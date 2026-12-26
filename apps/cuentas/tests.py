from unittest.mock import Mock, patch

from django.contrib import admin
from django.contrib.auth.admin import UserAdmin as BaseUserAdmin
from django.contrib.auth.models import UserManager
from django.contrib.contenttypes.fields import GenericForeignKey
from django.contrib.contenttypes.models import ContentType
from django.core.exceptions import PermissionDenied, ValidationError
from django.db import IntegrityError, connection, transaction, models
from django.db.models import ProtectedError
from django.test import RequestFactory, SimpleTestCase, TestCase

from .admin import UsuarioAdmin
from .models import HistorialOperacion, Usuario, UsuarioManager
from .services.auditoria import (
    registrar,
    registrar_autenticacion,
    registrar_denegacion,
    registrar_rechazo,
)

PERMISOS_ADMIN_NORMAL = {
    "cuentas.add_usuario",
    "cuentas.change_usuario",
    "cuentas.view_usuario",
}


def _usuario(
    pk,
    is_superuser=False,
    is_staff=True,
    is_active=True,
    permisos=PERMISOS_ADMIN_NORMAL,
):
    usuario = Mock(
        pk=pk,
        rol=Usuario.Rol.ADMINISTRADOR,
        is_superuser=is_superuser,
        is_staff=is_staff,
        is_active=is_active,
        is_authenticated=True,
    )
    if is_superuser:
        usuario.has_perm = Mock(return_value=True)
    else:
        usuario.has_perm = Mock(side_effect=lambda codename: codename in permisos)
    return usuario


def _objetivo(pk, rol=Usuario.Rol.USUARIO, is_superuser=False):
    return Mock(pk=pk, rol=rol, is_superuser=is_superuser)


class UsuarioModeloTests(SimpleTestCase):
    """Pruebas del modelo que no requieren base de datos."""

    def test_rol_por_defecto_es_usuario(self):
        self.assertEqual(Usuario(username="prueba").rol, Usuario.Rol.USUARIO)

    def test_roles_disponibles(self):
        self.assertEqual(
            list(Usuario.Rol.choices),
            [("administrador", "Administrador"), ("usuario", "Usuario")],
        )

    def test_es_administrador_por_rol(self):
        usuario = Usuario(username="prueba", rol=Usuario.Rol.ADMINISTRADOR)
        self.assertTrue(usuario.es_administrador)

    def test_es_administrador_falso_para_usuario(self):
        usuario = Usuario(username="prueba", rol=Usuario.Rol.USUARIO)
        self.assertFalse(usuario.es_administrador)

    def test_es_administrador_para_superusuario(self):
        usuario = Usuario(
            username="prueba",
            rol=Usuario.Rol.USUARIO,
            is_superuser=True,
        )
        self.assertTrue(usuario.es_administrador)

    def test_manager_personalizado(self):
        self.assertIsInstance(Usuario.objects, UsuarioManager)

    def test_restricciones_de_rol(self):
        nombres = {restriccion.name for restriccion in Usuario._meta.constraints}
        self.assertIn("cuentas_usuario_rol_valido", nombres)
        self.assertIn("cuentas_usuario_superusuario_administrador", nombres)

    def test_str_usa_nombre_completo(self):
        usuario = Usuario(username="prueba", first_name="Ana", last_name="Pérez")
        self.assertEqual(str(usuario), "Ana Pérez")

    def test_str_usa_username_sin_nombre(self):
        self.assertEqual(str(Usuario(username="prueba")), "prueba")

    def test_save_fuerza_rol_de_superusuario(self):
        usuario = Usuario(
            username="prueba",
            rol=Usuario.Rol.USUARIO,
            is_superuser=True,
        )
        with patch.object(models.Model, "save") as guardar:
            usuario.save()
        self.assertEqual(usuario.rol, Usuario.Rol.ADMINISTRADOR)
        guardar.assert_called_once()

    def test_save_respeta_rol_de_usuario_normal(self):
        usuario = Usuario(username="prueba", rol=Usuario.Rol.USUARIO)
        with patch.object(models.Model, "save"):
            usuario.save()
        self.assertEqual(usuario.rol, Usuario.Rol.USUARIO)

    def test_save_anade_rol_a_update_fields(self):
        usuario = Usuario(
            username="prueba",
            rol=Usuario.Rol.USUARIO,
            is_superuser=True,
        )
        with patch.object(models.Model, "save") as guardar:
            usuario.save(update_fields=["last_login"])
        _, kwargs = guardar.call_args
        self.assertEqual(set(kwargs["update_fields"]), {"last_login", "rol"})

    def test_create_superuser_asigna_rol(self):
        with patch.object(
            UserManager,
            "create_superuser",
            return_value="creado",
        ) as crear:
            resultado = Usuario.objects.create_superuser(
                "prueba",
                "prueba@example.com",
                "clave",
            )
        self.assertEqual(resultado, "creado")
        self.assertEqual(
            crear.call_args.kwargs.get("rol"),
            Usuario.Rol.ADMINISTRADOR,
        )


class UsuarioAdminTests(SimpleTestCase):
    """Pruebas de autorización del admin sin base de datos."""

    def setUp(self):
        self.model_admin = UsuarioAdmin(Usuario, admin.site)
        self.factory = RequestFactory()
        self.superuser = _usuario(1, is_superuser=True)
        self.admin = _usuario(2)
        self.otro_admin = _objetivo(4, rol=Usuario.Rol.ADMINISTRADOR)
        self.usuario_normal = _objetivo(3)

    def _request(self, usuario):
        request = self.factory.get("/admin/")
        request.user = usuario
        return request

    def _campos(self, fieldsets):
        return [
            campo
            for _, opciones in fieldsets
            for campo in opciones.get("fields", ())
        ]

    # --- fieldsets y formularios ---

    def test_no_superusuario_no_ve_campos_reservados(self):
        fieldsets = self.model_admin.get_fieldsets(
            self._request(self.admin),
            obj=Usuario(username="prueba"),
        )
        campos = self._campos(fieldsets)
        for campo in UsuarioAdmin.CAMPOS_RESERVADOS_A_SUPERUSUARIO:
            self.assertNotIn(campo, campos)

    def test_no_superusuario_no_ve_rol_al_crear(self):
        fieldsets = self.model_admin.get_fieldsets(self._request(self.admin), obj=None)
        self.assertNotIn("rol", self._campos(fieldsets))

    def test_superusuario_ve_campos_reservados(self):
        fieldsets = self.model_admin.get_fieldsets(
            self._request(self.superuser),
            obj=Usuario(username="prueba"),
        )
        campos = self._campos(fieldsets)
        for campo in UsuarioAdmin.CAMPOS_RESERVADOS_A_SUPERUSUARIO:
            self.assertIn(campo, campos)

    def test_formulario_edicion_admin_normal_usa_lista_blanca(self):
        formulario = self.model_admin.get_form(
            self._request(self.admin),
            obj=self.usuario_normal,
        )
        campos = set(formulario.base_fields)
        self.assertEqual(
            campos,
            set(UsuarioAdmin.CAMPOS_PERMITIDOS_EDICION_ADMIN_NORMAL),
        )

    def test_formulario_alta_admin_normal_no_permite_rol_ni_privilegios(self):
        formulario = self.model_admin.get_form(self._request(self.admin), obj=None)
        campos = set(formulario.base_fields)
        self.assertEqual(
            campos,
            set(UsuarioAdmin.CAMPOS_PERMITIDOS_ALTA_ADMIN_NORMAL),
        )

    def test_formulario_alta_superusuario_incluye_rol(self):
        formulario = self.model_admin.get_form(self._request(self.superuser), obj=None)
        campos = set(formulario.base_fields)
        self.assertIn("rol", campos)
        self.assertNotIn("is_staff", campos)
        self.assertNotIn("groups", campos)

    def test_formulario_edicion_superusuario_incluye_todos(self):
        formulario = self.model_admin.get_form(
            self._request(self.superuser),
            obj=self.otro_admin,
        )
        campos = set(formulario.base_fields)
        for campo in UsuarioAdmin.CAMPOS_RESERVADOS_A_SUPERUSUARIO:
            self.assertIn(campo, campos)

    def test_fechas_solo_lectura_para_admin_normal(self):
        readonly = self.model_admin.get_readonly_fields(
            self._request(self.admin),
            obj=self.usuario_normal,
        )
        for campo in UsuarioAdmin.CAMPOS_SOLO_LECTURA_ADMIN_NORMAL:
            self.assertIn(campo, readonly)

    def test_fechas_no_son_solo_lectura_para_superusuario(self):
        readonly = self.model_admin.get_readonly_fields(
            self._request(self.superuser),
            obj=self.usuario_normal,
        )
        for campo in UsuarioAdmin.CAMPOS_SOLO_LECTURA_ADMIN_NORMAL:
            self.assertNotIn(campo, readonly)

    # --- consulta y visibilidad ---

    def test_get_queryset_admin_normal_excluye_otros_administradores(self):
        qs = Mock()
        qs.order_by.return_value = qs
        qs.filter.return_value = qs
        with patch.object(Usuario._default_manager, "get_queryset", return_value=qs):
            self.model_admin.get_queryset(self._request(self.admin))
        qs.filter.assert_called_once()
        condicion = str(qs.filter.call_args.args[0])
        self.assertIn("is_superuser", condicion)
        self.assertIn("rol", condicion)

    def test_get_queryset_superusuario_no_filtra(self):
        qs = Mock()
        qs.order_by.return_value = qs
        qs.filter.return_value = qs
        with patch.object(Usuario._default_manager, "get_queryset", return_value=qs):
            self.model_admin.get_queryset(self._request(self.superuser))
        qs.filter.assert_not_called()

    # --- permisos ---

    def test_no_superusuario_no_puede_ver_otro_administrador(self):
        request = self._request(self.admin)
        self.assertFalse(
            self.model_admin.has_view_permission(request, self.otro_admin)
        )

    def test_no_superusuario_puede_ver_usuario_normal(self):
        request = self._request(self.admin)
        self.assertTrue(
            self.model_admin.has_view_permission(request, self.usuario_normal)
        )

    def test_no_superusuario_no_puede_cambiar_superusuario(self):
        objetivo = Mock(pk=5, rol=Usuario.Rol.ADMINISTRADOR, is_superuser=True)
        self.assertFalse(
            self.model_admin.has_change_permission(self._request(self.admin), objetivo)
        )

    def test_no_superusuario_no_puede_cambiar_otro_administrador(self):
        self.assertFalse(
            self.model_admin.has_change_permission(
                self._request(self.admin),
                self.otro_admin,
            )
        )

    def test_no_superusuario_puede_cambiar_usuario_normal(self):
        self.assertTrue(
            self.model_admin.has_change_permission(
                self._request(self.admin),
                self.usuario_normal,
            )
        )

    def test_no_superusuario_puede_cambiar_propia_cuenta(self):
        self.assertTrue(
            self.model_admin.has_change_permission(self._request(self.admin), self.admin)
        )

    def test_no_superusuario_no_puede_borrar_usuarios(self):
        con_permiso = _usuario(
            6,
            permisos=PERMISOS_ADMIN_NORMAL | {"cuentas.delete_usuario"},
        )
        request = self._request(con_permiso)
        self.assertFalse(self.model_admin.has_delete_permission(request))
        self.assertFalse(
            self.model_admin.has_delete_permission(request, self.usuario_normal)
        )

    def test_no_superusuario_no_tiene_accion_borrar_seleccionados(self):
        acciones = self.model_admin.get_actions(self._request(self.admin))
        self.assertNotIn("delete_selected", acciones)

    def test_superusuario_puede_cambiar_y_borrar_otro_administrador(self):
        request = self._request(self.superuser)
        self.assertTrue(
            self.model_admin.has_change_permission(request, self.otro_admin)
        )
        self.assertTrue(
            self.model_admin.has_delete_permission(request, self.otro_admin)
        )

    def test_superusuario_puede_crear_usuarios(self):
        self.assertTrue(
            self.model_admin.has_add_permission(self._request(self.superuser))
        )

    def test_admin_normal_puede_crear_usuarios(self):
        self.assertTrue(
            self.model_admin.has_add_permission(self._request(self.admin))
        )

    # --- contraseñas ---

    def test_admin_normal_no_puede_cambiar_contrasena_de_otro_admin(self):
        request = self._request(self.admin)
        with patch.object(
            self.model_admin, "get_object", return_value=self.otro_admin
        ), patch.object(
            BaseUserAdmin,
            "user_change_password",
            return_value="ok",
        ) as delegar:
            with self.assertRaises(PermissionDenied):
                self.model_admin.user_change_password(request, "4")
        delegar.assert_not_called()

    def test_admin_normal_puede_cambiar_su_propia_contrasena(self):
        request = self._request(self.admin)
        with patch.object(self.model_admin, "get_object", return_value=self.admin), patch.object(
            BaseUserAdmin,
            "user_change_password",
            return_value="ok",
        ) as delegar:
            resultado = self.model_admin.user_change_password(request, "2")
        self.assertEqual(resultado, "ok")
        delegar.assert_called_once()

    def test_admin_normal_puede_cambiar_contrasena_de_usuario_normal(self):
        request = self._request(self.admin)
        with patch.object(
            self.model_admin, "get_object", return_value=self.usuario_normal
        ), patch.object(
            BaseUserAdmin,
            "user_change_password",
            return_value="ok",
        ) as delegar:
            resultado = self.model_admin.user_change_password(request, "3")
        self.assertEqual(resultado, "ok")
        delegar.assert_called_once()

    def test_user_change_password_de_superusuario_delega(self):
        request = self._request(self.superuser)
        with patch.object(self.model_admin, "get_object") as buscar, patch.object(
            BaseUserAdmin,
            "user_change_password",
            return_value="ok",
        ) as delegar:
            resultado = self.model_admin.user_change_password(request, "4")
        self.assertEqual(resultado, "ok")
        buscar.assert_not_called()
        delegar.assert_called_once()

    # --- guardado ---

    def test_save_model_admin_normal_fuerza_valores_en_alta(self):
        obj = Mock(pk=9, rol=Usuario.Rol.ADMINISTRADOR, is_staff=True, is_superuser=True)
        with patch.object(BaseUserAdmin, "save_model") as guardar:
            self.model_admin.save_model(
                self._request(self.admin),
                obj,
                Mock(),
                False,
            )
        self.assertEqual(obj.rol, Usuario.Rol.USUARIO)
        self.assertFalse(obj.is_staff)
        self.assertFalse(obj.is_superuser)
        guardar.assert_called_once()

    def test_save_model_admin_normal_no_puede_editar_otro_admin(self):
        with patch.object(BaseUserAdmin, "save_model") as guardar:
            with self.assertRaises(PermissionDenied):
                self.model_admin.save_model(
                    self._request(self.admin),
                    self.otro_admin,
                    Mock(),
                    True,
                )
        guardar.assert_not_called()

    def test_save_model_admin_normal_no_puede_convertir_usuario_en_admin(self):
        obj = Mock(pk=3, rol=Usuario.Rol.USUARIO, is_staff=True, is_superuser=False)
        with patch.object(BaseUserAdmin, "save_model") as guardar:
            self.model_admin.save_model(
                self._request(self.admin),
                obj,
                Mock(),
                True,
            )
        self.assertEqual(obj.rol, Usuario.Rol.USUARIO)
        self.assertFalse(obj.is_staff)
        self.assertFalse(obj.is_superuser)
        guardar.assert_called_once()

    def test_save_model_admin_normal_puede_editar_propia_cuenta(self):
        with patch.object(BaseUserAdmin, "save_model") as guardar:
            self.model_admin.save_model(
                self._request(self.admin),
                self.admin,
                Mock(),
                True,
            )
        guardar.assert_called_once()

    # --- protección contra auto-desactivación ---

    def test_save_model_admin_normal_no_puede_desactivar_propia_cuenta(self):
        objetivo = _usuario(2)
        objetivo.is_active = False
        with patch.object(BaseUserAdmin, "save_model") as guardar:
            with self.assertRaises(PermissionDenied):
                self.model_admin.save_model(
                    self._request(self.admin),
                    objetivo,
                    Mock(),
                    True,
                )
        guardar.assert_not_called()

    def test_barrera_save_model_no_depende_del_formulario(self):
        objetivo = _usuario(2)
        objetivo.is_active = False
        formulario = Mock()
        formulario.cleaned_data = {"is_active": True}
        with patch.object(BaseUserAdmin, "save_model") as guardar:
            with self.assertRaises(PermissionDenied):
                self.model_admin.save_model(
                    self._request(self.admin),
                    objetivo,
                    formulario,
                    True,
                )
        guardar.assert_not_called()

    def test_is_active_solo_lectura_en_propia_cuenta(self):
        request = self._request(self.admin)
        readonly = self.model_admin.get_readonly_fields(request, self.admin)
        self.assertIn("is_active", readonly)
        formulario = self.model_admin.get_form(request, obj=self.admin)
        self.assertNotIn("is_active", formulario.base_fields)

    def test_admin_normal_puede_cambiar_contrasena_propia_tras_proteccion(self):
        request = self._request(self.admin)
        with patch.object(
            self.model_admin, "get_object", return_value=self.admin
        ), patch.object(
            BaseUserAdmin,
            "user_change_password",
            return_value="ok",
        ) as delegar, patch.object(
            BaseUserAdmin,
            "save_model",
        ) as guardar:
            resultado = self.model_admin.user_change_password(request, "2")
        self.assertEqual(resultado, "ok")
        delegar.assert_called_once()
        guardar.assert_not_called()

    def test_admin_normal_puede_desactivar_usuario_normal(self):
        objetivo = _objetivo(3)
        objetivo.is_active = False
        with patch.object(BaseUserAdmin, "save_model") as guardar:
            self.model_admin.save_model(
                self._request(self.admin),
                objetivo,
                Mock(),
                True,
            )
        guardar.assert_called_once()
        self.assertFalse(objetivo.is_active)

    def test_superusuario_conserva_auto_desactivacion(self):
        request = self._request(self.superuser)
        readonly = self.model_admin.get_readonly_fields(request, self.superuser)
        self.assertNotIn("is_active", readonly)
        objetivo = self.superuser
        objetivo.is_active = False
        with patch.object(BaseUserAdmin, "save_model") as guardar:
            self.model_admin.save_model(request, objetivo, Mock(), True)
        guardar.assert_called_once()

    def test_save_related_admin_normal_limpia_grupos_y_permisos_en_alta(self):
        instancia = Mock()
        instancia.groups = Mock()
        instancia.user_permissions = Mock()
        formulario = Mock(instance=instancia)
        with patch.object(BaseUserAdmin, "save_related") as guardar:
            self.model_admin.save_related(
                self._request(self.admin),
                formulario,
                [],
                False,
            )
        instancia.groups.clear.assert_called_once()
        instancia.user_permissions.clear.assert_called_once()
        guardar.assert_called_once()

    # --- acceso al panel ---

    def test_usuario_normal_no_accede_al_panel(self):
        request = self.factory.get("/admin/")
        request.user = _usuario(7, is_staff=False)
        self.assertFalse(admin.site.has_permission(request))

        request.user = _usuario(7, is_staff=True, is_active=False)
        self.assertFalse(admin.site.has_permission(request))

    def test_admin_normal_accede_al_panel(self):
        request = self.factory.get("/admin/")
        request.user = self.admin
        self.assertTrue(admin.site.has_permission(request))


# ---------------------------------------------------------------------------
# GRUPO A — HistorialOperacion: memoria y validaciones (sin BD)
# ---------------------------------------------------------------------------

class TestHistorialOperacionMemoria(SimpleTestCase):
    """Pruebas de HistorialOperacion que no requieren base de datos."""

    def test_campos_y_tipos(self):
        """Verifica campos y tipos del modelo."""
        self.assertIs(HistorialOperacion._meta.get_field("id").get_internal_type(), "BigAutoField")
        self.assertIsInstance(HistorialOperacion._meta.get_field("content_type"), models.ForeignKey)
        self.assertIsInstance(HistorialOperacion._meta.get_field("object_id"), models.CharField)
        self.assertIsInstance(HistorialOperacion._meta.get_field("usuario"), models.ForeignKey)
        self.assertIsInstance(HistorialOperacion._meta.get_field("accion"), models.CharField)
        self.assertIsInstance(HistorialOperacion._meta.get_field("detalle"), models.JSONField)
        self.assertIsInstance(HistorialOperacion._meta.get_field("fecha"), models.DateTimeField)

    def test_object_id_max_length_64(self):
        """object_id tiene max_length=64."""
        campo = HistorialOperacion._meta.get_field("object_id")
        self.assertEqual(campo.max_length, 64)
        self.assertFalse(campo.null)

    def test_usuario_nullable_set_null(self):
        """usuario es nullable y on_delete=SET_NULL."""
        campo = HistorialOperacion._meta.get_field("usuario")
        self.assertTrue(campo.null)
        self.assertTrue(campo.blank)
        self.assertEqual(campo.remote_field.on_delete, models.SET_NULL)

    def test_content_type_protect(self):
        """content_type es ForeignKey a ContentType con PROTECT."""
        campo = HistorialOperacion._meta.get_field("content_type")
        self.assertEqual(campo.remote_field.model, ContentType)
        self.assertEqual(campo.remote_field.on_delete, models.PROTECT)
        self.assertFalse(campo.null)

    def test_accion_choices_exactos(self):
        """Choices de accion contienen exactamente las 7 acciones aprobadas."""
        campo = HistorialOperacion._meta.get_field("accion")
        opciones = dict(campo.choices)
        esperadas = {
            "CREAR": "Crear",
            "MODIFICAR": "Modificar",
            "TRANSICION_ESTADO": "Transicion de estado",
            "RECHAZO": "Rechazo",
            "DENEGADO": "Denegado",
            "INICIO_SESION": "Inicio de sesion",
            "CIERRE_SESION": "Cierre de sesion",
        }
        self.assertEqual(set(opciones.keys()), set(esperadas.keys()))
        self.assertEqual(opciones, esperadas)
        self.assertEqual(campo.max_length, 50)
        self.assertFalse(campo.null)

    def test_detalle_nullable_blank(self):
        """detalle es JSONField nullable y blank."""
        campo = HistorialOperacion._meta.get_field("detalle")
        self.assertIsInstance(campo, models.JSONField)
        self.assertTrue(campo.null)
        self.assertTrue(campo.blank)

    def test_fecha_auto_now_add(self):
        """fecha es DateTimeField con auto_now_add=True."""
        campo = HistorialOperacion._meta.get_field("fecha")
        self.assertTrue(campo.auto_now_add)

    def test_genericforeignkey_resolucion(self):
        """GenericForeignKey se construye con content_type y object_id."""
        gfk = HistorialOperacion._meta.get_field("objeto")
        self.assertIsInstance(gfk, GenericForeignKey)
        self.assertEqual(gfk.ct_field, "content_type")
        self.assertEqual(gfk.fk_field, "object_id")

    def test_conjunto_inmutabilidad_todos_los_campos(self):
        """Todos los campos de HistorialOperacion son inmutables (incluye usuario)."""
        from apps.cuentas.models import CAMPOS_HISTORIALOPERACION_INMUTABLES
        self.assertEqual(
            CAMPOS_HISTORIALOPERACION_INMUTABLES,
            frozenset(
                {
                    "content_type",
                    "object_id",
                    "usuario",
                    "accion",
                    "detalle",
                    "fecha",
                }
            ),
        )

    def test_accion_no_permitida_rechazada(self):
        """Validacion de accion rechaza valores fuera del conjunto cerrado."""
        from apps.cuentas.services.auditoria.core import _validar_accion
        with self.assertRaises(ValidationError):
            _validar_accion("ACCION_INEXISTENTE")
        with self.assertRaises(ValidationError):
            _validar_accion(123)

    def test_detalle_clave_prohibida_rechazada(self):
        """Validacion de detalle rechaza claves prohibidas (secretos/credenciales)."""
        from apps.cuentas.services.auditoria.core import _validar_detalle
        with self.assertRaises(ValidationError):
            _validar_detalle({"modelo": "Usuario", "password": "secreto"}, "CREAR")
        with self.assertRaises(ValidationError):
            _validar_detalle({"modelo": "Usuario", "token": "abc"}, "CREAR")
        # detalle valido para CREAR
        self.assertEqual(
            _validar_detalle({"modelo": "Usuario", "resumen": "prueba"}, "CREAR"),
            {"modelo": "Usuario", "resumen": "prueba"},
        )
        self.assertIsNone(_validar_detalle(None, "CREAR"))

    def test_detalle_solo_claves_permitidas_crear(self):
        """CREAR acepta solo sus claves permitidas."""
        from apps.cuentas.services.auditoria.core import _validar_detalle
        resultado = _validar_detalle(
            {"modelo": "Usuario", "resumen": "alta"}, "CREAR"
        )
        self.assertEqual(resultado, {"modelo": "Usuario", "resumen": "alta"})

    def test_detalle_rechaza_clave_de_otra_accion(self):
        """Una accion no acepta claves de otra accion."""
        from apps.cuentas.services.auditoria.core import _validar_detalle
        # "estado_antes" es de TRANSICION_ESTADO, no de CREAR
        with self.assertRaises(ValidationError):
            _validar_detalle(
                {"modelo": "Usuario", "estado_antes": "activo"}, "CREAR"
            )

    def test_detalle_rechaza_clave_desconocida(self):
        """Claves desconocidas se rechazan."""
        from apps.cuentas.services.auditoria.core import _validar_detalle
        with self.assertRaises(ValidationError):
            _validar_detalle(
                {"modelo": "Usuario", "campo_inventado": "x"}, "CREAR"
            )

    def test_detalle_rechaza_tipo_incorrecto(self):
        """Tipos incorrectos se rechazan."""
        from apps.cuentas.services.auditoria.core import _validar_detalle
        with self.assertRaises(ValidationError):
            _validar_detalle({"modelo": 123}, "CREAR")

    def test_detalle_rechaza_cadena_demasiado_larga(self):
        """Cadenas que exceden límites se rechazan."""
        from apps.cuentas.services.auditoria.core import _validar_detalle
        with self.assertRaises(ValidationError):
            _validar_detalle({"modelo": "X" * 51}, "CREAR")

    def test_detalle_rechaza_booleano(self):
        """Booleanos no se aceptan como str."""
        from apps.cuentas.services.auditoria.core import _validar_detalle
        with self.assertRaises(ValidationError):
            _validar_detalle({"modelo": True}, "CREAR")

    def test_detalle_rechaza_estructura_anidada(self):
        """Estructuras anidadas se rechazan."""
        from apps.cuentas.services.auditoria.core import _validar_detalle
        with self.assertRaises(ValidationError):
            _validar_detalle(
                {"modelo": "Usuario", "resumen": {"clave": "valor"}}, "CREAR"
            )

    def test_detalle_rechaza_lista(self):
        """Listas se rechazan."""
        from apps.cuentas.services.auditoria.core import _validar_detalle
        with self.assertRaises(ValidationError):
            _validar_detalle({"modelo": ["a", "b"]}, "CREAR")

    def test_detalle_rechaza_objeto_python_arbitrario(self):
        """Objetos Python arbitrarios se rechazan."""
        from apps.cuentas.services.auditoria.core import _validar_detalle

        class MiClase:
            pass

        with self.assertRaises(ValidationError):
            _validar_detalle({"modelo": MiClase()}, "CREAR")

    def test_detalle_no_permite_secreto_bajo_clave_inocua(self):
        """Secretos no pueden introducirse bajo claves aparentemente inocuas."""
        from apps.cuentas.services.auditoria.core import _validar_detalle
        # "resumen" es clave permitida para CREAR, pero su valor es string limitado.
        # Un diccionario anidado con secreto se rechaza por no ser str.
        with self.assertRaises(ValidationError):
            _validar_detalle(
                {"modelo": "Usuario", "resumen": {"password": "secreto"}}, "CREAR"
            )

    def test_detalle_valido_sigue_registrandose(self):
        """Detalles validos siguen pudiendo registrarse."""
        from apps.cuentas.services.auditoria.core import _validar_detalle
        resultado = _validar_detalle(
            {"modelo": "Estacion", "resumen": "Creada GTBY"}, "CREAR"
        )
        self.assertEqual(resultado, {"modelo": "Estacion", "resumen": "Creada GTBY"})

    def test_registrar_autenticacion_rechaza_detalle_ajeno(self):
        """registrar_autenticacion no admite detalles ajenos a su esquema."""
        from apps.cuentas.services.auditoria.core import registrar_autenticacion
        # "modelo" no esta permitido en INICIO_SESION
        with self.assertRaises(ValidationError):
            registrar_autenticacion(
                accion="INICIO_SESION", detalle={"modelo": "Usuario"}
            )
        with self.assertRaises(ValidationError):
            registrar_autenticacion(
                accion="CIERRE_SESION", detalle={"origen": "web", "extra": "dato"}
            )


# ---------------------------------------------------------------------------
# GRUPO B — HistorialOperacion: base de datos
# ---------------------------------------------------------------------------

class TestHistorialOperacionBD(TestCase):
    """Pruebas de HistorialOperacion que requieren base de datos."""

    def _crear_usuario(self, username="usuario_historial", **sobreescritura):
        datos = {
            "username": username,
            "email": f"{username}@example.com",
            "password": "testpass123",
        }
        datos.update(sobreescritura)
        return Usuario.objects.create_user(**datos)

    def _crear_historial_valido(self, objeto=None, usuario=None, accion="CREAR", detalle=None):
        if objeto is None:
            objeto = self._crear_usuario(username="objeto_auditado")
        return registrar(
            objeto=objeto,
            accion=accion,
            usuario=usuario,
            detalle=detalle,
        )

    # --- Creacion mediante el servicio ---

    def test_crear_historial_mediante_servicio(self):
        """Creacion de historial mediante registrar()."""
        usuario = self._crear_usuario()
        objeto = self._crear_usuario(username="auditado")
        historial = self._crear_historial_valido(objeto=objeto, usuario=usuario)
        self.assertIsNotNone(historial.pk)
        self.assertEqual(historial.accion, "CREAR")
        self.assertEqual(historial.usuario, usuario)
        self.assertIsNotNone(historial.fecha)
        self.assertEqual(historial.objeto, objeto)

    def test_crear_historial_sin_usuario(self):
        """Historial puede crearse sin usuario (usuario=None)."""
        objeto = self._crear_usuario(username="auditado_sin_usuario")
        historial = self._crear_historial_valido(objeto=objeto, usuario=None)
        self.assertIsNotNone(historial.pk)
        self.assertIsNone(historial.usuario)

    def test_crear_historial_con_detalle_valido(self):
        """Historial con detalle valido segun el esquema de la accion."""
        objeto = self._crear_usuario(username="auditado_detalle")
        historial = self._crear_historial_valido(
            objeto=objeto,
            accion="MODIFICAR",
            detalle={
                "modelo": "Usuario",
                "campo": "estado",
                "valor_antes": "activo",
                "valor_despues": "inactivo",
            },
        )
        self.assertEqual(
            historial.detalle,
            {
                "modelo": "Usuario",
                "campo": "estado",
                "valor_antes": "activo",
                "valor_despues": "inactivo",
            },
        )

    def test_registrar_rechaza_detalle_con_clave_desconocida(self):
        """registrar rechaza detalle con claves no permitidas para la accion."""
        objeto = self._crear_usuario(username="auditado_rechazo1")
        with self.assertRaises(ValidationError):
            registrar(
                objeto=objeto,
                accion="CREAR",
                detalle={"modelo": "Usuario", "clave_invalida": "x"},
            )

    def test_registrar_rechaza_detalle_con_tipo_incorrecto(self):
        """registrar rechaza detalle con tipo de valor incorrecto."""
        objeto = self._crear_usuario(username="auditado_rechazo2")
        with self.assertRaises(ValidationError):
            registrar(
                objeto=objeto,
                accion="CREAR",
                detalle={"modelo": 123},
            )

    def test_registrar_rechaza_detalle_cadena_demasiado_larga(self):
        """registrar rechaza detalle con cadena que excede el límite."""
        objeto = self._crear_usuario(username="auditado_rechazo3")
        with self.assertRaises(ValidationError):
            registrar(
                objeto=objeto,
                accion="CREAR",
                detalle={"modelo": "X" * 51},
            )

    def test_registrar_rechaza_detalle_booleano(self):
        """registrar rechaza detalle con booleano en lugar de str."""
        objeto = self._crear_usuario(username="auditado_rechazo4")
        with self.assertRaises(ValidationError):
            registrar(
                objeto=objeto,
                accion="CREAR",
                detalle={"modelo": True},
            )

    def test_registrar_rechaza_detalle_estructura_anidada(self):
        """registrar rechaza detalle con estructura anidada."""
        objeto = self._crear_usuario(username="auditado_rechazo5")
        with self.assertRaises(ValidationError):
            registrar(
                objeto=objeto,
                accion="CREAR",
                detalle={"modelo": "Usuario", "resumen": {"clave": "valor"}},
            )

    def test_registrar_rechaza_detalle_lista(self):
        """registrar rechaza detalle con lista como valor."""
        objeto = self._crear_usuario(username="auditado_rechazo6")
        with self.assertRaises(ValidationError):
            registrar(
                objeto=objeto,
                accion="CREAR",
                detalle={"modelo": ["a", "b"]},
            )

    def test_registrar_acepta_detalle_valido_por_accion(self):
        """registrar acepta detalle valido para cada accion permitida."""
        objeto = self._crear_usuario(username="auditado_valido")
        casos = [
            ("CREAR", {"modelo": "Usuario", "resumen": "alta"}),
            ("MODIFICAR", {"modelo": "Usuario", "campo": "estado"}),
            (
                "TRANSICION_ESTADO",
                {"modelo": "Usuario", "estado_antes": "activo", "estado_despues": "inactivo"},
            ),
            ("RECHAZO", {"modelo": "Usuario", "motivo": "validacion"}),
            ("DENEGADO", {"modelo": "Usuario", "motivo": "permiso"}),
            ("INICIO_SESION", {"origen": "web", "resultado": "exitoso"}),
            ("CIERRE_SESION", {"origen": "web", "resultado": "exitoso"}),
        ]
        for accion, detalle in casos:
            with self.subTest(accion=accion):
                historial = self._crear_historial_valido(
                    objeto=objeto, accion=accion, detalle=detalle
                )
                self.assertEqual(historial.accion, accion)
                self.assertEqual(historial.detalle, detalle)

    def test_registrar_denegacion_rechaza_detalle_invalido(self):
        """registrar_denegacion rechaza detalle con claves no permitidas."""
        objeto = self._crear_usuario(username="auditado_den_rechazo")
        with self.assertRaises(ValidationError):
            registrar_denegacion(
                objeto=objeto,
                accion="DENEGADO",
                detalle={"modelo": "Usuario", "motivo": "permiso", "extra": "dato"},
            )

    def test_registrar_rechazo_rechaza_detalle_invalido(self):
        """registrar_rechazo rechaza detalle con claves no permitidas."""
        objeto = self._crear_usuario(username="auditado_rech_rechazo")
        with self.assertRaises(ValidationError):
            registrar_rechazo(
                objeto=objeto,
                accion="RECHAZO",
                detalle={"modelo": "Usuario", "motivo": "val", "clave_extra": "x"},
            )

    def test_registrar_autenticacion_rechaza_detalle_invalido(self):
        """registrar_autenticacion rechaza detalle ajeno a su esquema."""
        objeto = self._crear_usuario(username="auditado_auth_rechazo")
        with self.assertRaises(ValidationError):
            registrar_autenticacion(
                accion="INICIO_SESION",
                usuario=objeto,
                detalle={"modelo": "Usuario", "origen": "web"},
            )

    # --- Inmutabilidad: save() ---

    def test_save_modifica_usuario_rechazado(self):
        """save() rechazado al modificar usuario de historial existente."""
        historial = self._crear_historial_valido()
        otro_usuario = self._crear_usuario(username="otro_usuario")
        historial.usuario = otro_usuario
        with self.assertRaises(ValidationError):
            historial.save()

    def test_save_modifica_accion_rechazado(self):
        """save() rechazado al modificar accion."""
        historial = self._crear_historial_valido()
        historial.accion = "MODIFICAR"
        with self.assertRaises(ValidationError):
            historial.save()

    def test_save_modifica_detalle_rechazado(self):
        """save() rechazado al modificar detalle."""
        historial = self._crear_historial_valido()
        historial.detalle = {"nuevo": "valor"}
        with self.assertRaises(ValidationError):
            historial.save()

    def test_save_modifica_content_type_rechazado(self):
        """save() rechazado al modificar content_type."""
        historial = self._crear_historial_valido()
        # Cambiar a un content_type diferente (HistorialOperacion mismo)
        otro_ct = ContentType.objects.get_for_model(HistorialOperacion)
        self.assertNotEqual(otro_ct.pk, historial.content_type.pk)
        historial.content_type = otro_ct
        with self.assertRaises(ValidationError):
            historial.save()

    def test_save_modifica_fecha_rechazado(self):
        """save() rechazado al modificar fecha."""
        historial = self._crear_historial_valido()
        from datetime import datetime, timezone
        historial.fecha = datetime(2020, 1, 1, tzinfo=timezone.utc)
        with self.assertRaises(ValidationError):
            historial.save()

    def test_save_modifica_object_id_rechazado(self):
        """save() rechazado al modificar object_id."""
        historial = self._crear_historial_valido()
        historial.object_id = "99999"
        with self.assertRaises(ValidationError):
            historial.save()

    # --- Inmutabilidad: QuerySet.update() ---

    def test_queryset_update_modifica_usuario_rechazado(self):
        """QuerySet.update() rechazado al modificar usuario."""
        historial = self._crear_historial_valido()
        otro_usuario = self._crear_usuario(username="otro_usuario_update")
        with self.assertRaises(ValidationError):
            HistorialOperacion.objects.filter(pk=historial.pk).update(usuario=otro_usuario)

    def test_queryset_update_modifica_accion_rechazado(self):
        """QuerySet.update() rechazado al modificar accion."""
        historial = self._crear_historial_valido()
        with self.assertRaises(ValidationError):
            HistorialOperacion.objects.filter(pk=historial.pk).update(accion="MODIFICAR")

    def test_queryset_update_modifica_detalle_rechazado(self):
        """QuerySet.update() rechazado al modificar detalle."""
        historial = self._crear_historial_valido()
        with self.assertRaises(ValidationError):
            HistorialOperacion.objects.filter(pk=historial.pk).update(detalle={"x": 1})

    def test_queryset_update_modifica_fecha_rechazado(self):
        """QuerySet.update() rechazado al modificar fecha."""
        historial = self._crear_historial_valido()
        with self.assertRaises(ValidationError):
            HistorialOperacion.objects.filter(pk=historial.pk).update(fecha="2020-01-01")

    # --- Inmutabilidad: bulk_update() ---

    def test_bulk_update_modifica_usuario_rechazado(self):
        """bulk_update() rechazado al modificar usuario."""
        historial = self._crear_historial_valido()
        otro_usuario = self._crear_usuario(username="otro_usuario_bulk")
        historial.usuario = otro_usuario
        with self.assertRaises(ValidationError):
            HistorialOperacion.objects.bulk_update([historial], ["usuario"])

    def test_bulk_update_modifica_accion_rechazado(self):
        """bulk_update() rechazado al modificar accion."""
        historial = self._crear_historial_valido()
        historial.accion = "MODIFICAR"
        with self.assertRaises(ValidationError):
            HistorialOperacion.objects.bulk_update([historial], ["accion"])

    def test_bulk_update_modifica_detalle_rechazado(self):
        """bulk_update() rechazado al modificar detalle."""
        historial = self._crear_historial_valido()
        historial.detalle = {"x": 1}
        with self.assertRaises(ValidationError):
            HistorialOperacion.objects.bulk_update([historial], ["detalle"])

    # --- Eliminacion rechazada ---

    def test_model_delete_rechazado(self):
        """Model.delete() rechazado para cualquier registro de historial."""
        historial = self._crear_historial_valido()
        with self.assertRaises(ValidationError):
            historial.delete()
        # El registro debe seguir existiendo
        self.assertTrue(HistorialOperacion.objects.filter(pk=historial.pk).exists())

    def test_queryset_delete_rechazado(self):
        """QuerySet.delete() rechazado para cualquier registro de historial."""
        historial = self._crear_historial_valido()
        with self.assertRaises(ValidationError):
            HistorialOperacion.objects.filter(pk=historial.pk).delete()
        self.assertTrue(HistorialOperacion.objects.filter(pk=historial.pk).exists())

    # --- SET_NULL al eliminar usuario ---

    def test_eliminar_usuario_set_null_historial(self):
        """Eliminar un usuario establece usuario=NULL en el historial sin vulnerar inmutabilidad."""
        usuario_auditor = self._crear_usuario(username="auditor_para_borrar")
        objeto = self._crear_usuario(username="objeto_auditado")
        historial = self._crear_historial_valido(objeto=objeto, usuario=usuario_auditor, accion="CREAR")
        self.assertEqual(historial.usuario, usuario_auditor)

        usuario_auditor.delete()
        historial.refresh_from_db()
        self.assertIsNone(historial.usuario)
        # El registro de historial debe seguir existiendo (append-only)
        self.assertTrue(HistorialOperacion.objects.filter(pk=historial.pk).exists())

    def test_modificacion_ordinaria_usuario_rechazada(self):
        """Modificacion ordinaria de usuario por ORM queda rechazada."""
        historial = self._crear_historial_valido()
        otro_usuario = self._crear_usuario(username="otro_usuario_ord")
        # save() rechaza
        historial.usuario = otro_usuario
        with self.assertRaises(ValidationError):
            historial.save()
        # QuerySet.update() rechaza
        with self.assertRaises(ValidationError):
            HistorialOperacion.objects.filter(pk=historial.pk).update(usuario=otro_usuario)
        # bulk_update() rechaza
        historial.usuario = otro_usuario
        with self.assertRaises(ValidationError):
            HistorialOperacion.objects.bulk_update([historial], ["usuario"])
        # El usuario no debe haber cambiado
        historial.refresh_from_db()
        self.assertNotEqual(historial.usuario, otro_usuario)

    # --- Eliminacion de objeto auditado sin eliminar historial ---

    def test_eliminar_objeto_auditado_conserva_historial(self):
        """Eliminar el objeto auditado conserva el registro de historial (objeto=None)."""
        objeto = self._crear_usuario(username="objeto_que_se_borra")
        usuario = self._crear_usuario(username="auditor_objeto")
        historial = self._crear_historial_valido(objeto=objeto, usuario=usuario, accion="CREAR")
        historial_pk = historial.pk
        object_id_esperado = str(objeto.pk)

        objeto.delete()
        # El historial debe seguir existiendo
        self.assertTrue(HistorialOperacion.objects.filter(pk=historial_pk).exists())
        historial.refresh_from_db()
        self.assertIsNone(historial.objeto)
        self.assertEqual(historial.object_id, object_id_esperado)

    # --- Denegacion persistente despues de rollback ---

    def test_denegacion_persiste_despues_de_rollback(self):
        """Denegacion registrada mediante conexion independiente persiste despues de rollback externo."""
        objeto = self._crear_usuario(username="auditado_denegacion")

        # Registrar denegacion dentro de una transaccion externa que se revertira.
        # usuario=None evita problemas de FK con la conexion independiente
        # (los datos creados en el test estan en una transaccion de Django no commitida).
        try:
            with transaction.atomic():
                registrar_denegacion(
                    objeto=objeto,
                    accion="DENEGADO",
                    detalle={"modelo": "Usuario", "motivo": "prueba"},
                )
                # Provocar rollback de la transaccion externa
                raise IntegrityError("forzar rollback")
        except IntegrityError:
            pass

        # El registro de denegacion debe seguir existiendo (conexion independiente autocommit)
        self.assertTrue(
            HistorialOperacion.objects.filter(
                object_id=str(objeto.pk), accion="DENEGADO"
            ).exists()
        )

    def test_denegacion_persiste_dentro_de_atomic(self):
        """Denegacion persiste cuando la conexion principal ya esta dentro de transaction.atomic()."""
        objeto = self._crear_usuario(username="auditado_atomic")

        with transaction.atomic():
            registrar_denegacion(
                objeto=objeto,
                accion="DENEGADO",
                detalle={"modelo": "Usuario", "motivo": "atomic"},
            )
            # No hacer rollback aqui; solo verificar que el registro se creo
            self.assertTrue(
                HistorialOperacion.objects.filter(
                    object_id=str(objeto.pk), accion="DENEGADO"
                ).exists()
            )
        # Fuera de la transaccion, el registro debe seguir existiendo
        self.assertTrue(
            HistorialOperacion.objects.filter(
                object_id=str(objeto.pk), accion="DENEGADO"
            ).exists()
        )


# ---------------------------------------------------------------------------
# GRUPO C — HistorialOperacion: PostgreSQL real
# ---------------------------------------------------------------------------

class TestHistorialOperacionPostgreSQL(TestCase):
    """Pruebas de restricciones de HistorialOperacion en PostgreSQL real."""

    def _crear_usuario(self, username="usuario_pg", **sobreescritura):
        datos = {
            "username": username,
            "email": f"{username}@example.com",
            "password": "testpass123",
        }
        datos.update(sobreescritura)
        return Usuario.objects.create_user(**datos)

    # --- CheckConstraint de acciones ---

    def test_accion_invalida_rechazada_por_postgresql(self):
        """Accion invalida es rechazada por CheckConstraint de PostgreSQL."""
        objeto = self._crear_usuario(username="auditado_accion_invalida")
        usuario = self._crear_usuario(username="pg_user_accion")
        with self.assertRaises(IntegrityError):
            with transaction.atomic():
                HistorialOperacion.objects.create(
                    content_type=ContentType.objects.get_for_model(objeto),
                    object_id=str(objeto.pk),
                    usuario=usuario,
                    accion="ACCION_INEXISTENTE",
                )
                connection.check_constraints()

    # --- FK a ContentType ---

    def test_fk_content_type_invalida_rechazada(self):
        """FK a ContentType invalida es rechazada."""
        usuario = self._crear_usuario(username="pg_user_ct")
        with self.assertRaises(IntegrityError):
            with transaction.atomic():
                HistorialOperacion.objects.create(
                    content_type_id=99999,
                    object_id="1",
                    usuario=usuario,
                    accion="CREAR",
                )
                connection.check_constraints()

    # --- FK a usuario ---

    def test_fk_usuario_invalida_rechazada(self):
        """FK a usuario invalida es rechazada."""
        objeto = self._crear_usuario(username="auditado_fk_usuario")
        with self.assertRaises(IntegrityError):
            with transaction.atomic():
                HistorialOperacion.objects.create(
                    content_type=ContentType.objects.get_for_model(objeto),
                    object_id=str(objeto.pk),
                    usuario_id=99999,
                    accion="CREAR",
                )
                connection.check_constraints()

    # --- Comportamiento real de SET_NULL ---

    def test_set_null_real_al_eliminar_usuario(self):
        """SET_NULL real: eliminar usuario establece usuario=NULL en el historial."""
        usuario_auditor = self._crear_usuario(username="pg_auditor_borrar")
        objeto = self._crear_usuario(username="pg_objeto_auditado")
        historial = HistorialOperacion.objects.create(
            content_type=ContentType.objects.get_for_model(objeto),
            object_id=str(objeto.pk),
            usuario=usuario_auditor,
            accion="CREAR",
        )
        self.assertEqual(historial.usuario, usuario_auditor)

        usuario_auditor.delete()
        historial.refresh_from_db()
        self.assertIsNone(historial.usuario)

    # --- Indices ---

    def test_indice_compuesto_existe(self):
        """Indice compuesto (content_type, object_id) existe en PostgreSQL."""
        con = connection
        with con.cursor() as cur:
            cur.execute(
                """
                SELECT indexname FROM pg_indexes
                WHERE tablename = 'cuentas_historialoperacion'
                  AND indexname = 'cuentas_histop_obj_idx'
                """
            )
            resultado = cur.fetchone()
        self.assertIsNotNone(resultado, "El indice compuesto no existe en PostgreSQL")

    def test_indice_fecha_existe(self):
        """Indice simple sobre fecha existe en PostgreSQL."""
        con = connection
        with con.cursor() as cur:
            cur.execute(
                """
                SELECT indexname FROM pg_indexes
                WHERE tablename = 'cuentas_historialoperacion'
                  AND indexname = 'cuentas_histop_fecha_idx'
                """
            )
            resultado = cur.fetchone()
        self.assertIsNotNone(resultado, "El indice de fecha no existe en PostgreSQL")

    def test_ausencia_unicidad_no_aprobada(self):
        """No hay restriccion UNIQUE en el historial (múltiples registros por objeto)."""
        objeto = self._crear_usuario(username="pg_objeto_multiples")
        # Crear dos registros para el mismo objeto (debe permitirse)
        HistorialOperacion.objects.create(
            content_type=ContentType.objects.get_for_model(objeto),
            object_id=str(objeto.pk),
            accion="CREAR",
        )
        HistorialOperacion.objects.create(
            content_type=ContentType.objects.get_for_model(objeto),
            object_id=str(objeto.pk),
            accion="MODIFICAR",
        )
        self.assertEqual(
            HistorialOperacion.objects.filter(object_id=str(objeto.pk)).count(),
            2,
        )

    # --- E2: persistencia mediante conexion independiente y autocommit ---

    def test_e2_persistencia_conexion_independiente_autocommit(self):
        """E2: Denegacion persiste mediante conexion independiente despues de rollback externo."""
        objeto = self._crear_usuario(username="pg_e2_objeto")

        try:
            with transaction.atomic():
                registrar_denegacion(
                    objeto=objeto,
                    accion="DENEGADO",
                    detalle={"modelo": "Usuario", "motivo": "e2_prueba"},
                )
                # Forzar rollback de la transaccion externa
                raise IntegrityError("forzar rollback E2")
        except IntegrityError:
            pass

        # El registro de denegacion debe seguir existiendo
        self.assertTrue(
            HistorialOperacion.objects.filter(
                object_id=str(objeto.pk), accion="DENEGADO"
            ).exists()
        )

    def test_e2_funciona_dentro_de_atomic(self):
        """E2: Denegacion funciona cuando la conexion principal esta dentro de transaction.atomic()."""
        objeto = self._crear_usuario(username="pg_e2_atomic_objeto")

        with transaction.atomic():
            registrar_denegacion(
                objeto=objeto,
                accion="DENEGADO",
                detalle={"modelo": "Usuario", "motivo": "e2_atomic"},
            )
            self.assertTrue(
                HistorialOperacion.objects.filter(
                    object_id=str(objeto.pk), accion="DENEGADO"
                ).exists()
            )
        self.assertTrue(
            HistorialOperacion.objects.filter(
                object_id=str(objeto.pk), accion="DENEGADO"
            ).exists()
        )
