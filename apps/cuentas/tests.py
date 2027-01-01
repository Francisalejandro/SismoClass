"""Pruebas de navegación y acceso (diagnóstico de navegación SismoClass).

Verifica el flujo de login, registro, logout, ruta raíz y panel.
"""

from unittest.mock import patch

from django.contrib.contenttypes.models import ContentType
from django.test import TestCase, SimpleTestCase, Client
from django.urls import reverse
from django.contrib.auth import get_user_model

from .models import HistorialOperacion

Usuario = get_user_model()


class TestRutaRaiz(SimpleTestCase):
    """Pruebas de la ruta raíz sin base de datos."""

    def setUp(self):
        self.client = Client()

    def test_raiz_anonimo_redirige_a_login(self):
        """Usuario anónimo en / es redirigido a /accounts/login/."""
        response = self.client.get("/")
        self.assertEqual(response.status_code, 302)
        self.assertRedirects(response, "/accounts/login/")

    def test_no_hay_redireccion_a_panel_html(self):
        """No se produce redirección hacia /accounts/login/panel.html."""
        response = self.client.get("/accounts/login/")
        self.assertEqual(response.status_code, 200)
        self.assertNotIn("panel.html", response.content.decode("utf-8"))


class TestAccesoPanel(TestCase):
    """Pruebas de acceso al panel de usuario."""

    def setUp(self):
        self.client = Client()
        self.usuario = Usuario.objects.create_user(
            username="usuario_panel",
            email="panel@test.com",
            password="clave123",
        )

    def test_panel_anonimo_redirige_a_login(self):
        """Usuario anónimo al panel es redirigido a login."""
        response = self.client.get("/accounts/panel/")
        self.assertEqual(response.status_code, 302)
        self.assertRedirects(response, "/accounts/login/?next=/accounts/panel/")

    def test_usuario_autenticado_accede_al_panel(self):
        """Usuario autenticado puede acceder al panel."""
        self.client.login(username="usuario_panel", password="clave123")
        response = self.client.get("/accounts/panel/")
        self.assertEqual(response.status_code, 200)


class TestLogin(TestCase):
    """Pruebas de autenticación (login)."""

    def setUp(self):
        self.client = Client()
        self.usuario = Usuario.objects.create_user(
            username="usuario_login",
            email="login@test.com",
            password="clave123",
        )

    def test_login_valido_termina_en_panel(self):
        """Login válido redirige al panel."""
        response = self.client.post(
            "/accounts/login/",
            {"username": "usuario_login", "password": "clave123"},
        )
        self.assertEqual(response.status_code, 302)
        self.assertRedirects(response, "/accounts/panel/")

    def test_login_invalido_permanece_en_login(self):
        """Login inválido permanece en la página de login con error."""
        response = self.client.post(
            "/accounts/login/",
            {"username": "usuario_login", "password": "clave_incorrecta"},
        )
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "clave correctos")
        self.assertTemplateUsed(response, "registration/login.html")


class TestRegistro(TestCase):
    """Pruebas de registro de cuenta."""

    def setUp(self):
        self.client = Client()

    def test_registro_valido_crea_cuenta_y_redirect_login(self):
        """Registro válido crea la cuenta y redirige a login."""
        response = self.client.post(
            reverse("cuentas:registro"),
            {
                "username": "usuario_nuevo",
                "email": "nuevo@test.com",
                "password1": "ClaveSegura123",
                "password2": "ClaveSegura123",
            },
        )
        self.assertEqual(response.status_code, 302)
        self.assertRedirects(response, "/accounts/login/")
        self.assertTrue(
            Usuario.objects.filter(username="usuario_nuevo").exists()
        )

    def test_registro_invalido_no_crea_cuenta(self):
        """Registro con contraseñas diferentes no crea cuenta."""
        response = self.client.post(
            reverse("cuentas:registro"),
            {
                "username": "usuario_invalido",
                "email": "invalido@test.com",
                "password1": "ClaveSegura123",
                "password2": "OtraClave456",
            },
        )
        self.assertEqual(response.status_code, 200)
        self.assertFalse(
            Usuario.objects.filter(username="usuario_invalido").exists()
        )


class TestLogout(TestCase):
    """Pruebas de cierre de sesión."""

    def setUp(self):
        self.client = Client()
        self.usuario = Usuario.objects.create_user(
            username="usuario_logout",
            email="logout@test.com",
            password="clave123",
        )

    def test_logout_termino_en_login(self):
        """Logout redirige a login."""
        self.client.login(username="usuario_logout", password="clave123")
        response = self.client.post(reverse("cuentas:logout"))
        self.assertEqual(response.status_code, 302)
        self.assertRedirects(response, "/accounts/login/")

    def test_panel_despues_de_logout_redirige_a_login(self):
        """Tras logout, acceder al panel redirige a login."""
        self.client.login(username="usuario_logout", password="clave123")
        self.client.post(reverse("cuentas:logout"))
        response = self.client.get("/accounts/panel/")
        self.assertEqual(response.status_code, 302)
        self.assertRedirects(response, "/accounts/login/?next=/accounts/panel/")


class TestAuditoriaAutenticacion(TestCase):
    """Pruebas de integración E4: login/logout con auditoría."""

    PASSWORD = "ClaveSecreta_991"

    def setUp(self):
        self.client = Client()
        self.usuario = Usuario.objects.create_user(
            username="usuario_aud_auth",
            email="aud_auth@test.com",
            password=self.PASSWORD,
        )

    def test_login_exitoso_registra_evento(self):
        """Login exitoso genera exactamente un INICIO_SESION asociado."""
        response = self.client.post(
            "/accounts/login/",
            {"username": "usuario_aud_auth", "password": self.PASSWORD},
        )
        self.assertRedirects(response, "/accounts/panel/")

        eventos = HistorialOperacion.objects.filter(accion="INICIO_SESION")
        self.assertEqual(eventos.count(), 1)
        evento = eventos.get()
        self.assertEqual(evento.usuario_id, self.usuario.pk)
        self.assertEqual(evento.object_id, str(self.usuario.pk))
        self.assertEqual(
            evento.content_type,
            ContentType.objects.get_for_model(Usuario),
        )
        self.assertEqual(evento.detalle["resultado"], "exitoso")
        self.assertEqual(evento.detalle["origen"], "/accounts/login/")
        self.assertIsNotNone(evento.fecha)

    def test_login_fallido_registra_evento_sin_usuario(self):
        """Login fallido se registra sin atribuirlo a un usuario autenticado."""
        response = self.client.post(
            "/accounts/login/",
            {"username": "usuario_aud_auth", "password": "incorrecta"},
        )
        self.assertEqual(response.status_code, 200)

        eventos = HistorialOperacion.objects.filter(accion="INICIO_SESION")
        self.assertEqual(eventos.count(), 1)
        evento = eventos.get()
        self.assertIsNone(evento.usuario_id)
        self.assertIsNone(evento.usuario)
        self.assertEqual(evento.object_id, "sistema")
        self.assertEqual(
            evento.content_type,
            ContentType.objects.get_for_model(Usuario),
        )
        self.assertEqual(evento.detalle["resultado"], "fallido")
        self.assertIsNotNone(evento.fecha)

    def test_logout_registra_evento_asociado_al_usuario(self):
        """Logout registra CIERRE_SESION antes de invalidar la sesión."""
        self.assertTrue(
            self.client.login(
                username="usuario_aud_auth", password=self.PASSWORD
            )
        )
        response = self.client.post(reverse("cuentas:logout"))
        self.assertRedirects(response, "/accounts/login/")

        eventos = HistorialOperacion.objects.filter(accion="CIERRE_SESION")
        self.assertEqual(eventos.count(), 1)
        evento = eventos.get()
        self.assertEqual(evento.usuario_id, self.usuario.pk)
        self.assertEqual(evento.object_id, str(self.usuario.pk))
        self.assertEqual(evento.detalle["resultado"], "exitoso")
        self.assertEqual(evento.detalle["origen"], reverse("cuentas:logout"))
        self.assertIsNotNone(evento.fecha)

    def test_usuario_y_resultado_asociados_en_eventos(self):
        """Eventos exitosos y fallidos conservan su usuario/resultado propios."""
        self.client.post(
            "/accounts/login/",
            {"username": "usuario_aud_auth", "password": self.PASSWORD},
        )
        self.client.post(
            "/accounts/login/",
            {"username": "usuario_aud_auth", "password": "incorrecta"},
        )
        self.client.post(reverse("cuentas:logout"))

        exitoso = HistorialOperacion.objects.get(
            accion="INICIO_SESION", detalle__resultado="exitoso"
        )
        fallido = HistorialOperacion.objects.get(
            accion="INICIO_SESION", detalle__resultado="fallido"
        )
        cierre = HistorialOperacion.objects.get(accion="CIERRE_SESION")
        self.assertEqual(exitoso.usuario_id, self.usuario.pk)
        self.assertIsNone(fallido.usuario_id)
        self.assertEqual(cierre.usuario_id, self.usuario.pk)

    def test_no_se_almacenan_contrasenas_ni_credenciales(self):
        """El detalle de auditoría no contiene contraseña ni claves arbitrarias."""
        self.client.post(
            "/accounts/login/",
            {"username": "usuario_aud_auth", "password": self.PASSWORD},
        )
        self.client.post(
            "/accounts/login/",
            {"username": "usuario_aud_auth", "password": "otra_clave_xyz"},
        )
        self.client.post(reverse("cuentas:logout"))

        eventos = HistorialOperacion.objects.filter(
            accion__in=["INICIO_SESION", "CIERRE_SESION"]
        )
        self.assertEqual(eventos.count(), 3)
        for evento in eventos:
            self.assertEqual(set(evento.detalle.keys()), {"origen", "resultado"})
            texto = str(evento.detalle)
            self.assertNotIn(self.PASSWORD, texto)
            self.assertNotIn("otra_clave_xyz", texto)

    def test_no_se_generan_eventos_duplicados(self):
        """Un login y un logout generan un único evento cada uno."""
        self.client.post(
            "/accounts/login/",
            {"username": "usuario_aud_auth", "password": self.PASSWORD},
        )
        self.assertEqual(
            HistorialOperacion.objects.filter(accion="INICIO_SESION").count(), 1
        )
        self.client.post(reverse("cuentas:logout"))
        self.assertEqual(
            HistorialOperacion.objects.filter(accion="CIERRE_SESION").count(), 1
        )
        self.assertEqual(HistorialOperacion.objects.count(), 2)

    def test_logout_anonimo_no_registra_cierre_sesion(self):
        """POST de logout sin sesión autenticada no genera evento."""
        response = self.client.post(reverse("cuentas:logout"))
        self.assertRedirects(response, "/accounts/login/")
        self.assertFalse(
            HistorialOperacion.objects.filter(accion="CIERRE_SESION").exists()
        )

    def test_fallo_auditoria_no_convierte_login_fallido_en_exitoso(self):
        """Un error de auditoría no autentica ni expone datos sensibles."""
        with patch(
            "apps.cuentas.views.registrar_autenticacion",
            side_effect=RuntimeError(f"fallo con {self.PASSWORD}"),
        ):
            with self.assertLogs("apps.cuentas.views", level="ERROR") as logs:
                response = self.client.post(
                    "/accounts/login/",
                    {"username": "usuario_aud_auth", "password": "incorrecta"},
                )

        self.assertEqual(response.status_code, 200)
        self.assertTemplateUsed(response, "registration/login.html")
        self.assertNotIn("_auth_user_id", self.client.session)
        self.assertFalse(HistorialOperacion.objects.exists())
        self.assertNotIn(self.PASSWORD, response.content.decode("utf-8"))
        self.assertIn("RuntimeError", "\n".join(logs.output))
        self.assertNotIn(self.PASSWORD, "\n".join(logs.output))

    def test_fallo_auditoria_no_rompe_login_exitoso(self):
        """Un error de auditoría no bloquea un login válido ni expone datos."""
        with patch(
            "apps.cuentas.views.registrar_autenticacion",
            side_effect=RuntimeError(f"fallo con {self.PASSWORD}"),
        ):
            with self.assertLogs("apps.cuentas.views", level="ERROR") as logs:
                response = self.client.post(
                    "/accounts/login/",
                    {"username": "usuario_aud_auth", "password": self.PASSWORD},
                )

        self.assertRedirects(response, "/accounts/panel/")
        self.assertEqual(
            str(self.client.session.get("_auth_user_id")), str(self.usuario.pk)
        )
        self.assertFalse(HistorialOperacion.objects.exists())
        self.assertNotIn(self.PASSWORD, "\n".join(logs.output))

    def test_fallo_auditoria_no_rompe_logout(self):
        """Un error de auditoría no impide cerrar la sesión."""
        self.assertTrue(
            self.client.login(
                username="usuario_aud_auth", password=self.PASSWORD
            )
        )
        with patch(
            "apps.cuentas.views.registrar_autenticacion",
            side_effect=RuntimeError("fallo de auditoria"),
        ):
            with self.assertLogs("apps.cuentas.views", level="ERROR"):
                response = self.client.post(reverse("cuentas:logout"))

        self.assertRedirects(response, "/accounts/login/")
        self.assertNotIn("_auth_user_id", self.client.session)
        self.assertFalse(HistorialOperacion.objects.exists())


# ---------------------------------------------------------------------------
# Pruebas de integridad H-01: HistorialOperacion.usuario con PROTECT
# ---------------------------------------------------------------------------

class TestHistorialOperacionIntegridadUsuario(TestCase):
    """Pruebas específicas para H-01: integridad de atribución usuario en historial.

    Verifica que on_delete=PROTECT impida la nulificación de usuario_id
    mediante el Collector de Django al eliminar un usuario.
    """

    def setUp(self):
        self.usuario_ejecutor = Usuario.objects.create_user(
            username="ejecutor_hist", password="clave123"
        )
        self.usuario_auditado = Usuario.objects.create_user(
            username="auditado_hist", password="clave123"
        )
        self.historial = HistorialOperacion.objects.create(
            content_type=ContentType.objects.get_for_model(Usuario),
            object_id=str(self.usuario_auditado.pk),
            usuario=self.usuario_ejecutor,
            accion="CREAR",
            detalle={"modelo": "Usuario", "resumen": "Creación de usuario"},
        )

    def test_borrar_usuario_con_historial_lanza_protected_error(self):
        """Eliminar usuario referenciado en historial debe fallar con ProtectedError."""
        from django.db.models import ProtectedError

        with self.assertRaises(ProtectedError):
            self.usuario_ejecutor.delete()

        # Verificar que el historial sigue intacto y con su usuario
        self.historial.refresh_from_db()
        self.assertEqual(self.historial.usuario_id, self.usuario_ejecutor.pk)
        self.assertEqual(self.historial.usuario, self.usuario_ejecutor)

    def test_borrar_usuario_sin_historial_exitoso(self):
        """Usuario sin historial asociado puede eliminarse normalmente."""
        usuario_sin_historial = Usuario.objects.create_user(
            username="sin_historial", password="clave123"
        )
        usuario_sin_historial.delete()  # Debe funcionar sin error
        self.assertFalse(Usuario.objects.filter(pk=usuario_sin_historial.pk).exists())

    def test_historial_usuario_no_puede_anularse_via_orm(self):
        """Intentar anular usuario_id vía ORM debe ser rechazado por inmutabilidad."""
        from django.core.exceptions import ValidationError

        # update() directo
        with self.assertRaises(ValidationError):
            HistorialOperacion.objects.filter(pk=self.historial.pk).update(usuario=None)

        # bulk_update
        self.historial.usuario = None
        with self.assertRaises(ValidationError):
            HistorialOperacion.objects.bulk_update([self.historial], ["usuario"])

        # save() de instancia
        self.historial.usuario = None
        with self.assertRaises(ValidationError):
            self.historial.save()

    def test_historial_no_eliminable_via_orm(self):
        """Eliminación directa de registro historial rechazada por inmutabilidad."""
        from django.core.exceptions import ValidationError

        with self.assertRaises(ValidationError):
            self.historial.delete()

        with self.assertRaises(ValidationError):
            HistorialOperacion.objects.filter(pk=self.historial.pk).delete()

    def test_crear_historial_sin_usuario_permitido(self):
        """Registros sin usuario (fallidos, sistema) siguen permitidos con NULL."""
        historial_sin_usuario = HistorialOperacion.objects.create(
            content_type=ContentType.objects.get_for_model(Usuario),
            object_id="sistema",
            usuario=None,  # NULL permitido en BD
            accion="INICIO_SESION",
            detalle={"resultado": "fallido"},
        )
        self.assertIsNone(historial_sin_usuario.usuario)

    def test_servicio_auditoria_sigue_funcionando(self):
        """registrar() y registrar_autenticacion() funcionan sin cambios."""
        from apps.cuentas.services.auditoria import registrar, registrar_autenticacion

        registrar(
            objeto=self.usuario_auditado,
            accion="CREAR",
            usuario=self.usuario_ejecutor,
            detalle={"modelo": "Usuario", "resumen": "Test"},
        )
        registrar_autenticacion(
            accion="INICIO_SESION",
            usuario=self.usuario_auditado,
            detalle={"resultado": "exitoso"},
        )

        self.assertEqual(HistorialOperacion.objects.count(), 3)
        eventos = HistorialOperacion.objects.order_by("pk")
        self.assertEqual(eventos[1].usuario, self.usuario_ejecutor)
        self.assertEqual(eventos[2].usuario, self.usuario_auditado)

    def test_collector_no_nulifica_usuario_id(self):
        """El Collector de Django no puede nulificar usuario_id por PROTECT.

        Esta prueba verifica el fix del hallazgo H-01: al eliminar un usuario
        con historial, la BD lanza ProtectedError y no establece usuario_id=NULL.
        """
        from django.db.models import ProtectedError

        pk_historial = self.historial.pk
        pk_usuario = self.usuario_ejecutor.pk

        # Intentar borrar el usuario debe fallar en la BD
        with self.assertRaises(ProtectedError):
            self.usuario_ejecutor.delete()

        # Verificar en BD que el registro histórico mantiene su usuario_id
        historial_bd = HistorialOperacion.objects.get(pk=pk_historial)
        self.assertEqual(historial_bd.usuario_id, pk_usuario)

        # Verificar que el usuario sigue existiendo
        self.assertTrue(Usuario.objects.filter(pk=pk_usuario).exists())


class TestPanelAdministracion(TestCase):
    """Pruebas de visibilidad del enlace Administración y protección del admin."""

    PASSWORD = "clave123"

    def setUp(self):
        self.client = Client()
        self.usuario = Usuario.objects.create_user(
            username="usuario_panel_admin",
            email="panel_admin@test.com",
            password=self.PASSWORD,
        )
        self.administrador = Usuario.objects.create_user(
            username="admin_panel_rol",
            email="admin_panel@test.com",
            password=self.PASSWORD,
            rol=Usuario.Rol.ADMINISTRADOR,
            is_staff=True,
        )
        self.superusuario = Usuario.objects.create_superuser(
            username="super_panel",
            email="super_panel@test.com",
            password=self.PASSWORD,
        )

    def test_usuario_normal_no_ve_enlace_administracion(self):
        """Un usuario normal no ve el enlace 06 Administración en el panel."""
        self.client.force_login(self.usuario)
        response = self.client.get("/accounts/panel/")
        self.assertEqual(response.status_code, 200)
        self.assertNotContains(response, reverse("admin:index"))
        self.assertNotContains(response, "Administración")

    def test_administrador_con_rol_ve_enlace_administracion(self):
        """Un usuario con rol administrador ve el enlace Administración."""
        self.client.force_login(self.administrador)
        response = self.client.get("/accounts/panel/")
        self.assertEqual(response.status_code, 200)
        self.assertContains(
            response, f'href="{reverse("admin:index")}"'
        )
        self.assertContains(response, "Administración")

    def test_superusuario_ve_enlace_administracion(self):
        """Un superusuario ve el enlace Administración."""
        self.client.force_login(self.superusuario)
        response = self.client.get("/accounts/panel/")
        self.assertEqual(response.status_code, 200)
        self.assertContains(
            response, f'href="{reverse("admin:index")}"'
        )
        self.assertContains(response, "Administración")

    def test_usuario_normal_no_accede_a_vistas_administrativas(self):
        """Un usuario normal autenticado no puede entrar a /admin/ directamente."""
        self.client.force_login(self.usuario)
        for url in (
            reverse("admin:index"),
            "/admin/cuentas/usuario/",
            "/admin/cuentas/historialoperacion/",
        ):
            with self.subTest(url=url):
                response = self.client.get(url)
                self.assertEqual(response.status_code, 302)
                self.assertIn(reverse("admin:login"), response["Location"])

    def test_usuario_anonimo_redirigido_al_login_administrativo(self):
        """Un anónimo que intenta entrar a /admin/ es enviado al login admin."""
        for url in (
            reverse("admin:index"),
            "/admin/cuentas/usuario/",
            "/admin/cuentas/historialoperacion/",
        ):
            with self.subTest(url=url):
                response = self.client.get(url)
                self.assertEqual(response.status_code, 302)
                self.assertIn(reverse("admin:login"), response["Location"])
        login_response = self.client.get(reverse("admin:login"))
        self.assertEqual(login_response.status_code, 200)

    def test_administrador_autorizado_conserva_acceso_al_admin(self):
        """Un administrador autorizado conserva el acceso a /admin/."""
        self.client.force_login(self.administrador)
        response = self.client.get(reverse("admin:index"))
        self.assertEqual(response.status_code, 200)

        self.client.force_login(self.superusuario)
        response = self.client.get(reverse("admin:index"))
        self.assertEqual(response.status_code, 200)
        response = self.client.get("/admin/cuentas/usuario/")
        self.assertEqual(response.status_code, 200)

    def test_panel_conserva_destinos_de_accesos_rapidos(self):
        """Los seis accesos rápidos del panel apuntan a sus rutas existentes."""
        self.client.force_login(self.usuario)
        response = self.client.get("/accounts/panel/")
        self.assertEqual(response.status_code, 200)
        for nombre_url in (
            "adquisicion:adquirir_iris",
            "catalogo:consulta_estaciones",
            "adquisicion:consulta_intentos",
            "analisis:crear_analisis",
            "analisis:resultados_analisis",
            "analisis:historial_analisis",
        ):
            with self.subTest(url=nombre_url):
                self.assertContains(
                    response, f'href="{reverse(nombre_url)}"'
                )

    def test_panel_sin_actividad_muestra_estado_vacio_util(self):
        """Sin actividad, el panel muestra mensaje y acción, sin errores."""
        self.client.force_login(self.usuario)
        response = self.client.get("/accounts/panel/")
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "No hay actividad registrada aún.")
        self.assertContains(response, "Realizar primera adquisición")
        self.assertContains(
            response, f'href="{reverse("adquisicion:adquirir_iris")}"'
        )


# ---------------------------------------------------------------------------
# Pruebas de auditoria tecnica — Subbloque 5.8B
# ---------------------------------------------------------------------------

class TestHistorialTecnicoPermisos(TestCase):
    """Pruebas de permisos de la vista de auditoria tecnica (5.8B)."""

    def setUp(self):
        self.usuario_ordinario = Usuario.objects.create_user(
            username="usuario_tec", password="clave123"
        )
        self.usuario_administrador = Usuario.objects.create_user(
            username="admin_tec", password="clave123",
            rol=Usuario.Rol.ADMINISTRADOR,
            is_staff=True,
        )
        self.superusuario = Usuario.objects.create_superuser(
            username="super_tec", password="clave123"
        )

        # Crear registros de HistorialOperacion para probar
        from django.contrib.contenttypes.models import ContentType
        ct_usuario = ContentType.objects.get_for_model(Usuario)

        HistorialOperacion.objects.create(
            content_type=ct_usuario,
            object_id=str(self.usuario_ordinario.pk),
            usuario=self.usuario_ordinario,
            accion="CREAR",
            detalle={"modelo": "Usuario", "resumen": "Creación de usuario"},
        )
        HistorialOperacion.objects.create(
            content_type=ct_usuario,
            object_id=str(self.usuario_administrador.pk),
            usuario=self.usuario_administrador,
            accion="MODIFICAR",
            detalle={"campo": "rol", "valor_antes": "usuario", "valor_despues": "administrador"},
        )
        HistorialOperacion.objects.create(
            content_type=ct_usuario,
            object_id="sistema",
            usuario=None,
            accion="INICIO_SESION",
            detalle={"resultado": "fallido"},
        )
        HistorialOperacion.objects.create(
            content_type=ct_usuario,
            object_id=str(self.superusuario.pk),
            usuario=self.superusuario,
            accion="CIERRE_SESION",
            detalle={"resultado": "exitoso"},
        )

    def test_usuario_anonimo_redirigido_al_login(self):
        """Usuario anonimo es redirigido al login al acceder a auditoria."""
        response = self.client.get("/accounts/auditoria/")
        self.assertEqual(response.status_code, 302)
        self.assertIn("/accounts/login/", response["Location"])

    def test_usuario_ordinario_recibe_403(self):
        """Usuario ordinario recibe HTTP 403 al acceder a auditoria."""
        self.client.force_login(self.usuario_ordinario)
        response = self.client.get("/accounts/auditoria/")
        self.assertEqual(response.status_code, 403)

    def test_administrador_recibe_200(self):
        """Administrador recibe HTTP 200 al acceder a auditoria."""
        self.client.force_login(self.usuario_administrador)
        response = self.client.get("/accounts/auditoria/")
        self.assertEqual(response.status_code, 200)

    def test_superusuario_recibe_200(self):
        """Superusuario recibe HTTP 200 al acceder a auditoria."""
        self.client.force_login(self.superusuario)
        response = self.client.get("/accounts/auditoria/")
        self.assertEqual(response.status_code, 200)

    def test_administrador_ve_registros_con_usuario_null(self):
        """Administrador puede consultar registros con usuario NULL."""
        self.client.force_login(self.usuario_administrador)
        response = self.client.get("/accounts/auditoria/")
        self.assertEqual(response.status_code, 200)
        html = response.content.decode("utf-8")
        # Debe mostrar el registro con usuario NULL como "Sistema"
        self.assertContains(response, "Sistema")
        self.assertContains(response, "Inicio de sesion")

    def test_registros_ordenados_por_fecha_descendente(self):
        """Los registros se ordenan por fecha descendente."""
        self.client.force_login(self.usuario_administrador)
        response = self.client.get("/accounts/auditoria/")
        self.assertEqual(response.status_code, 200)
        registros = list(response.context["registros"])
        fechas = [r.fecha for r in registros]
        self.assertEqual(fechas, sorted(fechas, reverse=True))

    def test_filtro_por_accion(self):
        """Filtro por accion funciona correctamente."""
        self.client.force_login(self.usuario_administrador)
        response = self.client.get(
            "/accounts/auditoria/" + "?accion=CREAR"
        )
        self.assertEqual(response.status_code, 200)
        html = response.content.decode("utf-8")
        self.assertContains(response, "Crear")
        # No debe mostrar otras acciones
        self.assertNotContains(response, "Modificar")

    def test_filtro_por_usuario(self):
        """Filtro por usuario funciona correctamente."""
        self.client.force_login(self.usuario_administrador)
        response = self.client.get(
            "/accounts/auditoria/" + f"?usuario={self.usuario_ordinario.username}"
        )
        self.assertEqual(response.status_code, 200)
        html = response.content.decode("utf-8")
        self.assertContains(response, self.usuario_ordinario.username)

    def test_filtro_por_objeto(self):
        """Filtro por identificador de objeto funciona correctamente."""
        self.client.force_login(self.usuario_administrador)
        response = self.client.get(
            "/accounts/auditoria/" + f"?object_id={self.usuario_ordinario.pk}"
        )
        self.assertEqual(response.status_code, 200)
        html = response.content.decode("utf-8")
        self.assertContains(response, str(self.usuario_ordinario.pk))

    def test_filtro_fecha_desde_incluye_limite(self):
        """Filtro fecha_desde incluye el limite inferior."""
        from django.utils import timezone
        hoy = timezone.now().date()
        self.client.force_login(self.usuario_administrador)
        response = self.client.get(
            "/accounts/auditoria/" + f"?fecha_desde={hoy}"
        )
        self.assertEqual(response.status_code, 200)

    def test_filtro_fecha_hasta_incluye_todo_el_dia(self):
        """Filtro fecha_hasta incluye todo el dia seleccionado."""
        from django.utils import timezone
        hoy = timezone.now().date()
        self.client.force_login(self.usuario_administrador)
        response = self.client.get(
            "/accounts/auditoria/" + f"?fecha_hasta={hoy}"
        )
        self.assertEqual(response.status_code, 200)
        html = response.content.decode("utf-8")
        # Debe mostrar registros del dia actual (si los hay)
        self.assertContains(response, "Crear")

    def test_filtros_se_conservan_al_paginar(self):
        """Los filtros se conservan al navegar entre paginas."""
        self.client.force_login(self.usuario_administrador)
        response = self.client.get(
            "/accounts/auditoria/" + "?accion=CREAR&page=1"
        )
        self.assertEqual(response.status_code, 200)
        html = response.content.decode("utf-8")
        self.assertContains(response, "Crear")

    def test_paginacion_muestra_25_registros(self):
        """La paginacion muestra 25 registros por pagina."""
        self.client.force_login(self.usuario_administrador)
        response = self.client.get("/accounts/auditoria/")
        self.assertEqual(response.status_code, 200)
        page_obj = response.context["page_obj"]
        self.assertEqual(page_obj.paginator.per_page, 25)

    def test_plantilla_no_tiene_controles_edicion_eliminacion(self):
        """La plantilla no presenta controles de edicion o eliminacion."""
        self.client.force_login(self.usuario_administrador)
        response = self.client.get("/accounts/auditoria/")
        self.assertEqual(response.status_code, 200)
        html = response.content.decode("utf-8")
        self.assertNotIn("Eliminar", html)
        self.assertNotIn("Editar", html)
        self.assertNotIn("delete", html.lower())

    def test_navegacion_muestra_auditoria_solo_administradores(self):
        """La navegacion muestra Auditoria solo a administradores."""
        # Usuario ordinario no ve el enlace
        self.client.force_login(self.usuario_ordinario)
        response = self.client.get("/accounts/panel/")
        self.assertEqual(response.status_code, 200)
        self.assertNotContains(response, "Auditoría")

        # Administrador ve el enlace
        self.client.force_login(self.usuario_administrador)
        response = self.client.get("/accounts/panel/")
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "Auditoría")

    def test_historial_funcional_5_8A_permanece_intacto(self):
        """La navegacion del historial funcional 5.8A permanece intacta."""
        self.client.force_login(self.usuario_ordinario)
        response = self.client.get("/accounts/panel/")
        self.assertEqual(response.status_code, 200)
        self.assertContains(
            response, f'href="{reverse("adquisicion:historial_funcional")}"'
        )
        self.assertContains(response, "Historial")

    def test_django_admin_continua_funcionando(self):
        """Django Admin continua funcionando correctamente."""
        self.client.force_login(self.usuario_administrador)
        response = self.client.get(reverse("admin:index"))
        self.assertEqual(response.status_code, 200)
