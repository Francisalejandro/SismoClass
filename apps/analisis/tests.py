from datetime import datetime, timezone
from unittest.mock import patch

from django.core.exceptions import ValidationError
from django.db import IntegrityError, transaction
from django.db import connection
from django.db.models import ProtectedError
from django.db import models
from django.test import SimpleTestCase, TestCase

from apps.adquisicion.models import IntentoAdquisicion
from apps.analisis.models import (
    Analisis,
    CAMPOS_ANALISIS_INMUTABLES,
    CAMPOS_TENSOR_INMUTABLES,
    ModeloIA,
    RegistroSeismico,
    TensorEntradaCNN,
)
from apps.cuentas.models import Usuario


# ---------------------------------------------------------------------------
# GRUPO A — Pruebas sin base de datos (SimpleTestCase)
# ---------------------------------------------------------------------------

class TestModeloIAMemoria(SimpleTestCase):
    """Pruebas que no requieren persistencia ni base de datos.

    Solo instancian el modelo y comprueban metadatos, representación,
    valores predeterminados y configuración de campos. No ejecutan SQL.
    """

    def test_str_representa_nombre_y_version(self):
        modelo = ModeloIA(nombre="CNN_V1", version="1.0.0")
        self.assertEqual(str(modelo), "CNN_V1 v1.0.0")

    def test_activo_sin_valor_predeterminado(self):
        """El campo activo no tiene valor predeterminado aprobado.

        Requiere valor explícito al crear el registro.
        """
        campo = ModeloIA._meta.get_field("activo")
        from django.db.models.fields import NOT_PROVIDED
        self.assertIs(campo.default, NOT_PROVIDED)

    def test_activo_es_campo_obligatorio_sin_default(self):
        """El campo activo es obligatorio y no tiene valor predeterminado.

        Cualquier creación debe proporcionar un valor explícito.
        """
        campo = ModeloIA._meta.get_field("activo")
        from django.db.models.fields import NOT_PROVIDED
        self.assertIs(campo.default, NOT_PROVIDED)
        self.assertFalse(campo.blank)
        self.assertFalse(campo.null)

    def test_campos_opcionales_aceptan_none(self):
        modelo = ModeloIA(
            nombre="CNN_V1",
            version="1.0.0",
            umbral=0.5,
            configuracion=None,
            pesos_hash=None,
            pesos_ruta=None,
            input_shape=None,
        )
        self.assertIsNone(modelo.configuracion)
        self.assertIsNone(modelo.pesos_hash)
        self.assertIsNone(modelo.pesos_ruta)
        self.assertIsNone(modelo.input_shape)

    def test_campos_tecnicos_tienen_editable_falso(self):
        """Los campos técnicos deben tener editable=False."""
        for nombre_campo in [
            "nombre",
            "version",
            "umbral",
            "pesos_hash",
            "pesos_ruta",
            "input_shape",
        ]:
            campo = ModeloIA._meta.get_field(nombre_campo)
            self.assertIs(campo.editable, False)

    def test_longitud_campos_identificadores(self):
        modelo = ModeloIA(
            nombre="CNN_V1",
            version="1.0.0",
            umbral=0.5,
        )
        self.assertEqual(modelo._meta.get_field("nombre").max_length, 100)
        self.assertEqual(modelo._meta.get_field("version").max_length, 50)
        self.assertEqual(modelo._meta.get_field("pesos_hash").max_length, 64)
        self.assertEqual(modelo._meta.get_field("pesos_ruta").max_length, 500)
        self.assertEqual(modelo._meta.get_field("input_shape").max_length, 50)

    def test_umbral_decimal_places(self):
        campo = ModeloIA._meta.get_field("umbral")
        self.assertEqual(campo.max_digits, 20)
        self.assertEqual(campo.decimal_places, 16)

    def test_campos_tecnicos_estan_en_conjunto_inmutable(self):
        """Los campos técnicos declarados coinciden con el conjunto de inmutabilidad."""
        from apps.analisis.models import CAMPOS_TECNICOS_INMUTABLES
        campos_esperados = frozenset(
            {
                "nombre",
                "version",
                "umbral",
                "configuracion",
                "pesos_hash",
                "pesos_ruta",
                "input_shape",
            }
        )
        self.assertEqual(CAMPOS_TECNICOS_INMUTABLES, campos_esperados)

    def test_activo_no_esta_en_conjunto_inmutable(self):
        """El campo activo NO es t�cnico inmutable; puede modificarse."""
        from apps.analisis.models import CAMPOS_TECNICOS_INMUTABLES
        self.assertNotIn("activo", CAMPOS_TECNICOS_INMUTABLES)


# ---------------------------------------------------------------------------
# GRUPO B — Pruebas de modelo y restricciones con base de datos
# ---------------------------------------------------------------------------

class TestModeloIABD(TestCase):
    """Pruebas que requieren persistencia en base de datos.

    Se ejecutan contra la base de pruebas configurada (sismodetect_test).
    """

    def _datos_validos(self, **sobreescritura):
        datos = {
            "nombre": "CNN_V1",
            "version": "1.0.0",
            "umbral": 0.2927532196044922,
            "activo": False,
        }
        datos.update(sobreescritura)
        return datos

    def test_crear_modelo_ia_valido(self):
        modelo = ModeloIA.objects.create(**self._datos_validos())
        self.assertIsNotNone(modelo.pk)
        self.assertEqual(modelo.nombre, "CNN_V1")
        self.assertEqual(modelo.version, "1.0.0")
        self.assertIsNotNone(modelo.creado_en)
        self.assertIsNotNone(modelo.actualizado_en)

    def test_crear_modelo_con_campos_opcionales(self):
        modelo = ModeloIA.objects.create(
            **self._datos_validos(
                configuracion={"parametro": "valor"},
                pesos_hash="a" * 64,
                pesos_ruta="/ruta/pesos.h5",
                input_shape="(3000, 3)",
                activo=True,
            )
        )
        self.assertIsNotNone(modelo.pk)
        self.assertEqual(modelo.configuracion, {"parametro": "valor"})
        self.assertEqual(modelo.pesos_hash, "a" * 64)
        self.assertEqual(modelo.pesos_ruta, "/ruta/pesos.h5")
        self.assertEqual(modelo.input_shape, "(3000, 3)")
        self.assertIs(modelo.activo, True)

    def test_mismo_nombre_distinta_version_permitido(self):
        ModeloIA.objects.create(**self._datos_validos())
        modelo2 = ModeloIA.objects.create(
            **self._datos_validos(version="2.0.0")
        )
        self.assertIsNotNone(modelo2.pk)
        self.assertNotEqual(modelo2.pk, ModeloIA.objects.first().pk)

    def test_distinto_nombre_misma_version_permitido(self):
        ModeloIA.objects.create(**self._datos_validos())
        modelo2 = ModeloIA.objects.create(
            **self._datos_validos(nombre="OTRO_MODEL")
        )
        self.assertIsNotNone(modelo2.pk)
        self.assertNotEqual(modelo2.pk, ModeloIA.objects.first().pk)

    def test_nombre_y_version_duplicados_rechazados(self):
        ModeloIA.objects.create(**self._datos_validos())
        with self.assertRaises(IntegrityError):
            with transaction.atomic():
                ModeloIA.objects.create(**self._datos_validos())

    def test_crear_sin_activo_rechazado_por_bd(self):
        """Sin default aprobado, crear sin activo debe fallar en BD."""
        datos = {
            "nombre": "CNN_V1",
            "version": "2.0.0",
            "umbral": 0.5,
        }
        with self.assertRaises(IntegrityError):
            with transaction.atomic():
                ModeloIA.objects.create(**datos)

    # --- Protecci�n de inmutabilidad: save() ---

    def test_save_modifica_nombre_tecnico_rechazado(self):
        """Modificar nombre mediante save() de registro existente es rechazado."""
        modelo = ModeloIA.objects.create(**self._datos_validos())
        modelo.nombre = "OTRO_NOMBRE"
        with self.assertRaises(ValidationError):
            modelo.save()

    def test_save_modifica_version_tecnico_rechazado(self):
        """Modificar versi�n mediante save() de registro existente es rechazado."""
        modelo = ModeloIA.objects.create(**self._datos_validos())
        modelo.version = "2.0.0"
        with self.assertRaises(ValidationError):
            modelo.save()

    def test_save_modifica_umbral_tecnico_rechazado(self):
        """Modificar umbral mediante save() de registro existente es rechazado."""
        modelo = ModeloIA.objects.create(**self._datos_validos())
        modelo.umbral = 0.9
        with self.assertRaises(ValidationError):
            modelo.save()

    def test_save_modifica_configuracion_tecnico_rechazado(self):
        """Modificar configuraci�n mediante save() de registro existente es rechazado."""
        modelo = ModeloIA.objects.create(**self._datos_validos())
        modelo.configuracion = {"clave": "nueva"}
        with self.assertRaises(ValidationError):
            modelo.save()

    def test_save_modifica_pesos_hash_tecnico_rechazado(self):
        """Modificar pesos_hash mediante save() de registro existente es rechazado."""
        modelo = ModeloIA.objects.create(**self._datos_validos())
        modelo.pesos_hash = "b" * 64
        with self.assertRaises(ValidationError):
            modelo.save()

    def test_save_modifica_pesos_ruta_tecnico_rechazado(self):
        """Modificar pesos_ruta mediante save() de registro existente es rechazado."""
        modelo = ModeloIA.objects.create(**self._datos_validos())
        modelo.pesos_ruta="/ruta/nueva.h5"
        with self.assertRaises(ValidationError):
            modelo.save()

    def test_save_modifica_input_shape_tecnico_rechazado(self):
        """Modificar input_shape mediante save() de registro existente es rechazado."""
        modelo = ModeloIA.objects.create(**self._datos_validos())
        modelo.input_shape="(4000, 3)"
        with self.assertRaises(ValidationError):
            modelo.save()

    def test_save_modifica_varios_campos_tecnicos_rechazado(self):
        """Modificar varios campos t�cnicos en un solo save() es rechazado."""
        modelo = ModeloIA.objects.create(**self._datos_validos())
        modelo.nombre = "OTRO"
        modelo.umbral = 0.5
        with self.assertRaises(ValidationError):
            modelo.save()

    # --- Protecci�n de inmutabilidad: save(update_fields=...) ---

    def test_save_update_fields_modifica_nombre_rechazado(self):
        """Modificar nombre mediante save(update_fields=['nombre']) es rechazado."""
        modelo = ModeloIA.objects.create(**self._datos_validos())
        modelo.nombre = "OTRO_NOMBRE"
        with self.assertRaises(ValidationError):
            modelo.save(update_fields=["nombre"])

    def test_save_update_fields_modifica_activo_permitido(self):
        """Modificar activo mediante save(update_fields=['activo']) es permitido."""
        modelo = ModeloIA.objects.create(**self._datos_validos())
        modelo.activo = True
        modelo.save(update_fields=["activo"])
        modelo.refresh_from_db()
        self.assertIs(modelo.activo, True)

    def test_save_update_fields_no_tocan_tecnicos_permitido(self):
        """Guardar solo activo no afecta campos t�cnicos."""
        from decimal import Decimal
        modelo = ModeloIA.objects.create(**self._datos_validos())
        modelo.activo = True
        modelo.save(update_fields=["activo"])
        modelo.refresh_from_db()
        self.assertEqual(modelo.nombre, "CNN_V1")
        self.assertEqual(modelo.version, "1.0.0")
        self.assertEqual(modelo.umbral, Decimal("0.2927532196044922"))

    def test_save_update_fields_modifica_version_rechazado(self):
        """Modificar versi�n mediante save(update_fields=['version']) es rechazado."""
        modelo = ModeloIA.objects.create(**self._datos_validos())
        modelo.version = "2.0.0"
        with self.assertRaises(ValidationError):
            modelo.save(update_fields=["version"])

    def test_save_update_fields_modifica_umbral_rechazado(self):
        """Modificar umbral mediante save(update_fields=['umbral']) es rechazado."""
        modelo = ModeloIA.objects.create(**self._datos_validos())
        modelo.umbral = 0.9
        with self.assertRaises(ValidationError):
            modelo.save(update_fields=["umbral"])

    def test_save_update_fields_modifica_configuracion_rechazado(self):
        """Modificar configuraci�n mediante save(update_fields=['configuracion']) es rechazado."""
        modelo = ModeloIA.objects.create(**self._datos_validos())
        modelo.configuracion = {"clave": "nueva"}
        with self.assertRaises(ValidationError):
            modelo.save(update_fields=["configuracion"])

    def test_save_update_fields_modifica_pesos_hash_rechazado(self):
        """Modificar pesos_hash mediante save(update_fields=['pesos_hash']) es rechazado."""
        modelo = ModeloIA.objects.create(**self._datos_validos())
        modelo.pesos_hash = "b" * 64
        with self.assertRaises(ValidationError):
            modelo.save(update_fields=["pesos_hash"])

    def test_save_update_fields_modifica_pesos_ruta_rechazado(self):
        """Modificar pesos_ruta mediante save(update_fields=['pesos_ruta']) es rechazado."""
        modelo = ModeloIA.objects.create(**self._datos_validos())
        modelo.pesos_ruta = "/ruta/nueva.h5"
        with self.assertRaises(ValidationError):
            modelo.save(update_fields=["pesos_ruta"])

    def test_save_update_fields_modifica_input_shape_rechazado(self):
        """Modificar input_shape mediante save(update_fields=['input_shape']) es rechazado."""
        modelo = ModeloIA.objects.create(**self._datos_validos())
        modelo.input_shape = "(4000, 3)"
        with self.assertRaises(ValidationError):
            modelo.save(update_fields=["input_shape"])

    # --- Protecci�n de inmutabilidad: QuerySet.update() ---

    def test_queryset_update_modifica_nombre_rechazado(self):
        """QuerySet.update() modificando nombre es rechazado."""
        ModeloIA.objects.create(**self._datos_validos())
        with self.assertRaises(ValidationError):
            ModeloIA.objects.filter(nombre="CNN_V1").update(nombre="OTRO")

    def test_queryset_update_modifica_version_rechazado(self):
        """QuerySet.update() modificando versi�n es rechazado."""
        ModeloIA.objects.create(**self._datos_validos())
        with self.assertRaises(ValidationError):
            ModeloIA.objects.filter(version="1.0.0").update(version="2.0.0")

    def test_queryset_update_modifica_activo_permitido(self):
        """QuerySet.update() modificando activo es permitido."""
        modelo = ModeloIA.objects.create(**self._datos_validos())
        ModeloIA.objects.filter(pk=modelo.pk).update(activo=True)
        modelo.refresh_from_db()
        self.assertIs(modelo.activo, True)

    def test_queryset_update_no_tocan_tecnicos_permitido(self):
        """QuerySet.update() que solo toca activo no afecta campos t�cnicos."""
        modelo = ModeloIA.objects.create(**self._datos_validos())
        ModeloIA.objects.filter(pk=modelo.pk).update(activo=True)
        modelo.refresh_from_db()
        self.assertEqual(modelo.nombre, "CNN_V1")
        self.assertEqual(modelo.version, "1.0.0")

    def test_queryset_update_modifica_umbral_rechazado(self):
        """QuerySet.update() modificando umbral es rechazado."""
        ModeloIA.objects.create(**self._datos_validos())
        with self.assertRaises(ValidationError):
            ModeloIA.objects.filter(version="1.0.0").update(umbral=0.9)

    def test_queryset_update_modifica_configuracion_rechazado(self):
        """QuerySet.update() modificando configuraci�n es rechazado."""
        ModeloIA.objects.create(**self._datos_validos())
        with self.assertRaises(ValidationError):
            ModeloIA.objects.filter(version="1.0.0").update(configuracion={"clave": "nueva"})

    def test_queryset_update_modifica_pesos_hash_rechazado(self):
        """QuerySet.update() modificando pesos_hash es rechazado."""
        ModeloIA.objects.create(**self._datos_validos())
        with self.assertRaises(ValidationError):
            ModeloIA.objects.filter(version="1.0.0").update(pesos_hash="b" * 64)

    def test_queryset_update_modifica_pesos_ruta_rechazado(self):
        """QuerySet.update() modificando pesos_ruta es rechazado."""
        ModeloIA.objects.create(**self._datos_validos())
        with self.assertRaises(ValidationError):
            ModeloIA.objects.filter(version="1.0.0").update(pesos_ruta="/ruta/nueva.h5")

    def test_queryset_update_modifica_input_shape_rechazado(self):
        """QuerySet.update() modificando input_shape es rechazado."""
        ModeloIA.objects.create(**self._datos_validos())
        with self.assertRaises(ValidationError):
            ModeloIA.objects.filter(version="1.0.0").update(input_shape="(4000, 3)")

    # --- Protecci�n de inmutabilidad: bulk_update() ---

    def test_bulk_update_modifica_nombre_rechazado(self):
        """bulk_update() modificando nombre es rechazado."""
        modelo = ModeloIA.objects.create(**self._datos_validos())
        modelo.nombre = "OTRO_NOMBRE"
        with self.assertRaises(ValidationError):
            ModeloIA.objects.bulk_update([modelo], ["nombre"])

    def test_bulk_update_modifica_version_rechazado(self):
        """bulk_update() modificando versi�n es rechazado."""
        modelo = ModeloIA.objects.create(**self._datos_validos())
        modelo.version = "2.0.0"
        with self.assertRaises(ValidationError):
            ModeloIA.objects.bulk_update([modelo], ["version"])

    def test_bulk_update_modifica_activo_permitido(self):
        """bulk_update() modificando activo es permitido."""
        modelo = ModeloIA.objects.create(**self._datos_validos())
        modelo.activo = True
        ModeloIA.objects.bulk_update([modelo], ["activo"])
        modelo.refresh_from_db()
        self.assertIs(modelo.activo, True)

    def test_bulk_update_no_tocan_tecnicos_permitido(self):
        """bulk_update() que solo toca activo no afecta campos t�cnicos."""
        modelo = ModeloIA.objects.create(**self._datos_validos())
        modelo.activo = True
        ModeloIA.objects.bulk_update([modelo], ["activo"])
        modelo.refresh_from_db()
        self.assertEqual(modelo.nombre, "CNN_V1")
        self.assertEqual(modelo.version, "1.0.0")

    def test_bulk_update_modifica_version_rechazado(self):
        """bulk_update() modificando versi�n es rechazado."""
        modelo = ModeloIA.objects.create(**self._datos_validos())
        modelo.version = "2.0.0"
        with self.assertRaises(ValidationError):
            ModeloIA.objects.bulk_update([modelo], ["version"])

    def test_bulk_update_modifica_umbral_rechazado(self):
        """bulk_update() modificando umbral es rechazado."""
        modelo = ModeloIA.objects.create(**self._datos_validos())
        modelo.umbral = 0.9
        with self.assertRaises(ValidationError):
            ModeloIA.objects.bulk_update([modelo], ["umbral"])

    def test_bulk_update_modifica_configuracion_rechazado(self):
        """bulk_update() modificando configuraci�n es rechazado."""
        modelo = ModeloIA.objects.create(**self._datos_validos())
        modelo.configuracion = {"clave": "nueva"}
        with self.assertRaises(ValidationError):
            ModeloIA.objects.bulk_update([modelo], ["configuracion"])

    def test_bulk_update_modifica_pesos_hash_rechazado(self):
        """bulk_update() modificando pesos_hash es rechazado."""
        modelo = ModeloIA.objects.create(**self._datos_validos())
        modelo.pesos_hash = "b" * 64
        with self.assertRaises(ValidationError):
            ModeloIA.objects.bulk_update([modelo], ["pesos_hash"])

    def test_bulk_update_modifica_pesos_ruta_rechazado(self):
        """bulk_update() modificando pesos_ruta es rechazado."""
        modelo = ModeloIA.objects.create(**self._datos_validos())
        modelo.pesos_ruta = "/ruta/nueva.h5"
        with self.assertRaises(ValidationError):
            ModeloIA.objects.bulk_update([modelo], ["pesos_ruta"])

    def test_bulk_update_modifica_input_shape_rechazado(self):
        """bulk_update() modificando input_shape es rechazado."""
        modelo = ModeloIA.objects.create(**self._datos_validos())
        modelo.input_shape = "(4000, 3)"
        with self.assertRaises(ValidationError):
            ModeloIA.objects.bulk_update([modelo], ["input_shape"])

    # --- Comportamiento temporal ---

    @patch("django.utils.timezone.now")
    def test_actualizado_en_cambia_deterministamente(self, mock_now):
        """Actualizaci�n determinista con instantes controlados por mock.

        No depende del reloj real, esperas ni microsegundos.
        """
        instante_creacion = datetime(2026, 1, 1, 12, 0, 0, tzinfo=timezone.utc)
        instante_actualizacion = datetime(2026, 1, 1, 12, 0, 1, tzinfo=timezone.utc)

        with patch("django.utils.timezone.now", return_value=instante_creacion):
            modelo = ModeloIA.objects.create(**self._datos_validos())
            self.assertEqual(modelo.creado_en, instante_creacion)
            self.assertEqual(modelo.actualizado_en, instante_creacion)

        modelo.activo = True
        with patch("django.utils.timezone.now", return_value=instante_actualizacion):
            modelo.save()

        modelo.refresh_from_db()
        self.assertEqual(modelo.actualizado_en, instante_actualizacion)
        self.assertEqual(modelo.creado_en, instante_creacion)
        self.assertNotEqual(modelo.actualizado_en, modelo.creado_en)

    def test_creado_en_no_cambia_despues_de_save(self):
        modelo = ModeloIA.objects.create(**self._datos_validos())
        creado_en_inicial = modelo.creado_en
        modelo.activo = True
        modelo.save()
        modelo.refresh_from_db()
        self.assertEqual(modelo.creado_en, creado_en_inicial)

    def test_activo_puede_cambiarse(self):
        modelo = ModeloIA.objects.create(**self._datos_validos())
        self.assertIs(modelo.activo, False)
        modelo.activo = True
        modelo.save()
        modelo.refresh_from_db()
        self.assertIs(modelo.activo, True)

    def test_crear_con_pk_asignada_manualmente_permitido(self):
        """Una instancia nueva con PK asignada manualmente puede crearse."""
        datos = self._datos_validos()
        datos["pk"] = 99999
        datos["nombre"] = "MODELO_PK_MANUAL"
        datos["version"] = "1.0.0"
        modelo = ModeloIA(**datos)
        modelo.save()
        self.assertIsNotNone(modelo.pk)
        self.assertEqual(modelo.pk, 99999)
        modelo.delete()

    def test_registro_eliminado_no_puede_recrearse_via_save(self):
        """Una instancia previamente persistida cuyo registro fue eliminado
        no puede recrearse mediante save()."""
        modelo = ModeloIA.objects.create(**self._datos_validos())
        pk = modelo.pk
        modelo.delete()
        modelo.activo = True
        with self.assertRaises(ValidationError):
            modelo.save()
        self.assertFalse(ModeloIA.objects.filter(pk=pk).exists())

    def test_registro_eliminado_campos_tecnicos_todavia_rechazados(self):
        """La modificación de campos técnicos continúa siendo rechazada
        incluso después de que el registro fue eliminado."""
        modelo = ModeloIA.objects.create(**self._datos_validos())
        pk = modelo.pk
        modelo.delete()
        modelo.nombre = "NOMBRE_MODIFICADO"
        with self.assertRaises(ValidationError):
            modelo.save()
        self.assertFalse(ModeloIA.objects.filter(pk=pk).exists())

    # --- Protecci�n de inmutabilidad: campos diferidos (only/defer) ---

    def test_only_activo_modificar_activo_permitido(self):
        """Instancia con only('activo') puede modificar activo."""
        modelo = ModeloIA.objects.create(**self._datos_validos())
        modelo_diferido = ModeloIA.objects.only("activo").get(pk=modelo.pk)
        modelo_diferido.activo = True
        modelo_diferido.save()
        modelo_diferido.refresh_from_db()
        self.assertIs(modelo_diferido.activo, True)

    def test_only_activo_no_tocar_tecnicos_permitido(self):
        """Instancia con only('activo') guardar sin cambios t�cnicos es permitido."""
        modelo = ModeloIA.objects.create(**self._datos_validos())
        modelo_diferido = ModeloIA.objects.only("activo").get(pk=modelo.pk)
        modelo_diferido.activo = True
        modelo_diferido.save(update_fields=["activo"])
        modelo_diferido.refresh_from_db()
        self.assertIs(modelo_diferido.activo, True)
        self.assertEqual(modelo_diferido.nombre, "CNN_V1")
        self.assertEqual(modelo_diferido.version, "1.0.0")

    def test_defer_campos_tecnicos_modificar_activo_permitido(self):
        """Instancia con defer() sobre campos t�cnicos puede modificar activo."""
        modelo = ModeloIA.objects.create(**self._datos_validos())
        modelo_diferido = ModeloIA.objects.defer(
            "nombre", "version", "umbral", "configuracion", "pesos_hash",
            "pesos_ruta", "input_shape",
        ).get(pk=modelo.pk)
        modelo_diferido.activo = True
        modelo_diferido.save()
        modelo_diferido.refresh_from_db()
        self.assertIs(modelo_diferido.activo, True)

    def test_campo_diferido_asignar_explicitamente_rechazado(self):
        """Campo t�cnico diferido asignado explícitamente es rechazado al guardar."""
        modelo = ModeloIA.objects.create(**self._datos_validos())
        modelo_diferido = ModeloIA.objects.only("activo").get(pk=modelo.pk)
        modelo_diferido.nombre = "OTRO_NOMBRE"
        with self.assertRaises(ValidationError):
            modelo_diferido.save()

    def test_instancia_parcialmente_cargada_guardado_normal_sin_falso_positivo(self):
        """Guardado normal de instancia parcialmente cargada no produce falso positivo."""
        from decimal import Decimal
        modelo = ModeloIA.objects.create(**self._datos_validos())
        modelo_diferido = ModeloIA.objects.only("activo").get(pk=modelo.pk)
        modelo_diferido.activo = True
        modelo_diferido.save()
        modelo_diferido.refresh_from_db()
        self.assertIs(modelo_diferido.activo, True)
        self.assertEqual(modelo_diferido.nombre, "CNN_V1")
        self.assertEqual(modelo_diferido.version, "1.0.0")
        self.assertEqual(modelo_diferido.umbral, Decimal("0.2927532196044922"))

    # --- Comparaci�n de JSON ---

    def test_configuracion_mismos_valores_distinto_orden_equivalentes(self):
        """Diccionarios con mismos pares clave-valor pero distinto orden son equivalentes."""
        from apps.analisis.models import _valores_diferentes
        dict_a = {"b": 2, "a": 1}
        dict_b = {"a": 1, "b": 2}
        self.assertFalse(_valores_diferentes(dict_a, dict_b))

    def test_configuracion_estructura_anidada_comparada_correctamente(self):
        """Estructuras JSON anidadas se comparan correctamente."""
        from apps.analisis.models import _valores_diferentes
        anidado_a = {"nivel1": {"nivel2": {"valor": 42}}}
        anidado_b = {"nivel1": {"nivel2": {"valor": 42}}}
        self.assertFalse(_valores_diferentes(anidado_a, anidado_b))
        anidado_c = {"nivel1": {"nivel2": {"valor": 99}}}
        self.assertTrue(_valores_diferentes(anidado_a, anidado_c))

    def test_configuracion_lista_conserva_orden(self):
        """Listas en JSON conservan su orden significativo."""
        from apps.analisis.models import _valores_diferentes
        lista_a = {"items": ["a", "b", "c"]}
        lista_b = {"items": ["c", "b", "a"]}
        self.assertTrue(_valores_diferentes(lista_a, lista_b))

    def test_configuracion_modificacion_real_rechazada(self):
        """Una modificaci�n real de configuraci�n sigue siendo rechazada al guardar."""
        modelo = ModeloIA.objects.create(**self._datos_validos())
        modelo.configuracion = {"clave": "valor_modificado"}
        with self.assertRaises(ValidationError):
            modelo.save()


# ---------------------------------------------------------------------------
# GRUPO C — Restricciones en PostgreSQL real
# ---------------------------------------------------------------------------

class TestModeloIAPostgreSQL(TestCase):
    """Pruebas de restricciones que requieren PostgreSQL real.

    Verifican errores reales del motor (IntegrityError), no solo
    full_clean(). Requieren la base de pruebas sismodetect_test ya provista.
    """

    def _datos_validos(self, **sobreescritura):
        datos = {
            "nombre": "CNN_V1",
            "version": "1.0.0",
            "umbral": 0.2927532196044922,
            "activo": False,
        }
        datos.update(sobreescritura)
        return datos

    def test_nombre_y_version_duplicados_rechazados_por_postgresql(self):
        ModeloIA.objects.create(**self._datos_validos())
        with self.assertRaises(IntegrityError):
            with transaction.atomic():
                ModeloIA.objects.create(**self._datos_validos())

    def test_mismo_nombre_distinta_version_aceptado_postgresql(self):
        ModeloIA.objects.create(**self._datos_validos())
        modelo = ModeloIA.objects.create(**self._datos_validos(version="2.0.0"))
        self.assertIsNotNone(modelo.pk)

    def test_distinto_nombre_misma_version_aceptado_postgresql(self):
        ModeloIA.objects.create(**self._datos_validos())
        modelo = ModeloIA.objects.create(**self._datos_validos(nombre="OTRO_MODEL"))
        self.assertIsNotNone(modelo.pk)

    def test_campos_tecnicos_opcionales_aceptan_null_postgresql(self):
        modelo = ModeloIA.objects.create(
            **self._datos_validos(
                configuracion=None,
                pesos_hash=None,
                pesos_ruta=None,
                input_shape=None,
            )
        )
        self.assertIsNotNone(modelo.pk)

    def test_campos_tecnicos_opcionales_aceptan_valores_postgresql(self):
        modelo = ModeloIA.objects.create(
            **self._datos_validos(
                configuracion={"clave": "valor"},
                pesos_hash="a" * 64,
                pesos_ruta="/ruta/pesos.h5",
                input_shape="(3000, 3)",
            )
        )
        self.assertIsNotNone(modelo.pk)
        self.assertEqual(modelo.configuracion, {"clave": "valor"})
        self.assertEqual(modelo.pesos_hash, "a" * 64)
        self.assertEqual(modelo.pesos_ruta, "/ruta/pesos.h5")
        self.assertEqual(modelo.input_shape, "(3000, 3)")


# ---------------------------------------------------------------------------
# GRUPO D — Pruebas de RegistroSeismico con base de datos
# ---------------------------------------------------------------------------

class TestRegistroSeismicoBD(TestCase):
    """Pruebas de RegistroSeismico que requieren base de datos.

    Se ejecutan contra la base de pruebas configurada (sismodetect_test).
    """

    def _datos_intento_validos(self, **sobreescritura):
        datos = {
            "red": "CW",
            "codigo": "GTBY",
            "canal": "HHZ",
            "ubicacion": "00",
            "inicio_solicitado": datetime(2026, 1, 1, 0, 0, 0, tzinfo=timezone.utc),
            "fin_solicitado": datetime(2026, 1, 1, 0, 5, 0, tzinfo=timezone.utc),
            "estado": "adquirido",
        }
        datos.update(sobreescritura)
        return datos

    def _crear_intento(self, **sobreescritura):
        return IntentoAdquisicion.objects.create(
            **self._datos_intento_validos(**sobreescritura)
        )

    def _datos_registro_validos(self, intento=None, **sobreescritura):
        if intento is None:
            intento = self._crear_intento()
        datos = {
            "intento_adquisicion": intento,
            "inicio_ventana_ns": 1735689600000000000,
            "fin_ventana_ns": 1735689630000000000,
            "pico_ventana_ns": 1735689615000000000,
            "npts": 3000,
            "fs": 100.00,
            "canales_orden": ["HHZ", "HHN", "HHE"],
            "ruta_archivo": "registros/abc123.npy",
            "sha256_tensor": "a" * 64,
            "sha256_npy": "b" * 64,
            "tamano_bytes": 36000,
        }
        datos.update(sobreescritura)
        return datos

    def test_crear_registro_valido(self):
        intento = self._crear_intento()
        registro = RegistroSeismico.objects.create(**self._datos_registro_validos(intento))
        self.assertIsNotNone(registro.pk)
        self.assertEqual(registro.intento_adquisicion, intento)
        self.assertIsNotNone(registro.creado_en)
        self.assertIsNotNone(registro.actualizado_en)

    def test_uno_a_uno_intento_adquisicion(self):
        """Un intento solo puede tener un registro sísmico."""
        intento = self._crear_intento()
        RegistroSeismico.objects.create(**self._datos_registro_validos(intento))
        with self.assertRaises(IntegrityError):
            with transaction.atomic():
                RegistroSeismico.objects.create(
                    **self._datos_registro_validos(intento, sha256_npy="c" * 64)
                )

    def test_intento_no_adquirido_permitido_en_modelo(self):
        """El modelo no impide crear con intento no adquirido (validación de app pendiente)."""
        intento = self._crear_intento(
            estado="rechazado",
            etapa="validacion",
            codigo_rechazo="ARCHIVO_VACIO",
            motivo_rechazo="El MiniSEED no contiene trazas",
        )
        registro = RegistroSeismico.objects.create(**self._datos_registro_validos(intento))
        self.assertIsNotNone(registro.pk)

    def test_proteger_eliminacion_intento(self):
        """Eliminar un intento con registro asociado debe estar protegido."""
        intento = self._crear_intento()
        RegistroSeismico.objects.create(**self._datos_registro_validos(intento))
        with self.assertRaises(ProtectedError):
            intento.delete()

    def test_inicio_menor_que_pico_rechazado(self):
        """inicio_ventana_ns mayor que pico_ventana_ns es rechazado por BD."""
        intento = self._crear_intento()
        with self.assertRaises(IntegrityError):
            with transaction.atomic():
                RegistroSeismico.objects.create(
                    **self._datos_registro_validos(
                        intento,
                        inicio_ventana_ns=1735689620000000000,
                        pico_ventana_ns=1735689615000000000,
                    )
                )

    def test_pico_menor_que_fin_rechazado(self):
        """pico_ventana_ns mayor que fin_ventana_ns es rechazado por BD."""
        intento = self._crear_intento()
        with self.assertRaises(IntegrityError):
            with transaction.atomic():
                RegistroSeismico.objects.create(
                    **self._datos_registro_validos(
                        intento,
                        pico_ventana_ns=1735689635000000000,
                        fin_ventana_ns=1735689630000000000,
                    )
                )

    def test_npts_cero_rechazado(self):
        """npts = 0 es rechazado por restricción de base de datos."""
        intento = self._crear_intento()
        with self.assertRaises(IntegrityError):
            with transaction.atomic():
                RegistroSeismico.objects.create(
                    **self._datos_registro_validos(intento, npts=0)
                )

    def test_fs_cero_rechazado(self):
        """fs = 0 es rechazado por restricción de base de datos."""
        intento = self._crear_intento()
        with self.assertRaises(IntegrityError):
            with transaction.atomic():
                RegistroSeismico.objects.create(
                    **self._datos_registro_validos(intento, fs=0)
                )

    def test_canales_orden_conserva_lista(self):
        """canales_orden conserva la lista de canales."""
        intento = self._crear_intento()
        registro = RegistroSeismico.objects.create(
            **self._datos_registro_validos(
                intento,
                canales_orden=["HHZ", "HHN", "HHE"],
            )
        )
        self.assertEqual(registro.canales_orden, ["HHZ", "HHN", "HHE"])

    def test_ruta_archivo_no_vacia(self):
        """ruta_archivo vacía es rechazada por BD."""
        intento = self._crear_intento()
        with self.assertRaises(IntegrityError):
            with transaction.atomic():
                RegistroSeismico.objects.create(
                    **self._datos_registro_validos(intento, ruta_archivo="")
                )

    def test_sha256_tensor_invalido_rechazado(self):
        """sha256_tensor con menos de 64 caracteres es rechazado por BD."""
        intento = self._crear_intento()
        with self.assertRaises(IntegrityError):
            with transaction.atomic():
                RegistroSeismico.objects.create(
                    **self._datos_registro_validos(
                        intento, sha256_tensor="abc"
                    )
                )

    def test_sha256_npy_invalido_rechazado(self):
        """sha256_npy con caracteres no hexadecimales es rechazado por BD."""
        intento = self._crear_intento()
        with self.assertRaises(IntegrityError):
            with transaction.atomic():
                RegistroSeismico.objects.create(
                    **self._datos_registro_validos(
                        intento, sha256_npy="G" * 64
                    )
                )

    def test_tamano_bytes_negativo_rechazado(self):
        """tamano_bytes negativo es rechazado por base de datos."""
        intento = self._crear_intento()
        with self.assertRaises(IntegrityError):
            with transaction.atomic():
                RegistroSeismico.objects.create(
                    **self._datos_registro_validos(intento, tamano_bytes=-1)
                )

    def test_fechas_automaticas(self):
        """creado_en y actualizado_en se asignan automáticamente."""
        intento = self._crear_intento()
        registro = RegistroSeismico.objects.create(**self._datos_registro_validos(intento))
        self.assertIsNotNone(registro.creado_en)
        self.assertIsNotNone(registro.actualizado_en)

    def test_consulta_por_intento_adquisicion(self):
        """Se puede consultar el registro a través del intento."""
        intento = self._crear_intento()
        registro = RegistroSeismico.objects.create(**self._datos_registro_validos(intento))
        resultado = RegistroSeismico.objects.filter(intento_adquisicion=intento).first()
        self.assertIsNotNone(resultado)
        self.assertEqual(resultado.pk, registro.pk)

    def test_coexistencia_con_modeloia(self):
        """RegistroSeismico y ModeloIA coexisten sin alterarse."""
        intento = self._crear_intento()
        registro = RegistroSeismico.objects.create(**self._datos_registro_validos(intento))
        modelo_ia = ModeloIA.objects.create(
            nombre="CNN_V1",
            version="1.0.0",
            umbral=0.2927532196044922,
            activo=True,
        )
        self.assertIsNotNone(registro.pk)
        self.assertIsNotNone(modelo_ia.pk)
        # Verificar que ambos siguen accesibles
        registro.refresh_from_db()
        modelo_ia.refresh_from_db()
        self.assertEqual(registro.intento_adquisicion, intento)
        self.assertEqual(modelo_ia.nombre, "CNN_V1")


# ---------------------------------------------------------------------------
# GRUPO E — Restricciones de RegistroSeismico en PostgreSQL real
# ---------------------------------------------------------------------------

class TestRegistroSeismicoPostgreSQL(TestCase):
    """Pruebas de restricciones de RegistroSeismico en PostgreSQL real.

    Verifican errores reales del motor (IntegrityError), no solo
    full_clean(). Requieren la base de pruebas sismodetect_test ya provista.
    """

    def _datos_intento_validos(self, **sobreescritura):
        datos = {
            "red": "CW",
            "codigo": "GTBY",
            "canal": "HHZ",
            "ubicacion": "00",
            "inicio_solicitado": datetime(2026, 1, 1, 0, 0, 0, tzinfo=timezone.utc),
            "fin_solicitado": datetime(2026, 1, 1, 0, 5, 0, tzinfo=timezone.utc),
            "estado": "adquirido",
        }
        datos.update(sobreescritura)
        return datos

    def _crear_intento(self, **sobreescritura):
        return IntentoAdquisicion.objects.create(
            **self._datos_intento_validos(**sobreescritura)
        )

    def _datos_registro_validos(self, intento=None, **sobreescritura):
        if intento is None:
            intento = self._crear_intento()
        datos = {
            "intento_adquisicion": intento,
            "inicio_ventana_ns": 1735689600000000000,
            "fin_ventana_ns": 1735689630000000000,
            "pico_ventana_ns": 1735689615000000000,
            "npts": 3000,
            "fs": 100.00,
            "canales_orden": ["HHZ", "HHN", "HHE"],
            "ruta_archivo": "registros/abc123.npy",
            "sha256_tensor": "a" * 64,
            "sha256_npy": "b" * 64,
            "tamano_bytes": 36000,
        }
        datos.update(sobreescritura)
        return datos

    def test_inicio_mayor_que_pico_rechazado_por_postgresql(self):
        """inicio_ventana_ns > pico_ventana_ns es rechazado por BD."""
        intento = self._crear_intento()
        with self.assertRaises(IntegrityError):
            with transaction.atomic():
                RegistroSeismico.objects.create(
                    **self._datos_registro_validos(
                        intento,
                        inicio_ventana_ns=1735689620000000000,
                        pico_ventana_ns=1735689615000000000,
                    )
                )

    def test_pico_mayor_que_fin_rechazado_por_postgresql(self):
        """pico_ventana_ns > fin_ventana_ns es rechazado por BD."""
        intento = self._crear_intento()
        with self.assertRaises(IntegrityError):
            with transaction.atomic():
                RegistroSeismico.objects.create(
                    **self._datos_registro_validos(
                        intento,
                        pico_ventana_ns=1735689635000000000,
                        fin_ventana_ns=1735689630000000000,
                    )
                )

    def test_npts_cero_rechazado_por_postgresql(self):
        """npts = 0 es rechazado por BD."""
        intento = self._crear_intento()
        with self.assertRaises(IntegrityError):
            with transaction.atomic():
                RegistroSeismico.objects.create(
                    **self._datos_registro_validos(intento, npts=0)
                )

    def test_fs_cero_rechazado_por_postgresql(self):
        """fs = 0 es rechazado por BD."""
        intento = self._crear_intento()
        with self.assertRaises(IntegrityError):
            with transaction.atomic():
                RegistroSeismico.objects.create(
                    **self._datos_registro_validos(intento, fs=0)
                )

    def test_sha256_tensor_invalido_rechazado_por_postgresql(self):
        """sha256_tensor con formato inválido es rechazado por BD."""
        intento = self._crear_intento()
        with self.assertRaises(IntegrityError):
            with transaction.atomic():
                RegistroSeismico.objects.create(
                    **self._datos_registro_validos(
                        intento, sha256_tensor="abc"
                    )
                )

    def test_sha256_npy_invalido_rechazado_por_postgresql(self):
        """sha256_npy con formato inválido es rechazado por BD."""
        intento = self._crear_intento()
        with self.assertRaises(IntegrityError):
            with transaction.atomic():
                RegistroSeismico.objects.create(
                    **self._datos_registro_validos(
                        intento, sha256_npy="G" * 64
                    )
                )

    def test_ruta_vacia_rechazada_por_postgresql(self):
        """ruta_archivo vacía es rechazada por BD."""
        intento = self._crear_intento()
        with self.assertRaises(IntegrityError):
            with transaction.atomic():
                RegistroSeismico.objects.create(
                    **self._datos_registro_validos(intento, ruta_archivo="")
                )

    def test_tamano_negativo_rechazado_por_postgresql(self):
        """tamano_bytes negativo es rechazado por BD."""
        intento = self._crear_intento()
        with self.assertRaises(IntegrityError):
            with transaction.atomic():
                RegistroSeismico.objects.create(
                    **self._datos_registro_validos(intento, tamano_bytes=-1)
                )

    def test_registro_valido_aceptado_por_postgresql(self):
        """Un registro válido es aceptado por PostgreSQL."""
        intento = self._crear_intento()
        registro = RegistroSeismico.objects.create(**self._datos_registro_validos(intento))
        self.assertIsNotNone(registro.pk)


# ---------------------------------------------------------------------------
# GRUPO F — Pruebas de Analisis y TensorEntradaCNN sin base de datos (A)
# ---------------------------------------------------------------------------

class TestAnalisisMemoria(SimpleTestCase):
    """Pruebas de Analisis que no requieren persistencia ni base de datos."""

    def test_str(self):
        analisis = Analisis(pk=1, estado="completado")
        self.assertEqual(str(analisis), "Analisis 1 - completado")

    def test_estado_valores_permitidos(self):
        campo = Analisis._meta.get_field("estado")
        opciones = [c[0] for c in campo.choices]
        self.assertEqual(set(opciones), {"completado", "fallido", "cancelado"})

    def test_clase_valores_permitidos(self):
        campo = Analisis._meta.get_field("clase")
        opciones = [c[0] for c in campo.choices]
        self.assertEqual(set(opciones), {"SISMO", "RUIDO"})

    def test_score_decimal_20_16_nulo(self):
        campo = Analisis._meta.get_field("score")
        self.assertEqual(campo.max_digits, 20)
        self.assertEqual(campo.decimal_places, 16)
        self.assertTrue(campo.null)
        self.assertTrue(campo.blank)

    def test_umbral_usado_decimal_20_16_nulo(self):
        campo = Analisis._meta.get_field("umbral_usado")
        self.assertEqual(campo.max_digits, 20)
        self.assertEqual(campo.decimal_places, 16)
        self.assertTrue(campo.null)
        self.assertTrue(campo.blank)

    def test_fecha_auto_now_add(self):
        campo = Analisis._meta.get_field("fecha")
        self.assertTrue(campo.auto_now_add)

    def test_usuario_foreignkey_opcional_set_null(self):
        campo = Analisis._meta.get_field("usuario")
        self.assertTrue(campo.null)
        self.assertTrue(campo.blank)
        self.assertEqual(campo.remote_field.on_delete, models.SET_NULL)

    def test_registro_seismico_foreignkey_obligatorio_protect(self):
        campo = Analisis._meta.get_field("registro_seismico")
        self.assertFalse(campo.null)
        self.assertEqual(campo.remote_field.on_delete, models.PROTECT)

    def test_modelo_ia_foreignkey_obligatorio_protect(self):
        campo = Analisis._meta.get_field("modelo_ia")
        self.assertFalse(campo.null)
        self.assertEqual(campo.remote_field.on_delete, models.PROTECT)

    def test_conjunto_inmutable_analisis_excluye_usuario(self):
        """CAMPOS_ANALISIS_INMUTABLES no incluye usuario."""
        self.assertNotIn("usuario", CAMPOS_ANALISIS_INMUTABLES)
        self.assertEqual(
            CAMPOS_ANALISIS_INMUTABLES,
            frozenset(
                {
                    "registro_seismico",
                    "modelo_ia",
                    "score",
                    "umbral_usado",
                    "clase",
                    "resultado_json",
                    "fecha",
                    "estado",
                }
            ),
        )


class TestTensorEntradaCNNMemoria(SimpleTestCase):
    """Pruebas de TensorEntradaCNN que no requieren persistencia ni base de datos."""

    def test_str(self):
        tensor = TensorEntradaCNN(pk=1, dtype="<f4")
        self.assertEqual(str(tensor), "TensorEntradaCNN 1 - <f4")

    def test_dtype_charfield_20_no_nulo_valor_contractual(self):
        campo = TensorEntradaCNN._meta.get_field("dtype")
        self.assertEqual(campo.max_length, 20)
        self.assertFalse(campo.null)
        self.assertFalse(campo.blank)

    def test_ruta_archivo_charfield_500(self):
        campo = TensorEntradaCNN._meta.get_field("ruta_archivo")
        self.assertEqual(campo.max_length, 500)
        self.assertFalse(campo.null)

    def test_sha256_tensor_charfield_64(self):
        campo = TensorEntradaCNN._meta.get_field("sha256_tensor")
        self.assertEqual(campo.max_length, 64)
        self.assertFalse(campo.null)

    def test_sha256_npy_charfield_64(self):
        campo = TensorEntradaCNN._meta.get_field("sha256_npy")
        self.assertEqual(campo.max_length, 64)
        self.assertFalse(campo.null)

    def test_forma_jsonfield_no_nulo(self):
        campo = TensorEntradaCNN._meta.get_field("forma")
        self.assertIsInstance(campo, models.JSONField)
        self.assertFalse(campo.null)

    def test_canales_orden_jsonfield_no_nulo(self):
        campo = TensorEntradaCNN._meta.get_field("canales_orden")
        self.assertIsInstance(campo, models.JSONField)
        self.assertFalse(campo.null)

    def test_creado_en_auto_now_add(self):
        campo = TensorEntradaCNN._meta.get_field("creado_en")
        self.assertTrue(campo.auto_now_add)

    def test_analisis_one_to_one_obligatorio_protect(self):
        campo = TensorEntradaCNN._meta.get_field("analisis")
        self.assertFalse(campo.null)
        self.assertEqual(campo.remote_field.on_delete, models.PROTECT)
        self.assertTrue(campo.unique)

    def test_conjunto_inmutable_tensor_todos_los_campos(self):
        """CAMPOS_TENSOR_INMUTABLES incluye todos los campos de TensorEntradaCNN."""
        self.assertEqual(
            CAMPOS_TENSOR_INMUTABLES,
            frozenset(
                {
                    "analisis",
                    "ruta_archivo",
                    "sha256_tensor",
                    "sha256_npy",
                    "forma",
                    "dtype",
                    "canales_orden",
                    "creado_en",
                }
            ),
        )


# ---------------------------------------------------------------------------
# GRUPO G — Pruebas de Analisis y TensorEntradaCNN con base de datos (B)
# ---------------------------------------------------------------------------

class TestAnalisisBD(TestCase):
    """Pruebas de Analisis que requieren base de datos."""

    def _crear_usuario(self, **sobreescritura):
        datos = {
            "username": "test_user",
            "email": "test@example.com",
            "password": "testpass123",
        }
        datos.update(sobreescritura)
        return Usuario.objects.create_user(**datos)

    def _crear_modelo_ia(self, **sobreescritura):
        datos = {
            "nombre": "CNN_V1",
            "version": "1.0.0",
            "umbral": 0.2927532196044922,
            "activo": True,
        }
        datos.update(sobreescritura)
        return ModeloIA.objects.create(**datos)

    def _crear_intento(self, **sobreescritura):
        datos = {
            "red": "CW",
            "codigo": "GTBY",
            "canal": "HHZ",
            "ubicacion": "00",
            "inicio_solicitado": datetime(2026, 1, 1, 0, 0, 0, tzinfo=timezone.utc),
            "fin_solicitado": datetime(2026, 1, 1, 0, 5, 0, tzinfo=timezone.utc),
            "estado": "adquirido",
        }
        datos.update(sobreescritura)
        return IntentoAdquisicion.objects.create(**datos)

    def _crear_registro(self, intento=None, **sobreescritura):
        if intento is None:
            intento = self._crear_intento()
        datos = {
            "intento_adquisicion": intento,
            "inicio_ventana_ns": 1735689600000000000,
            "fin_ventana_ns": 1735689630000000000,
            "pico_ventana_ns": 1735689615000000000,
            "npts": 3000,
            "fs": 100.00,
            "canales_orden": ["HHZ", "HHN", "HHE"],
            "ruta_archivo": "registros/abc123.npy",
            "sha256_tensor": "a" * 64,
            "sha256_npy": "b" * 64,
            "tamano_bytes": 36000,
        }
        datos.update(sobreescritura)
        return RegistroSeismico.objects.create(**datos)

    def _datos_analisis_validos(self, registro=None, modelo=None, usuario=None, **sobreescritura):
        if registro is None:
            registro = self._crear_registro()
        if modelo is None:
            modelo = self._crear_modelo_ia()
        datos = {
            "registro_seismico": registro,
            "modelo_ia": modelo,
            "usuario": usuario,
            "estado": "completado",
            "score": 0.85,
            "umbral_usado": 0.5,
            "clase": "SISMO",
            "resultado_json": {"score_calibrado": False, "advertencia_score": "test"},
        }
        datos.update(sobreescritura)
        return datos

    # --- Creación ---

    def test_crear_analisis_valido(self):
        analisis = Analisis.objects.create(**self._datos_analisis_validos())
        self.assertIsNotNone(analisis.pk)
        self.assertEqual(analisis.estado, "completado")
        self.assertEqual(analisis.clase, "SISMO")
        self.assertIsNotNone(analisis.fecha)

    def test_crear_analisis_fallido_sin_score(self):
        datos = self._datos_analisis_validos(
            estado="fallido", score=None, umbral_usado=None, clase=None
        )
        analisis = Analisis.objects.create(**datos)
        self.assertIsNotNone(analisis.pk)
        self.assertEqual(analisis.estado, "fallido")
        self.assertIsNone(analisis.score)

    def test_crear_analisis_con_usuario(self):
        usuario = self._crear_usuario()
        analisis = Analisis.objects.create(**self._datos_analisis_validos(usuario=usuario))
        self.assertEqual(analisis.usuario, usuario)

    def test_crear_analisis_sin_usuario(self):
        analisis = Analisis.objects.create(**self._datos_analisis_validos(usuario=None))
        self.assertIsNone(analisis.usuario)

    def test_multiple_analisis_por_registro(self):
        """Un RegistroSeismico puede tener múltiples Analisis (FK, no OneToOne)."""
        registro = self._crear_registro()
        modelo = self._crear_modelo_ia()
        a1 = Analisis.objects.create(
            registro_seismico=registro,
            modelo_ia=modelo,
            estado="completado",
            score=0.8,
            umbral_usado=0.5,
            clase="SISMO",
        )
        a2 = Analisis.objects.create(
            registro_seismico=registro,
            modelo_ia=modelo,
            estado="completado",
            score=0.3,
            umbral_usado=0.5,
            clase="RUIDO",
        )
        self.assertNotEqual(a1.pk, a2.pk)
        self.assertEqual(Analisis.objects.filter(registro_seismico=registro).count(), 2)

    # --- Inmutabilidad: save() ---

    def test_save_modifica_registro_seismico_rechazado(self):
        analisis = Analisis.objects.create(**self._datos_analisis_validos())
        otro_registro = self._crear_registro()
        analisis.registro_seismico = otro_registro
        with self.assertRaises(ValidationError):
            analisis.save()

    def test_save_modifica_modelo_ia_rechazado(self):
        analisis = Analisis.objects.create(**self._datos_analisis_validos())
        otro_modelo = self._crear_modelo_ia(version="2.0.0")
        analisis.modelo_ia = otro_modelo
        with self.assertRaises(ValidationError):
            analisis.save()

    def test_save_modifica_score_rechazado(self):
        analisis = Analisis.objects.create(**self._datos_analisis_validos())
        analisis.score = 0.99
        with self.assertRaises(ValidationError):
            analisis.save()

    def test_save_modifica_umbral_usado_rechazado(self):
        analisis = Analisis.objects.create(**self._datos_analisis_validos())
        analisis.umbral_usado = 0.99
        with self.assertRaises(ValidationError):
            analisis.save()

    def test_save_modifica_clase_rechazado(self):
        analisis = Analisis.objects.create(**self._datos_analisis_validos())
        analisis.clase = "RUIDO"
        with self.assertRaises(ValidationError):
            analisis.save()

    def test_save_modifica_estado_rechazado(self):
        analisis = Analisis.objects.create(**self._datos_analisis_validos())
        analisis.estado = "fallido"
        with self.assertRaises(ValidationError):
            analisis.save()

    def test_save_modifica_resultado_json_rechazado(self):
        analisis = Analisis.objects.create(**self._datos_analisis_validos())
        analisis.resultado_json = {"otro": "valor"}
        with self.assertRaises(ValidationError):
            analisis.save()

    def test_save_modifica_fecha_rechazado(self):
        analisis = Analisis.objects.create(**self._datos_analisis_validos())
        analisis.fecha = datetime(2020, 1, 1, tzinfo=timezone.utc)
        with self.assertRaises(ValidationError):
            analisis.save()

    def test_save_modifica_usuario_permitido(self):
        """usuario NO es inmutable: se puede modificar mediante save()."""
        analisis = Analisis.objects.create(**self._datos_analisis_validos(usuario=None))
        usuario = self._crear_usuario()
        analisis.usuario = usuario
        analisis.save()
        analisis.refresh_from_db()
        self.assertEqual(analisis.usuario, usuario)

    # --- Inmutabilidad: QuerySet.update() ---

    def test_queryset_update_modifica_estado_rechazado(self):
        analisis = Analisis.objects.create(**self._datos_analisis_validos())
        with self.assertRaises(ValidationError):
            Analisis.objects.filter(pk=analisis.pk).update(estado="fallido")

    def test_queryset_update_modifica_score_rechazado(self):
        analisis = Analisis.objects.create(**self._datos_analisis_validos())
        with self.assertRaises(ValidationError):
            Analisis.objects.filter(pk=analisis.pk).update(score=0.99)

    def test_queryset_update_modifica_umbral_usado_rechazado(self):
        analisis = Analisis.objects.create(**self._datos_analisis_validos())
        with self.assertRaises(ValidationError):
            Analisis.objects.filter(pk=analisis.pk).update(umbral_usado=0.99)

    def test_queryset_update_modifica_clase_rechazado(self):
        analisis = Analisis.objects.create(**self._datos_analisis_validos())
        with self.assertRaises(ValidationError):
            Analisis.objects.filter(pk=analisis.pk).update(clase="RUIDO")

    def test_queryset_update_modifica_resultado_json_rechazado(self):
        analisis = Analisis.objects.create(**self._datos_analisis_validos())
        with self.assertRaises(ValidationError):
            Analisis.objects.filter(pk=analisis.pk).update(resultado_json={"otro": "valor"})

    def test_queryset_update_modifica_fecha_rechazado(self):
        analisis = Analisis.objects.create(**self._datos_analisis_validos())
        with self.assertRaises(ValidationError):
            Analisis.objects.filter(pk=analisis.pk).update(
                fecha=datetime(2020, 1, 1, tzinfo=timezone.utc)
            )

    def test_queryset_update_modifica_registro_seismico_rechazado(self):
        analisis = Analisis.objects.create(**self._datos_analisis_validos())
        otro_registro = self._crear_registro()
        with self.assertRaises(ValidationError):
            Analisis.objects.filter(pk=analisis.pk).update(registro_seismico=otro_registro)

    def test_queryset_update_modifica_modelo_ia_rechazado(self):
        analisis = Analisis.objects.create(**self._datos_analisis_validos())
        otro_modelo = self._crear_modelo_ia(version="2.0.0")
        with self.assertRaises(ValidationError):
            Analisis.objects.filter(pk=analisis.pk).update(modelo_ia=otro_modelo)

    def test_queryset_update_modifica_usuario_permitido(self):
        """usuario NO es inmutable: update() de usuario es permitido."""
        analisis = Analisis.objects.create(**self._datos_analisis_validos(usuario=None))
        usuario = self._crear_usuario()
        Analisis.objects.filter(pk=analisis.pk).update(usuario=usuario)
        analisis.refresh_from_db()
        self.assertEqual(analisis.usuario, usuario)

    def test_queryset_update_usuario_con_campo_inmutable_rechazado(self):
        """update() que toca usuario y un campo inmutable es rechazado."""
        analisis = Analisis.objects.create(**self._datos_analisis_validos(usuario=None))
        usuario = self._crear_usuario()
        with self.assertRaises(ValidationError):
            Analisis.objects.filter(pk=analisis.pk).update(
                usuario=usuario, estado="fallido"
            )

    # --- Inmutabilidad: bulk_update() ---

    def test_bulk_update_modifica_estado_rechazado(self):
        analisis = Analisis.objects.create(**self._datos_analisis_validos())
        analisis.estado = "fallido"
        with self.assertRaises(ValidationError):
            Analisis.objects.bulk_update([analisis], ["estado"])

    def test_bulk_update_modifica_score_rechazado(self):
        analisis = Analisis.objects.create(**self._datos_analisis_validos())
        analisis.score = 0.99
        with self.assertRaises(ValidationError):
            Analisis.objects.bulk_update([analisis], ["score"])

    def test_bulk_update_modifica_umbral_usado_rechazado(self):
        analisis = Analisis.objects.create(**self._datos_analisis_validos())
        analisis.umbral_usado = 0.99
        with self.assertRaises(ValidationError):
            Analisis.objects.bulk_update([analisis], ["umbral_usado"])

    def test_bulk_update_modifica_clase_rechazado(self):
        analisis = Analisis.objects.create(**self._datos_analisis_validos())
        analisis.clase = "RUIDO"
        with self.assertRaises(ValidationError):
            Analisis.objects.bulk_update([analisis], ["clase"])

    def test_bulk_update_modifica_resultado_json_rechazado(self):
        analisis = Analisis.objects.create(**self._datos_analisis_validos())
        analisis.resultado_json = {"otro": "valor"}
        with self.assertRaises(ValidationError):
            Analisis.objects.bulk_update([analisis], ["resultado_json"])

    def test_bulk_update_modifica_fecha_rechazado(self):
        analisis = Analisis.objects.create(**self._datos_analisis_validos())
        analisis.fecha = datetime(2020, 1, 1, tzinfo=timezone.utc)
        with self.assertRaises(ValidationError):
            Analisis.objects.bulk_update([analisis], ["fecha"])

    def test_bulk_update_modifica_registro_seismico_rechazado(self):
        analisis = Analisis.objects.create(**self._datos_analisis_validos())
        otro_registro = self._crear_registro()
        analisis.registro_seismico = otro_registro
        with self.assertRaises(ValidationError):
            Analisis.objects.bulk_update([analisis], ["registro_seismico"])

    def test_bulk_update_modifica_modelo_ia_rechazado(self):
        analisis = Analisis.objects.create(**self._datos_analisis_validos())
        otro_modelo = self._crear_modelo_ia(version="2.0.0")
        analisis.modelo_ia = otro_modelo
        with self.assertRaises(ValidationError):
            Analisis.objects.bulk_update([analisis], ["modelo_ia"])

    def test_bulk_update_modifica_usuario_permitido(self):
        """usuario NO es inmutable: bulk_update() de usuario es permitido."""
        analisis = Analisis.objects.create(**self._datos_analisis_validos(usuario=None))
        usuario = self._crear_usuario()
        analisis.usuario = usuario
        Analisis.objects.bulk_update([analisis], ["usuario"])
        analisis.refresh_from_db()
        self.assertEqual(analisis.usuario, usuario)

    # --- usuario SET_NULL al eliminar usuario ---

    def test_eliminar_usuario_establece_analisis_usuario_null(self):
        """Eliminar un usuario establece Analisis.usuario=NULL sin que la inmutabilidad lo impida."""
        usuario = self._crear_usuario()
        analisis = Analisis.objects.create(**self._datos_analisis_validos(usuario=usuario))
        self.assertEqual(analisis.usuario, usuario)
        usuario.delete()
        analisis.refresh_from_db()
        self.assertIsNone(analisis.usuario)


class TestTensorEntradaCNNBd(TestCase):
    """Pruebas de TensorEntradaCNN que requieren base de datos."""

    def _crear_usuario(self, **sobreescritura):
        datos = {
            "username": "tensor_user",
            "email": "tensor@example.com",
            "password": "tensorpass123",
        }
        datos.update(sobreescritura)
        return Usuario.objects.create_user(**datos)

    def _crear_modelo_ia(self, **sobreescritura):
        datos = {
            "nombre": "CNN_V1",
            "version": "1.0.0",
            "umbral": 0.2927532196044922,
            "activo": True,
        }
        datos.update(sobreescritura)
        modelo, _ = ModeloIA.objects.get_or_create(
            nombre=datos["nombre"],
            version=datos["version"],
            defaults={
                "umbral": datos["umbral"],
                "activo": datos["activo"],
            },
        )
        return modelo

    def _crear_intento(self, **sobreescritura):
        datos = {
            "red": "CW",
            "codigo": "GTBY",
            "canal": "HHZ",
            "ubicacion": "00",
            "inicio_solicitado": datetime(2026, 1, 1, 0, 0, 0, tzinfo=timezone.utc),
            "fin_solicitado": datetime(2026, 1, 1, 0, 5, 0, tzinfo=timezone.utc),
            "estado": "adquirido",
        }
        datos.update(sobreescritura)
        return IntentoAdquisicion.objects.create(**datos)

    def _crear_registro(self, intento=None, **sobreescritura):
        if intento is None:
            intento = self._crear_intento()
        datos = {
            "intento_adquisicion": intento,
            "inicio_ventana_ns": 1735689600000000000,
            "fin_ventana_ns": 1735689630000000000,
            "pico_ventana_ns": 1735689615000000000,
            "npts": 3000,
            "fs": 100.00,
            "canales_orden": ["HHZ", "HHN", "HHE"],
            "ruta_archivo": "registros/abc123.npy",
            "sha256_tensor": "a" * 64,
            "sha256_npy": "b" * 64,
            "tamano_bytes": 36000,
        }
        datos.update(sobreescritura)
        return RegistroSeismico.objects.create(**datos)

    def _crear_analisis(self, registro=None, modelo=None, usuario=None, estado="completado", **sobreescritura):
        if registro is None:
            registro = self._crear_registro()
        if modelo is None:
            modelo = self._crear_modelo_ia()
        datos = {
            "registro_seismico": registro,
            "modelo_ia": modelo,
            "usuario": usuario,
            "estado": estado,
        }
        if estado == "completado":
            datos["score"] = 0.85
            datos["umbral_usado"] = 0.5
            datos["clase"] = "SISMO"
        datos.update(sobreescritura)
        return Analisis.objects.create(**datos)

    def _datos_tensor_validos(self, analisis=None, **sobreescritura):
        if analisis is None:
            analisis = self._crear_analisis()
        datos = {
            "analisis": analisis,
            "ruta_archivo": "tensores/abc123.npy",
            "sha256_tensor": "c" * 64,
            "sha256_npy": "d" * 64,
            "forma": [3000, 3],
            "dtype": "<f4",
            "canales_orden": ["HHZ", "HHN", "HHE"],
        }
        datos.update(sobreescritura)
        return datos

    # --- Creación ---

    def test_crear_tensor_valido(self):
        tensor = TensorEntradaCNN.objects.create(**self._datos_tensor_validos())
        self.assertIsNotNone(tensor.pk)
        self.assertEqual(tensor.dtype, "<f4")
        self.assertIsNotNone(tensor.creado_en)

    def test_tensor_asociado_a_analisis_fallido(self):
        """Un tensor puede existir asociado a un análisis fallido."""
        analisis = self._crear_analisis(estado="fallido")
        tensor = TensorEntradaCNN.objects.create(**self._datos_tensor_validos(analisis=analisis))
        self.assertIsNotNone(tensor.pk)
        self.assertEqual(tensor.analisis, analisis)
        self.assertEqual(analisis.estado, "fallido")

    def test_uno_a_uno_analisis_rechaza_duplicado(self):
        """Un Analisis solo puede tener un TensorEntradaCNN."""
        analisis = self._crear_analisis()
        TensorEntradaCNN.objects.create(**self._datos_tensor_validos(analisis=analisis))
        with self.assertRaises(IntegrityError):
            with transaction.atomic():
                TensorEntradaCNN.objects.create(
                    **self._datos_tensor_validos(
                        analisis=analisis, sha256_tensor="e" * 64, sha256_npy="f" * 64
                    )
                )

    def test_proteger_eliminacion_analisis_con_tensor(self):
        """Eliminar un Analisis con TensorEntradaCNN asociado está protegido."""
        analisis = self._crear_analisis()
        TensorEntradaCNN.objects.create(**self._datos_tensor_validos(analisis=analisis))
        with self.assertRaises(ProtectedError):
            analisis.delete()

    # --- Inmutabilidad: save() ---

    def test_save_modifica_analisis_rechazado(self):
        tensor = TensorEntradaCNN.objects.create(**self._datos_tensor_validos())
        otro_analisis = self._crear_analisis()
        tensor.analisis = otro_analisis
        with self.assertRaises(ValidationError):
            tensor.save()

    def test_save_modifica_ruta_archivo_rechazado(self):
        tensor = TensorEntradaCNN.objects.create(**self._datos_tensor_validos())
        tensor.ruta_archivo = "tensores/otro.npy"
        with self.assertRaises(ValidationError):
            tensor.save()

    def test_save_modifica_sha256_tensor_rechazado(self):
        tensor = TensorEntradaCNN.objects.create(**self._datos_tensor_validos())
        tensor.sha256_tensor = "e" * 64
        with self.assertRaises(ValidationError):
            tensor.save()

    def test_save_modifica_sha256_npy_rechazado(self):
        tensor = TensorEntradaCNN.objects.create(**self._datos_tensor_validos())
        tensor.sha256_npy = "f" * 64
        with self.assertRaises(ValidationError):
            tensor.save()

    def test_save_modifica_forma_rechazado(self):
        tensor = TensorEntradaCNN.objects.create(**self._datos_tensor_validos())
        tensor.forma = [4000, 3]
        with self.assertRaises(ValidationError):
            tensor.save()

    def test_save_modifica_dtype_rechazado(self):
        tensor = TensorEntradaCNN.objects.create(**self._datos_tensor_validos())
        tensor.dtype = "<f8"
        with self.assertRaises(ValidationError):
            tensor.save()

    def test_save_modifica_canales_orden_rechazado(self):
        tensor = TensorEntradaCNN.objects.create(**self._datos_tensor_validos())
        tensor.canales_orden = ["HHN", "HHE"]
        with self.assertRaises(ValidationError):
            tensor.save()

    def test_save_modifica_creado_en_rechazado(self):
        tensor = TensorEntradaCNN.objects.create(**self._datos_tensor_validos())
        tensor.creado_en = datetime(2020, 1, 1, tzinfo=timezone.utc)
        with self.assertRaises(ValidationError):
            tensor.save()

    # --- Inmutabilidad: QuerySet.update() ---

    def test_queryset_update_modifica_analisis_rechazado(self):
        tensor = TensorEntradaCNN.objects.create(**self._datos_tensor_validos())
        otro_analisis = self._crear_analisis()
        with self.assertRaises(ValidationError):
            TensorEntradaCNN.objects.filter(pk=tensor.pk).update(analisis=otro_analisis)

    def test_queryset_update_modifica_ruta_archivo_rechazado(self):
        tensor = TensorEntradaCNN.objects.create(**self._datos_tensor_validos())
        with self.assertRaises(ValidationError):
            TensorEntradaCNN.objects.filter(pk=tensor.pk).update(ruta_archivo="otro.npy")

    def test_queryset_update_modifica_sha256_tensor_rechazado(self):
        tensor = TensorEntradaCNN.objects.create(**self._datos_tensor_validos())
        with self.assertRaises(ValidationError):
            TensorEntradaCNN.objects.filter(pk=tensor.pk).update(sha256_tensor="e" * 64)

    def test_queryset_update_modifica_sha256_npy_rechazado(self):
        tensor = TensorEntradaCNN.objects.create(**self._datos_tensor_validos())
        with self.assertRaises(ValidationError):
            TensorEntradaCNN.objects.filter(pk=tensor.pk).update(sha256_npy="f" * 64)

    def test_queryset_update_modifica_forma_rechazado(self):
        tensor = TensorEntradaCNN.objects.create(**self._datos_tensor_validos())
        with self.assertRaises(ValidationError):
            TensorEntradaCNN.objects.filter(pk=tensor.pk).update(forma=[4000, 3])

    def test_queryset_update_modifica_dtype_rechazado(self):
        tensor = TensorEntradaCNN.objects.create(**self._datos_tensor_validos())
        with self.assertRaises(ValidationError):
            TensorEntradaCNN.objects.filter(pk=tensor.pk).update(dtype="<f8")

    def test_queryset_update_modifica_canales_orden_rechazado(self):
        tensor = TensorEntradaCNN.objects.create(**self._datos_tensor_validos())
        with self.assertRaises(ValidationError):
            TensorEntradaCNN.objects.filter(pk=tensor.pk).update(canales_orden=["HHN"])

    def test_queryset_update_modifica_creado_en_rechazado(self):
        tensor = TensorEntradaCNN.objects.create(**self._datos_tensor_validos())
        with self.assertRaises(ValidationError):
            TensorEntradaCNN.objects.filter(pk=tensor.pk).update(
                creado_en=datetime(2020, 1, 1, tzinfo=timezone.utc)
            )

    # --- Inmutabilidad: bulk_update() ---

    def test_bulk_update_modifica_analisis_rechazado(self):
        tensor = TensorEntradaCNN.objects.create(**self._datos_tensor_validos())
        otro_analisis = self._crear_analisis()
        tensor.analisis = otro_analisis
        with self.assertRaises(ValidationError):
            TensorEntradaCNN.objects.bulk_update([tensor], ["analisis"])

    def test_bulk_update_modifica_ruta_archivo_rechazado(self):
        tensor = TensorEntradaCNN.objects.create(**self._datos_tensor_validos())
        tensor.ruta_archivo = "tensores/otro.npy"
        with self.assertRaises(ValidationError):
            TensorEntradaCNN.objects.bulk_update([tensor], ["ruta_archivo"])

    def test_bulk_update_modifica_sha256_tensor_rechazado(self):
        tensor = TensorEntradaCNN.objects.create(**self._datos_tensor_validos())
        tensor.sha256_tensor = "e" * 64
        with self.assertRaises(ValidationError):
            TensorEntradaCNN.objects.bulk_update([tensor], ["sha256_tensor"])

    def test_bulk_update_modifica_sha256_npy_rechazado(self):
        tensor = TensorEntradaCNN.objects.create(**self._datos_tensor_validos())
        tensor.sha256_npy = "f" * 64
        with self.assertRaises(ValidationError):
            TensorEntradaCNN.objects.bulk_update([tensor], ["sha256_npy"])

    def test_bulk_update_modifica_forma_rechazado(self):
        tensor = TensorEntradaCNN.objects.create(**self._datos_tensor_validos())
        tensor.forma = [4000, 3]
        with self.assertRaises(ValidationError):
            TensorEntradaCNN.objects.bulk_update([tensor], ["forma"])

    def test_bulk_update_modifica_dtype_rechazado(self):
        tensor = TensorEntradaCNN.objects.create(**self._datos_tensor_validos())
        tensor.dtype = "<f8"
        with self.assertRaises(ValidationError):
            TensorEntradaCNN.objects.bulk_update([tensor], ["dtype"])

    def test_bulk_update_modifica_canales_orden_rechazado(self):
        tensor = TensorEntradaCNN.objects.create(**self._datos_tensor_validos())
        tensor.canales_orden = ["HHN", "HHE"]
        with self.assertRaises(ValidationError):
            TensorEntradaCNN.objects.bulk_update([tensor], ["canales_orden"])

    def test_bulk_update_modifica_creado_en_rechazado(self):
        tensor = TensorEntradaCNN.objects.create(**self._datos_tensor_validos())
        tensor.creado_en = datetime(2020, 1, 1, tzinfo=timezone.utc)
        with self.assertRaises(ValidationError):
            TensorEntradaCNN.objects.bulk_update([tensor], ["creado_en"])

    def test_proteger_eliminacion_registro_seismico_con_analisis(self):
        """Eliminar un RegistroSeismico con Analisis asociado está protegido."""
        registro = self._crear_registro()
        modelo = self._crear_modelo_ia()
        Analisis.objects.create(
            registro_seismico=registro,
            modelo_ia=modelo,
            estado="completado",
            score=0.8,
            umbral_usado=0.5,
            clase="SISMO",
        )
        with self.assertRaises(ProtectedError):
            registro.delete()

    def test_proteger_eliminacion_modelo_ia_con_analisis(self):
        """Eliminar un ModeloIA con Analisis asociado está protegido."""
        registro = self._crear_registro()
        modelo = self._crear_modelo_ia()
        Analisis.objects.create(
            registro_seismico=registro,
            modelo_ia=modelo,
            estado="completado",
            score=0.8,
            umbral_usado=0.5,
            clase="SISMO",
        )
        with self.assertRaises(ProtectedError):
            modelo.delete()


# ---------------------------------------------------------------------------
# GRUPO H — Restricciones de Analisis y TensorEntradaCNN en PostgreSQL real (C)
# ---------------------------------------------------------------------------

class TestAnalisisPostgreSQL(TestCase):
    """Pruebas de restricciones de Analisis en PostgreSQL real."""

    def _crear_usuario(self, **sobreescritura):
        datos = {
            "username": "pg_user",
            "email": "pg@example.com",
            "password": "pgpass123",
        }
        datos.update(sobreescritura)
        return Usuario.objects.create_user(**datos)

    def _crear_modelo_ia(self, **sobreescritura):
        datos = {
            "nombre": "CNN_V1",
            "version": "1.0.0",
            "umbral": 0.2927532196044922,
            "activo": True,
        }
        datos.update(sobreescritura)
        return ModeloIA.objects.create(**datos)

    def _crear_intento(self, **sobreescritura):
        datos = {
            "red": "CW",
            "codigo": "GTBY",
            "canal": "HHZ",
            "ubicacion": "00",
            "inicio_solicitado": datetime(2026, 1, 1, 0, 0, 0, tzinfo=timezone.utc),
            "fin_solicitado": datetime(2026, 1, 1, 0, 5, 0, tzinfo=timezone.utc),
            "estado": "adquirido",
        }
        datos.update(sobreescritura)
        return IntentoAdquisicion.objects.create(**datos)

    def _crear_registro(self, intento=None, **sobreescritura):
        if intento is None:
            intento = self._crear_intento()
        datos = {
            "intento_adquisicion": intento,
            "inicio_ventana_ns": 1735689600000000000,
            "fin_ventana_ns": 1735689630000000000,
            "pico_ventana_ns": 1735689615000000000,
            "npts": 3000,
            "fs": 100.00,
            "canales_orden": ["HHZ", "HHN", "HHE"],
            "ruta_archivo": "registros/abc123.npy",
            "sha256_tensor": "a" * 64,
            "sha256_npy": "b" * 64,
            "tamano_bytes": 36000,
        }
        datos.update(sobreescritura)
        return RegistroSeismico.objects.create(**datos)

    def _datos_analisis_validos(self, registro=None, modelo=None, **sobreescritura):
        if registro is None:
            registro = self._crear_registro()
        if modelo is None:
            modelo = self._crear_modelo_ia()
        datos = {
            "registro_seismico": registro,
            "modelo_ia": modelo,
            "estado": "completado",
            "score": 0.85,
            "umbral_usado": 0.5,
            "clase": "SISMO",
        }
        datos.update(sobreescritura)
        return datos

    def test_estado_invalido_rechazado(self):
        registro = self._crear_registro()
        modelo = self._crear_modelo_ia()
        with self.assertRaises(IntegrityError):
            with transaction.atomic():
                Analisis.objects.create(
                    **self._datos_analisis_validos(registro, modelo, estado="desconocido")
                )

    def test_score_fuera_de_rango_rechazado(self):
        registro = self._crear_registro()
        modelo = self._crear_modelo_ia()
        with self.assertRaises(IntegrityError):
            with transaction.atomic():
                Analisis.objects.create(
                    **self._datos_analisis_validos(registro, modelo, score=1.5)
                )

    def test_umbral_usado_fuera_de_rango_rechazado(self):
        registro = self._crear_registro()
        modelo = self._crear_modelo_ia()
        with self.assertRaises(IntegrityError):
            with transaction.atomic():
                Analisis.objects.create(
                    **self._datos_analisis_validos(registro, modelo, umbral_usado=-0.1)
                )

    def test_clase_invalida_rechazada(self):
        registro = self._crear_registro()
        modelo = self._crear_modelo_ia()
        with self.assertRaises(IntegrityError):
            with transaction.atomic():
                Analisis.objects.create(
                    **self._datos_analisis_validos(registro, modelo, clase="OTRO")
                )

    def test_estado_completado_con_score_nulo_rechazado(self):
        """analisis_estado_coherente_resultado: completado requiere score."""
        registro = self._crear_registro()
        modelo = self._crear_modelo_ia()
        with self.assertRaises(IntegrityError):
            with transaction.atomic():
                Analisis.objects.create(
                    **self._datos_analisis_validos(registro, modelo, estado="completado", score=None)
                )

    def test_estado_fallido_con_score_nulo_aceptado(self):
        """analisis_estado_coherente_resultado: fallido permite score NULL."""
        registro = self._crear_registro()
        modelo = self._crear_modelo_ia()
        analisis = Analisis.objects.create(
            **self._datos_analisis_validos(registro, modelo, estado="fallido", score=None, umbral_usado=None, clase=None)
        )
        self.assertIsNotNone(analisis.pk)

    def test_fk_modelo_ia_invalida_rechazada(self):
        registro = self._crear_registro()
        # Forzar FK inválida pasando un ID inexistente
        with self.assertRaises(IntegrityError):
            Analisis.objects.create(
                registro_seismico=registro,
                modelo_ia_id=99999,
                estado="fallido",
            )
            connection.check_constraints()

    def test_fk_registro_seismico_invalido_rechazado(self):
        modelo = self._crear_modelo_ia()
        with self.assertRaises(IntegrityError):
            Analisis.objects.create(
                registro_seismico_id=99999,
                modelo_ia=modelo,
                estado="fallido",
            )
            connection.check_constraints()


class TestTensorEntradaCNNPostgreSQL(TestCase):
    """Pruebas de restricciones de TensorEntradaCNN en PostgreSQL real."""

    def _crear_modelo_ia(self, **sobreescritura):
        datos = {
            "nombre": "CNN_V1",
            "version": "1.0.0",
            "umbral": 0.2927532196044922,
            "activo": True,
        }
        datos.update(sobreescritura)
        modelo, _ = ModeloIA.objects.get_or_create(
            nombre=datos["nombre"],
            version=datos["version"],
            defaults={
                "umbral": datos["umbral"],
                "activo": datos["activo"],
            },
        )
        return modelo

    def _crear_intento(self, **sobreescritura):
        datos = {
            "red": "CW",
            "codigo": "GTBY",
            "canal": "HHZ",
            "ubicacion": "00",
            "inicio_solicitado": datetime(2026, 1, 1, 0, 0, 0, tzinfo=timezone.utc),
            "fin_solicitado": datetime(2026, 1, 1, 0, 5, 0, tzinfo=timezone.utc),
            "estado": "adquirido",
        }
        datos.update(sobreescritura)
        return IntentoAdquisicion.objects.create(**datos)

    def _crear_registro(self, intento=None, **sobreescritura):
        if intento is None:
            intento = self._crear_intento()
        datos = {
            "intento_adquisicion": intento,
            "inicio_ventana_ns": 1735689600000000000,
            "fin_ventana_ns": 1735689630000000000,
            "pico_ventana_ns": 1735689615000000000,
            "npts": 3000,
            "fs": 100.00,
            "canales_orden": ["HHZ", "HHN", "HHE"],
            "ruta_archivo": "registros/abc123.npy",
            "sha256_tensor": "a" * 64,
            "sha256_npy": "b" * 64,
            "tamano_bytes": 36000,
        }
        datos.update(sobreescritura)
        return RegistroSeismico.objects.create(**datos)

    def _crear_analisis(self, estado="completado", **sobreescritura):
        registro = self._crear_registro()
        modelo = self._crear_modelo_ia()
        datos = {
            "registro_seismico": registro,
            "modelo_ia": modelo,
            "estado": estado,
        }
        if estado == "completado":
            datos["score"] = 0.85
            datos["umbral_usado"] = 0.5
            datos["clase"] = "SISMO"
        datos.update(sobreescritura)
        return Analisis.objects.create(**datos)

    def _datos_tensor_validos(self, analisis=None, **sobreescritura):
        if analisis is None:
            analisis = self._crear_analisis()
        datos = {
            "analisis": analisis,
            "ruta_archivo": "tensores/abc123.npy",
            "sha256_tensor": "c" * 64,
            "sha256_npy": "d" * 64,
            "forma": [3000, 3],
            "dtype": "<f4",
            "canales_orden": ["HHZ", "HHN", "HHE"],
        }
        datos.update(sobreescritura)
        return datos

    def test_sha256_tensor_invalido_rechazado(self):
        analisis = self._crear_analisis()
        with self.assertRaises(IntegrityError):
            with transaction.atomic():
                TensorEntradaCNN.objects.create(
                    **self._datos_tensor_validos(analisis, sha256_tensor="abc")
                )

    def test_sha256_npy_invalido_rechazado(self):
        analisis = self._crear_analisis()
        with self.assertRaises(IntegrityError):
            with transaction.atomic():
                TensorEntradaCNN.objects.create(
                    **self._datos_tensor_validos(analisis, sha256_npy="G" * 64)
                )

    def test_ruta_archivo_vacia_rechazada(self):
        analisis = self._crear_analisis()
        with self.assertRaises(IntegrityError):
            with transaction.atomic():
                TensorEntradaCNN.objects.create(
                    **self._datos_tensor_validos(analisis, ruta_archivo="")
                )

    def test_duplicado_analisis_rechazado(self):
        """OneToOneField: un Analisis solo puede tener un tensor."""
        analisis = self._crear_analisis()
        TensorEntradaCNN.objects.create(**self._datos_tensor_validos(analisis))
        with self.assertRaises(IntegrityError):
            with transaction.atomic():
                TensorEntradaCNN.objects.create(
                    **self._datos_tensor_validos(
                        analisis,
                        sha256_tensor="e" * 64,
                        sha256_npy="f" * 64,
                    )
                )

    def test_fk_analisis_invalido_rechazado(self):
        with self.assertRaises(IntegrityError):
            TensorEntradaCNN.objects.create(
                **self._datos_tensor_validos(analisis_id=99999)
            )
            connection.check_constraints()
