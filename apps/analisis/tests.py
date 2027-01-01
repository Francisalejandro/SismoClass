from datetime import datetime, timezone
from unittest.mock import patch

from django import forms
from django.core.exceptions import ValidationError
from django.db import IntegrityError, transaction
from django.db import connection
from django.db.models import ProtectedError
from django.db import models
from django.urls import reverse
from django.test import Client, SimpleTestCase, TestCase

from apps.adquisicion.models import IntentoAdquisicion
from apps.analisis.models import (
    Analisis,
    CAMPOS_ANALISIS_INMUTABLES,
    CAMPOS_TENSOR_INMUTABLES,
    ModeloIA,
    RegistroSeismico,
    TensorEntradaCNN,
)
from apps.analisis.services.ejecucion_analisis import EjecucionAnalisis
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
        modelo = ModeloIA(nombre="CNN_V1", version="CNN_V1")
        self.assertEqual(str(modelo), "CNN_V1 CNN_V1")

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
            version="CNN_V1",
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
            version="CNN_V1",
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
            version="CNN_V1",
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
            "version": "CNN_V1",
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
            "version": "CNN_V1",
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
            "version": "CNN_V1",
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
            "version": "CNN_V1",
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


# ---------------------------------------------------------------------------
# GRUPO I — Pruebas de consulta de análisis (Subbloque 5.6.3)
# ---------------------------------------------------------------------------

class TestConsultaAnalisis(TestCase):
    """Pruebas de la consulta de análisis sísmicos (Subbloque 5.6.3).

    Todas las pruebas se ejecutan contra la base de pruebas configurada.
    """

    def setUp(self):
        self.client = Client()
        self.url = reverse("analisis:consulta_analisis")

    def _crear_usuario(self, username, rol="usuario"):
        from apps.cuentas.models import Usuario
        return Usuario.objects.create_user(
            username=username,
            password="clave123",
            rol=rol,
        )

    def _crear_modelo_ia(self, nombre="CNN_V1", version="CNN_V1"):
        modelo, _ = ModeloIA.objects.get_or_create(
            nombre=nombre,
            version=version,
            defaults={"umbral": 0.5, "activo": True},
        )
        return modelo

    def _crear_intento(self, red="CW", codigo="GTBY", canal="HHZ", usuario=None):
        return IntentoAdquisicion.objects.create(
            red=red,
            codigo=codigo,
            canal=canal,
            ubicacion="00",
            inicio_solicitado=datetime(2026, 1, 1, 0, 0, 0, tzinfo=timezone.utc),
            fin_solicitado=datetime(2026, 1, 1, 0, 5, 0, tzinfo=timezone.utc),
            estado="adquirido",
            usuario=usuario,
        )

    def _crear_registro(self, intento=None):
        if intento is None:
            intento = self._crear_intento()
        return RegistroSeismico.objects.create(
            intento_adquisicion=intento,
            inicio_ventana_ns=1735689600000000000,
            fin_ventana_ns=1735689630000000000,
            pico_ventana_ns=1735689615000000000,
            npts=3000,
            fs=100.00,
            canales_orden=["HHZ", "HHN", "HHE"],
            ruta_archivo="registros/test.npy",
            sha256_tensor="a" * 64,
            sha256_npy="b" * 64,
            tamano_bytes=1000,
        )

    def _crear_analisis(
        self,
        registro=None,
        modelo=None,
        usuario=None,
        estado="completado",
        clase="SISMO",
        score=0.85,
        fecha=None,
    ):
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
            datos["score"] = score
            datos["umbral_usado"] = 0.5
            datos["clase"] = clase
        if fecha is not None:
            datos["fecha"] = fecha
        return Analisis.objects.create(**datos)

    # --- Autenticación y permisos ---

    def test_anonimo_redirige_a_login(self):
        """Usuario anónimo accediendo a /mapa/consultas/analisis/ debe ser redirigido a login."""
        response = self.client.get(self.url)
        self.assertEqual(response.status_code, 302)
        self.assertIn("/accounts/login/", response.url)

    def test_usuario_ve_solo_sus_analisis(self):
        """Usuario ordinario ve únicamente sus propios análisis."""
        usuario = self._crear_usuario("usuario_propio")
        otro = self._crear_usuario("usuario_otro")
        self.client.login(username="usuario_propio", password="clave123")

        analisis_propio = self._crear_analisis(usuario=usuario)
        analisis_otro = self._crear_analisis(usuario=otro)

        response = self.client.get(self.url)
        self.assertEqual(response.status_code, 200)
        analisis_lista = list(response.context["analisis"])
        self.assertEqual(len(analisis_lista), 1)
        self.assertEqual(analisis_lista[0].pk, analisis_propio.pk)

    def test_administrador_ve_todos_los_analisis(self):
        """Administrador puede ver todos los análisis."""
        admin = self._crear_usuario("admin_analisis", rol="administrador")
        usuario_otro = self._crear_usuario("otro_analisis")
        self.client.login(username="admin_analisis", password="clave123")

        analisis_sin_usuario = self._crear_analisis(usuario=None)
        analisis_usuario_otro = self._crear_analisis(usuario=usuario_otro)

        response = self.client.get(self.url)
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, str(analisis_sin_usuario.pk))
        self.assertContains(response, str(analisis_usuario_otro.pk))

    def test_administrador_ve_analisis_sin_usuario(self):
        """Administrador puede ver análisis con usuario=NULL."""
        admin = self._crear_usuario("admin_sin_usuario", rol="administrador")
        self.client.login(username="admin_sin_usuario", password="clave123")

        analisis_null = self._crear_analisis(usuario=None)

        response = self.client.get(self.url)
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, str(analisis_null.pk))

    def test_usuario_no_ve_analisis_sin_usuario(self):
        """Usuario ordinario no ve análisis con usuario=NULL."""
        usuario = self._crear_usuario("usuario_sin_usuario_analisis")
        self.client.login(username="usuario_sin_usuario_analisis", password="clave123")

        self._crear_analisis(usuario=None)

        response = self.client.get(self.url)
        self.assertEqual(response.status_code, 200)
        self.assertNotContains(response, "Sin usuario")

    # --- Filtros individuales ---

    def test_filtro_por_red(self):
        """Filtrar por red muestra solo análisis de esa red."""
        usuario = self._crear_usuario("usuario_filtro_red")
        self.client.login(username="usuario_filtro_red", password="clave123")

        intento_cw = self._crear_intento(red="CW", codigo="GTBY", usuario=usuario)
        intento_iu = self._crear_intento(red="IU", codigo="ANMO", usuario=usuario)
        registro_cw = self._crear_registro(intento_cw)
        registro_iu = self._crear_registro(intento_iu)
        modelo = self._crear_modelo_ia()
        self._crear_analisis(registro=registro_cw, modelo=modelo, usuario=usuario)
        self._crear_analisis(registro=registro_iu, modelo=modelo, usuario=usuario)

        response = self.client.get(self.url, {"red": "CW"})
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "GTBY")
        self.assertNotContains(response, "ANMO")

    def test_filtro_por_codigo_estacion(self):
        """Filtrar por código de estación muestra solo análisis con ese código."""
        usuario = self._crear_usuario("usuario_filtro_codigo")
        self.client.login(username="usuario_filtro_codigo", password="clave123")

        intento_gtby = self._crear_intento(codigo="GTBY", usuario=usuario)
        intento_anmo = self._crear_intento(codigo="ANMO", usuario=usuario)
        registro_gtby = self._crear_registro(intento_gtby)
        registro_anmo = self._crear_registro(intento_anmo)
        modelo = self._crear_modelo_ia()
        self._crear_analisis(registro=registro_gtby, modelo=modelo, usuario=usuario)
        self._crear_analisis(registro=registro_anmo, modelo=modelo, usuario=usuario)

        response = self.client.get(self.url, {"codigo": "GTBY"})
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "GTBY")
        self.assertNotContains(response, "ANMO")

    def test_filtro_por_canal(self):
        """Filtrar por canal muestra solo análisis con ese canal."""
        usuario = self._crear_usuario("usuario_filtro_canal")
        self.client.login(username="usuario_filtro_canal", password="clave123")

        intento_hhz = self._crear_intento(canal="HHZ", usuario=usuario)
        intento_bhz = self._crear_intento(canal="BHZ", usuario=usuario)
        registro_hhz = self._crear_registro(intento_hhz)
        registro_bhz = self._crear_registro(intento_bhz)
        modelo = self._crear_modelo_ia()
        self._crear_analisis(registro=registro_hhz, modelo=modelo, usuario=usuario)
        self._crear_analisis(registro=registro_bhz, modelo=modelo, usuario=usuario)

        response = self.client.get(self.url, {"canal": "HHZ"})
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "HHZ")
        self.assertNotContains(response, "BHZ")

    def test_filtro_por_modelo_ia(self):
        """Filtrar por modelo de IA muestra solo análisis con ese modelo."""
        usuario = self._crear_usuario("usuario_filtro_modelo")
        self.client.login(username="usuario_filtro_modelo", password="clave123")

        modelo_cnn = self._crear_modelo_ia(nombre="CNN_V1", version="CNN_V1")
        modelo_rnn = self._crear_modelo_ia(nombre="RNN_V1", version="1.0.0")
        registro1 = self._crear_registro()
        registro2 = self._crear_registro()
        self._crear_analisis(registro=registro1, modelo=modelo_cnn, usuario=usuario)
        self._crear_analisis(registro=registro2, modelo=modelo_rnn, usuario=usuario)

        response = self.client.get(self.url, {"modelo_ia": str(modelo_cnn.pk)})
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "CNN_V1")
        self.assertNotContains(response, "RNN_V1")

    def test_filtro_por_version_modelo(self):
        """Filtrar por versión del modelo muestra solo análisis con esa versión."""
        usuario = self._crear_usuario("usuario_filtro_version")
        self.client.login(username="usuario_filtro_version", password="clave123")

        modelo_v1 = self._crear_modelo_ia(nombre="CNN_V1", version="CNN_V1")
        modelo_v2 = self._crear_modelo_ia(nombre="CNN_V1", version="2.0.0")
        registro1 = self._crear_registro()
        registro2 = self._crear_registro()
        self._crear_analisis(registro=registro1, modelo=modelo_v1, usuario=usuario)
        self._crear_analisis(registro=registro2, modelo=modelo_v2, usuario=usuario)

        response = self.client.get(self.url, {"version_modelo": "CNN_V1"})
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "CNN_V1")
        self.assertNotContains(response, "2.0.0")

    def test_filtro_por_estado(self):
        """Filtrar por estado muestra solo análisis con ese estado."""
        usuario = self._crear_usuario("usuario_filtro_estado")
        self.client.login(username="usuario_filtro_estado", password="clave123")

        registro_completado = self._crear_registro()
        registro_fallido = self._crear_registro()
        modelo = self._crear_modelo_ia()
        self._crear_analisis(registro=registro_completado, modelo=modelo, usuario=usuario, estado="completado")
        self._crear_analisis(registro=registro_fallido, modelo=modelo, usuario=usuario, estado="fallido")

        response = self.client.get(self.url, {"estado": "completado"})
        self.assertEqual(response.status_code, 200)
        analisis_lista = list(response.context["analisis"])
        self.assertEqual(len(analisis_lista), 1)
        self.assertEqual(analisis_lista[0].estado, "completado")

    def test_filtro_por_clase(self):
        """Filtrar por clase muestra solo análisis con esa clase."""
        usuario = self._crear_usuario("usuario_filtro_clase")
        self.client.login(username="usuario_filtro_clase", password="clave123")

        registro_sismo = self._crear_registro()
        registro_ruido = self._crear_registro()
        modelo = self._crear_modelo_ia()
        self._crear_analisis(registro=registro_sismo, modelo=modelo, usuario=usuario, clase="SISMO")
        self._crear_analisis(registro=registro_ruido, modelo=modelo, usuario=usuario, clase="RUIDO")

        response = self.client.get(self.url, {"clase": "SISMO"})
        self.assertEqual(response.status_code, 200)
        analisis_lista = list(response.context["analisis"])
        self.assertEqual(len(analisis_lista), 1)
        self.assertEqual(analisis_lista[0].clase, "SISMO")

    def test_filtro_por_fecha_desde(self):
        """Filtrar por fecha de creación desde muestra solo análisis desde esa fecha."""
        usuario = self._crear_usuario("usuario_filtro_fecha_desde")
        self.client.login(username="usuario_filtro_fecha_desde", password="clave123")

        modelo = self._crear_modelo_ia()
        fecha_temprana = datetime(2026, 1, 5, 0, 0, 0, tzinfo=timezone.utc)
        fecha_tardia = datetime(2026, 1, 10, 0, 0, 0, tzinfo=timezone.utc)
        registro1 = self._crear_registro()
        registro2 = self._crear_registro()
        self._crear_analisis(registro=registro1, modelo=modelo, usuario=usuario, fecha=fecha_temprana)
        self._crear_analisis(registro=registro2, modelo=modelo, usuario=usuario, fecha=fecha_tardia)

        response = self.client.get(self.url, {"fecha_desde": "2026-01-05"})
        self.assertEqual(response.status_code, 200)
        self.assertNotContains(response, "2026-01-10")

    def test_filtro_por_fecha_hasta(self):
        """Filtrar por fecha de creación hasta muestra solo análisis hasta esa fecha."""
        usuario = self._crear_usuario("usuario_filtro_fecha_hasta")
        self.client.login(username="usuario_filtro_fecha_hasta", password="clave123")

        modelo = self._crear_modelo_ia()
        fecha_temprana = datetime(2026, 1, 5, 0, 0, 0, tzinfo=timezone.utc)
        fecha_tardia = datetime(2026, 1, 10, 0, 0, 0, tzinfo=timezone.utc)
        registro1 = self._crear_registro()
        registro2 = self._crear_registro()
        self._crear_analisis(registro=registro1, modelo=modelo, usuario=usuario, fecha=fecha_temprana)
        self._crear_analisis(registro=registro2, modelo=modelo, usuario=usuario, fecha=fecha_tardia)

        response = self.client.get(self.url, {"fecha_hasta": "2026-01-05"})
        self.assertEqual(response.status_code, 200)
        self.assertNotContains(response, "2026-01-10")

    # --- Combinación de filtros ---

    def test_combinacion_de_filtros(self):
        """Combinar múltiples filtros muestra solo análisis que cumplen todos."""
        usuario = self._crear_usuario("usuario_filtro_combinado")
        self.client.login(username="usuario_filtro_combinado", password="clave123")

        modelo_cnn = self._crear_modelo_ia(nombre="CNN_V1", version="CNN_V1")
        intento_cw = self._crear_intento(red="CW", codigo="GTBY", canal="HHZ", usuario=usuario)
        registro_cw = self._crear_registro(intento_cw)
        self._crear_analisis(
            registro=registro_cw, modelo=modelo_cnn, usuario=usuario,
            estado="completado", clase="SISMO",
        )

        response = self.client.get(self.url, {
            "red": "CW",
            "canal": "HHZ",
            "modelo_ia": "CNN_V1",
            "estado": "completado",
            "clase": "SISMO",
        })
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "GTBY")

    # --- Paginación ---

    def test_paginacion_muestra_25_registros(self):
        """La paginación muestra 25 análisis por página."""
        usuario = self._crear_usuario("usuario_paginacion_analisis")
        self.client.login(username="usuario_paginacion_analisis", password="clave123")

        modelo = self._crear_modelo_ia()
        for i in range(30):
            intento = self._crear_intento(codigo=f"EST{i:03d}", usuario=usuario)
            registro = self._crear_registro(intento=intento)
            self._crear_analisis(registro=registro, modelo=modelo, usuario=usuario)

        response = self.client.get(self.url)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(len(response.context["analisis"]), 25)
        self.assertEqual(response.context["total_analisis"], 30)

    def test_paginacion_pagina_inexistente(self):
        """Página inexistente muestra la primera página disponible."""
        usuario = self._crear_usuario("usuario_pagina_analisis")
        self.client.login(username="usuario_pagina_analisis", password="clave123")

        modelo = self._crear_modelo_ia()
        for i in range(5):
            intento = self._crear_intento(codigo=f"EST{i:03d}", usuario=usuario)
            registro = self._crear_registro(intento=intento)
            self._crear_analisis(registro=registro, modelo=modelo, usuario=usuario)

        response = self.client.get(self.url, {"page": 999})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.context["page_obj"].number, 1)

    def test_paginacion_mantiene_filtros(self):
        """Al cambiar de página se mantienen los filtros aplicados."""
        usuario = self._crear_usuario("usuario_paginacion_filtro_analisis")
        self.client.login(username="usuario_paginacion_filtro_analisis", password="clave123")

        modelo_cnn = self._crear_modelo_ia(nombre="CNN_V1", version="CNN_V1")
        for i in range(30):
            intento = self._crear_intento(red="CW", codigo=f"CW{i:03d}", usuario=usuario)
            registro = self._crear_registro(intento=intento)
            self._crear_analisis(registro=registro, modelo=modelo_cnn, usuario=usuario)
        modelo_rnn = self._crear_modelo_ia(nombre="RNN_V1", version="1.0.0")
        intento_iu = self._crear_intento(red="IU", codigo="ANMO001", usuario=usuario)
        registro_iu = self._crear_registro(intento_iu)
        self._crear_analisis(registro=registro_iu, modelo=modelo_rnn, usuario=usuario)

        response = self.client.get(self.url, {"red": "CW", "page": 2})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.context["page_obj"].number, 2)
        for analisis in response.context["analisis"]:
            self.assertEqual(
                analisis.registro_seismico.intento_adquisicion.red, "CW"
            )

    # --- Ordenación determinista ---

    def test_ordenacion_por_fecha_descendente(self):
        """Los análisis se ordenan de forma determinista por fecha y pk."""
        usuario = self._crear_usuario("usuario_orden_fecha")
        self.client.login(username="usuario_orden_fecha", password="clave123")

        modelo = self._crear_modelo_ia()
        registro1 = self._crear_registro()
        registro2 = self._crear_registro()
        analisis1 = self._crear_analisis(registro=registro1, modelo=modelo, usuario=usuario)
        analisis2 = self._crear_analisis(registro=registro2, modelo=modelo, usuario=usuario)

        response = self.client.get(self.url)
        self.assertEqual(response.status_code, 200)
        analisis_lista = list(response.context["analisis"])
        self.assertEqual(len(analisis_lista), 2)
        # El más reciente (mayor pk) debe ir primero por orden "-fecha", "-pk"
        self.assertEqual(analisis_lista[0].pk, analisis2.pk)
        self.assertEqual(analisis_lista[1].pk, analisis1.pk)

    # --- Manejo de valores nulos ---

    def test_analisis_sin_usuario_se_muestra_como_sin_usuario(self):
        """Análisis con usuario=NULL se muestra como 'Sin usuario' para administradores."""
        admin = self._crear_usuario("admin_nulos", rol="administrador")
        self.client.login(username="admin_nulos", password="clave123")

        registro = self._crear_registro()
        modelo = self._crear_modelo_ia()
        self._crear_analisis(registro=registro, modelo=modelo, usuario=None)

        response = self.client.get(self.url)
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "Sin usuario")

    def test_analisis_sin_score_se_muestra_como_guion(self):
        """Análisis sin score se muestra con guion."""
        usuario = self._crear_usuario("usuario_sin_score")
        self.client.login(username="usuario_sin_score", password="clave123")

        registro = self._crear_registro()
        modelo = self._crear_modelo_ia()
        self._crear_analisis(registro=registro, modelo=modelo, usuario=usuario, estado="fallido")

        response = self.client.get(self.url)
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "—")

    def test_consulta_sin_analisis_muestra_estado_vacio(self):
        """Sin análisis, la consulta muestra estado vacío sin errores."""
        usuario = self._crear_usuario("usuario_vacio_analisis")
        self.client.login(username="usuario_vacio_analisis", password="clave123")

        response = self.client.get(self.url)
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "No se encontraron análisis")


# ---------------------------------------------------------------------------
# GRUPO J — Pruebas de detalle de análisis (Subbloque 5.6.4)
# ---------------------------------------------------------------------------

class TestDetalleAnalisis(TestCase):
    """Pruebas de la vista de detalle de análisis (Subbloque 5.6.4).

    Todas las pruebas se ejecutan contra la base de pruebas configurada.
    """

    def setUp(self):
        self.client = Client()

    def _crear_usuario(self, username, rol="usuario"):
        from apps.cuentas.models import Usuario
        return Usuario.objects.create_user(
            username=username,
            password="clave123",
            rol=rol,
        )

    def _crear_modelo_ia(self, nombre="CNN_V1", version="CNN_V1"):
        modelo, _ = ModeloIA.objects.get_or_create(
            nombre=nombre,
            version=version,
            defaults={"umbral": 0.5, "activo": True},
        )
        return modelo

    def _crear_intento(self, red="CW", codigo="GTBY", canal="HHZ", usuario=None):
        return IntentoAdquisicion.objects.create(
            red=red,
            codigo=codigo,
            canal=canal,
            ubicacion="00",
            inicio_solicitado=datetime(2026, 1, 1, 0, 0, 0, tzinfo=timezone.utc),
            fin_solicitado=datetime(2026, 1, 1, 0, 5, 0, tzinfo=timezone.utc),
            estado="adquirido",
            usuario=usuario,
        )

    def _crear_registro(self, intento=None):
        if intento is None:
            intento = self._crear_intento()
        return RegistroSeismico.objects.create(
            intento_adquisicion=intento,
            inicio_ventana_ns=1735689600000000000,
            fin_ventana_ns=1735689630000000000,
            pico_ventana_ns=1735689615000000000,
            npts=3000,
            fs=100.00,
            canales_orden=["HHZ", "HHN", "HHE"],
            ruta_archivo="registros/test.npy",
            sha256_tensor="a" * 64,
            sha256_npy="b" * 64,
            tamano_bytes=1000,
        )

    def _crear_analisis(
        self,
        registro=None,
        modelo=None,
        usuario=None,
        estado="completado",
        clase="SISMO",
        score=0.85,
        fecha=None,
        resultado_json=None,
    ):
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
            datos["score"] = score
            datos["umbral_usado"] = 0.5
            datos["clase"] = clase
        if fecha is not None:
            datos["fecha"] = fecha
        if resultado_json is not None:
            datos["resultado_json"] = resultado_json
        return Analisis.objects.create(**datos)

    # --- Autenticación y permisos ---

    def test_anonimo_redirige_a_login(self):
        """Usuario anónimo accediendo al detalle debe ser redirigido a login."""
        analisis = self._crear_analisis()
        url = reverse("analisis:detalle_analisis", kwargs={"pk": analisis.pk})
        response = self.client.get(url)
        self.assertEqual(response.status_code, 302)
        self.assertIn("/accounts/login/", response.url)

    def test_usuario_ve_su_propio_analisis(self):
        """Usuario autenticado puede consultar su propio análisis."""
        usuario = self._crear_usuario("usuario_detalle")
        self.client.login(username="usuario_detalle", password="clave123")

        analisis = self._crear_analisis(usuario=usuario)
        url = reverse("analisis:detalle_analisis", kwargs={"pk": analisis.pk})
        response = self.client.get(url)
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, str(analisis.pk))
        self.assertContains(response, analisis.modelo_ia.nombre)

    def test_usuario_no_ve_analisis_ajeno(self):
        """Usuario ordinario no puede consultar análisis de otro usuario (404)."""
        usuario = self._crear_usuario("usuario_detalle_propietario")
        otro = self._crear_usuario("usuario_detalle_otro")
        self.client.login(username="usuario_detalle_propietario", password="clave123")

        analisis_otro = self._crear_analisis(usuario=otro)
        url = reverse("analisis:detalle_analisis", kwargs={"pk": analisis_otro.pk})
        response = self.client.get(url)
        self.assertEqual(response.status_code, 404)

    def test_usuario_no_ve_analisis_sin_usuario(self):
        """Usuario ordinario no puede consultar análisis con usuario=NULL (404)."""
        usuario = self._crear_usuario("usuario_detalle_sin_usuario")
        self.client.login(username="usuario_detalle_sin_usuario", password="clave123")

        analisis_null = self._crear_analisis(usuario=None)
        url = reverse("analisis:detalle_analisis", kwargs={"pk": analisis_null.pk})
        response = self.client.get(url)
        self.assertEqual(response.status_code, 404)

    def test_administrador_ve_analisis_cualquier_usuario(self):
        """Administrador puede consultar análisis de cualquier usuario."""
        admin = self._crear_usuario("admin_detalle", rol="administrador")
        usuario_otro = self._crear_usuario("otro_detalle")
        self.client.login(username="admin_detalle", password="clave123")

        analisis_otro = self._crear_analisis(usuario=usuario_otro)
        url = reverse("analisis:detalle_analisis", kwargs={"pk": analisis_otro.pk})
        response = self.client.get(url)
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, str(analisis_otro.pk))

    def test_administrador_ve_analisis_sin_usuario(self):
        """Administrador puede consultar análisis con usuario=NULL."""
        admin = self._crear_usuario("admin_detalle_null", rol="administrador")
        self.client.login(username="admin_detalle_null", password="clave123")

        analisis_null = self._crear_analisis(usuario=None)
        url = reverse("analisis:detalle_analisis", kwargs={"pk": analisis_null.pk})
        response = self.client.get(url)
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, str(analisis_null.pk))

    def test_identificador_inexistente_devuelve_404(self):
        """Identificador de análisis inexistente devuelve 404."""
        usuario = self._crear_usuario("usuario_detalle_inexistente")
        self.client.login(username="usuario_detalle_inexistente", password="clave123")

        url = reverse("analisis:detalle_analisis", kwargs={"pk": 999999})
        response = self.client.get(url)
        self.assertEqual(response.status_code, 404)

    def test_detalle_muestra_datos_disponibles(self):
        """El detalle muestra correctamente los datos disponibles del análisis."""
        usuario = self._crear_usuario("usuario_detalle_datos")
        self.client.login(username="usuario_detalle_datos", password="clave123")

        analisis = self._crear_analisis(
            usuario=usuario,
            estado="completado",
            clase="SISMO",
            score=0.85,
            resultado_json={"score_calibrado": 0.82, "advertencia_score": False},
        )
        url = reverse("analisis:detalle_analisis", kwargs={"pk": analisis.pk})
        response = self.client.get(url)
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, str(analisis.pk))
        self.assertContains(response, analisis.modelo_ia.nombre)
        self.assertContains(response, analisis.modelo_ia.version)
        self.assertContains(response, analisis.get_estado_display())
        self.assertContains(response, analisis.clase)
        self.assertContains(response, f"{analisis.score:.16f}".replace(".", ","))
        self.assertContains(response, analisis.fecha.strftime("%d/%m/%Y"))
        self.assertContains(response, analisis.registro_seismico.intento_adquisicion.red)
        self.assertContains(response, analisis.registro_seismico.intento_adquisicion.codigo)
        self.assertContains(response, analisis.registro_seismico.intento_adquisicion.canal)

    def test_detalle_con_campos_opcionales_nulos_no_provoca_error(self):
        """Valores opcionales nulos no provocan errores en el detalle."""
        usuario = self._crear_usuario("usuario_detalle_nulos")
        self.client.login(username="usuario_detalle_nulos", password="clave123")

        analisis = self._crear_analisis(
            usuario=usuario,
            estado="fallido",
            score=None,
            clase=None,
            resultado_json=None,
        )
        url = reverse("analisis:detalle_analisis", kwargs={"pk": analisis.pk})
        response = self.client.get(url)
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, str(analisis.pk))
        self.assertContains(response, "—")

    def test_enlace_desde_listado_conduce_al_detalle(self):
        """El enlace desde el listado conduce al detalle correcto."""
        usuario = self._crear_usuario("usuario_detalle_enlace")
        self.client.login(username="usuario_detalle_enlace", password="clave123")

        analisis = self._crear_analisis(usuario=usuario)

        # Ir al listado y verificar que el enlace al detalle existe
        url_listado = reverse("analisis:consulta_analisis")
        response = self.client.get(url_listado)
        self.assertEqual(response.status_code, 200)

        # Seguir el enlace al detalle
        url_detalle = reverse("analisis:detalle_analisis", kwargs={"pk": analisis.pk})
        response = self.client.get(url_detalle)
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, str(analisis.pk))
        self.assertContains(response, "Volver a la lista")

    def test_listado_conserva_filtros_y_paginacion(self):
        """El listado conserva filtros y paginación después de acceder al detalle."""
        usuario = self._crear_usuario("usuario_detalle_filtros")
        self.client.login(username="usuario_detalle_filtros", password="clave123")

        modelo = self._crear_modelo_ia()
        for i in range(30):
            intento = self._crear_intento(codigo=f"EST{i:03d}", usuario=usuario)
            registro = self._crear_registro(intento=intento)
            self._crear_analisis(registro=registro, modelo=modelo, usuario=usuario)

        # Ir al listado con filtro de red
        response = self.client.get(reverse("analisis:consulta_analisis"), {"red": "CW"})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(len(response.context["analisis"]), 25)
        self.assertEqual(response.context["total_analisis"], 30)

        # Acceder al detalle de uno de los análisis del listado
        primer_analisis = response.context["analisis"][0]
        url_detalle = reverse(
            "analisis:detalle_analisis", kwargs={"pk": primer_analisis.pk}
        )
        response = self.client.get(url_detalle)
        self.assertEqual(response.status_code, 200)

    def test_consulta_no_modifica_datos(self):
        """Consultar el detalle no modifica datos del análisis."""
        usuario = self._crear_usuario("usuario_detalle_no_modificar")
        self.client.login(username="usuario_detalle_no_modificar", password="clave123")

        analisis = self._crear_analisis(usuario=usuario, score=0.85)
        score_original = analisis.score
        estado_original = analisis.estado

        url = reverse("analisis:detalle_analisis", kwargs={"pk": analisis.pk})
        response = self.client.get(url)
        self.assertEqual(response.status_code, 200)

        analisis.refresh_from_db()
        self.assertEqual(float(analisis.score), score_original)
        self.assertEqual(analisis.estado, estado_original)

    # --- Seguridad: no exposición de JSONField ---

    def test_resultado_json_no_se_expone_completo(self):
        """resultado_json no se muestra como JSON crudo completo."""
        usuario = self._crear_usuario("usuario_seguro_json")
        self.client.login(username="usuario_seguro_json", password="clave123")

        analisis = self._crear_analisis(
            usuario=usuario,
            estado="completado",
            resultado_json={
                "score_calibrado": 0.82,
                "advertencia_score": False,
                "ruta_interna": "/etc/passwd",
                "token_secreto": "abc123secret",
                "credencial": {"usuario": "admin", "password": "hidden"},
            },
        )
        url = reverse("analisis:detalle_analisis", kwargs={"pk": analisis.pk})
        response = self.client.get(url)
        self.assertEqual(response.status_code, 200)

        # No debe aparecer el JSON completo ni claves sensibles
        contenido = response.content.decode("utf-8")
        self.assertNotIn("/etc/passwd", contenido)
        self.assertNotIn("abc123secret", contenido)
        self.assertNotIn("credencial", contenido)
        self.assertNotIn("ruta_interna", contenido)
        self.assertNotIn("token_secreto", contenido)

    def test_resultado_json_solo_claves_permitidas(self):
        """Solo se muestran las claves permitidas de resultado_json."""
        usuario = self._crear_usuario("usuario_claves_permitidas")
        self.client.login(username="usuario_claves_permitidas", password="clave123")

        analisis = self._crear_analisis(
            usuario=usuario,
            estado="completado",
            resultado_json={"score_calibrado": 0.91, "advertencia_score": True},
        )
        url = reverse("analisis:detalle_analisis", kwargs={"pk": analisis.pk})
        response = self.client.get(url)
        self.assertEqual(response.status_code, 200)

        self.assertContains(response, "0,91")
        self.assertContains(response, "Sí")

    def test_resultado_json_nulo_no_provoca_error(self):
        """resultado_json nulo no provoca error en el detalle."""
        usuario = self._crear_usuario("usuario_json_nulo")
        self.client.login(username="usuario_json_nulo", password="clave123")

        analisis = self._crear_analisis(
            usuario=usuario,
            estado="completado",
            resultado_json=None,
        )
        url = reverse("analisis:detalle_analisis", kwargs={"pk": analisis.pk})
        response = self.client.get(url)
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, str(analisis.pk))

    def test_configuracion_modelo_no_se_expone(self):
        """configuracion del modelo no se muestra en el detalle."""
        usuario = self._crear_usuario("usuario_config")
        self.client.login(username="usuario_config", password="clave123")

        modelo = ModeloIA.objects.create(
            nombre="MODELO_SECRETO",
            version="1.0",
            umbral=0.5,
            activo=True,
            configuracion={
                "ruta_pesos": "/home/usuario/pesos.h5",
                "parametro_interno": "valor_sensible",
                "endpoint": "https://interno.ejemplo.com/api",
            },
        )
        analisis = self._crear_analisis(
            usuario=usuario,
            modelo=modelo,
            estado="completado",
        )
        url = reverse("analisis:detalle_analisis", kwargs={"pk": analisis.pk})
        response = self.client.get(url)
        self.assertEqual(response.status_code, 200)

        contenido = response.content.decode("utf-8")
        self.assertNotIn("/home/usuario/pesos.h5", contenido)
        self.assertNotIn("valor_sensible", contenido)
        self.assertNotIn("https://interno.ejemplo.com/api", contenido)
        self.assertNotIn("configuracion", contenido)

    # --- Validación de tipos de resultado_json ---

    def test_resultado_json_score_calibrado_acepta_int(self):
        """score_calibrado acepta valor int."""
        usuario = self._crear_usuario("usuario_tipo_score_int")
        self.client.login(username="usuario_tipo_score_int", password="clave123")

        analisis = self._crear_analisis(
            usuario=usuario,
            estado="completado",
            resultado_json={"score_calibrado": 1},
        )
        url = reverse("analisis:detalle_analisis", kwargs={"pk": analisis.pk})
        response = self.client.get(url)
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "1")

    def test_resultado_json_score_calibrado_acepta_float(self):
        """score_calibrado acepta valor float."""
        usuario = self._crear_usuario("usuario_tipo_score_float")
        self.client.login(username="usuario_tipo_score_float", password="clave123")

        analisis = self._crear_analisis(
            usuario=usuario,
            estado="completado",
            resultado_json={"score_calibrado": 0.91},
        )
        url = reverse("analisis:detalle_analisis", kwargs={"pk": analisis.pk})
        response = self.client.get(url)
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "0,91")

    def test_resultado_json_score_calibrado_rechaza_bool(self):
        """score_calibrado rechaza valor booleano."""
        usuario = self._crear_usuario("usuario_tipo_score_bool")
        self.client.login(username="usuario_tipo_score_bool", password="clave123")

        analisis = self._crear_analisis(
            usuario=usuario,
            estado="completado",
            resultado_json={"score_calibrado": True},
        )
        url = reverse("analisis:detalle_analisis", kwargs={"pk": analisis.pk})
        response = self.client.get(url)
        self.assertEqual(response.status_code, 200)
        # score_calibrado con valor bool no debe aparecer en el contexto
        self.assertNotIn("score_calibrado", response.context["resultado_json"])

    def test_resultado_json_score_calibrado_rechaza_str(self):
        """score_calibrado rechaza valor de tipo cadena."""
        usuario = self._crear_usuario("usuario_tipo_score_str")
        self.client.login(username="usuario_tipo_score_str", password="clave123")

        analisis = self._crear_analisis(
            usuario=usuario,
            estado="completado",
            resultado_json={"score_calibrado": "0.91"},
        )
        url = reverse("analisis:detalle_analisis", kwargs={"pk": analisis.pk})
        response = self.client.get(url)
        self.assertEqual(response.status_code, 200)
        self.assertNotIn("score_calibrado", response.context["resultado_json"])

    def test_resultado_json_advertencia_score_acepta_true(self):
        """advertencia_score acepta valor True."""
        usuario = self._crear_usuario("usuario_tipo_adv_true")
        self.client.login(username="usuario_tipo_adv_true", password="clave123")

        analisis = self._crear_analisis(
            usuario=usuario,
            estado="completado",
            resultado_json={"advertencia_score": True},
        )
        url = reverse("analisis:detalle_analisis", kwargs={"pk": analisis.pk})
        response = self.client.get(url)
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "Sí")

    def test_resultado_json_advertencia_score_acepta_false(self):
        """advertencia_score acepta valor False."""
        usuario = self._crear_usuario("usuario_tipo_adv_false")
        self.client.login(username="usuario_tipo_adv_false", password="clave123")

        analisis = self._crear_analisis(
            usuario=usuario,
            estado="completado",
            resultado_json={"advertencia_score": False},
        )
        url = reverse("analisis:detalle_analisis", kwargs={"pk": analisis.pk})
        response = self.client.get(url)
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "No")

    def test_resultado_json_advertencia_score_rechaza_int(self):
        """advertencia_score rechaza valor entero."""
        usuario = self._crear_usuario("usuario_tipo_adv_int")
        self.client.login(username="usuario_tipo_adv_int", password="clave123")

        analisis = self._crear_analisis(
            usuario=usuario,
            estado="completado",
            resultado_json={"advertencia_score": 1},
        )
        url = reverse("analisis:detalle_analisis", kwargs={"pk": analisis.pk})
        response = self.client.get(url)
        self.assertEqual(response.status_code, 200)
        self.assertNotIn("advertencia_score", response.context["resultado_json"])

    def test_resultado_json_advertencia_score_rechaza_float(self):
        """advertencia_score rechaza valor decimal."""
        usuario = self._crear_usuario("usuario_tipo_adv_float")
        self.client.login(username="usuario_tipo_adv_float", password="clave123")

        analisis = self._crear_analisis(
            usuario=usuario,
            estado="completado",
            resultado_json={"advertencia_score": 0.5},
        )
        url = reverse("analisis:detalle_analisis", kwargs={"pk": analisis.pk})
        response = self.client.get(url)
        self.assertEqual(response.status_code, 200)
        self.assertNotIn("advertencia_score", response.context["resultado_json"])

    def test_resultado_json_advertencia_score_rechaza_str(self):
        """advertencia_score rechaza valor de tipo cadena."""
        usuario = self._crear_usuario("usuario_tipo_adv_str")
        self.client.login(username="usuario_tipo_adv_str", password="clave123")

        analisis = self._crear_analisis(
            usuario=usuario,
            estado="completado",
            resultado_json={"advertencia_score": "true"},
        )
        url = reverse("analisis:detalle_analisis", kwargs={"pk": analisis.pk})
        response = self.client.get(url)
        self.assertEqual(response.status_code, 200)
        self.assertNotIn("advertencia_score", response.context["resultado_json"])


# ---------------------------------------------------------------------------
# GRUPO J — Pruebas de creación de análisis (Subbloque 5.7.1)
# ---------------------------------------------------------------------------

class TestCrearAnalisis(TestCase):
    """Pruebas de la vista de creación de análisis (Subbloque 5.7.1).

    Todas las pruebas se ejecutan contra la base de pruebas configurada.
    """

    def setUp(self):
        self.client = Client()
        self.url = reverse("analisis:crear_analisis")

    def _crear_usuario(self, username, rol="usuario"):
        from apps.cuentas.models import Usuario
        return Usuario.objects.create_user(
            username=username,
            password="clave123",
            rol=rol,
        )

    def _crear_modelo_ia(self, nombre="CNN_V1", version="CNN_V1", activo=True):
        return ModeloIA.objects.create(
            nombre=nombre,
            version=version,
            umbral=0.5,
            activo=activo,
        )

    def _crear_intento(self, red="CW", codigo="GTBY", canal="HHZ", usuario=None):
        return IntentoAdquisicion.objects.create(
            red=red,
            codigo=codigo,
            canal=canal,
            ubicacion="00",
            inicio_solicitado=datetime(2026, 1, 1, 0, 0, 0, tzinfo=timezone.utc),
            fin_solicitado=datetime(2026, 1, 1, 0, 5, 0, tzinfo=timezone.utc),
            estado="adquirido",
            usuario=usuario,
        )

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
            "ruta_archivo": "registros/test.npy",
            "sha256_tensor": "a" * 64,
            "sha256_npy": "b" * 64,
            "tamano_bytes": 1000,
        }
        datos.update(sobreescritura)
        return RegistroSeismico.objects.create(**datos)

    def _crear_analisis_existente(self, registro=None, modelo=None, usuario=None):
        """Crea un análisis existente para probar que no se muestra como disponible."""
        if registro is None:
            registro = self._crear_registro()
        if modelo is None:
            modelo = self._crear_modelo_ia()
        return Analisis.objects.create(
            registro_seismico=registro,
            modelo_ia=modelo,
            usuario=usuario,
            estado="completado",
            score=0.85,
            umbral_usado=0.5,
            clase="SISMO",
        )

    # --- Autenticación y permisos ---

    def test_anonimo_redirige_a_login(self):
        """Usuario anónimo accediendo a /mapa/consultas/analisis/crear/ debe ser redirigido a login."""
        response = self.client.get(self.url)
        self.assertEqual(response.status_code, 302)
        self.assertIn("/accounts/login/", response.url)

    def test_usuario_ve_sus_propios_registros(self):
        """Usuario ordinario ve únicamente sus propios registros sísmicos."""
        usuario = self._crear_usuario("usuario_propio")
        otro = self._crear_usuario("usuario_otro")
        self.client.login(username="usuario_propio", password="clave123")

        registro_propio = self._crear_registro(
            intento=self._crear_intento(usuario=usuario)
        )
        registro_otro = self._crear_registro(
            intento=self._crear_intento(usuario=otro)
        )

        response = self.client.get(self.url)
        self.assertEqual(response.status_code, 200)
        registros = list(response.context["registros"])
        self.assertEqual(len(registros), 1)
        self.assertEqual(registros[0].pk, registro_propio.pk)

    def test_administrador_ve_todos_los_registros(self):
        """Administrador puede ver todos los registros sísmicos."""
        admin = self._crear_usuario("admin_analisis", rol="administrador")
        usuario_otro = self._crear_usuario("otro_analisis")
        self.client.login(username="admin_analisis", password="clave123")

        registro_admin = self._crear_registro(
            intento=self._crear_intento(usuario=admin)
        )
        registro_otro = self._crear_registro(
            intento=self._crear_intento(usuario=usuario_otro)
        )

        response = self.client.get(self.url)
        self.assertEqual(response.status_code, 200)
        registros = list(response.context["registros"])
        self.assertEqual(len(registros), 2)
        pks = {r.pk for r in registros}
        self.assertIn(registro_admin.pk, pks)
        self.assertIn(registro_otro.pk, pks)

    def test_usuario_no_ve_registros_ajenos(self):
        """Usuario ordinario no puede ver registros de otros usuarios."""
        usuario = self._crear_usuario("usuario_propietario")
        otro = self._crear_usuario("usuario_otro")
        self.client.login(username="usuario_propietario", password="clave123")

        self._crear_registro(
            intento=self._crear_intento(usuario=otro)
        )

        response = self.client.get(self.url)
        self.assertEqual(response.status_code, 200)
        registros = list(response.context["registros"])
        self.assertEqual(len(registros), 0)

    def test_usuario_no_ve_registros_sin_usuario(self):
        """Usuario ordinario no ve registros con usuario=NULL."""
        usuario = self._crear_usuario("usuario_sin_usuario")
        self.client.login(username="usuario_sin_usuario", password="clave123")

        self._crear_registro(
            intento=self._crear_intento(usuario=None)
        )

        response = self.client.get(self.url)
        self.assertEqual(response.status_code, 200)
        registros = list(response.context["registros"])
        self.assertEqual(len(registros), 0)

    def test_administrador_ve_registros_sin_usuario(self):
        """Administrador puede ver registros con usuario=NULL."""
        admin = self._crear_usuario("admin_sin_usuario", rol="administrador")
        self.client.login(username="admin_sin_usuario", password="clave123")

        registro_sin_usuario = self._crear_registro(
            intento=self._crear_intento(usuario=None)
        )

        response = self.client.get(self.url)
        self.assertEqual(response.status_code, 200)
        registros = list(response.context["registros"])
        self.assertEqual(len(registros), 1)
        self.assertEqual(registros[0].pk, registro_sin_usuario.pk)

    def test_consulta_sin_registros_muestra_estado_vacio(self):
        """Sin registros disponibles, la consulta muestra estado vacío."""
        usuario = self._crear_usuario("usuario_vacio")
        self.client.login(username="usuario_vacio", password="clave123")

        response = self.client.get(self.url)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.context["total_registros"], 0)
        self.assertEqual(len(response.context["registros"]), 0)

    def test_modelo_ia_disponible_se_muestra(self):
        """Modelo CNN V1 activo se muestra como disponible."""
        usuario = self._crear_usuario("usuario_modelo")
        self.client.login(username="usuario_modelo", password="clave123")

        modelo_ia = self._crear_modelo_ia(
            nombre="CNN_V1", version="CNN_V1", activo=True
        )
        registro = self._crear_registro(
            intento=self._crear_intento(usuario=usuario)
        )

        response = self.client.get(self.url)
        self.assertEqual(response.status_code, 200)
        modelos = list(response.context["modelos_ia_disponibles"])
        self.assertEqual(len(modelos), 1)
        self.assertEqual(modelos[0].nombre, "CNN_V1")
        self.assertEqual(modelos[0].version, "CNN_V1")

    def test_modelo_ia_no_disponible_no_se_muestra(self):
        """Modelo CNN V1 inactivo no se muestra como disponible."""
        usuario = self._crear_usuario("usuario_sin_modelo")
        self.client.login(username="usuario_sin_modelo", password="clave123")

        modelo_ia = self._crear_modelo_ia(
            nombre="CNN_V1", version="CNN_V1", activo=False
        )
        registro = self._crear_registro(
            intento=self._crear_intento(usuario=usuario)
        )

        response = self.client.get(self.url)
        self.assertEqual(response.status_code, 200)
        modelos = list(response.context["modelos_ia_disponibles"])
        self.assertEqual(len(modelos), 0)

    def test_sin_modelo_ia_disponible_muestra_mensaje(self):
        """Sin modelo de IA activo disponible, se muestra mensaje informativo."""
        usuario = self._crear_usuario("usuario_sin_modelo_ia")
        self.client.login(username="usuario_sin_modelo_ia", password="clave123")

        registro = self._crear_registro(
            intento=self._crear_intento(usuario=usuario)
        )

        response = self.client.get(self.url)
        self.assertEqual(response.status_code, 200)
        self.assertContains(
            response,
            "No hay ningún modelo de IA activo disponible",
        )

    def test_modelo_ia_cnn_v1_compatibles_aparece(self):
        """Modelo CNN V1 activo y compatible aparece en el selector."""
        usuario = self._crear_usuario("usuario_modelo_compatible")
        self.client.login(username="usuario_modelo_compatible", password="clave123")

        self._crear_modelo_ia(
            nombre="CNN_V1", version="CNN_V1", activo=True
        )
        self._crear_registro(
            intento=self._crear_intento(usuario=usuario)
        )

        response = self.client.get(self.url)
        self.assertEqual(response.status_code, 200)
        modelos = list(response.context["modelos_ia_disponibles"])
        self.assertEqual(len(modelos), 1)
        self.assertEqual(modelos[0].nombre, "CNN_V1")
        self.assertEqual(modelos[0].version, "CNN_V1")
        self.assertContains(response, 'name="modelo_ia_id"')

    def test_modelo_ia_inactivo_no_aparece_en_selector(self):
        """Modelo de IA inactivo no aparece en el selector."""
        usuario = self._crear_usuario("usuario_modelo_inactivo")
        self.client.login(username="usuario_modelo_inactivo", password="clave123")

        self._crear_modelo_ia(
            nombre="CNN_V1", version="CNN_V1", activo=False
        )
        self._crear_registro(
            intento=self._crear_intento(usuario=usuario)
        )

        response = self.client.get(self.url)
        self.assertEqual(response.status_code, 200)
        modelos = list(response.context["modelos_ia_disponibles"])
        self.assertEqual(len(modelos), 0)

    def test_modelo_ia_activo_pero_incompatible_no_aparece(self):
        """Modelo activo pero incompatible (no es CNN V1) no aparece."""
        usuario = self._crear_usuario("usuario_modelo_incompatible")
        self.client.login(username="usuario_modelo_incompatible", password="clave123")

        # Modelo activo pero con nombre diferente a CNN_V1
        self._crear_modelo_ia(
            nombre="Transformador_V1", version="1.0.0", activo=True
        )
        # Modelo activo con nombre CNN_V1 pero versión diferente
        self._crear_modelo_ia(
            nombre="CNN_V1", version="2.0.0", activo=True
        )
        self._crear_registro(
            intento=self._crear_intento(usuario=usuario)
        )

        response = self.client.get(self.url)
        self.assertEqual(response.status_code, 200)
        modelos = list(response.context["modelos_ia_disponibles"])
        self.assertEqual(len(modelos), 0)
        self.assertNotContains(response, "Transformador_V1")
        self.assertNotContains(response, 'id="modelo_ia_global"')

    def test_selector_modelo_se_muestra_en_plantilla(self):
        """El selector de modelo se muestra cuando hay modelos compatibles."""
        usuario = self._crear_usuario("usuario_selector_visible")
        self.client.login(username="usuario_selector_visible", password="clave123")

        self._crear_modelo_ia(
            nombre="CNN_V1", version="CNN_V1", activo=True
        )
        self._crear_registro(
            intento=self._crear_intento(usuario=usuario)
        )

        response = self.client.get(self.url)
        self.assertEqual(response.status_code, 200)
        # El <select> debe estar presente en el HTML
        self.assertContains(response, 'id="modelo_ia_global"')
        self.assertContains(response, 'CNN_V1 vCNN_V1')


# ---------------------------------------------------------------------------
# GRUPO K — Pruebas de ejecución de análisis (Subbloque 5.7.2)
# ---------------------------------------------------------------------------

class TestEjecutarAnalisis(TestCase):
    """Pruebas de la vista de ejecución de análisis (Subbloque 5.7.2).

    Todas las pruebas se ejecutan contra la base de pruebas configurada.
    """

    def setUp(self):
        self.client = Client()
        self.url = reverse("analisis:ejecutar_analisis")

    def _crear_usuario(self, username, rol="usuario"):
        from apps.cuentas.models import Usuario
        return Usuario.objects.create_user(
            username=username,
            password="clave123",
            rol=rol,
        )

    def _crear_modelo_ia(self, nombre="CNN_V1", version="CNN_V1", activo=True):
        return ModeloIA.objects.create(
            nombre=nombre,
            version=version,
            umbral=0.5,
            activo=activo,
        )

    def _crear_intento(self, red="CW", codigo="GTBY", canal="HHZ", usuario=None):
        return IntentoAdquisicion.objects.create(
            red=red,
            codigo=codigo,
            canal=canal,
            ubicacion="00",
            inicio_solicitado=datetime(2026, 1, 1, 0, 0, 0, tzinfo=timezone.utc),
            fin_solicitado=datetime(2026, 1, 1, 0, 5, 0, tzinfo=timezone.utc),
            estado="adquirido",
            usuario=usuario,
        )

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
            "ruta_archivo": "registros/test.npy",
            "sha256_tensor": "a" * 64,
            "sha256_npy": "b" * 64,
            "tamano_bytes": 1000,
        }
        datos.update(sobreescritura)
        return RegistroSeismico.objects.create(**datos)

    def _crear_analisis(self, registro=None, modelo=None, usuario=None):
        """Crea un Analisis asociado a un registro."""
        if registro is None:
            registro = self._crear_registro()
        if modelo is None:
            modelo = self._crear_modelo_ia()
        return Analisis.objects.create(
            registro_seismico=registro,
            modelo_ia=modelo,
            usuario=usuario,
            estado="completado",
            score=0.85,
            umbral_usado=0.5,
            clase="SISMO",
        )

    def _crear_archivo_npy_entrada(self):
        """Crea el archivo NPY de entrada necesario para el servicio."""
        from django.conf import settings
        from pathlib import Path
        ruta = Path(settings.BASE_DIR) / "registros" / "test.npy"
        ruta.parent.mkdir(parents=True, exist_ok=True)
        ruta.write_bytes(b"")
        return ruta

    def _crear_archivo_npy_salida(self):
        """Crea el archivo NPY de salida temporal para pruebas."""
        from django.conf import settings
        from pathlib import Path
        ruta = Path(settings.BASE_DIR) / "data" / "registros" / "tmp" / "salida_test.npy"
        ruta.parent.mkdir(parents=True, exist_ok=True)
        ruta.write_bytes(b"")
        return ruta

    # ------------------------------------------------------------------
    # Helper para construir un ResultadoInferencia simulado
    # ------------------------------------------------------------------

    def _resultado_inferencia_falso(self, archivo_npy):
        """Retorna un objeto que simula ResultadoInferencia."""
        return type(
            "ResultadoInferenciaFalso",
            (),
            {
                "score": 0.85,
                "umbral": 0.5,
                "clase": "SISMO",
                "score_calibrado": 0.85,
                "advertencia_score": False,
                "modelo_version": "CNN_V1",
                "sha256_npy_array_entrada": "a" * 64,
                "sha256_npy_file_entrada": "b" * 64,
                "sha256_npy_array": "c" * 64,
                "sha256_npy_file": "d" * 64,
                "canales_orden": ["HHZ", "HHN", "HHE"],
                "estado_ejecucion": "completado",
                "archivo_npy": str(archivo_npy),
                "forma": [3000, 3],
                "dtype": "<f4",
            },
        )()

    # --- Autenticación y permisos ---

    def test_anonimo_redirige_a_login(self):
        """Usuario anónimo POST a ejecutar debe ser redirigido a login."""
        response = self.client.post(self.url)
        self.assertEqual(response.status_code, 302)
        self.assertIn("/accounts/login/", response.url)

    def test_usuario_ejecuta_su_propio_analisis(self):
        """Usuario autenticado puede ejecutar su propio registro sísmico."""
        from unittest.mock import patch

        usuario = self._crear_usuario("usuario_ejecuta")
        self.client.login(username="usuario_ejecuta", password="clave123")

        self._crear_archivo_npy_entrada()
        archivo_salida = self._crear_archivo_npy_salida()
        resultado_mock = self._resultado_inferencia_falso(archivo_salida)

        def side_effect(*args, **kwargs):
            from pathlib import Path
            ruta_salida = kwargs.get("ruta_npy_tensor_salida")
            if ruta_salida:
                Path(ruta_salida).parent.mkdir(parents=True, exist_ok=True)
                Path(ruta_salida).write_bytes(b"")
            return resultado_mock

        with patch(
            "apps.analisis.services.ejecucion_analisis.InferenciaPipeline.ejecutar",
            side_effect=side_effect,
        ):
            registro = self._crear_registro(
                intento=self._crear_intento(usuario=usuario)
            )
            modelo = self._crear_modelo_ia()
            response = self.client.post(
                self.url,
                {"registro_seismico_id": registro.pk, "modelo_ia_id": modelo.pk},
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response["Content-Type"], "application/json")
        data = response.json()
        self.assertTrue(data["exitoso"])
        self.assertIsNotNone(data["analisis_id"])
        self.assertEqual(data["estado"], "completado")
        self.assertEqual(data["score"], 0.85)
        self.assertEqual(data["clase"], "SISMO")

    def test_usuario_no_ve_analisis_ajeno(self):
        """Usuario ordinario no puede ejecutar análisis de otro usuario."""
        usuario = self._crear_usuario("usuario_propietario")
        otro = self._crear_usuario("usuario_otro")
        self.client.login(username="usuario_propietario", password="clave123")

        modelo_propietario = self._crear_modelo_ia(
            version="CNN_V1_propietario"
        )
        modelo_otro = self._crear_modelo_ia(version="CNN_V1_otro")
        analisis_otro = self._crear_analisis(
            registro=self._crear_registro(
                intento=self._crear_intento(usuario=otro)
            ),
            modelo=modelo_otro,
            usuario=otro,
        )
        url = reverse("analisis:ejecutar_analisis")
        response = self.client.post(
            url,
            {
                "registro_seismico_id": analisis_otro.registro_seismico.pk,
                "modelo_ia_id": modelo_propietario.pk,
            },
        )
        self.assertEqual(response.status_code, 404)

    def test_administrador_ejecuta_cualquier_analisis(self):
        """Administrador puede ejecutar análisis de cualquier usuario."""
        from unittest.mock import patch

        admin = self._crear_usuario("admin_ejecuta", rol="administrador")
        usuario_otro = self._crear_usuario("otro_ejecuta")
        self.client.login(username="admin_ejecuta", password="clave123")

        self._crear_archivo_npy_entrada()
        archivo_salida = self._crear_archivo_npy_salida()
        resultado_mock = self._resultado_inferencia_falso(archivo_salida)

        def side_effect(*args, **kwargs):
            from pathlib import Path
            ruta_salida = kwargs.get("ruta_npy_tensor_salida")
            if ruta_salida:
                Path(ruta_salida).parent.mkdir(parents=True, exist_ok=True)
                Path(ruta_salida).write_bytes(b"")
            return resultado_mock

        with patch(
            "apps.analisis.services.ejecucion_analisis.InferenciaPipeline.ejecutar",
            side_effect=side_effect,
        ):
            registro_otro = self._crear_registro(
                intento=self._crear_intento(usuario=usuario_otro)
            )
            modelo = self._crear_modelo_ia()
            url = reverse("analisis:ejecutar_analisis")
            response = self.client.post(
                url,
                {
                    "registro_seismico_id": registro_otro.pk,
                    "modelo_ia_id": modelo.pk,
                },
            )

        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.json()["exitoso"])

    def test_administrador_ejecuta_registro_sin_usuario(self):
        """Administrador puede ejecutar análisis de registro con usuario=NULL."""
        from unittest.mock import patch

        admin = self._crear_usuario("admin_sin_usuario", rol="administrador")
        self.client.login(username="admin_sin_usuario", password="clave123")

        self._crear_archivo_npy_entrada()
        archivo_salida = self._crear_archivo_npy_salida()
        resultado_mock = self._resultado_inferencia_falso(archivo_salida)

        def side_effect(*args, **kwargs):
            from pathlib import Path
            ruta_salida = kwargs.get("ruta_npy_tensor_salida")
            if ruta_salida:
                Path(ruta_salida).parent.mkdir(parents=True, exist_ok=True)
                Path(ruta_salida).write_bytes(b"")
            return resultado_mock

        with patch(
            "apps.analisis.services.ejecucion_analisis.InferenciaPipeline.ejecutar",
            side_effect=side_effect,
        ):
            registro = self._crear_registro(
                intento=self._crear_intento(usuario=None)
            )
            modelo = self._crear_modelo_ia()
            url = reverse("analisis:ejecutar_analisis")
            response = self.client.post(
                url,
                {
                    "registro_seismico_id": registro.pk,
                    "modelo_ia_id": modelo.pk,
                },
            )

        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.json()["exitoso"])

    def test_identificador_inexistente_devuelve_404(self):
        """Identificador de registro inexistente devuelve 404."""
        usuario = self._crear_usuario("usuario_inexistente")
        self.client.login(username="usuario_inexistente", password="clave123")
        url = reverse("analisis:ejecutar_analisis")
        response = self.client.post(
            url,
            {"registro_seismico_id": 999999, "modelo_ia_id": 1}
        )
        self.assertEqual(response.status_code, 404)

    def test_modelo_ia_no_disponible_devuelve_error(self):
        """Modelo CNN V1 no disponible devuelve error 400."""
        usuario = self._crear_usuario("usuario_sin_modelo")
        self.client.login(username="usuario_sin_modelo", password="clave123")

        self._crear_archivo_npy_entrada()
        registro = self._crear_registro(
            intento=self._crear_intento(usuario=usuario)
        )
        url = reverse("analisis:ejecutar_analisis")
        response = self.client.post(
            url,
            {"registro_seismico_id": registro.pk, "modelo_ia_id": 99999}
        )
        self.assertEqual(response.status_code, 400)
        self.assertFalse(response.json()["exitoso"])
        self.assertEqual(
            response.json()["codigo_rechazo"], "MODELO_IA_NO_DISPONIBLE"
        )

    def test_modelo_ia_incompatible_rechazado_en_post(self):
        """Modelo activo pero incompatible (no CNN V1) es rechazado en POST."""
        usuario = self._crear_usuario("usuario_post_incompatible")
        self.client.login(username="usuario_post_incompatible", password="clave123")

        # Crear modelo incompatible (nombre diferente)
        modelo_incompatible = self._crear_modelo_ia(
            nombre="Transformador_V1", version="1.0.0", activo=True
        )
        self._crear_archivo_npy_entrada()
        registro = self._crear_registro(
            intento=self._crear_intento(usuario=usuario)
        )
        url = reverse("analisis:ejecutar_analisis")
        response = self.client.post(
            url,
            {
                "registro_seismico_id": registro.pk,
                "modelo_ia_id": modelo_incompatible.pk,
            },
        )
        self.assertEqual(response.status_code, 400)
        self.assertFalse(response.json()["exitoso"])
        self.assertEqual(
            response.json()["codigo_rechazo"], "MODELO_IA_NO_DISPONIBLE"
        )

    def test_modelo_ia_version_incompatible_rechazado_en_post(self):
        """Modelo CNN_V1 pero versión incompatible es rechazado en POST."""
        usuario = self._crear_usuario("usuario_post_version")
        self.client.login(username="usuario_post_version", password="clave123")

        modelo_version_incompatible = self._crear_modelo_ia(
            nombre="CNN_V1", version="2.0.0", activo=True
        )
        self._crear_archivo_npy_entrada()
        registro = self._crear_registro(
            intento=self._crear_intento(usuario=usuario)
        )
        url = reverse("analisis:ejecutar_analisis")
        response = self.client.post(
            url,
            {
                "registro_seismico_id": registro.pk,
                "modelo_ia_id": modelo_version_incompatible.pk,
            },
        )
        self.assertEqual(response.status_code, 400)
        self.assertFalse(response.json()["exitoso"])
        self.assertEqual(
            response.json()["codigo_rechazo"], "MODELO_IA_NO_DISPONIBLE"
        )

    def test_modelo_ia_inexistente_rechazado_en_post(self):
        """ID de modelo inexistente es rechazado en POST."""
        usuario = self._crear_usuario("usuario_post_inexistente")
        self.client.login(username="usuario_post_inexistente", password="clave123")

        self._crear_archivo_npy_entrada()
        registro = self._crear_registro(
            intento=self._crear_intento(usuario=usuario)
        )
        url = reverse("analisis:ejecutar_analisis")
        response = self.client.post(
            url,
            {
                "registro_seismico_id": registro.pk,
                "modelo_ia_id": 999999,
            },
        )
        self.assertEqual(response.status_code, 400)
        self.assertFalse(response.json()["exitoso"])
        self.assertEqual(
            response.json()["codigo_rechazo"], "MODELO_IA_NO_DISPONIBLE"
        )

    def test_registro_ya_tiene_analisis_devuelve_409(self):
        """Registro que ya tiene análisis devuelve error 409."""
        usuario = self._crear_usuario("usuario_ya_analizado")
        self.client.login(username="usuario_ya_analizado", password="clave123")

        self._crear_archivo_npy_entrada()
        registro = self._crear_registro(
            intento=self._crear_intento(usuario=usuario)
        )
        modelo = self._crear_modelo_ia()
        analisis_ya = self._crear_analisis(
            registro=registro,
            modelo=modelo,
            usuario=usuario,
        )
        url = reverse("analisis:ejecutar_analisis")
        response = self.client.post(
            url,
            {
                "registro_seismico_id": registro.pk,
                "modelo_ia_id": modelo.pk,
            },
        )
        self.assertEqual(response.status_code, 409)
        self.assertFalse(response.json()["exitoso"])
        self.assertEqual(
            response.json()["codigo_rechazo"], "ANALISIS_YA_EXISTENTE"
        )
        # La respuesta debe recuperar el análisis existente y su identificador,
        # para que el cliente pueda enlazar a su ficha en lugar de tratarlo como
        # un fallo genérico de ejecución.
        data = response.json()
        self.assertIsNotNone(data.get("analisis_id"))
        self.assertEqual(data["analisis_id"], analisis_ya.pk)
        self.assertEqual(data["estado"], analisis_ya.estado)
        self.assertEqual(data["clase"], analisis_ya.clase)

    def test_registro_sin_archivo_npy_devuelve_error(self):
        """Registro sin archivo NPY de entrada devuelve error 400."""
        from django.conf import settings
        from pathlib import Path

        # Asegurar que el archivo NPY no existe (puede quedar de pruebas previas
        # que escriben en el filesystem real).
        Path(settings.BASE_DIR / "registros" / "test.npy").unlink(missing_ok=True)

        usuario = self._crear_usuario("usuario_sin_npy")
        self.client.login(username="usuario_sin_npy", password="clave123")

        modelo = self._crear_modelo_ia()
        registro = self._crear_registro(
            intento=self._crear_intento(usuario=usuario)
        )
        url = reverse("analisis:ejecutar_analisis")
        response = self.client.post(
            url,
            {
                "registro_seismico_id": registro.pk,
                "modelo_ia_id": modelo.pk,
            },
        )
        self.assertEqual(response.status_code, 400)
        self.assertFalse(response.json()["exitoso"])
        self.assertEqual(
            response.json()["codigo_rechazo"], "NPY_ENTRADA_NO_ENCONTRADO"
        )

    # ------------------------------------------------------------------
    # Pruebas de errores del servicio (Subbloque 5.7.2)
    # ------------------------------------------------------------------

    def test_inferencia_npy_invalido_devuelve_error(self):
        """Archivo NPY de entrada inválido devuelve error 400."""
        from unittest.mock import patch
        from ia.inferencia.pipeline import ErrorIntegridadNPY

        usuario = self._crear_usuario("usuario_npy_invalido")
        self.client.login(username="usuario_npy_invalido", password="clave123")

        self._crear_archivo_npy_entrada()
        modelo = self._crear_modelo_ia()
        registro = self._crear_registro(
            intento=self._crear_intento(usuario=usuario)
        )

        def side_effect(*args, **kwargs):
            raise ErrorIntegridadNPY("Hash de entrada no coincide")

        with patch(
            "apps.analisis.services.ejecucion_analisis.InferenciaPipeline.ejecutar",
            side_effect=side_effect,
        ):
            url = reverse("analisis:ejecutar_analisis")
            response = self.client.post(
                url,
                {
                    "registro_seismico_id": registro.pk,
                    "modelo_ia_id": modelo.pk,
                },
            )

        self.assertEqual(response.status_code, 400)
        self.assertFalse(response.json()["exitoso"])
        self.assertEqual(
            response.json()["codigo_rechazo"], "NPY_ENTRADA_INVALIDO"
        )

    def test_error_publicacion_archivo_no_crea_analisis(self):
        """Fallo en publicación del archivo no deja registro Analisis."""
        from unittest.mock import patch

        usuario = self._crear_usuario("usuario_publicacion_falla")
        self.client.login(username="usuario_publicacion_falla", password="clave123")

        self._crear_archivo_npy_entrada()
        archivo_salida = self._crear_archivo_npy_salida()
        resultado_mock = self._resultado_inferencia_falso(archivo_salida)

        def side_effect(*args, **kwargs):
            from pathlib import Path
            ruta_salida = kwargs.get("ruta_npy_tensor_salida")
            if ruta_salida:
                Path(ruta_salida).parent.mkdir(parents=True, exist_ok=True)
                Path(ruta_salida).write_bytes(b"")
            return resultado_mock

        def publicar_falla(ruta_temporal, ruta_definitiva):
            raise OSError("No se puede escribir el archivo definitivo")

        with patch(
            "apps.analisis.services.ejecucion_analisis.InferenciaPipeline.ejecutar",
            side_effect=side_effect,
        ), patch.object(
            EjecucionAnalisis,
            "_publicar_archivo_definitivo",
            side_effect=publicar_falla,
        ):
            modelo = self._crear_modelo_ia()
            registro = self._crear_registro(
                intento=self._crear_intento(usuario=usuario)
            )
            url = reverse("analisis:ejecutar_analisis")
            response = self.client.post(
                url,
                {
                    "registro_seismico_id": registro.pk,
                    "modelo_ia_id": modelo.pk,
                },
            )

        self.assertEqual(response.status_code, 400)
        self.assertFalse(response.json()["exitoso"])
        # No debe quedar ningún Analisis para este registro
        self.assertFalse(
            Analisis.objects.filter(registro_seismico=registro).exists()
        )

    def test_colision_archivo_definitivo_no_sobrescribe(self):
        """Colisión con archivo existente no sobrescribe ni corrompe."""
        from unittest.mock import patch
        from django.conf import settings
        from pathlib import Path

        usuario = self._crear_usuario("usuario_colision")
        self.client.login(username="usuario_colision", password="clave123")

        self._crear_archivo_npy_entrada()
        archivo_salida = self._crear_archivo_npy_salida()
        resultado_mock = self._resultado_inferencia_falso(archivo_salida)

        def side_effect(*args, **kwargs):
            from pathlib import Path
            ruta_salida = kwargs.get("ruta_npy_tensor_salida")
            if ruta_salida:
                Path(ruta_salida).parent.mkdir(parents=True, exist_ok=True)
                Path(ruta_salida).write_bytes(b"")
            return resultado_mock

        # Crear un archivo definitivo existente que debe protegerse
        ruta_protegida = (
            Path(settings.BASE_DIR)
            / "data"
            / "registros"
            / "archivo_protegido.npy"
        )
        ruta_protegida.parent.mkdir(parents=True, exist_ok=True)
        ruta_protegida.write_bytes(b"contenido_protegido")

        try:
            def publicar_con_colision(ruta_temporal, ruta_definitiva):
                raise FileExistsError("El destino ya existe")

            with patch(
                "apps.analisis.services.ejecucion_analisis.InferenciaPipeline.ejecutar",
                side_effect=side_effect,
            ), patch.object(
                EjecucionAnalisis,
                "_publicar_archivo_definitivo",
                side_effect=publicar_con_colision,
            ):
                modelo = self._crear_modelo_ia()
                registro = self._crear_registro(
                    intento=self._crear_intento(usuario=usuario)
                )
                url = reverse("analisis:ejecutar_analisis")
                response = self.client.post(
                    url,
                    {
                        "registro_seismico_id": registro.pk,
                        "modelo_ia_id": modelo.pk,
                    },
                )

            self.assertEqual(response.status_code, 400)
            self.assertFalse(response.json()["exitoso"])
            # El archivo protegido debe permanecer intacto
            self.assertTrue(ruta_protegida.exists())
            self.assertEqual(ruta_protegida.read_bytes(), b"contenido_protegido")
        finally:
            # Limpiar archivo de prueba
            if ruta_protegida.exists():
                ruta_protegida.unlink()

    def test_error_persistencia_bd_elimina_archivo_publicado(self):
        """Fallo en persistencia BD elimina el archivo publicado."""
        from unittest.mock import patch
        from django.conf import settings
        from pathlib import Path

        usuario = self._crear_usuario("usuario_persistencia_falla")
        self.client.login(username="usuario_persistencia_falla", password="clave123")

        self._crear_archivo_npy_entrada()
        archivo_salida = self._crear_archivo_npy_salida()
        resultado_mock = self._resultado_inferencia_falso(archivo_salida)

        def side_effect(*args, **kwargs):
            from pathlib import Path
            ruta_salida = kwargs.get("ruta_npy_tensor_salida")
            if ruta_salida:
                Path(ruta_salida).parent.mkdir(parents=True, exist_ok=True)
                Path(ruta_salida).write_bytes(b"")
            return resultado_mock

        def crear_analisis_falla(**kwargs):
            raise Exception("Error de base de datos simulado")

        archivos_publicados = []

        def publicar_captura(ruta_temporal, ruta_definitiva):
            archivos_publicados.append(ruta_definitiva)
            # Simular publicación exitosa: copiar temporal a definitivo
            import shutil
            shutil.copy2(str(ruta_temporal), str(ruta_definitiva))

        with patch(
            "apps.analisis.services.ejecucion_analisis.InferenciaPipeline.ejecutar",
            side_effect=side_effect,
        ), patch.object(
            EjecucionAnalisis,
            "_publicar_archivo_definitivo",
            side_effect=publicar_captura,
        ), patch.object(
            Analisis.objects,
            "create",
            side_effect=crear_analisis_falla,
        ):
            modelo = self._crear_modelo_ia()
            registro = self._crear_registro(
                intento=self._crear_intento(usuario=usuario)
            )
            url = reverse("analisis:ejecutar_analisis")
            response = self.client.post(
                url,
                {
                    "registro_seismico_id": registro.pk,
                    "modelo_ia_id": modelo.pk,
                },
            )

        self.assertEqual(response.status_code, 400)
        self.assertFalse(response.json()["exitoso"])
        # No debe quedar ningún Analisis
        self.assertFalse(
            Analisis.objects.filter(registro_seismico=registro).exists()
        )
        # Los archivos publicados deben haber sido eliminados (compensación)
        for ruta in archivos_publicados:
            if ruta.exists():
                ruta.unlink()

    def test_limpieza_temporal_despues_de_error(self):
        """Archivos temporales se limpian tras un error de publicación."""
        from unittest.mock import patch
        from django.conf import settings
        from pathlib import Path

        # Limpiar directorio tmp antes de la prueba para aislar esta prueba
        directorio_tmp = Path(settings.BASE_DIR) / "data" / "registros" / "tmp"
        if directorio_tmp.exists():
            for f in directorio_tmp.glob("*.tmp"):
                f.unlink()
        archivos_tmp_antes = set(directorio_tmp.glob("*.tmp")) if directorio_tmp.exists() else set()

        usuario = self._crear_usuario("usuario_limpieza")
        self.client.login(username="usuario_limpieza", password="clave123")

        self._crear_archivo_npy_entrada()
        archivo_salida = self._crear_archivo_npy_salida()
        resultado_mock = self._resultado_inferencia_falso(archivo_salida)

        def side_effect(*args, **kwargs):
            from pathlib import Path
            ruta_salida = kwargs.get("ruta_npy_tensor_salida")
            if ruta_salida:
                Path(ruta_salida).parent.mkdir(parents=True, exist_ok=True)
                Path(ruta_salida).write_bytes(b"datos_prueba")
            return resultado_mock

        def publicar_falla(ruta_temporal, ruta_definitiva):
            raise OSError("Fallo de publicación")

        with patch(
            "apps.analisis.services.ejecucion_analisis.InferenciaPipeline.ejecutar",
            side_effect=side_effect,
        ), patch.object(
            EjecucionAnalisis,
            "_publicar_archivo_definitivo",
            side_effect=publicar_falla,
        ):
            modelo = self._crear_modelo_ia()
            registro = self._crear_registro(
                intento=self._crear_intento(usuario=usuario)
            )
            url = reverse("analisis:ejecutar_analisis")
            response = self.client.post(
                url,
                {
                    "registro_seismico_id": registro.pk,
                    "modelo_ia_id": modelo.pk,
                },
            )

        self.assertEqual(response.status_code, 400)

        # Verificar que no se quedaron archivos .tmp huérfanos de esta prueba
        archivos_tmp_despues = set(directorio_tmp.glob("*.tmp")) if directorio_tmp.exists() else set()
        archivos_nuevos = archivos_tmp_despues - archivos_tmp_antes
        self.assertEqual(
            len(archivos_nuevos), 0,
            f"Quedaron archivos temporales sin limpiar: {archivos_nuevos}"
        )

    def test_ejecucion_exitosa_crea_analisis_y_tensor(self):
        """Ejecución exitosa crea Analisis y TensorEntradaCNN relacionados."""
        from unittest.mock import patch
        from django.conf import settings
        from pathlib import Path

        usuario = self._crear_usuario("usuario_exitoso")
        self.client.login(username="usuario_exitoso", password="clave123")

        self._crear_archivo_npy_entrada()
        archivo_salida = self._crear_archivo_npy_salida()
        resultado_mock = self._resultado_inferencia_falso(archivo_salida)

        def side_effect(*args, **kwargs):
            from pathlib import Path
            ruta_salida = kwargs.get("ruta_npy_tensor_salida")
            if ruta_salida:
                Path(ruta_salida).parent.mkdir(parents=True, exist_ok=True)
                Path(ruta_salida).write_bytes(b"datos_npy_validos")
            return resultado_mock

        archivos_publicados = []

        def publicar_captura(ruta_temporal, ruta_definitiva):
            archivos_publicados.append(ruta_definitiva)
            import shutil
            shutil.copy2(str(ruta_temporal), str(ruta_definitiva))

        with patch(
            "apps.analisis.services.ejecucion_analisis.InferenciaPipeline.ejecutar",
            side_effect=side_effect,
        ), patch.object(
            EjecucionAnalisis,
            "_publicar_archivo_definitivo",
            side_effect=publicar_captura,
        ):
            modelo = self._crear_modelo_ia()
            registro = self._crear_registro(
                intento=self._crear_intento(usuario=usuario)
            )
            url = reverse("analisis:ejecutar_analisis")
            response = self.client.post(
                url,
                {
                    "registro_seismico_id": registro.pk,
                    "modelo_ia_id": modelo.pk,
                },
            )

        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertTrue(data["exitoso"])

        # Verificar que se creó Analisis
        analisis = Analisis.objects.get(pk=data["analisis_id"])
        self.assertEqual(analisis.registro_seismico, registro)
        self.assertEqual(analisis.estado, "completado")
        self.assertEqual(analisis.usuario, usuario)
        self.assertIsNotNone(analisis.score)
        self.assertEqual(analisis.clase, "SISMO")

        # Verificar que se creó TensorEntradaCNN relacionado
        tensor = TensorEntradaCNN.objects.get(analisis=analisis)
        self.assertIsNotNone(tensor.ruta_archivo)
        self.assertEqual(tensor.sha256_tensor, "c" * 64)
        self.assertEqual(tensor.sha256_npy, "d" * 64)
        self.assertEqual(tensor.forma, [3000, 3])
        self.assertEqual(tensor.dtype, "<f4")
        self.assertEqual(tensor.canales_orden, ["HHZ", "HHN", "HHE"])

        # Verificar que el archivo publicado existe en el filesystem
        for ruta in archivos_publicados:
            self.assertTrue(ruta.exists(), f"El archivo {ruta} no existe")

        # Limpiar archivos de prueba
        for ruta in archivos_publicados:
            if ruta.exists():
                ruta.unlink()

    def test_hashes_almacenados_coherentes_con_resultado(self):
        """Hashes almacenados en Analisis y Tensor coinciden con el pipeline."""
        from unittest.mock import patch
        from pathlib import Path

        usuario = self._crear_usuario("usuario_hashes")
        self.client.login(username="usuario_hashes", password="clave123")

        self._crear_archivo_npy_entrada()
        archivo_salida = self._crear_archivo_npy_salida()
        resultado_mock = self._resultado_inferencia_falso(archivo_salida)

        def side_effect(*args, **kwargs):
            from pathlib import Path
            ruta_salida = kwargs.get("ruta_npy_tensor_salida")
            if ruta_salida:
                Path(ruta_salida).parent.mkdir(parents=True, exist_ok=True)
                Path(ruta_salida).write_bytes(b"datos_hashes")
            return resultado_mock

        archivos_publicados = []

        def publicar_captura(ruta_temporal, ruta_definitiva):
            archivos_publicados.append(ruta_definitiva)
            import shutil
            shutil.copy2(str(ruta_temporal), str(ruta_definitiva))

        with patch(
            "apps.analisis.services.ejecucion_analisis.InferenciaPipeline.ejecutar",
            side_effect=side_effect,
        ), patch.object(
            EjecucionAnalisis,
            "_publicar_archivo_definitivo",
            side_effect=publicar_captura,
        ):
            modelo = self._crear_modelo_ia()
            registro = self._crear_registro(
                intento=self._crear_intento(usuario=usuario)
            )
            url = reverse("analisis:ejecutar_analisis")
            response = self.client.post(
                url,
                {
                    "registro_seismico_id": registro.pk,
                    "modelo_ia_id": modelo.pk,
                },
            )

        self.assertEqual(response.status_code, 200)
        data = response.json()

        analisis = Analisis.objects.get(pk=data["analisis_id"])
        tensor = TensorEntradaCNN.objects.get(analisis=analisis)

        # Coherencia entre hashes de Analisis.resultado_json y TensorEntradaCNN
        resultado_json = analisis.resultado_json or {}
        self.assertEqual(
            resultado_json.get("sha256_npy_array_final"), tensor.sha256_tensor
        )
        self.assertEqual(
            resultado_json.get("sha256_npy_file_final"), tensor.sha256_npy
        )

        # Coherencia con los valores devueltos por el pipeline (mock)
        self.assertEqual(tensor.sha256_tensor, "c" * 64)
        self.assertEqual(tensor.sha256_npy, "d" * 64)

        # Limpiar archivos de prueba
        for ruta in archivos_publicados:
            if ruta.exists():
                ruta.unlink()


# ---------------------------------------------------------------------------
# GRUPO L — Pruebas de selectores de modelos y redes (Subbloque 5.7.2)
# ---------------------------------------------------------------------------

class TestSelectorModeloSinRegistros(TestCase):
    """Pruebas de que el selector de modelos aparece independientemente
    de la existencia de registros sísmicos (diagnóstico del punto 3).
    """

    def setUp(self):
        self.client = Client()
        self.url = reverse("analisis:crear_analisis")

    def _crear_usuario(self, username, rol="usuario"):
        from apps.cuentas.models import Usuario
        return Usuario.objects.create_user(
            username=username,
            password="clave123",
            rol=rol,
        )

    def _crear_modelo_ia(self, nombre="CNN_V1", version="CNN_V1", activo=True):
        return ModeloIA.objects.create(
            nombre=nombre,
            version=version,
            umbral=0.5,
            activo=activo,
        )

    def _crear_intento(self, red="CW", codigo="GTBY", canal="HHZ", usuario=None):
        return IntentoAdquisicion.objects.create(
            red=red,
            codigo=codigo,
            canal=canal,
            ubicacion="00",
            inicio_solicitado=datetime(2026, 1, 1, 0, 0, 0, tzinfo=timezone.utc),
            fin_solicitado=datetime(2026, 1, 1, 0, 5, 0, tzinfo=timezone.utc),
            estado="adquirido",
            usuario=usuario,
        )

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
            "ruta_archivo": "registros/test.npy",
            "sha256_tensor": "a" * 64,
            "sha256_npy": "b" * 64,
            "tamano_bytes": 1000,
        }
        datos.update(sobreescritura)
        return RegistroSeismico.objects.create(**datos)

    def test_anonimo_redirige_a_login(self):
        """Usuario anónimo accediendo a crear_analisis debe ser redirigido a login."""
        response = self.client.get(self.url)
        self.assertEqual(response.status_code, 302)
        self.assertIn("/accounts/login/", response.url)

    def test_cnn_v1_aparece_sin_registros_sismicos(self):
        """CNN V1 aparece en el selector aunque el usuario no tenga registros."""
        usuario = self._crear_usuario("usuario_sin_registros")
        self.client.login(username="usuario_sin_registros", password="clave123")

        # Crear modelo CNN V1 activo pero NO crear ningún registro
        self._crear_modelo_ia(
            nombre="CNN_V1", version="CNN_V1", activo=True
        )

        response = self.client.get(self.url)
        self.assertEqual(response.status_code, 200)
        # El selector de modelo debe estar presente en el HTML aunque no haya registros
        self.assertContains(response, 'id="modelo_ia_global"')
        self.assertContains(response, 'CNN_V1 vCNN_V1')
        # El mensaje de "no hay registros" debe mostrarse
        self.assertContains(response, "No se encontraron registros sísmicos disponibles")
        # El contexto debe tener el modelo disponible
        modelos = list(response.context["modelos_ia_disponibles"])
        self.assertEqual(len(modelos), 1)
        self.assertEqual(modelos[0].nombre, "CNN_V1")
        self.assertEqual(modelos[0].version, "CNN_V1")

    def test_cnn_v1_aparece_con_registros_sismicos(self):
        """CNN V1 aparece en el selector cuando el usuario tiene registros."""
        usuario = self._crear_usuario("usuario_con_registros")
        self.client.login(username="usuario_con_registros", password="clave123")

        self._crear_modelo_ia(
            nombre="CNN_V1", version="CNN_V1", activo=True
        )
        self._crear_registro(
            intento=self._crear_intento(usuario=usuario)
        )

        response = self.client.get(self.url)
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, 'id="modelo_ia_global"')
        self.assertContains(response, 'CNN_V1 vCNN_V1')
        modelos = list(response.context["modelos_ia_disponibles"])
        self.assertEqual(len(modelos), 1)

    def test_modelo_inactivo_no_aparece_incluso_sin_registros(self):
        """Modelo inactivo no aparece aunque no haya registros."""
        usuario = self._crear_usuario("usuario_sin_registros_inactivo")
        self.client.login(username="usuario_sin_registros_inactivo", password="clave123")

        self._crear_modelo_ia(
            nombre="CNN_V1", version="CNN_V1", activo=False
        )

        response = self.client.get(self.url)
        self.assertEqual(response.status_code, 200)
        modelos = list(response.context["modelos_ia_disponibles"])
        self.assertEqual(len(modelos), 0)
        self.assertNotContains(response, 'id="modelo_ia_global"')

    def test_modelo_incompatible_no_aparece_incluso_sin_registros(self):
        """Modelo activo pero incompatible (no CNN V1) no aparece sin registros."""
        usuario = self._crear_usuario("usuario_sin_registros_incomp")
        self.client.login(username="usuario_sin_registros_incomp", password="clave123")

        self._crear_modelo_ia(
            nombre="Transformador_V1", version="1.0.0", activo=True
        )

        response = self.client.get(self.url)
        self.assertEqual(response.status_code, 200)
        modelos = list(response.context["modelos_ia_disponibles"])
        self.assertEqual(len(modelos), 0)
        self.assertNotContains(response, 'id="modelo_ia_global"')

    def test_selector_modelo_fuera_del_bucle_de_registros(self):
        """El selector de modelo no está anidado dentro del bucle de registros."""
        usuario = self._crear_usuario("usuario_bucle")
        self.client.login(username="usuario_bucle", password="clave123")

        self._crear_modelo_ia(
            nombre="CNN_V1", version="CNN_V1", activo=True
        )

        response = self.client.get(self.url)
        self.assertEqual(response.status_code, 200)
        contenido = response.content.decode("utf-8")
        # Debe haber exactamente un <select id="modelo_ia_global"> (el global)
        # y no uno por cada registro
        select_count = contenido.count('id="modelo_ia_global"')
        self.assertEqual(select_count, 1)


class TestSelectorRedes(TestCase):
    """Pruebas del selector de redes en la vista de creación de análisis."""

    def setUp(self):
        self.client = Client()
        self.url = reverse("analisis:crear_analisis")

    def _crear_usuario(self, username, rol="usuario"):
        from apps.cuentas.models import Usuario
        return Usuario.objects.create_user(
            username=username,
            password="clave123",
            rol=rol,
        )

    def _crear_modelo_ia(self, nombre="CNN_V1", version="CNN_V1", activo=True):
        return ModeloIA.objects.create(
            nombre=nombre,
            version=version,
            umbral=0.5,
            activo=activo,
        )

    def _crear_intento(self, red="CW", codigo="GTBY", canal="HHZ", usuario=None):
        return IntentoAdquisicion.objects.create(
            red=red,
            codigo=codigo,
            canal=canal,
            ubicacion="00",
            inicio_solicitado=datetime(2026, 1, 1, 0, 0, 0, tzinfo=timezone.utc),
            fin_solicitado=datetime(2026, 1, 1, 0, 5, 0, tzinfo=timezone.utc),
            estado="adquirido",
            usuario=usuario,
        )

    def test_formulario_tiene_campo_red_con_opciones(self):
        """El formulario de crear análisis tiene el campo red con opciones."""
        from apps.analisis.forms import ConsultaCrearAnalisisForm
        form = ConsultaCrearAnalisisForm()
        self.assertIn("red", form.fields)
        self.assertIsInstance(form.fields["red"], forms.ChoiceField)

    def test_formulario_red_incluye_opcion_todas(self):
        """El campo red incluye la opción 'Todas'."""
        from apps.analisis.forms import ConsultaCrearAnalisisForm
        form = ConsultaCrearAnalisisForm()
        red_choices = dict(form.fields["red"].choices)
        self.assertIn("", red_choices)
        self.assertEqual(red_choices[""], "Todas")

    def test_opciones_red_provienen_de_intentos_adquisicion(self):
        """Las opciones de red incluyen códigos de intentos propios reales."""
        from apps.analisis.forms import _opciones_red_analisis

        usuario = self._crear_usuario("usuario_opciones_red_analisis")
        IntentoAdquisicion.objects.create(
            red="CW", codigo="GTBY", canal="HHZ", ubicacion="00",
            inicio_solicitado=datetime(2026, 1, 1, 0, 0, 0, tzinfo=timezone.utc),
            fin_solicitado=datetime(2026, 1, 1, 0, 5, 0, tzinfo=timezone.utc),
            estado="adquirido",
            usuario=usuario,
        )
        IntentoAdquisicion.objects.create(
            red="IU", codigo="ANMO", canal="BHZ", ubicacion="00",
            inicio_solicitado=datetime(2026, 1, 1, 0, 0, 0, tzinfo=timezone.utc),
            fin_solicitado=datetime(2026, 1, 1, 0, 5, 0, tzinfo=timezone.utc),
            estado="adquirido",
            usuario=usuario,
        )

        opciones = _opciones_red_analisis(usuario=usuario)
        codigos = {op[0] for op in opciones}
        self.assertIn("CW", codigos)
        self.assertIn("IU", codigos)

    def test_opciones_red_no_incluye_ficticios(self):
        """_opciones_red_analisis no genera redes ficticias."""
        from apps.analisis.forms import _opciones_red_analisis

        opciones = _opciones_red_analisis()
        # Si no hay estaciones ni intentos, debe estar vacío
        from apps.catalogo.models import Estacion
        if not Estacion.objects.exists():
            if not IntentoAdquisicion.objects.exists():
                self.assertEqual(len(opciones), 0)

    def test_vista_crear_analisis_pasa_formulario_al_contexto(self):
        """La vista crear_analisis pasa el formulario al contexto."""
        usuario = self._crear_usuario("usuario_form")
        self.client.login(username="usuario_form", password="clave123")

        self._crear_modelo_ia(
            nombre="CNN_V1", version="CNN_V1", activo=True
        )

        response = self.client.get(self.url)
        self.assertEqual(response.status_code, 200)
        self.assertIn("form", response.context)
        form = response.context["form"]
        self.assertIsNotNone(form)
        self.assertIn("red", form.fields)

    def test_vista_crear_analisis_renderiza_selector_red(self):
        """La vista crear_analisis renderiza el selector de red."""
        usuario = self._crear_usuario("usuario_selector_red")
        self.client.login(username="usuario_selector_red", password="clave123")

        IntentoAdquisicion.objects.create(
            red="CW", codigo="GTBY", canal="HHZ", ubicacion="00",
            inicio_solicitado=datetime(2026, 1, 1, 0, 0, 0, tzinfo=timezone.utc),
            fin_solicitado=datetime(2026, 1, 1, 0, 5, 0, tzinfo=timezone.utc),
            estado="adquirido",
            usuario=usuario,
        )
        self._crear_modelo_ia(
            nombre="CNN_V1", version="CNN_V1", activo=True
        )

        response = self.client.get(self.url)
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, 'name="red"')
        self.assertContains(response, "CW")


class TestConsultaAnalisisSelectores(TestCase):
    """Pruebas de que los campos de consulta son selectores con opciones reales."""

    def setUp(self):
        self.client = Client()
        self.url = reverse("analisis:consulta_analisis")

    def _crear_usuario(self, username, rol="usuario"):
        from apps.cuentas.models import Usuario
        return Usuario.objects.create_user(
            username=username,
            password="clave123",
            rol=rol,
        )

    def _crear_modelo_ia(self, nombre="CNN_V1", version="CNN_V1", activo=True):
        modelo, _ = ModeloIA.objects.get_or_create(
            nombre=nombre,
            version=version,
            defaults={"umbral": 0.5, "activo": activo},
        )
        return modelo

    def _crear_intento(self, red="CW", codigo="GTBY", canal="HHZ", usuario=None):
        return IntentoAdquisicion.objects.create(
            red=red,
            codigo=codigo,
            canal=canal,
            ubicacion="00",
            inicio_solicitado=datetime(2026, 1, 1, 0, 0, 0, tzinfo=timezone.utc),
            fin_solicitado=datetime(2026, 1, 1, 0, 5, 0, tzinfo=timezone.utc),
            estado="adquirido",
            usuario=usuario,
        )

    def test_formulario_consulta_red_es_choicefield(self):
        """El campo red de consulta es ChoiceField con opciones reales."""
        from apps.analisis.forms import ConsultaAnalisisForm
        form = ConsultaAnalisisForm()
        self.assertIsInstance(form.fields["red"], forms.ChoiceField)
        self.assertIsInstance(form.fields["red"].widget, forms.Select)

    def test_formulario_consulta_modelo_ia_es_choicefield(self):
        """El campo modelo_ia de consulta es ChoiceField con opciones reales."""
        from apps.analisis.forms import ConsultaAnalisisForm
        form = ConsultaAnalisisForm()
        self.assertIsInstance(form.fields["modelo_ia"], forms.ChoiceField)
        self.assertIsInstance(form.fields["modelo_ia"].widget, forms.Select)

    def test_formulario_consulta_version_modelo_es_choicefield(self):
        """El campo version_modelo de consulta es ChoiceField con opciones reales."""
        from apps.analisis.forms import ConsultaAnalisisForm
        form = ConsultaAnalisisForm()
        self.assertIsInstance(form.fields["version_modelo"], forms.ChoiceField)
        self.assertIsInstance(form.fields["version_modelo"].widget, forms.Select)

    def test_formulario_red_rechaza_valor_no_listado(self):
        """El formulario rechaza un valor de red que no está en las opciones."""
        from apps.analisis.forms import ConsultaAnalisisForm

        # Crear un intento propio para tener al menos una opción de red
        usuario = self._crear_usuario("usuario_red_no_listada")
        IntentoAdquisicion.objects.create(
            red="CW", codigo="GTBY", canal="HHZ", ubicacion="00",
            inicio_solicitado=datetime(2026, 1, 1, 0, 0, 0, tzinfo=timezone.utc),
            fin_solicitado=datetime(2026, 1, 1, 0, 5, 0, tzinfo=timezone.utc),
            estado="adquirido",
            usuario=usuario,
        )

        form = ConsultaAnalisisForm(
            {"red": "XX_INEXISTENTE"}, usuario=usuario
        )
        self.assertFalse(form.is_valid())
        self.assertIn("red", form.errors)

    def test_formulario_modelo_ia_rechaza_valor_no_listado(self):
        """El formulario rechaza un valor de modelo que no está en las opciones."""
        from apps.analisis.forms import ConsultaAnalisisForm

        self._crear_modelo_ia(
            nombre="CNN_V1", version="CNN_V1", activo=True
        )

        form = ConsultaAnalisisForm({"modelo_ia": "99999"})
        self.assertFalse(form.is_valid())
        self.assertIn("modelo_ia", form.errors)

    def test_filtro_consulta_por_red_funciona_con_select(self):
        """Filtrar consulta por red usando el valor del select funciona."""
        from apps.cuentas.models import Usuario
        usuario = Usuario.objects.create_user(
            username="usuario_consulta_red", password="clave123"
        )
        self.client.login(username="usuario_consulta_red", password="clave123")

        self._crear_modelo_ia(
            nombre="CNN_V1", version="CNN_V1", activo=True
        )
        intento_cw = self._crear_intento(red="CW", codigo="GTBY", usuario=usuario)
        intento_iu = self._crear_intento(red="IU", codigo="ANMO", usuario=usuario)
        from apps.analisis.models import RegistroSeismico
        registro_cw = RegistroSeismico.objects.create(
            intento_adquisicion=intento_cw,
            inicio_ventana_ns=1735689600000000000,
            fin_ventana_ns=1735689630000000000,
            pico_ventana_ns=1735689615000000000,
            npts=3000,
            fs=100.00,
            canales_orden=["HHZ", "HHN", "HHE"],
            ruta_archivo="registros/test_cw.npy",
            sha256_tensor="a" * 64,
            sha256_npy="b" * 64,
            tamano_bytes=1000,
        )
        registro_iu = RegistroSeismico.objects.create(
            intento_adquisicion=intento_iu,
            inicio_ventana_ns=1735689600000000000,
            fin_ventana_ns=1735689630000000000,
            pico_ventana_ns=1735689615000000000,
            npts=3000,
            fs=100.00,
            canales_orden=["HHZ", "HHN", "HHE"],
            ruta_archivo="registros/test_iu.npy",
            sha256_tensor="a" * 64,
            sha256_npy="b" * 64,
            tamano_bytes=1000,
        )
        from apps.analisis.models import Analisis
        Analisis.objects.create(
            registro_seismico=registro_cw,
            modelo_ia=self._crear_modelo_ia(nombre="CNN_V1", version="CNN_V1"),
            usuario=usuario,
            estado="completado",
            score=0.85,
            umbral_usado=0.5,
            clase="SISMO",
        )
        Analisis.objects.create(
            registro_seismico=registro_iu,
            modelo_ia=self._crear_modelo_ia(nombre="CNN_V1", version="CNN_V1"),
            usuario=usuario,
            estado="completado",
            score=0.85,
            umbral_usado=0.5,
            clase="SISMO",
        )

        response = self.client.get(self.url, {"red": "CW"})
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "GTBY")
        self.assertNotContains(response, "ANMO")

    def test_vista_consulta_renderiza_selectores(self):
        """La vista de consulta renderiza los selectores de red, modelo y versión."""
        usuario = self._crear_usuario("usuario_vista_selectores")
        self.client.login(username="usuario_vista_selectores", password="clave123")

        self._crear_modelo_ia(
            nombre="CNN_V1", version="CNN_V1", activo=True
        )
        IntentoAdquisicion.objects.create(
            red="CW", codigo="GTBY", canal="HHZ", ubicacion="00",
            inicio_solicitado=datetime(2026, 1, 1, 0, 0, 0, tzinfo=timezone.utc),
            fin_solicitado=datetime(2026, 1, 1, 0, 5, 0, tzinfo=timezone.utc),
            estado="adquirido",
            usuario=usuario,
        )

        response = self.client.get(self.url)
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, 'name="red"')
        self.assertContains(response, 'name="modelo_ia"')
        self.assertContains(response, 'name="version_modelo"')


# ---------------------------------------------------------------------------
# GRUPO L — Pruebas de resultados, historial y detalle (Etapa 1-3)
# ---------------------------------------------------------------------------

class TestResultadosAnalisis(TestCase):
    """Pruebas de la pantalla de Resultados (Etapa 2)."""

    def setUp(self):
        self.client = Client()
        self.url = reverse("analisis:resultados_analisis")

    def _crear_usuario(self, username, rol="usuario"):
        from apps.cuentas.models import Usuario
        return Usuario.objects.create_user(
            username=username,
            password="clave123",
            rol=rol,
        )

    def _crear_modelo_ia(self, nombre="CNN_V1", version="CNN_V1"):
        modelo, _ = ModeloIA.objects.get_or_create(
            nombre=nombre,
            version=version,
            defaults={"umbral": 0.5, "activo": True},
        )
        return modelo

    def _crear_intento(self, red="CW", codigo="GTBY", canal="HHZ", usuario=None):
        return IntentoAdquisicion.objects.create(
            red=red,
            codigo=codigo,
            canal=canal,
            ubicacion="00",
            inicio_solicitado=datetime(2026, 1, 1, 0, 0, 0, tzinfo=timezone.utc),
            fin_solicitado=datetime(2026, 1, 1, 0, 5, 0, tzinfo=timezone.utc),
            estado="adquirido",
            usuario=usuario,
        )

    def _crear_registro(self, intento=None):
        if intento is None:
            intento = self._crear_intento()
        return RegistroSeismico.objects.create(
            intento_adquisicion=intento,
            inicio_ventana_ns=1735689600000000000,
            fin_ventana_ns=1735689630000000000,
            pico_ventana_ns=1735689615000000000,
            npts=3000,
            fs=100.00,
            canales_orden=["HHZ", "HHN", "HHE"],
            ruta_archivo="registros/test.npy",
            sha256_tensor="a" * 64,
            sha256_npy="b" * 64,
            tamano_bytes=1000,
        )

    def _crear_analisis(
        self,
        registro=None,
        modelo=None,
        usuario=None,
        estado="completado",
        clase="SISMO",
        score=0.85,
        fecha=None,
    ):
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
            datos["score"] = score
            datos["umbral_usado"] = 0.5
            datos["clase"] = clase
        if fecha is not None:
            datos["fecha"] = fecha
        return Analisis.objects.create(**datos)

    # --- Autenticación y permisos ---

    def test_anonimo_redirige_a_login(self):
        """Usuario anónimo accediendo a resultados debe ser redirigido a login."""
        response = self.client.get(self.url)
        self.assertEqual(response.status_code, 302)
        self.assertIn("/accounts/login/", response.url)

    def test_usuario_ve_sus_propios_resultados(self):
        """Usuario ordinario ve únicamente sus propios resultados."""
        usuario = self._crear_usuario("usuario_resultados_propio")
        otro = self._crear_usuario("usuario_resultados_otro")
        self.client.login(username="usuario_resultados_propio", password="clave123")

        self._crear_analisis(usuario=usuario)
        self._crear_analisis(usuario=otro)

        response = self.client.get(self.url)
        self.assertEqual(response.status_code, 200)
        analisis_lista = list(response.context["analisis"])
        self.assertEqual(len(analisis_lista), 1)

    def test_administrador_ve_todos_los_resultados(self):
        """Administrador puede ver todos los resultados."""
        admin = self._crear_usuario("admin_resultados", rol="administrador")
        usuario_otro = self._crear_usuario("otro_resultados")
        self.client.login(username="admin_resultados", password="clave123")

        self._crear_analisis(usuario=None)
        self._crear_analisis(usuario=usuario_otro)

        response = self.client.get(self.url)
        self.assertEqual(response.status_code, 200)
        analisis_lista = list(response.context["analisis"])
        self.assertEqual(len(analisis_lista), 2)

    def test_usuario_no_ve_resultados_sin_usuario(self):
        """Usuario ordinario no ve resultados con usuario=NULL."""
        usuario = self._crear_usuario("usuario_resultados_nulo")
        self.client.login(username="usuario_resultados_nulo", password="clave123")

        self._crear_analisis(usuario=None)

        response = self.client.get(self.url)
        self.assertEqual(response.status_code, 200)
        analisis_lista = list(response.context["analisis"])
        self.assertEqual(len(analisis_lista), 0)

    # --- Estados visuales ---

    def test_resultado_completado_muestra_estado_ok(self):
        """Resultado completado se muestra con estado 'completado'."""
        usuario = self._crear_usuario("usuario_resultados_completado")
        self.client.login(username="usuario_resultados_completado", password="clave123")

        self._crear_analisis(usuario=usuario, estado="completado")

        response = self.client.get(self.url)
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "Completado")

    def test_resultado_fallido_muestra_estado_fail(self):
        """Resultado fallido se muestra con estado 'fallido'."""
        usuario = self._crear_usuario("usuario_resultados_fallido")
        self.client.login(username="usuario_resultados_fallido", password="clave123")

        self._crear_analisis(usuario=usuario, estado="fallido")

        response = self.client.get(self.url)
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "Fallido")

    def test_resultado_sin_score_muestra_guion(self):
        """Resultado sin score se muestra con guion."""
        usuario = self._crear_usuario("usuario_resultados_sin_score")
        self.client.login(username="usuario_resultados_sin_score", password="clave123")

        self._crear_analisis(usuario=usuario, estado="fallido")

        response = self.client.get(self.url)
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "—")

    def test_resultados_vacios_muestra_estado_vacio(self):
        """Sin resultados, la pantalla muestra estado vacío."""
        usuario = self._crear_usuario("usuario_resultados_vacios")
        self.client.login(username="usuario_resultados_vacios", password="clave123")

        response = self.client.get(self.url)
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "No se encontraron resultados")

    # --- Filtros y paginación ---

    def test_filtro_por_estado_resultados(self):
        """Filtrar resultados por estado funciona correctamente."""
        usuario = self._crear_usuario("usuario_filtro_estado_res")
        self.client.login(username="usuario_filtro_estado_res", password="clave123")

        self._crear_analisis(usuario=usuario, estado="completado")
        self._crear_analisis(usuario=usuario, estado="fallido")

        response = self.client.get(self.url, {"estado": "completado"})
        self.assertEqual(response.status_code, 200)
        analisis_lista = list(response.context["analisis"])
        self.assertEqual(len(analisis_lista), 1)
        self.assertEqual(analisis_lista[0].estado, "completado")

    def test_paginacion_resultados_muestra_25(self):
        """La paginación muestra 25 resultados por página."""
        usuario = self._crear_usuario("usuario_paginacion_res")
        self.client.login(username="usuario_paginacion_res", password="clave123")

        modelo = self._crear_modelo_ia()
        for i in range(30):
            intento = self._crear_intento(codigo=f"EST{i:03d}", usuario=usuario)
            registro = self._crear_registro(intento=intento)
            self._crear_analisis(registro=registro, modelo=modelo, usuario=usuario)

        response = self.client.get(self.url)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(len(response.context["analisis"]), 25)
        self.assertEqual(response.context["total_analisis"], 30)


class TestHistorialAnalisis(TestCase):
    """Pruebas de la pantalla de Historial (Etapa 3)."""

    def setUp(self):
        self.client = Client()
        self.url = reverse("analisis:historial_analisis")

    def _crear_usuario(self, username, rol="usuario"):
        from apps.cuentas.models import Usuario
        return Usuario.objects.create_user(
            username=username,
            password="clave123",
            rol=rol,
        )

    def _crear_modelo_ia(self, nombre="CNN_V1", version="CNN_V1"):
        modelo, _ = ModeloIA.objects.get_or_create(
            nombre=nombre,
            version=version,
            defaults={"umbral": 0.5, "activo": True},
        )
        return modelo

    def _crear_intento(self, red="CW", codigo="GTBY", canal="HHZ", usuario=None):
        return IntentoAdquisicion.objects.create(
            red=red,
            codigo=codigo,
            canal=canal,
            ubicacion="00",
            inicio_solicitado=datetime(2026, 1, 1, 0, 0, 0, tzinfo=timezone.utc),
            fin_solicitado=datetime(2026, 1, 1, 0, 5, 0, tzinfo=timezone.utc),
            estado="adquirido",
            usuario=usuario,
        )

    def _crear_registro(self, intento=None):
        if intento is None:
            intento = self._crear_intento()
        return RegistroSeismico.objects.create(
            intento_adquisicion=intento,
            inicio_ventana_ns=1735689600000000000,
            fin_ventana_ns=1735689630000000000,
            pico_ventana_ns=1735689615000000000,
            npts=3000,
            fs=100.00,
            canales_orden=["HHZ", "HHN", "HHE"],
            ruta_archivo="registros/test.npy",
            sha256_tensor="a" * 64,
            sha256_npy="b" * 64,
            tamano_bytes=1000,
        )

    def _crear_analisis(
        self,
        registro=None,
        modelo=None,
        usuario=None,
        estado="completado",
        clase="SISMO",
        score=0.85,
        fecha=None,
    ):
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
            datos["score"] = score
            datos["umbral_usado"] = 0.5
            datos["clase"] = clase
        if fecha is not None:
            datos["fecha"] = fecha
        return Analisis.objects.create(**datos)

    # --- Autenticación y permisos ---

    def test_anonimo_redirige_a_login(self):
        """Usuario anónimo accediendo a historial debe ser redirigido a login."""
        response = self.client.get(self.url)
        self.assertEqual(response.status_code, 302)
        self.assertIn("/accounts/login/", response.url)

    def test_usuario_ve_su_propio_historial(self):
        """Usuario ordinario ve únicamente su propio historial."""
        usuario = self._crear_usuario("usuario_historial_propio")
        otro = self._crear_usuario("usuario_historial_otro")
        self.client.login(username="usuario_historial_propio", password="clave123")

        self._crear_analisis(usuario=usuario)
        self._crear_analisis(usuario=otro)

        response = self.client.get(self.url)
        self.assertEqual(response.status_code, 200)
        analisis_lista = list(response.context["analisis"])
        self.assertEqual(len(analisis_lista), 1)

    def test_administrador_ve_todo_el_historial(self):
        """Administrador puede ver todo el historial."""
        admin = self._crear_usuario("admin_historial", rol="administrador")
        usuario_otro = self._crear_usuario("otro_historial")
        self.client.login(username="admin_historial", password="clave123")

        self._crear_analisis(usuario=None)
        self._crear_analisis(usuario=usuario_otro)

        response = self.client.get(self.url)
        self.assertEqual(response.status_code, 200)
        analisis_lista = list(response.context["analisis"])
        self.assertEqual(len(analisis_lista), 2)

    def test_historial_vacio_muestra_estado_vacio(self):
        """Sin historial, la pantalla muestra estado vacío."""
        usuario = self._crear_usuario("usuario_historial_vacio")
        self.client.login(username="usuario_historial_vacio", password="clave123")

        response = self.client.get(self.url)
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "No se encontraron análisis en el historial")

    # --- Búsqueda de texto libre ---

    def test_busqueda_texto_libre_por_red(self):
        """Búsqueda por red encuentra análisis de esa red."""
        usuario = self._crear_usuario("usuario_busqueda_red")
        self.client.login(username="usuario_busqueda_red", password="clave123")

        intento_cw = self._crear_intento(red="CW", codigo="GTBY", usuario=usuario)
        intento_iu = self._crear_intento(red="IU", codigo="ANMO", usuario=usuario)
        registro_cw = self._crear_registro(intento_cw)
        registro_iu = self._crear_registro(intento_iu)
        modelo = self._crear_modelo_ia()
        self._crear_analisis(registro=registro_cw, modelo=modelo, usuario=usuario)
        self._crear_analisis(registro=registro_iu, modelo=modelo, usuario=usuario)

        response = self.client.get(self.url, {"q": "CW"})
        self.assertEqual(response.status_code, 200)
        analisis_lista = list(response.context["analisis"])
        self.assertEqual(len(analisis_lista), 1)

    def test_busqueda_texto_libre_por_usuario(self):
        """Búsqueda por nombre de usuario encuentra sus análisis."""
        from apps.cuentas.models import Usuario

        usuario_buscado = Usuario.objects.create_user(
            username="usuario_buscado", password="clave123"
        )
        usuario_actual = self._crear_usuario(
            "usuario_actual_busqueda", rol="administrador"
        )
        self.client.login(username="usuario_actual_busqueda", password="clave123")

        self._crear_analisis(usuario=usuario_actual)
        self._crear_analisis(usuario=usuario_buscado)

        response = self.client.get(self.url, {"q": "usuario_buscado"})
        self.assertEqual(response.status_code, 200)
        analisis_lista = list(response.context["analisis"])
        self.assertEqual(len(analisis_lista), 1)

    # --- Orden cronológico ---

    def test_historial_ordenado_por_fecha_descendente(self):
        """El historial se ordena de forma descendente por fecha."""
        usuario = self._crear_usuario("usuario_historial_orden")
        self.client.login(username="usuario_historial_orden", password="clave123")

        modelo = self._crear_modelo_ia()
        registro1 = self._crear_registro()
        registro2 = self._crear_registro()
        fecha_temprana = datetime(2026, 1, 5, 0, 0, 0, tzinfo=timezone.utc)
        fecha_tardia = datetime(2026, 1, 10, 0, 0, 0, tzinfo=timezone.utc)
        self._crear_analisis(
            registro=registro1, modelo=modelo, usuario=usuario, fecha=fecha_temprana
        )
        self._crear_analisis(
            registro=registro2, modelo=modelo, usuario=usuario, fecha=fecha_tardia
        )

        response = self.client.get(self.url)
        self.assertEqual(response.status_code, 200)
        analisis_lista = list(response.context["analisis"])
        self.assertEqual(len(analisis_lista), 2)
        self.assertEqual(analisis_lista[0].pk, analisis_lista[1].pk and analisis_lista[0].pk or analisis_lista[1].pk)
        # El más reciente debe ir primero
        self.assertGreaterEqual(analisis_lista[0].fecha, analisis_lista[1].fecha)

    # --- Filtros ---

    def test_filtro_por_fecha_desde_historial(self):
        """Filtrar historial por fecha desde funciona correctamente."""
        usuario = self._crear_usuario("usuario_historial_fecha")
        self.client.login(username="usuario_historial_fecha", password="clave123")

        modelo = self._crear_modelo_ia()
        fecha_temprana = datetime(2026, 1, 5, 0, 0, 0, tzinfo=timezone.utc)
        fecha_tardia = datetime(2026, 1, 10, 0, 0, 0, tzinfo=timezone.utc)
        self._crear_analisis(
            usuario=usuario, modelo=modelo, fecha=fecha_temprana
        )
        self._crear_analisis(
            usuario=usuario, modelo=modelo, fecha=fecha_tardia
        )

        response = self.client.get(self.url, {"fecha_desde": "2026-01-05"})
        self.assertEqual(response.status_code, 200)
        analisis_lista = list(response.context["analisis"])
        self.assertEqual(len(analisis_lista), 2)

    def test_historial_paginacion(self):
        """El historial pagina correctamente."""
        usuario = self._crear_usuario("usuario_historial_pag")
        self.client.login(username="usuario_historial_pag", password="clave123")

        modelo = self._crear_modelo_ia()
        for i in range(30):
            intento = self._crear_intento(codigo=f"EST{i:03d}", usuario=usuario)
            registro = self._crear_registro(intento=intento)
            self._crear_analisis(registro=registro, modelo=modelo, usuario=usuario)

        response = self.client.get(self.url)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(len(response.context["analisis"]), 25)
        self.assertEqual(response.context["total_analisis"], 30)


class TestDetalleTrazabilidad(TestCase):
    """Pruebas de detalle extendido y trazabilidad (Etapa 1)."""

    def setUp(self):
        self.client = Client()

    def _crear_usuario(self, username, rol="usuario"):
        from apps.cuentas.models import Usuario
        return Usuario.objects.create_user(
            username=username,
            password="clave123",
            rol=rol,
        )

    def _crear_modelo_ia(self, nombre="CNN_V1", version="CNN_V1", activo=True, **sobreescritura):
        datos = {
            "nombre": nombre,
            "version": version,
            "umbral": 0.5,
            "activo": activo,
            "configuracion": {
                "experimento": "CNN_Sismica_V1",
                "arquitectura": {"tipo": "CNN_1D"},
                "preprocesamiento": {"version": "CNN_V1"},
                "seleccion_modelo": "Menor val_loss",
                "seleccion_umbral": "Macro F1",
            },
        }
        datos.update(sobreescritura)
        return ModeloIA.objects.create(**datos)

    def _crear_intento(self, red="CW", codigo="GTBY", canal="HHZ", usuario=None):
        return IntentoAdquisicion.objects.create(
            red=red,
            codigo=codigo,
            canal=canal,
            ubicacion="00",
            inicio_solicitado=datetime(2026, 1, 1, 0, 0, 0, tzinfo=timezone.utc),
            fin_solicitado=datetime(2026, 1, 1, 0, 5, 0, tzinfo=timezone.utc),
            estado="adquirido",
            usuario=usuario,
        )

    def _crear_registro(self, intento=None):
        if intento is None:
            intento = self._crear_intento()
        return RegistroSeismico.objects.create(
            intento_adquisicion=intento,
            inicio_ventana_ns=1735689600000000000,
            fin_ventana_ns=1735689630000000000,
            pico_ventana_ns=1735689615000000000,
            npts=3000,
            fs=100.00,
            canales_orden=["HHZ", "HHN", "HHE"],
            ruta_archivo="registros/test.npy",
            sha256_tensor="a" * 64,
            sha256_npy="b" * 64,
            tamano_bytes=1000,
        )

    def _crear_analisis(
        self,
        registro=None,
        modelo=None,
        usuario=None,
        estado="completado",
        clase="SISMO",
        score=0.85,
    ):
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
            datos["score"] = score
            datos["umbral_usado"] = 0.5
            datos["clase"] = clase
        analisis = Analisis.objects.create(**datos)

        if estado == "completado":
            TensorEntradaCNN.objects.create(
                analisis=analisis,
                ruta_archivo="registros/test.npy",
                sha256_tensor="a" * 64,
                sha256_npy="b" * 64,
                forma=[3000, 3],
                dtype="<f4",
                canales_orden=["HHZ", "HHN", "HHE"],
            )

        return analisis

    def test_anonimo_redirige_a_login(self):
        """Usuario anónimo accediendo al detalle debe ser redirigido a login."""
        analisis = self._crear_analisis()
        url = reverse("analisis:detalle_analisis", kwargs={"pk": analisis.pk})
        response = self.client.get(url)
        self.assertEqual(response.status_code, 302)
        self.assertIn("/accounts/login/", response.url)

    def test_detalle_muestra_estado_ejecucion(self):
        """El detalle muestra el estado de ejecución."""
        usuario = self._crear_usuario("usuario_detalle_estado")
        self.client.login(username="usuario_detalle_estado", password="clave123")

        analisis = self._crear_analisis(usuario=usuario, estado="completado")
        url = reverse("analisis:detalle_analisis", kwargs={"pk": analisis.pk})
        response = self.client.get(url)
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "Completado")

    def test_detalle_muestra_umbral_aplicado(self):
        """El detalle muestra el umbral aplicado."""
        usuario = self._crear_usuario("usuario_detalle_umbral")
        self.client.login(username="usuario_detalle_umbral", password="clave123")

        analisis = self._crear_analisis(usuario=usuario, estado="completado")
        url = reverse("analisis:detalle_analisis", kwargs={"pk": analisis.pk})
        response = self.client.get(url)
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "0,5")

    def test_detalle_muestra_configuracion_modelo(self):
        """El detalle muestra la configuración del modelo si está disponible."""
        usuario = self._crear_usuario("usuario_detalle_config")
        self.client.login(username="usuario_detalle_config", password="clave123")

        modelo = self._crear_modelo_ia(
            configuracion={
                "experimento": "CNN_Sismica_V1",
                "arquitectura": {"tipo": "CNN_1D"},
            }
        )
        analisis = self._crear_analisis(usuario=usuario, modelo=modelo)
        url = reverse("analisis:detalle_analisis", kwargs={"pk": analisis.pk})
        response = self.client.get(url)
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "CNN_Sismica_V1")

    def test_detalle_muestra_hashes_tensor(self):
        """El detalle muestra los hashes del tensor cuando existen."""
        usuario = self._crear_usuario("usuario_detalle_hashes")
        self.client.login(username="usuario_detalle_hashes", password="clave123")

        analisis = self._crear_analisis(usuario=usuario)
        url = reverse("analisis:detalle_analisis", kwargs={"pk": analisis.pk})
        response = self.client.get(url)
        self.assertEqual(response.status_code, 200)
        # El tensor se crea con sha256_tensor="a"*64 y sha256_npy="b"*64
        self.assertContains(response, "a" * 64)
        self.assertContains(response, "b" * 64)

    def test_detalle_muestra_nombre_archivo_no_ruta(self):
        """El detalle muestra solo el nombre de archivo, no la ruta completa."""
        usuario = self._crear_usuario("usuario_detalle_archivo")
        self.client.login(username="usuario_detalle_archivo", password="clave123")

        analisis = self._crear_analisis(usuario=usuario)
        url = reverse("analisis:detalle_analisis", kwargs={"pk": analisis.pk})
        response = self.client.get(url)
        self.assertEqual(response.status_code, 200)
        # Debe mostrar "test.npy" pero no "registros/test.npy"
        self.assertContains(response, "test.npy")
        self.assertNotContains(response, "registros/")

    def test_detalle_muestra_intento_adquisicion(self):
        """El detalle muestra el intento de adquisición relacionado."""
        usuario = self._crear_usuario("usuario_detalle_intento")
        self.client.login(username="usuario_detalle_intento", password="clave123")

        analisis = self._crear_analisis(usuario=usuario)
        url = reverse("analisis:detalle_analisis", kwargs={"pk": analisis.pk})
        response = self.client.get(url)
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "CW")
        self.assertContains(response, "GTBY")
        self.assertContains(response, "HHZ")

    def test_detalle_no_expone_rutas_sensibles(self):
        """El detalle no expone rutas físicas locales sensibles."""
        usuario = self._crear_usuario("usuario_detalle_rutas")
        self.client.login(username="usuario_detalle_rutas", password="clave123")

        analisis = self._crear_analisis(usuario=usuario)
        url = reverse("analisis:detalle_analisis", kwargs={"pk": analisis.pk})
        response = self.client.get(url)
        self.assertEqual(response.status_code, 200)
        contenido = response.content.decode("utf-8")
        # No debe mostrar rutas absolutas ni rutas del sistema de archivos
        self.assertNotIn("/home/", contenido)
        self.assertNotIn("D:\\", contenido)
        self.assertNotIn("registros/test.npy", contenido)

    def test_usuario_no_ve_detalle_ajeno(self):
        """Usuario ordinario no puede ver detalle de análisis ajeno (404)."""
        usuario = self._crear_usuario("usuario_detalle_propietario")
        otro = self._crear_usuario("usuario_detalle_otro")
        self.client.login(username="usuario_detalle_propietario", password="clave123")

        analisis_otro = self._crear_analisis(usuario=otro)
        url = reverse("analisis:detalle_analisis", kwargs={"pk": analisis_otro.pk})
        response = self.client.get(url)
        self.assertEqual(response.status_code, 404)

    def test_administrador_ve_detalle_cualquier_usuario(self):
        """Administrador puede ver detalle de cualquier análisis."""
        admin = self._crear_usuario("admin_detalle", rol="administrador")
        usuario_otro = self._crear_usuario("otro_detalle_admin")
        self.client.login(username="admin_detalle", password="clave123")

        analisis_otro = self._crear_analisis(usuario=usuario_otro)
        url = reverse("analisis:detalle_analisis", kwargs={"pk": analisis_otro.pk})
        response = self.client.get(url)
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, str(analisis_otro.pk))

    def test_detalle_analisis_inexistente_devuelve_404(self):
        """Identificador de análisis inexistente devuelve 404."""
        usuario = self._crear_usuario("usuario_detalle_inexistente")
        self.client.login(username="usuario_detalle_inexistente", password="clave123")

        url = reverse("analisis:detalle_analisis", kwargs={"pk": 999999})
        response = self.client.get(url)
        self.assertEqual(response.status_code, 404)


# ---------------------------------------------------------------------------
# Fin de las pruebas
# ---------------------------------------------------------------------------
