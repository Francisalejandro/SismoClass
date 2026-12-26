from datetime import datetime, timezone
from unittest.mock import patch

from django.core.exceptions import ValidationError
from django.db import IntegrityError, connection
from django.db.models.functions import Trim
from django.test import SimpleTestCase, TestCase

from apps.catalogo.models import Estacion


# ---------------------------------------------------------------------------
# GRUPO A — Validaciones en memoria (no requieren persistencia ni base de datos)
# ---------------------------------------------------------------------------

class TestEstacionMemoria(SimpleTestCase):
    """Pruebas que no persisten en la base de datos.

    Solo instancian el modelo y comprueban metadatos, representación y
    valores por defecto. No ejecutan consultas SQL.
    """

    def test_str_representa_red_y_codigo(self):
        estacion = Estacion(red="CW", codigo="GTBY")
        self.assertEqual(str(estacion), "CW - GTBY")

    def test_str_conserva_mayusculas_y_minusculas_exactas(self):
        estacion = Estacion(red="Cw", codigo="GtBy")
        self.assertEqual(str(estacion), "Cw - GtBy")

    def test_activa_valor_por_defecto_verdadero(self):
        estacion = Estacion(red="CW", codigo="GTBY")
        self.assertIs(estacion.activa, True)

    def test_campos_opcionales_aceptan_none(self):
        estacion = Estacion(
            red="CW",
            codigo="GTBY",
            nombre=None,
            latitud=None,
            longitud=None,
            elevacion=None,
        )
        self.assertIsNone(estacion.nombre)
        self.assertIsNone(estacion.latitud)
        self.assertIsNone(estacion.longitud)
        self.assertIsNone(estacion.elevacion)

    def test_campos_opcionales_pueden_omitirse(self):
        estacion = Estacion(red="CW", codigo="GTBY")
        self.assertIsNone(estacion.nombre)
        self.assertIsNone(estacion.latitud)
        self.assertIsNone(estacion.longitud)
        self.assertIsNone(estacion.elevacion)


# ---------------------------------------------------------------------------
# GRUPO B — Pruebas de modelo con base de datos
# ---------------------------------------------------------------------------

class TestEstacionBD(TestCase):
    """Pruebas que requieren persistencia en base de datos.

    Se ejecutan contra la base de pruebas configurada. Requieren que el
    entorno de pruebas disponga de una base de datos usable (SQLite para
    pruebas rápidas de lógica, PostgreSQL real para restricciones).
    """

    def test_crear_estacion_con_coordenadas(self):
        estacion = Estacion.objects.create(
            red="CW",
            codigo="GTBY",
            nombre="Güitara",
            latitud=1.234567,
            longitud=-78.901234,
            elevacion=1234.56,
            activa=True,
        )
        self.assertIsNotNone(estacion.pk)
        self.assertEqual(str(estacion), "CW - GTBY")
        self.assertEqual(estacion.latitud, 1.234567)
        self.assertEqual(estacion.longitud, -78.901234)
        self.assertEqual(estacion.elevacion, 1234.56)

    def test_crear_estacion_sin_coordenadas(self):
        estacion = Estacion.objects.create(
            red="CW",
            codigo="GTBY2",
            nombre="Sin coordenadas",
        )
        self.assertIsNotNone(estacion.pk)
        self.assertIsNone(estacion.latitud)
        self.assertIsNone(estacion.longitud)
        self.assertIsNone(estacion.elevacion)
        self.assertIs(estacion.activa, True)

    def test_fecha_alta_y_actualizacion_se_asignan_automaticamente(self):
        estacion = Estacion.objects.create(red="CW", codigo="GTBY3")
        self.assertIsNotNone(estacion.fecha_alta)
        self.assertIsNotNone(estacion.fecha_actualizacion)

    @patch("django.utils.timezone.now")
    def test_fecha_actualizacion_actualiza_deterministamente(self, mock_now):
        """Actualización determinista con instantes controlados por mock.

        No depende del reloj real, esperas ni microsegundos.
        """
        instante_creacion = datetime(2026, 1, 1, 12, 0, 0, tzinfo=timezone.utc)
        instante_actualizacion = datetime(2026, 1, 1, 12, 0, 1, tzinfo=timezone.utc)

        with patch("django.utils.timezone.now", return_value=instante_creacion):
            estacion = Estacion.objects.create(red="CW", codigo="GTBY4")
            self.assertEqual(estacion.fecha_alta, instante_creacion)
            self.assertEqual(estacion.fecha_actualizacion, instante_creacion)

        estacion.nombre = "Nombre modificado"
        with patch("django.utils.timezone.now", return_value=instante_actualizacion):
            estacion.save()

        estacion.refresh_from_db()
        self.assertEqual(estacion.fecha_actualizacion, instante_actualizacion)
        self.assertEqual(estacion.fecha_alta, instante_creacion)
        self.assertNotEqual(estacion.fecha_actualizacion, estacion.fecha_alta)

    def test_fecha_alta_no_cambia_después_de_save(self):
        estacion = Estacion.objects.create(red="CW", codigo="GTBY5")
        fecha_alta_inicial = estacion.fecha_alta
        estacion.nombre = "Otro nombre"
        estacion.save()
        estacion.refresh_from_db()
        self.assertEqual(estacion.fecha_alta, fecha_alta_inicial)


# ---------------------------------------------------------------------------
# GRUPO C — Restricciones en PostgreSQL real
# ---------------------------------------------------------------------------

class TestEstacionRestriccionesPostgreSQL(TestCase):
    """Pruebas de restricciones que requieren PostgreSQL real.

    Verifican errores reales del motor (IntegrityError), no solo
    full_clean(). Requieren una base de pruebas PostgreSQL ya provista;
    si no existe, quedan bloqueadas (ver informe de entrega).
    """

    databases = {"default"}

    def test_duplicado_red_codigo_rechazado(self):
        Estacion.objects.create(red="CW", codigo="GTBY")
        with self.assertRaises(IntegrityError):
            Estacion.objects.create(red="CW", codigo="GTBY")

    def test_codigo_con_case_diferente_coexiste(self):
        Estacion.objects.create(red="CW", codigo="CW")
        estacion = Estacion.objects.create(red="CW", codigo="cw")
        self.assertIsNotNone(estacion.pk)
        self.assertEqual(str(estacion), "CW - cw")

    def test_red_vacio_rechazado(self):
        with self.assertRaises(IntegrityError):
            Estacion.objects.create(red="", codigo="VACIO")

    def test_codigo_vacio_rechazado(self):
        with self.assertRaises(IntegrityError):
            Estacion.objects.create(red="VACIO", codigo="")

    def test_red_con_espacio_inicial_rechazado(self):
        with self.assertRaises(IntegrityError):
            Estacion.objects.create(red=" CW", codigo="ESPACIO")

    def test_codigo_con_espacio_final_rechazado(self):
        with self.assertRaises(IntegrityError):
            Estacion.objects.create(red="ESPACIO", codigo="GTBY ")

    def test_solo_latitud_sin_longitud_rechazado(self):
        with self.assertRaises(IntegrityError):
            Estacion.objects.create(red="CW", codigo="PARCIAL", latitud=1.0)

    def test_solo_longitud_sin_latitud_rechazado(self):
        with self.assertRaises(IntegrityError):
            Estacion.objects.create(red="CW", codigo="PARCIAL2", longitud=1.0)

    def test_latitud_fuera_de_rango_rechazado(self):
        with self.assertRaises(IntegrityError):
            Estacion.objects.create(
                red="CW", codigo="RANGO1", latitud=90.000001, longitud=0.0
            )

    def test_longitud_fuera_de_rango_rechazado(self):
        with self.assertRaises(IntegrityError):
            Estacion.objects.create(
                red="CW", codigo="RANGO2", latitud=0.0, longitud=180.000001
            )

    def test_limites_geograficos_validos_aceptados(self):
        estacion = Estacion.objects.create(
            red="CW", codigo="LIMITE", latitud=90.000000, longitud=180.000000
        )
        self.assertIsNotNone(estacion.pk)
        estacion2 = Estacion.objects.create(
            red="CW", codigo="LIMITE2", latitud=-90.000000, longitud=-180.000000
        )
        self.assertIsNotNone(estacion2.pk)

    def test_campo_obligatorio_red_nulo_rechazado(self):
        with self.assertRaises(IntegrityError):
            Estacion.objects.create(red=None, codigo="NULO")

    def test_campo_obligatorio_codigo_nulo_rechazado(self):
        with self.assertRaises(IntegrityError):
            Estacion.objects.create(codigo=None, red="NULO")
