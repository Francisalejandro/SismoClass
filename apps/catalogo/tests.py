from datetime import datetime, timezone
from unittest.mock import patch

from django.core.exceptions import ValidationError
from django.db import IntegrityError, connection
from django.db.models.functions import Trim
from django.test import Client, SimpleTestCase, TestCase
from django.urls import reverse

from apps.adquisicion.models import IntentoAdquisicion
from apps.catalogo.forms import ConsultaEstacionesForm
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


# ---------------------------------------------------------------------------
# GRUPO D — Pruebas de consulta de estaciones (Subbloque 5.6.1)
# ---------------------------------------------------------------------------

class TestConsultaEstaciones(TestCase):
    """Pruebas de la vista de consulta de estaciones (Subbloque 5.6.1).

    Todas las pruebas se ejecutan contra sismodetect_test.
    Nunca contra sismodetect (desarrollo).
    """

    def setUp(self):
        self.client = Client()
        self.url = "/mapa/consultas/"

    def _crear_estacion(self, **sobreescritura):
        datos = {
            "red": "CW",
            "codigo": "GTBY",
            "nombre": "Estación de prueba",
            "latitud": 1.234567,
            "longitud": -78.901234,
            "elevacion": 100.00,
            "activa": True,
        }
        datos.update(sobreescritura)
        return Estacion.objects.create(**datos)

    # --- Acceso y autenticación ---

    def test_get_consulta_anonimo_redirige_a_login(self):
        """Usuario anónimo accediendo a /catalogo/consultas/ debe ser redirigido a login."""
        response = self.client.get(self.url)
        self.assertEqual(response.status_code, 302)
        self.assertIn("/accounts/login/", response.url)

    def test_get_consulta_autenticado_retorna_200(self):
        """Usuario autenticado accede correctamente a la consulta de estaciones."""
        from django.contrib.auth import get_user_model
        User = get_user_model()
        User.objects.create_user(username="usuario_prueba", password="clave123")
        self.client.login(username="usuario_prueba", password="clave123")

        response = self.client.get(self.url)
        self.assertEqual(response.status_code, 200)
        self.assertTemplateUsed(response, "catalogo/consulta_estaciones.html")

    def test_consulta_muestra_formulario_filtros(self):
        """La página de consulta muestra el formulario de filtros."""
        from django.contrib.auth import get_user_model
        User = get_user_model()
        User.objects.create_user(username="usuario_filtro", password="clave123")
        self.client.login(username="usuario_filtro", password="clave123")

        response = self.client.get(self.url)
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "Red")
        self.assertContains(response, "Código")
        self.assertContains(response, "Nombre")
        self.assertContains(response, "Estado")
        self.assertContains(response, "Coordenadas")

    # --- Estaciones vacías ---

    def test_consulta_sin_estaciones_muestra_estado_vacio(self):
        """Sin estaciones, la consulta muestra estado vacío sin errores."""
        from django.contrib.auth import get_user_model
        User = get_user_model()
        User.objects.create_user(username="usuario_vacio", password="clave123")
        self.client.login(username="usuario_vacio", password="clave123")

        response = self.client.get(self.url)
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "No se encontraron estaciones")

    # --- Registro de estaciones no se modifica ---

    def test_consulta_no_modifica_estaciones(self):
        """Consultar estaciones no crea ni modifica registros."""
        from django.contrib.auth import get_user_model
        from decimal import Decimal
        User = get_user_model()
        User.objects.create_user(username="usuario_no_modificar", password="clave123")
        self.client.login(username="usuario_no_modificar", password="clave123")

        estacion_antes = Estacion.objects.create(
            red="CW", codigo="GTBY", nombre="Estación original",
            latitud=Decimal("1.234567"), longitud=Decimal("-78.901234"), activa=True,
        )

        self.client.get(self.url)

        estacion_despues = Estacion.objects.get(pk=estacion_antes.pk)
        self.assertEqual(estacion_despues.nombre, estacion_antes.nombre)
        self.assertEqual(
            estacion_despues.latitud, estacion_antes.latitud
        )
        self.assertEqual(
            estacion_despues.longitud, estacion_antes.longitud
        )
        self.assertEqual(estacion_despues.activa, estacion_antes.activa)

    # --- Filtros ---

    def test_filtro_por_red(self):
        """Filtrar por red muestra solo estaciones de esa red."""
        from django.contrib.auth import get_user_model
        User = get_user_model()
        User.objects.create_user(username="usuario_filtro_red", password="clave123")
        self.client.login(username="usuario_filtro_red", password="clave123")

        Estacion.objects.create(red="CW", codigo="GTBY", nombre="Estación CW", activa=True)
        Estacion.objects.create(red="IU", codigo="ANMO", nombre="Estación IU", activa=True)

        response = self.client.get(self.url, {"red": "CW"})
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "GTBY")
        self.assertNotContains(response, "ANMO")

    def test_filtro_por_codigo(self):
        """Filtrar por código muestra solo estaciones con ese código."""
        from django.contrib.auth import get_user_model
        User = get_user_model()
        User.objects.create_user(username="usuario_filtro_codigo", password="clave123")
        self.client.login(username="usuario_filtro_codigo", password="clave123")

        Estacion.objects.create(red="CW", codigo="GTBY", nombre="Estación GTBY", activa=True)
        Estacion.objects.create(red="CW", codigo="ANMO", nombre="Estación ANMO", activa=True)

        response = self.client.get(self.url, {"codigo": "GTBY"})
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "GTBY")
        self.assertNotContains(response, "ANMO")

    def test_busqueda_por_nombre(self):
        """Buscar por nombre muestra estaciones que contienen ese texto."""
        from django.contrib.auth import get_user_model
        User = get_user_model()
        User.objects.create_user(username="usuario_busqueda", password="clave123")
        self.client.login(username="usuario_busqueda", password="clave123")

        Estacion.objects.create(red="CW", codigo="GTBY", nombre="Santiago de Cuba", activa=True)
        Estacion.objects.create(red="CW", codigo="ANMO", nombre="Albuquerque", activa=True)

        response = self.client.get(self.url, {"nombre": "Santiago"})
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "Santiago de Cuba")
        self.assertNotContains(response, "Albuquerque")

    def test_filtro_por_estado_activo(self):
        """Filtrar por estado activo muestra solo estaciones activas."""
        from django.contrib.auth import get_user_model
        User = get_user_model()
        User.objects.create_user(username="usuario_estado_activo", password="clave123")
        self.client.login(username="usuario_estado_activo", password="clave123")

        Estacion.objects.create(red="CW", codigo="GTBY", nombre="Activa", activa=True)
        Estacion.objects.create(red="CW", codigo="ANMO", nombre="Inactiva", activa=False)

        response = self.client.get(self.url, {"activa": "true"})
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "GTBY")
        self.assertNotContains(response, "ANMO")

    def test_filtro_por_estado_inactivo(self):
        """Filtrar por estado inactivo muestra solo estaciones inactivas."""
        from django.contrib.auth import get_user_model
        User = get_user_model()
        User.objects.create_user(username="usuario_estado_inactivo", password="clave123")
        self.client.login(username="usuario_estado_inactivo", password="clave123")

        Estacion.objects.create(red="CW", codigo="GTBY", nombre="Activa", activa=True)
        Estacion.objects.create(red="CW", codigo="ANMO", nombre="Inactiva", activa=False)

        response = self.client.get(self.url, {"activa": "false"})
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "ANMO")
        self.assertNotContains(response, "GTBY")

    def test_filtro_por_coordenadas_disponibles(self):
        """Filtrar por coordenadas disponibles muestra solo estaciones con latitud y longitud."""
        from django.contrib.auth import get_user_model
        User = get_user_model()
        User.objects.create_user(username="usuario_coordenadas", password="clave123")
        self.client.login(username="usuario_coordenadas", password="clave123")

        Estacion.objects.create(red="CW", codigo="GTBY", nombre="Con coordenadas",
                                latitud=1.234567, longitud=-78.901234, activa=True)
        Estacion.objects.create(red="CW", codigo="ANMO", nombre="Sin coordenadas",
                                latitud=None, longitud=None, activa=True)

        response = self.client.get(self.url, {"con_coordenadas": "true"})
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "GTBY")
        self.assertNotContains(response, "ANMO")

    def test_filtro_por_sin_coordenadas(self):
        """Filtrar por sin coordenadas muestra solo estaciones sin latitud ni longitud."""
        from django.contrib.auth import get_user_model
        User = get_user_model()
        User.objects.create_user(username="usuario_sin_coordenadas", password="clave123")
        self.client.login(username="usuario_sin_coordenadas", password="clave123")

        Estacion.objects.create(red="CW", codigo="GTBY", nombre="Con coordenadas",
                                latitud=1.234567, longitud=-78.901234, activa=True)
        Estacion.objects.create(red="CW", codigo="ANMO", nombre="Sin coordenadas",
                                latitud=None, longitud=None, activa=True)

        response = self.client.get(self.url, {"con_coordenadas": "false"})
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "ANMO")
        self.assertNotContains(response, "GTBY")

    # --- Combinación de filtros ---

    def test_combinacion_de_filtros(self):
        """Combinar múltiples filtros muestra solo estaciones que cumplen todos."""
        from django.contrib.auth import get_user_model
        User = get_user_model()
        User.objects.create_user(username="usuario_combinacion", password="clave123")
        self.client.login(username="usuario_combinacion", password="clave123")

        Estacion.objects.create(red="CW", codigo="GTBY", nombre="Santiago",
                                latitud=1.234567, longitud=-78.901234, activa=True)
        Estacion.objects.create(red="CW", codigo="ANMO", nombre="Albuquerque",
                                latitud=2.345678, longitud=-79.123456, activa=True)
        Estacion.objects.create(red="IU", codigo="ANMO", nombre="Otra Albuquerque",
                                latitud=3.456789, longitud=-80.123456, activa=False)

        response = self.client.get(self.url, {
            "red": "CW",
            "activa": "true",
            "con_coordenadas": "true",
        })
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "GTBY")
        self.assertContains(response, "ANMO")
        self.assertNotContains(response, "Otra Albuquerque")

    # --- Paginación ---

    def test_paginacion_muestra_25_registros(self):
        """La paginación muestra 25 estaciones por página."""
        from django.contrib.auth import get_user_model
        User = get_user_model()
        User.objects.create_user(username="usuario_paginacion", password="clave123")
        self.client.login(username="usuario_paginacion", password="clave123")

        for i in range(30):
            Estacion.objects.create(
                red="CW", codigo=f"EST{i:03d}", nombre=f"Estación {i:03d}",
                latitud=1.0 + i * 0.001, longitud=-78.0 + i * 0.001, activa=True,
            )

        response = self.client.get(self.url)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(len(response.context["estaciones"]), 25)
        self.assertEqual(response.context["total_estaciones"], 30)

    def test_paginacion_pagina_inexistente(self):
        """Página inexistente muestra la última página disponible."""
        from django.contrib.auth import get_user_model
        User = get_user_model()
        User.objects.create_user(username="usuario_pagina", password="clave123")
        self.client.login(username="usuario_pagina", password="clave123")

        for i in range(5):
            Estacion.objects.create(
                red="CW", codigo=f"EST{i:03d}", nombre=f"Estación {i:03d}",
                latitud=1.0 + i * 0.001, longitud=-78.0 + i * 0.001, activa=True,
            )

        response = self.client.get(self.url, {"page": 999})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.context["page_obj"].number, 1)

    def test_paginacion_mantiene_filtros(self):
        """Al cambiar de página se mantienen los filtros aplicados."""
        from django.contrib.auth import get_user_model
        User = get_user_model()
        User.objects.create_user(username="usuario_paginacion_filtro", password="clave123")
        self.client.login(username="usuario_paginacion_filtro", password="clave123")

        for i in range(30):
            Estacion.objects.create(
                red="CW", codigo=f"CW{i:03d}", nombre=f"Estación CW {i:03d}",
                latitud=1.0 + i * 0.001, longitud=-78.0 + i * 0.001, activa=True,
            )
        Estacion.objects.create(
            red="IU", codigo="ANMO001", nombre="Estación IU",
            latitud=2.0, longitud=-79.0, activa=True,
        )

        response = self.client.get(self.url, {"red": "CW", "page": 2})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.context["page_obj"].number, 2)
        # Todas las estaciones de la página 2 deben ser de red CW
        for estacion in response.context["estaciones"]:
            self.assertEqual(estacion.red, "CW")

    # ---------------------------------------------------------------------------
    # Pruebas del selector de redes (ConsultaEstacionesForm)
    # ---------------------------------------------------------------------------

    def test_opciones_red_provienen_de_estaciones(self):
        """_opciones_red incluye redes de estaciones existentes."""
        from apps.catalogo.forms import _opciones_red

        Estacion.objects.create(
            red="CW", codigo="GTBY", nombre="Guantánamo",
            latitud=2.0, longitud=-78.0, activa=True,
        )
        Estacion.objects.create(
            red="IU", codigo="ANMO", nombre="Otra red",
            latitud=3.0, longitud=-79.0, activa=True,
        )

        opciones = _opciones_red()
        codigos = {op[0] for op in opciones}
        self.assertIn("CW", codigos)
        self.assertIn("IU", codigos)

    def test_opciones_red_incluye_intentos_adquisicion(self):
        """_opciones_red incluye redes de intentos propios de adquisición."""
        from apps.catalogo.forms import _opciones_red
        from apps.adquisicion.models import IntentoAdquisicion
        from apps.cuentas.models import Usuario

        usuario = Usuario.objects.create_user(
            username="usuario_red_intentos_catalogo",
            password="clave123",
        )
        # Crear intento propio con red que no tiene estación
        IntentoAdquisicion.objects.create(
            red="II", codigo="ANMO", canal="BHZ", ubicacion="00",
            inicio_solicitado=datetime(2026, 1, 1, 0, 0, 0, tzinfo=timezone.utc),
            fin_solicitado=datetime(2026, 1, 1, 1, 0, 0, tzinfo=timezone.utc),
            estado="adquirido",
            usuario=usuario,
        )

        opciones = _opciones_red(usuario=usuario)
        codigos = {op[0] for op in opciones}
        self.assertIn("II", codigos)

    def test_opciones_red_no_incluye_valores_ficticios(self):
        """_opciones_red no genera redes ficticias."""
        from apps.catalogo.forms import _opciones_red

        opciones = _opciones_red()
        # Si no hay estaciones ni intentos, debe estar vacío (salvo "Todas")
        if not Estacion.objects.exists():
            from apps.adquisicion.models import IntentoAdquisicion
            if not IntentoAdquisicion.objects.exists():
                self.assertEqual(len(opciones), 0)

    def test_formulario_red_tiene_opcion_todas(self):
        """El formulario siempre incluye la opción 'Todas' para red."""
        form = ConsultaEstacionesForm()
        red_choices = dict(form.fields["red"].choices)
        self.assertIn("", red_choices)
        self.assertEqual(red_choices[""], "Todas")

    def test_formulario_red_valida_opcion_no_listada(self):
        """El formulario rechaza un valor de red que no está en las opciones."""
        from apps.catalogo.forms import _opciones_red

        # Crear una estación para tener al menos una opción
        Estacion.objects.create(
            red="CW", codigo="GTBY", nombre="Guantánamo",
            latitud=2.0, longitud=-78.0, activa=True,
        )

        form = ConsultaEstacionesForm({"red": "XX_INEEXISTENTE"})
        self.assertFalse(form.is_valid())
        self.assertIn("red", form.errors)

    def test_consulta_estaciones_muestra_selector_red(self):
        """La vista de consulta muestra el selector de red con opciones."""
        from django.contrib.auth import get_user_model
        User = get_user_model()
        User.objects.create_user(username="usuario_selector_red", password="clave123")
        self.client.login(username="usuario_selector_red", password="clave123")

        Estacion.objects.create(
            red="CW", codigo="GTBY", nombre="Guantánamo",
            latitud=2.0, longitud=-78.0, activa=True,
        )

        response = self.client.get(self.url)
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, 'name="red"')
        self.assertContains(response, "CW")



# ---------------------------------------------------------------------------
# GRUPO D — Pruebas de consulta de intentos de adquisición (Subbloque 5.6.2)
# ---------------------------------------------------------------------------

class TestConsultaIntentos(TestCase):
    """Pruebas de la consulta de intentos de adquisición (Subbloque 5.6.2).

    Todas las pruebas se ejecutan contra sismodetect_test.
    Nunca contra sismodetect (desarrollo).
    """

    def setUp(self):
        self.client = Client()
        self.url = reverse("adquisicion:consulta_intentos")

    def _crear_intento(self, **sobreescritura):
        datos = {
            "red": "CW",
            "codigo": "GTBY",
            "canal": "HHZ",
            "ubicacion": "00",
            "inicio_solicitado": datetime(2026, 1, 1, 0, 0, 0, tzinfo=timezone.utc),
            "fin_solicitado": datetime(2026, 1, 1, 1, 0, 0, tzinfo=timezone.utc),
            "estado": "creado",
        }
        datos.update(sobreescritura)
        return IntentoAdquisicion.objects.create(**datos)

    # --- Autenticación y permisos ---

    def test_anonimo_redirige_a_login(self):
        """Usuario anónimo accediendo a /mapa/consultas/ debe ser redirigido a login."""
        response = self.client.get(self.url)
        self.assertEqual(response.status_code, 302)
        self.assertIn("/accounts/login/", response.url)

    def test_usuario_autenticado_accede(self):
        """Usuario autenticado accede correctamente a la consulta de intentos."""
        from django.contrib.auth import get_user_model
        User = get_user_model()
        User.objects.create_user(username="usuario_prueba", password="clave123")
        self.client.login(username="usuario_prueba", password="clave123")

        response = self.client.get(self.url)
        self.assertEqual(response.status_code, 200)
        self.assertTemplateUsed(response, "adquisicion/consulta_intentos.html")

    def test_administrador_accede(self):
        """Administrador accede correctamente a la consulta de intentos."""
        from django.contrib.auth import get_user_model
        User = get_user_model()
        User.objects.create_user(username="admin", password="clave123", is_superuser=True, rol="administrador")
        self.client.login(username="admin", password="clave123")

        response = self.client.get(self.url)
        self.assertEqual(response.status_code, 200)

    def test_usuario_no_ve_intentos_ajenos(self):
        """Usuario ordinario no puede ver intentos de otros usuarios."""
        from django.contrib.auth import get_user_model
        User = get_user_model()
        usuario_otro = User.objects.create_user(username="otro", password="clave123")
        usuario_actual = User.objects.create_user(username="actual", password="clave123")
        self.client.login(username="actual", password="clave123")

        IntentoAdquisicion.objects.create(
            red="CW", codigo="GTBY", canal="HHZ",
            inicio_solicitado=datetime(2026, 1, 1, 0, 0, 0, tzinfo=timezone.utc),
            fin_solicitado=datetime(2026, 1, 1, 0, 5, 0, tzinfo=timezone.utc),
            estado="creado",
            usuario=usuario_otro,
        )
        IntentoAdquisicion.objects.create(
            red="CW", codigo="ANMO", canal="HHZ",
            inicio_solicitado=datetime(2026, 1, 1, 0, 0, 0, tzinfo=timezone.utc),
            fin_solicitado=datetime(2026, 1, 1, 0, 5, 0, tzinfo=timezone.utc),
            estado="creado",
            usuario=usuario_actual,
        )

        response = self.client.get(self.url)
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "ANMO")
        self.assertNotContains(response, "GTBY")

    def test_usuario_no_ve_intentos_sin_usuario(self):
        """Usuario ordinario no ve intentos con usuario=NULL."""
        from django.contrib.auth import get_user_model
        User = get_user_model()
        User.objects.create_user(username="usuario_sin_usuario", password="clave123")
        self.client.login(username="usuario_sin_usuario", password="clave123")

        IntentoAdquisicion.objects.create(
            red="CW", codigo="GTBY", canal="HHZ",
            inicio_solicitado=datetime(2026, 1, 1, 0, 0, 0, tzinfo=timezone.utc),
            fin_solicitado=datetime(2026, 1, 1, 0, 5, 0, tzinfo=timezone.utc),
            estado="creado",
            usuario=None,
        )

        response = self.client.get(self.url)
        self.assertEqual(response.status_code, 200)
        self.assertNotContains(response, "GTBY")

    def test_administrador_ve_intentos_sin_usuario(self):
        """Administrador puede ver intentos con usuario=NULL."""
        from django.contrib.auth import get_user_model
        User = get_user_model()
        User.objects.create_user(username="admin_sin_usuario", password="clave123", is_superuser=True, rol="administrador")
        self.client.login(username="admin_sin_usuario", password="clave123")

        IntentoAdquisicion.objects.create(
            red="CW", codigo="GTBY", canal="HHZ",
            inicio_solicitado=datetime(2026, 1, 1, 0, 0, 0, tzinfo=timezone.utc),
            fin_solicitado=datetime(2026, 1, 1, 0, 5, 0, tzinfo=timezone.utc),
            estado="creado",
            usuario=None,
        )

        response = self.client.get(self.url)
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "GTBY")

    def test_usuario_no_accede_detalle_ajeno(self):
        """Usuario ordinario no puede abrir el detalle de un intento ajeno."""
        from django.contrib.auth import get_user_model
        User = get_user_model()
        usuario_otro = User.objects.create_user(username="otro_detalle", password="clave123")
        usuario_actual = User.objects.create_user(username="actual_detalle", password="clave123")
        self.client.login(username="actual_detalle", password="clave123")

        intento_otro = IntentoAdquisicion.objects.create(
            red="CW", codigo="GTBY", canal="HHZ",
            inicio_solicitado=datetime(2026, 1, 1, 0, 0, 0, tzinfo=timezone.utc),
            fin_solicitado=datetime(2026, 1, 1, 0, 5, 0, tzinfo=timezone.utc),
            estado="creado",
            usuario=usuario_otro,
        )

        response = self.client.get(reverse("adquisicion:detalle_intento", kwargs={"pk": intento_otro.pk}))
        self.assertEqual(response.status_code, 404)

    def test_administrador_accede_detalle_ajeno(self):
        """Administrador puede abrir el detalle de cualquier intento."""
        from django.contrib.auth import get_user_model
        User = get_user_model()
        usuario_otro = User.objects.create_user(username="otro_detalle_admin", password="clave123")
        admin = User.objects.create_user(username="admin_detalle", password="clave123", is_superuser=True, rol="administrador")
        self.client.login(username="admin_detalle", password="clave123")

        intento_otro = IntentoAdquisicion.objects.create(
            red="CW", codigo="GTBY", canal="HHZ",
            inicio_solicitado=datetime(2026, 1, 1, 0, 0, 0, tzinfo=timezone.utc),
            fin_solicitado=datetime(2026, 1, 1, 0, 5, 0, tzinfo=timezone.utc),
            estado="creado",
            usuario=usuario_otro,
        )

        response = self.client.get(reverse("adquisicion:detalle_intento", kwargs={"pk": intento_otro.pk}))
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "GTBY")

    # --- Filtros ---

    def test_filtro_por_red(self):
        """Filtrar por red muestra solo intentos de esa red."""
        from django.contrib.auth import get_user_model
        User = get_user_model()
        user = User.objects.create_user(username="usuario_filtro_red", password="clave123")
        self.client.login(username="usuario_filtro_red", password="clave123")

        IntentoAdquisicion.objects.create(
            red="CW", codigo="GTBY", canal="HHZ",
            inicio_solicitado=datetime(2026, 1, 1, 0, 0, 0, tzinfo=timezone.utc),
            fin_solicitado=datetime(2026, 1, 1, 0, 5, 0, tzinfo=timezone.utc),
            estado="creado", usuario=user,
        )
        IntentoAdquisicion.objects.create(
            red="IU", codigo="ANMO", canal="HHZ",
            inicio_solicitado=datetime(2026, 1, 1, 0, 0, 0, tzinfo=timezone.utc),
            fin_solicitado=datetime(2026, 1, 1, 0, 5, 0, tzinfo=timezone.utc),
            estado="creado", usuario=user,
        )

        response = self.client.get(self.url, {"red": "CW"})
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "GTBY")
        self.assertNotContains(response, "ANMO")

    def test_filtro_por_codigo(self):
        """Filtrar por código muestra solo estaciones con ese código."""
        from django.contrib.auth import get_user_model
        User = get_user_model()
        user = User.objects.create_user(username="usuario_filtro_codigo_intentos", password="clave123")
        self.client.login(username="usuario_filtro_codigo_intentos", password="clave123")

        IntentoAdquisicion.objects.create(
            red="CW", codigo="GTBY", canal="HHZ",
            inicio_solicitado=datetime(2026, 1, 1, 0, 0, 0, tzinfo=timezone.utc),
            fin_solicitado=datetime(2026, 1, 1, 0, 5, 0, tzinfo=timezone.utc),
            estado="creado", usuario=user,
        )
        IntentoAdquisicion.objects.create(
            red="CW", codigo="ANMO", canal="HHZ",
            inicio_solicitado=datetime(2026, 1, 1, 0, 0, 0, tzinfo=timezone.utc),
            fin_solicitado=datetime(2026, 1, 1, 0, 5, 0, tzinfo=timezone.utc),
            estado="creado", usuario=user,
        )

        response = self.client.get(self.url, {"codigo": "GTBY"})
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "GTBY")
        self.assertNotContains(response, "ANMO")

    def test_filtro_por_canal(self):
        """Filtrar por canal muestra solo intentos con ese canal."""
        from django.contrib.auth import get_user_model
        User = get_user_model()
        user = User.objects.create_user(username="usuario_filtro_canal", password="clave123")
        self.client.login(username="usuario_filtro_canal", password="clave123")

        IntentoAdquisicion.objects.create(
            red="CW", codigo="GTBY", canal="HHZ",
            inicio_solicitado=datetime(2026, 1, 1, 0, 0, 0, tzinfo=timezone.utc),
            fin_solicitado=datetime(2026, 1, 1, 0, 5, 0, tzinfo=timezone.utc),
            estado="creado", usuario=user,
        )
        IntentoAdquisicion.objects.create(
            red="CW", codigo="ANMO", canal="BHZ",
            inicio_solicitado=datetime(2026, 1, 1, 0, 0, 0, tzinfo=timezone.utc),
            fin_solicitado=datetime(2026, 1, 1, 0, 5, 0, tzinfo=timezone.utc),
            estado="creado", usuario=user,
        )

        response = self.client.get(self.url, {"canal": "HHZ"})
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "GTBY")
        self.assertNotContains(response, "ANMO")

    def test_filtro_por_ubicacion(self):
        """Filtrar por ubicación muestra solo intentos con esa ubicación."""
        from django.contrib.auth import get_user_model
        User = get_user_model()
        user = User.objects.create_user(username="usuario_filtro_ubicacion", password="clave123")
        self.client.login(username="usuario_filtro_ubicacion", password="clave123")

        IntentoAdquisicion.objects.create(
            red="CW", codigo="GTBY", canal="HHZ", ubicacion="00",
            inicio_solicitado=datetime(2026, 1, 1, 0, 0, 0, tzinfo=timezone.utc),
            fin_solicitado=datetime(2026, 1, 1, 0, 5, 0, tzinfo=timezone.utc),
            estado="creado", usuario=user,
        )
        IntentoAdquisicion.objects.create(
            red="CW", codigo="ANMO", canal="HHZ", ubicacion="01",
            inicio_solicitado=datetime(2026, 1, 1, 0, 0, 0, tzinfo=timezone.utc),
            fin_solicitado=datetime(2026, 1, 1, 0, 5, 0, tzinfo=timezone.utc),
            estado="creado", usuario=user,
        )

        response = self.client.get(self.url, {"ubicacion": "00"})
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "GTBY")
        self.assertNotContains(response, "ANMO")

    def test_filtro_por_estado(self):
        """Filtrar por estado muestra solo intentos con ese estado."""
        from django.contrib.auth import get_user_model
        User = get_user_model()
        user = User.objects.create_user(username="usuario_filtro_estado", password="clave123")
        self.client.login(username="usuario_filtro_estado", password="clave123")

        IntentoAdquisicion.objects.create(
            red="CW", codigo="GTBY", canal="HHZ",
            inicio_solicitado=datetime(2026, 1, 1, 0, 0, 0, tzinfo=timezone.utc),
            fin_solicitado=datetime(2026, 1, 1, 0, 5, 0, tzinfo=timezone.utc),
            estado="creado", usuario=user,
        )
        IntentoAdquisicion.objects.create(
            red="CW", codigo="ANMO", canal="HHZ",
            inicio_solicitado=datetime(2026, 1, 1, 0, 0, 0, tzinfo=timezone.utc),
            fin_solicitado=datetime(2026, 1, 1, 0, 5, 0, tzinfo=timezone.utc),
            estado="fallido", usuario=user,
        )

        response = self.client.get(self.url, {"estado": "creado"})
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "GTBY")
        self.assertNotContains(response, "ANMO")

    def test_filtro_por_etapa(self):
        """Filtrar por etapa muestra solo intentos con esa etapa."""
        from django.contrib.auth import get_user_model
        User = get_user_model()
        user = User.objects.create_user(username="usuario_filtro_etapa", password="clave123")
        self.client.login(username="usuario_filtro_etapa", password="clave123")

        IntentoAdquisicion.objects.create(
            red="CW", codigo="GTBY", canal="HHZ",
            inicio_solicitado=datetime(2026, 1, 1, 0, 0, 0, tzinfo=timezone.utc),
            fin_solicitado=datetime(2026, 1, 1, 0, 5, 0, tzinfo=timezone.utc),
            estado="adquirido", etapa="almacenamiento", usuario=user,
        )
        IntentoAdquisicion.objects.create(
            red="CW", codigo="ANMO", canal="HHZ",
            inicio_solicitado=datetime(2026, 1, 1, 0, 0, 0, tzinfo=timezone.utc),
            fin_solicitado=datetime(2026, 1, 1, 0, 5, 0, tzinfo=timezone.utc),
            estado="rechazado", etapa="descarga",
            codigo_rechazo="ETAPA_DESCARGA_FALLIDA",
            motivo_rechazo="Fallo en la descarga del archivo", usuario=user,
        )

        response = self.client.get(self.url, {"etapa": "almacenamiento"})
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "GTBY")
        self.assertNotContains(response, "ANMO")

    def test_filtro_por_fecha_creacion_desde(self):
        """Filtrar por fecha de creación desde muestra solo intentos creados desde esa fecha."""
        from django.contrib.auth import get_user_model
        User = get_user_model()
        user = User.objects.create_user(username="usuario_filtro_fecha_desde", password="clave123")
        self.client.login(username="usuario_filtro_fecha_desde", password="clave123")

        IntentoAdquisicion.objects.create(
            red="CW", codigo="GTBY1", canal="HHZ",
            inicio_solicitado=datetime(2026, 1, 5, 0, 0, 0, tzinfo=timezone.utc),
            fin_solicitado=datetime(2026, 1, 6, 0, 5, 0, tzinfo=timezone.utc),
            estado="creado", usuario=user,
        )
        IntentoAdquisicion.objects.create(
            red="CW", codigo="GTBY2", canal="HHZ",
            inicio_solicitado=datetime(2026, 1, 1, 0, 0, 0, tzinfo=timezone.utc),
            fin_solicitado=datetime(2026, 1, 2, 0, 5, 0, tzinfo=timezone.utc),
            estado="creado", usuario=user,
        )

        response = self.client.get(self.url, {"inicio_solicitado_desde": "2026-01-05"})
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "GTBY1")
        self.assertNotContains(response, "GTBY2")

    def test_filtro_por_fecha_creacion_hasta(self):
        """Filtrar por fecha de creación hasta muestra solo intentos creados hasta esa fecha."""
        from django.contrib.auth import get_user_model
        User = get_user_model()
        user = User.objects.create_user(username="usuario_filtro_fecha_hasta", password="clave123")
        self.client.login(username="usuario_filtro_fecha_hasta", password="clave123")

        IntentoAdquisicion.objects.create(
            red="CW", codigo="GTBY1", canal="HHZ",
            inicio_solicitado=datetime(2026, 1, 5, 0, 0, 0, tzinfo=timezone.utc),
            fin_solicitado=datetime(2026, 1, 6, 0, 5, 0, tzinfo=timezone.utc),
            estado="creado", usuario=user,
        )
        IntentoAdquisicion.objects.create(
            red="CW", codigo="GTBY2", canal="HHZ",
            inicio_solicitado=datetime(2026, 1, 10, 0, 0, 0, tzinfo=timezone.utc),
            fin_solicitado=datetime(2026, 1, 11, 0, 5, 0, tzinfo=timezone.utc),
            estado="creado", usuario=user,
        )

        response = self.client.get(self.url, {"inicio_solicitado_hasta": "2026-01-05"})
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "GTBY1")
        self.assertNotContains(response, "GTBY2")

    def test_filtro_por_periodo_solicitado_desde(self):
        """Filtrar por inicio solicitado desde muestra solo intentos iniciados desde esa fecha."""
        from django.contrib.auth import get_user_model
        User = get_user_model()
        user = User.objects.create_user(username="usuario_filtro_inicio", password="clave123")
        self.client.login(username="usuario_filtro_inicio", password="clave123")

        IntentoAdquisicion.objects.create(
            red="CW", codigo="GTBY1", canal="HHZ",
            inicio_solicitado=datetime(2026, 1, 5, 0, 0, 0, tzinfo=timezone.utc),
            fin_solicitado=datetime(2026, 1, 6, 0, 5, 0, tzinfo=timezone.utc),
            estado="creado", usuario=user,
        )
        IntentoAdquisicion.objects.create(
            red="CW", codigo="GTBY2", canal="HHZ",
            inicio_solicitado=datetime(2026, 1, 1, 0, 0, 0, tzinfo=timezone.utc),
            fin_solicitado=datetime(2026, 1, 2, 0, 5, 0, tzinfo=timezone.utc),
            estado="creado", usuario=user,
        )

        response = self.client.get(self.url, {"inicio_solicitado_desde": "2026-01-05"})
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "GTBY1")
        self.assertNotContains(response, "GTBY2")

    def test_filtro_por_periodo_solicitado_hasta(self):
        """Filtrar por fin solicitado hasta muestra solo intentos con fin solicitado hasta esa fecha."""
        from django.contrib.auth import get_user_model
        User = get_user_model()
        user = User.objects.create_user(username="usuario_filtro_fin_hasta", password="clave123")
        self.client.login(username="usuario_filtro_fin_hasta", password="clave123")

        IntentoAdquisicion.objects.create(
            red="CW", codigo="GTBY1", canal="HHZ",
            inicio_solicitado=datetime(2026, 1, 1, 0, 0, 0, tzinfo=timezone.utc),
            fin_solicitado=datetime(2026, 1, 5, 0, 0, 0, tzinfo=timezone.utc),
            estado="creado", usuario=user,
        )
        IntentoAdquisicion.objects.create(
            red="CW", codigo="GTBY2", canal="HHZ",
            inicio_solicitado=datetime(2026, 1, 1, 0, 0, 0, tzinfo=timezone.utc),
            fin_solicitado=datetime(2026, 1, 10, 0, 0, 0, tzinfo=timezone.utc),
            estado="creado", usuario=user,
        )

        response = self.client.get(self.url, {"fin_solicitado_hasta": "2026-01-05"})
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "GTBY1")
        self.assertNotContains(response, "GTBY2")

    def test_filtro_por_codigo_rechazo(self):
        """Filtrar por código de rechazo muestra solo intentos con ese código."""
        from django.contrib.auth import get_user_model
        User = get_user_model()
        user = User.objects.create_user(username="usuario_filtro_codigo_rechazo", password="clave123")
        self.client.login(username="usuario_filtro_codigo_rechazo", password="clave123")

        IntentoAdquisicion.objects.create(
            red="CW", codigo="GTBY", canal="HHZ",
            inicio_solicitado=datetime(2026, 1, 1, 0, 0, 0, tzinfo=timezone.utc),
            fin_solicitado=datetime(2026, 1, 1, 0, 5, 0, tzinfo=timezone.utc),
            estado="rechazado", codigo_rechazo="ETAPA_DESCARGA_FALLIDA",
            motivo_rechazo="Fallo en la descarga del archivo", usuario=user,
        )
        IntentoAdquisicion.objects.create(
            red="CW", codigo="ANMO", canal="HHZ",
            inicio_solicitado=datetime(2026, 1, 1, 0, 0, 0, tzinfo=timezone.utc),
            fin_solicitado=datetime(2026, 1, 1, 0, 5, 0, tzinfo=timezone.utc),
            estado="rechazado", codigo_rechazo="ETAPA_VALIDACION_RECHAZADA",
            motivo_rechazo="Validación de metadatos rechazada", usuario=user,
        )

        response = self.client.get(self.url, {"codigo_rechazo": "ETAPA_DESCARGA_FALLIDA"})
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "GTBY")
        self.assertNotContains(response, "ANMO")

    def test_filtro_por_con_registro(self):
        """Filtrar por existencia de registro sísmico."""
        from django.contrib.auth import get_user_model
        User = get_user_model()
        user = User.objects.create_user(username="usuario_filtro_registro", password="clave123")
        self.client.login(username="usuario_filtro_registro", password="clave123")

        intento_con_registro = IntentoAdquisicion.objects.create(
            red="CW", codigo="GTBY", canal="HHZ",
            inicio_solicitado=datetime(2026, 1, 1, 0, 0, 0, tzinfo=timezone.utc),
            fin_solicitado=datetime(2026, 1, 1, 0, 5, 0, tzinfo=timezone.utc),
            estado="adquirido", usuario=user,
        )
        IntentoAdquisicion.objects.create(
            red="CW", codigo="ANMO", canal="HHZ",
            inicio_solicitado=datetime(2026, 1, 1, 0, 0, 0, tzinfo=timezone.utc),
            fin_solicitado=datetime(2026, 1, 1, 0, 5, 0, tzinfo=timezone.utc),
            estado="rechazado",
            codigo_rechazo="ETAPA_VALIDACION_RECHAZADA",
            motivo_rechazo="Validación de metadatos rechazada", usuario=user,
        )

        from apps.analisis.models import RegistroSeismico
        RegistroSeismico.objects.create(
            intento_adquisicion=intento_con_registro,
            inicio_ventana_ns=0,
            fin_ventana_ns=1000,
            pico_ventana_ns=500,
            npts=1000,
            fs=100.0,
            canales_orden=["HHZ", "HHN", "HHE"],
            ruta_archivo="registros/test.npy",
            sha256_tensor="a" * 64,
            sha256_npy="b" * 64,
            tamano_bytes=1000,
        )

        response = self.client.get(self.url, {"con_registro": "true"})
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "GTBY")
        self.assertNotContains(response, "ANMO")

    # --- Paginación ---

    def test_paginacion_muestra_25_registros(self):
        """La paginación muestra 25 intentos por página."""
        from django.contrib.auth import get_user_model
        User = get_user_model()
        user = User.objects.create_user(username="usuario_paginacion_intentos", password="clave123")
        self.client.login(username="usuario_paginacion_intentos", password="clave123")

        for i in range(30):
            IntentoAdquisicion.objects.create(
                red="CW", codigo=f"EST{i:03d}", canal="HHZ",
                inicio_solicitado=datetime(2026, 1, 1, 0, 0, 0, tzinfo=timezone.utc),
                fin_solicitado=datetime(2026, 1, 1, 0, 5, 0, tzinfo=timezone.utc),
                estado="creado", usuario=user,
            )

        response = self.client.get(self.url)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(len(response.context["intentos"]), 25)
        self.assertEqual(response.context["total_intentos"], 30)

    def test_paginacion_pagina_inexistente(self):
        """Página inexistente muestra la última página disponible."""
        from django.contrib.auth import get_user_model
        User = get_user_model()
        user = User.objects.create_user(username="usuario_pagina_intentos", password="clave123")
        self.client.login(username="usuario_pagina_intentos", password="clave123")

        for i in range(5):
            IntentoAdquisicion.objects.create(
                red="CW", codigo=f"EST{i:03d}", canal="HHZ",
                inicio_solicitado=datetime(2026, 1, 1, 0, 0, 0, tzinfo=timezone.utc),
                fin_solicitado=datetime(2026, 1, 1, 0, 5, 0, tzinfo=timezone.utc),
                estado="creado", usuario=user,
            )

        response = self.client.get(self.url, {"page": 999})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.context["page_obj"].number, 1)

    def test_paginacion_mantiene_filtros(self):
        """Al cambiar de página se mantienen los filtros aplicados."""
        from django.contrib.auth import get_user_model
        User = get_user_model()
        user = User.objects.create_user(username="usuario_paginacion_filtro_intentos", password="clave123")
        self.client.login(username="usuario_paginacion_filtro_intentos", password="clave123")

        for i in range(30):
            IntentoAdquisicion.objects.create(
                red="CW", codigo=f"CW{i:03d}", canal="HHZ",
                inicio_solicitado=datetime(2026, 1, 1, 0, 0, 0, tzinfo=timezone.utc),
                fin_solicitado=datetime(2026, 1, 1, 0, 5, 0, tzinfo=timezone.utc),
                estado="creado", usuario=user,
            )
        IntentoAdquisicion.objects.create(
            red="IU", codigo="ANMO001", canal="HHZ",
            inicio_solicitado=datetime(2026, 1, 1, 0, 0, 0, tzinfo=timezone.utc),
            fin_solicitado=datetime(2026, 1, 1, 0, 5, 0, tzinfo=timezone.utc),
            estado="creado", usuario=user,
        )

        response = self.client.get(self.url, {"red": "CW", "page": 2})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.context["page_obj"].number, 2)
        # Todos los intentos de la página 2 deben ser de red CW
        for intento in response.context["intentos"]:
            self.assertEqual(intento.red, "CW")

    # --- Detalle ---

    def test_detalle_con_datos_completos(self):
        """Detalle de intento con datos completos muestra toda la información."""
        from django.contrib.auth import get_user_model
        User = get_user_model()
        User.objects.create_user(username="usuario_detalle_completo", password="clave123")
        self.client.login(username="usuario_detalle_completo", password="clave123")

        intento = IntentoAdquisicion.objects.create(
            red="CW", codigo="GTBY", canal="HHZ", ubicacion="00",
            inicio_solicitado=datetime(2026, 1, 1, 0, 0, 0, tzinfo=timezone.utc),
            fin_solicitado=datetime(2026, 1, 1, 0, 5, 0, tzinfo=timezone.utc),
            estado="adquirido", etapa="completado",
            ruta_archivo="registros/test.npy",
            sha256_tensor="a" * 64,
            sha256_npy="c" * 64,
            tamano_bytes=1000,
            usuario=User.objects.get(username="usuario_detalle_completo"),
        )
        response = self.client.get(reverse("adquisicion:detalle_intento", kwargs={"pk": intento.pk}))
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "GTBY")
        self.assertContains(response, "CW")
        self.assertContains(response, "HHZ")

    def test_detalle_con_campos_opcionales_nulos(self):
        """Detalle de intento con campos opcionales nulos se muestra correctamente."""
        from django.contrib.auth import get_user_model
        User = get_user_model()
        user = User.objects.create_user(username="usuario_detalle_nulos", password="clave123")
        self.client.login(username="usuario_detalle_nulos", password="clave123")

        intento = IntentoAdquisicion.objects.create(
            red="CW", codigo="GTBY", canal="HHZ",
            inicio_solicitado=datetime(2026, 1, 1, 0, 0, 0, tzinfo=timezone.utc),
            fin_solicitado=datetime(2026, 1, 1, 0, 5, 0, tzinfo=timezone.utc),
            estado="creado", etapa="descarga",
            ubicacion="00", usuario=user,
        )
        response = self.client.get(reverse("adquisicion:detalle_intento", kwargs={"pk": intento.pk}))
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "GTBY")
        self.assertContains(response, "Creado")

    def test_consulta_no_modifica_registros(self):
        """Consultar intentos no crea ni modifica registros."""
        from django.contrib.auth import get_user_model
        User = get_user_model()
        User.objects.create_user(username="usuario_no_modificar_intentos", password="clave123")
        self.client.login(username="usuario_no_modificar_intentos", password="clave123")

        intento = IntentoAdquisicion.objects.create(
            red="CW", codigo="GTBY", canal="HHZ",
            inicio_solicitado=datetime(2026, 1, 1, 0, 0, 0, tzinfo=timezone.utc),
            fin_solicitado=datetime(2026, 1, 1, 0, 5, 0, tzinfo=timezone.utc),
            estado="creado",
        )
        intento_id = intento.pk
        estado_inicial = intento.estado

        self.client.get(self.url)

        intento.refresh_from_db()
        self.assertEqual(intento.pk, intento_id)
        self.assertEqual(intento.estado, estado_inicial)


# ---------------------------------------------------------------------------
# GRUPO I — Mapa de estaciones
# ---------------------------------------------------------------------------


class TestMapaView(TestCase):
    """Pruebas del mapa de estaciones: los marcadores se renderizan desde
    PostgreSQL con sus coordenadas geográficas convertidas a SVG.
    """

    def setUp(self):
        self.client = Client()
        self.url = reverse("catalogo:mapa")
        from django.contrib.auth import get_user_model
        User = get_user_model()
        self.usuario = User.objects.create_user(
            username="usuario_mapa", password="clave123"
        )
        self.client.login(username=self.usuario.username, password="clave123")
        from decimal import Decimal
        self.estaciones_datos = [
            ("CW", "CHIV", Decimal("19.976480"), Decimal("-76.415131")),
            ("CW", "HLG", Decimal("20.920046"), Decimal("-76.236176")),
            ("CW", "MARV", Decimal("20.005285"), Decimal("-75.906555")),
            ("CW", "MASC", Decimal("20.175501"), Decimal("-74.231201")),
        ]
        for red, codigo, lat, lon in self.estaciones_datos:
            Estacion.objects.create(
                red=red, codigo=codigo, nombre=codigo,
                latitud=lat, longitud=lon, activa=True,
            )

    def test_mapa_consulta_estaciones_activas_con_coordenadas(self):
        response = self.client.get(self.url)
        self.assertEqual(response.status_code, 200)
        estaciones = response.context["estaciones"]
        # Las 4 estaciones deben venir de la base de datos.
        self.assertEqual(len(estaciones), 4)
        codigos = {item["obj"].codigo for item in estaciones}
        self.assertEqual(codigos, {"CHIV", "HLG", "MARV", "MASC"})
        # Cada una debe tener coordenadas SVG válidas (porcentajes 0-100).
        for item in estaciones:
            svg_x = float(item["svg_x"])
            svg_y = float(item["svg_y"])
            self.assertGreaterEqual(svg_x, 0)
            self.assertLessEqual(svg_x, 100)
            self.assertGreaterEqual(svg_y, 0)
            self.assertLessEqual(svg_y, 100)

    def test_mapa_renderiza_marcador_por_estacion(self):
        response = self.client.get(self.url)
        self.assertEqual(response.status_code, 200)
        html = response.content.decode("utf-8")
        # Un marcador por estación, con su código FDSN y posición.
        self.assertEqual(html.count('class="c-marker"'), 4)
        for red, codigo, _lat, _lon in self.estaciones_datos:
            self.assertIn(
                'data-station="%s.%s"' % (red, codigo), html
            )
            self.assertIn('data-estacion-id', html)

    def test_mapa_sin_estaciones_muestra_mensaje_vacio(self):
        from apps.catalogo.models import Estacion
        Estacion.objects.all().delete()
        response = self.client.get(self.url)
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "No hay estaciones con coordenadas")
