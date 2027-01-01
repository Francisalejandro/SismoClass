"""Pruebas del catálogo verificado CENAIS/FDSN y selectores del Bloque B."""

from datetime import datetime, timezone
from decimal import Decimal

from django.test import Client, TestCase
from django.urls import reverse

from apps.adquisicion.consultas import (
    canales_por_estacion,
    opciones_canales_por_estacion,
)
from apps.adquisicion.forms import AdquisicionIRISForm
from apps.adquisicion.models import IntentoAdquisicion
from apps.catalogo.carga import cargar_estaciones_verificadas
from apps.catalogo.metadatos_oficiales import (
    ESTACIONES_VERIFICADAS,
    canales_oficiales_estacion,
)
from apps.catalogo.models import Estacion
from apps.cuentas.models import Usuario


class TestMetadatosOficialesCW(TestCase):
    def test_cuatro_estaciones_verificadas_con_coordenadas_exactas(self):
        self.assertEqual(
            set(ESTACIONES_VERIFICADAS),
            {("CW", "CHIV"), ("CW", "HLG"), ("CW", "MARV"), ("CW", "MASC")},
        )
        esperado = {
            "CHIV": (
                Decimal("19.976480"),
                Decimal("-76.415131"),
                Decimal("20.00"),
            ),
            "HLG": (
                Decimal("20.920046"),
                Decimal("-76.236176"),
                Decimal("100.00"),
            ),
            "MARV": (
                Decimal("20.005285"),
                Decimal("-75.906555"),
                Decimal("100.00"),
            ),
            "MASC": (
                Decimal("20.175501"),
                Decimal("-74.231201"),
                Decimal("413.60"),
            ),
        }
        for codigo, (lat, lon, elev) in esperado.items():
            datos = ESTACIONES_VERIFICADAS[("CW", codigo)]
            self.assertEqual(datos["latitud"], lat)
            self.assertEqual(datos["longitud"], lon)
            self.assertEqual(datos["elevacion"], elev)

    def test_canales_oficiales_exactos_por_estacion(self):
        for codigo in ("CHIV", "HLG", "MARV"):
            self.assertEqual(
                canales_oficiales_estacion("CW", codigo),
                ("HHE", "HHN", "HHZ"),
            )
        self.assertEqual(
            canales_oficiales_estacion("CW", "MASC"),
            ("HHE", "HHN", "HHZ", "HNE", "HNN", "HNZ"),
        )
        self.assertEqual(canales_oficiales_estacion("CW", "OTRA"), ())


class TestCargaCatalogoOficial(TestCase):
    def test_carga_crea_cuatro_estaciones_sin_intentos(self):
        resultados = cargar_estaciones_verificadas()
        self.assertEqual(len(resultados), 4)
        self.assertTrue(all(accion == "creada" for _, _, accion in resultados))
        self.assertEqual(Estacion.objects.count(), 4)
        self.assertEqual(IntentoAdquisicion.objects.count(), 0)
        for datos in ESTACIONES_VERIFICADAS.values():
            estacion = Estacion.objects.get(
                red=datos["red"], codigo=datos["codigo"]
            )
            self.assertEqual(estacion.nombre, datos["nombre"])
            self.assertEqual(estacion.latitud, datos["latitud"])
            self.assertEqual(estacion.longitud, datos["longitud"])
            self.assertEqual(estacion.elevacion, datos["elevacion"])
            self.assertTrue(estacion.activa)

    def test_carga_idempotente_sin_duplicados(self):
        cargar_estaciones_verificadas()
        resultados = cargar_estaciones_verificadas()
        self.assertTrue(
            all(accion == "sin_cambios" for _, _, accion in resultados)
        )
        self.assertEqual(Estacion.objects.count(), 4)
        self.assertEqual(
            Estacion.objects.filter(red="CW").values("codigo").distinct().count(),
            4,
        )

    def test_carga_actualiza_registro_existente_sin_duplicar(self):
        Estacion.objects.create(
            red="CW",
            codigo="CHIV",
            nombre="Nombre antiguo",
            latitud=Decimal("0.000000"),
            longitud=Decimal("0.000000"),
            elevacion=Decimal("0.00"),
        )
        cargar_estaciones_verificadas()
        self.assertEqual(Estacion.objects.count(), 4)
        chiv = Estacion.objects.get(red="CW", codigo="CHIV")
        self.assertEqual(chiv.nombre, "Chivirico, Guama, Santiago de Cuba")
        self.assertEqual(chiv.latitud, Decimal("19.976480"))


class TestSelectoresBloqueB(TestCase):
    def setUp(self):
        cargar_estaciones_verificadas()
        self.usuario_a = Usuario.objects.create_user(
            username="usuario_b_selectores_a", password="clave123"
        )
        self.usuario_b = Usuario.objects.create_user(
            username="usuario_b_selectores_b", password="clave123"
        )

    def test_api_estaciones_y_canales_catalogo_oficial(self):
        client = Client()
        client.login(
            username="usuario_b_selectores_a", password="clave123"
        )
        resp_est = client.get(
            reverse("adquisicion:api_estaciones_por_red"),
            {"red": "CW"},
        )
        self.assertEqual(resp_est.status_code, 200)
        codigos = [e["codigo"] for e in resp_est.json()["estaciones"]]
        self.assertEqual(codigos, ["CHIV", "HLG", "MARV", "MASC"])

        resp_can = client.get(
            reverse("adquisicion:api_canales_por_estacion"),
            {"red": "CW", "codigo": "MASC"},
        )
        self.assertEqual(resp_can.status_code, 200)
        canales = [c["canal"] for c in resp_can.json()["canales"]]
        self.assertEqual(
            canales, ["HHE", "HHN", "HHZ", "HNE", "HNN", "HNZ", "HH?"]
        )

    def test_canales_oficiales_compartidos_sin_filtrar_catalogo(self):
        # Los canales oficiales del catálogo son visibles para ambos usuarios.
        for usuario in (self.usuario_a, self.usuario_b):
            opciones = opciones_canales_por_estacion(
                "CW", "CHIV", usuario=usuario
            )
            self.assertEqual(
                [c[0] for c in opciones], ["HHE", "HHN", "HHZ", "HH?"]
            )
            self.assertEqual(
                [c["canal"] for c in canales_por_estacion(usuario, "CW", "CHIV")],
                ["HHE", "HHN", "HHZ", "HH?"],
            )

    def test_intentos_siguen_aislados_por_usuario(self):
        IntentoAdquisicion.objects.create(
            red="PRIV",
            codigo="SECRETA",
            canal="CANALPRIVADO",
            ubicacion="00",
            inicio_solicitado=datetime(2025, 1, 1, tzinfo=timezone.utc),
            fin_solicitado=datetime(2025, 1, 1, 0, 5, tzinfo=timezone.utc),
            estado="adquirido",
            usuario=self.usuario_b,
        )
        opciones_b = opciones_canales_por_estacion(
            "PRIV", "SECRETA", usuario=self.usuario_b
        )
        opciones_a = opciones_canales_por_estacion(
            "PRIV", "SECRETA", usuario=self.usuario_a
        )
        self.assertEqual([c[0] for c in opciones_b], ["CANALPRIVADO"])
        self.assertEqual(opciones_a, [])

    def test_canales_oficiales_no_aplican_a_estacion_fuera_de_catalogo(self):
        # Aunque el código coincida con metadatos oficiales, si no existe en
        # Estacion no se ofrecen canales oficiales; solo intentos visibles.
        Estacion.objects.filter(red="CW", codigo="CHIV").delete()
        self.assertEqual(
            opciones_canales_por_estacion(
                "CW", "CHIV", usuario=self.usuario_a
            ),
            [],
        )

    def test_formulario_adquisicion_opciones_dependientes(self):
        form_vacio = AdquisicionIRISForm(usuario=self.usuario_a)
        self.assertEqual(
            [v for v, _ in form_vacio.fields["codigo"].choices], [""]
        )
        self.assertEqual(
            [v for v, _ in form_vacio.fields["canal"].choices], [""]
        )

        form_red = AdquisicionIRISForm(
            {"red": "CW"}, usuario=self.usuario_a
        )
        self.assertEqual(
            [v for v, _ in form_red.fields["codigo"].choices],
            ["", "CHIV", "HLG", "MARV", "MASC"],
        )
        self.assertEqual(
            [v for v, _ in form_red.fields["canal"].choices], [""]
        )

        form_estacion = AdquisicionIRISForm(
            {"red": "CW", "codigo": "CHIV"}, usuario=self.usuario_a
        )
        self.assertEqual(
            [v for v, _ in form_estacion.fields["canal"].choices],
            ["", "HHE", "HHN", "HHZ", "HH?"],
        )

        form_masc = AdquisicionIRISForm(
            {"red": "CW", "codigo": "MASC"}, usuario=self.usuario_a
        )
        valores = [v for v, _ in form_masc.fields["canal"].choices]
        self.assertEqual(
            valores, ["", "HHE", "HHN", "HHZ", "HNE", "HNN", "HNZ", "HH?"]
        )

    def test_formulario_rechaza_canal_incoherente_para_estacion(self):
        datos = {
            "red": "CW",
            "codigo": "CHIV",
            "canal": "HNZ",
            "ubicacion": "00",
            "inicio_solicitado": "2025-01-01T00:00",
            "fin_solicitado": "2025-01-01T00:05",
        }
        form = AdquisicionIRISForm(datos, usuario=self.usuario_a)
        self.assertFalse(form.is_valid())
        self.assertIn("canal", form.errors)

    def test_formulario_acepta_canal_oficial_coherente(self):
        datos = {
            "red": "CW",
            "codigo": "MASC",
            "canal": "HNZ",
            "ubicacion": "00",
            "inicio_solicitado": "2025-01-01T00:00",
            "fin_solicitado": "2025-01-01T00:05",
        }
        form = AdquisicionIRISForm(datos, usuario=self.usuario_a)
        self.assertTrue(form.is_valid(), form.errors)
