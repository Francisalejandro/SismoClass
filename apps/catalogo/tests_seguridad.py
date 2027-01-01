"""Pruebas de seguridad del subbloque 5.7.3.2A para el catálogo.

Verifica que el catálogo compartido Estacion siga siendo consultable por
cualquier usuario autenticado y que el aislamiento de IntentoAdquisicion
no bloquee estaciones legítimas ni exponga intentos ajenos.
"""

from datetime import datetime, timezone

from django.test import Client, TestCase
from django.urls import reverse

from apps.adquisicion.models import IntentoAdquisicion
from apps.catalogo.forms import ConsultaEstacionesForm, _opciones_red
from apps.catalogo.models import Estacion
from apps.cuentas.models import Usuario


class TestCatalogoCompartidoYAislamiento(TestCase):
    def setUp(self):
        self.usuario_a = Usuario.objects.create_user(
            username="usuario_a_cat", password="clave123"
        )
        self.usuario_b = Usuario.objects.create_user(
            username="usuario_b_cat", password="clave123"
        )
        self.estacion_compartida = Estacion.objects.create(
            red="SH",
            codigo="SHARED1",
            nombre="Estación Compartida",
            latitud=21.0,
            longitud=-76.0,
            activa=True,
        )
        self.intento_b = IntentoAdquisicion.objects.create(
            red="QX",
            codigo="PRIVB2",
            canal="CHANX",
            ubicacion="00",
            inicio_solicitado=datetime(2026, 1, 1, 0, 0, 0, tzinfo=timezone.utc),
            fin_solicitado=datetime(2026, 1, 1, 0, 5, 0, tzinfo=timezone.utc),
            estado="adquirido",
            usuario=self.usuario_b,
        )
        self.intento_b_misma_red = IntentoAdquisicion.objects.create(
            red="SH",
            codigo="PRIVSH",
            canal="CHANSH",
            ubicacion="00",
            inicio_solicitado=datetime(2026, 1, 1, 0, 0, 0, tzinfo=timezone.utc),
            fin_solicitado=datetime(2026, 1, 1, 0, 5, 0, tzinfo=timezone.utc),
            estado="adquirido",
            usuario=self.usuario_b,
        )

    def test_catalogo_visible_para_usuario_sin_intentos(self):
        client = Client()
        client.login(username="usuario_a_cat", password="clave123")
        url = reverse("catalogo:consulta_estaciones")

        response = client.get(url)
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "SHARED1")
        self.assertNotContains(response, "PRIVSH")
        self.assertNotContains(response, 'value="QX"')

        response = client.get(url, {"red": "SH"})
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "SHARED1")
        self.assertNotContains(response, "PRIVSH")

    def test_formulario_catalogo_incluye_red_de_catalogo_y_excluye_ajena(self):
        form = ConsultaEstacionesForm(usuario=self.usuario_a)
        redes = {valor for valor, _ in form.fields["red"].choices}
        self.assertIn("SH", redes)  # red del catálogo compartido
        self.assertNotIn("QX", redes)  # red solo de intento ajeno

    def test_helper_anonimo_solo_devuelve_catalogo(self):
        redes = {r for r, _ in _opciones_red()}
        self.assertIn("SH", redes)
        self.assertNotIn("QX", redes)

    def test_api_estaciones_incluye_catalogo_y_excluye_intento_ajeno(self):
        client = Client()
        client.login(username="usuario_a_cat", password="clave123")
        for namespace in ("adquisicion", "analisis"):
            with self.subTest(namespace=namespace):
                url = reverse(f"{namespace}:api_estaciones_por_red")
                response = client.get(url, {"red": "SH"})
                self.assertEqual(response.status_code, 200)
                codigos = {
                    e["codigo"] for e in response.json()["estaciones"]
                }
                self.assertIn("SHARED1", codigos)
                self.assertNotIn("PRIVSH", codigos)

                response = client.get(url, {"red": "QX"})
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.json(), {"estaciones": []})

    def test_propietario_ve_su_red_y_catalogo(self):
        form = ConsultaEstacionesForm(usuario=self.usuario_b)
        redes = {valor for valor, _ in form.fields["red"].choices}
        self.assertIn("SH", redes)
        self.assertIn("QX", redes)
