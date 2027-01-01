"""Pruebas de protección CSRF del subbloque 5.7.3.2A.

Usa Client(enforce_csrf_checks=True) para verificar el comportamiento real
de los endpoints POST de autenticación.
"""

from django.test import Client, TestCase
from django.urls import reverse

from .models import Usuario


class TestCSRFProteccionAutenticacion(TestCase):
    def setUp(self):
        self.client = Client(enforce_csrf_checks=True)
        self.usuario = Usuario.objects.create_user(
            username="usuario_csrf",
            email="csrf@test.com",
            password="clave123",
        )

    def _obtener_token(self, url):
        response = self.client.get(url)
        self.assertIn("csrftoken", response.cookies)
        return response.cookies["csrftoken"].value

    def test_formularios_login_y_registro_contienen_csrf(self):
        for nombre in ("login", "registro"):
            with self.subTest(vista=nombre):
                response = self.client.get(reverse("cuentas:" + nombre))
                self.assertEqual(response.status_code, 200)
                self.assertContains(response, "csrfmiddlewaretoken")

    def test_login_post_sin_token_rechazado(self):
        response = self.client.post(
            reverse("cuentas:login"),
            {"username": "usuario_csrf", "password": "clave123"},
        )
        self.assertEqual(response.status_code, 403)
        self.assertNotIn("_auth_user_id", self.client.session)

    def test_login_post_con_token_valido_aceptado(self):
        token = self._obtener_token(reverse("cuentas:login"))
        response = self.client.post(
            reverse("cuentas:login"),
            {
                "username": "usuario_csrf",
                "password": "clave123",
                "csrfmiddlewaretoken": token,
            },
        )
        self.assertEqual(response.status_code, 302)
        self.assertRedirects(response, "/accounts/panel/")
        self.assertIn("_auth_user_id", self.client.session)

    def test_registro_post_sin_token_rechazado(self):
        response = self.client.post(
            reverse("cuentas:registro"),
            {
                "username": "usuario_sin_csrf",
                "email": "sin@test.com",
                "password1": "ClaveSegura123",
                "password2": "ClaveSegura123",
            },
        )
        self.assertEqual(response.status_code, 403)
        self.assertFalse(
            Usuario.objects.filter(username="usuario_sin_csrf").exists()
        )

    def test_registro_post_con_token_valido_aceptado(self):
        token = self._obtener_token(reverse("cuentas:registro"))
        response = self.client.post(
            reverse("cuentas:registro"),
            {
                "username": "usuario_con_csrf",
                "email": "con@test.com",
                "password1": "ClaveSegura123",
                "password2": "ClaveSegura123",
                "csrfmiddlewaretoken": token,
            },
        )
        self.assertEqual(response.status_code, 302)
        self.assertRedirects(response, "/accounts/login/")
        self.assertTrue(
            Usuario.objects.filter(username="usuario_con_csrf").exists()
        )

    def test_logout_get_devuelve_405(self):
        self.client.force_login(self.usuario)
        response = self.client.get(reverse("cuentas:logout"))
        self.assertEqual(response.status_code, 405)
        self.assertIn("_auth_user_id", self.client.session)

    def test_logout_post_sin_token_rechazado_y_conserva_sesion(self):
        self.client.force_login(self.usuario)
        response = self.client.post(reverse("cuentas:logout"))
        self.assertEqual(response.status_code, 403)
        self.assertIn("_auth_user_id", self.client.session)

    def test_logout_post_con_token_valido_aceptado(self):
        self.client.force_login(self.usuario)
        token = self._obtener_token(reverse("cuentas:panel"))
        response = self.client.post(
            reverse("cuentas:logout"), {"csrfmiddlewaretoken": token}
        )
        self.assertEqual(response.status_code, 302)
        self.assertRedirects(response, "/accounts/login/")
        self.assertNotIn("_auth_user_id", self.client.session)
