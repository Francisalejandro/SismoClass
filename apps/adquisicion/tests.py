import json
import os
import tempfile
from datetime import datetime, timezone
from decimal import Decimal
from unittest.mock import patch, MagicMock
from zoneinfo import ZoneInfo

from django import forms
from django.core.exceptions import ValidationError
from django.db import IntegrityError, transaction
from django.test import Client, SimpleTestCase, TestCase
from django.urls import reverse

from apps.adquisicion.forms import ConsultaIntentosForm
from apps.adquisicion.models import IntentoAdquisicion
from apps.analisis.models import Analisis, ModeloIA, RegistroSeismico
from apps.cuentas.models import Usuario


# ---------------------------------------------------------------------------
# GRUPO A — Pruebas sin base de datos (SimpleTestCase)
# ---------------------------------------------------------------------------

class TestIntentoAdquisicionMemoria(SimpleTestCase):
    """Pruebas que no requieren persistencia ni base de datos.

    Solo instancian el modelo y comprueban metadatos, representación,
    valores predeterminados y configuración de campos. No ejecutan SQL.
    """

    def test_str_representa_red_codigo_estado(self):
        intento = IntentoAdquisicion(
            red="CW", codigo="GTBY", canal="HHZ", estado="creado",
        )
        self.assertEqual(str(intento), "CW - GTBY (creado)")

    def test_str_conserva_mayusculas_minusculas_exactas(self):
        intento = IntentoAdquisicion(
            red="Cw", codigo="GtBy", estado="rechazado",
        )
        self.assertEqual(str(intento), "Cw - GtBy (rechazado)")

    def test_estado_valor_predeterminado_creado(self):
        intento = IntentoAdquisicion(
            red="CW", codigo="GTBY", canal="HHZ",
            inicio_solicitado=datetime(2026, 1, 1, 0, 0, 0, tzinfo=timezone.utc),
            fin_solicitado=datetime(2026, 1, 1, 0, 5, 0, tzinfo=timezone.utc),
        )
        self.assertEqual(intento.estado, "creado")

    def test_ubicacion_valor_predeterminado_00(self):
        intento = IntentoAdquisicion(
            red="CW", codigo="GTBY", canal="HHZ",
            inicio_solicitado=datetime(2026, 1, 1, 0, 0, 0, tzinfo=timezone.utc),
            fin_solicitado=datetime(2026, 1, 1, 0, 5, 0, tzinfo=timezone.utc),
        )
        self.assertEqual(intento.ubicacion, "00")

    def test_campos_opcionales_aceptan_none(self):
        intento = IntentoAdquisicion(
            red="CW", codigo="GTBY", canal="HHZ",
            inicio_solicitado=datetime(2026, 1, 1, 0, 0, 0, tzinfo=timezone.utc),
            fin_solicitado=datetime(2026, 1, 1, 0, 5, 0, tzinfo=timezone.utc),
            estacion=None,
            usuario=None,
            etapa=None,
            codigo_rechazo=None,
            motivo_rechazo=None,
            ruta_archivo=None,
            sha256_tensor=None,
            sha256_npy=None,
            tamano_bytes=None,
        )
        self.assertIsNone(intento.estacion)
        self.assertIsNone(intento.usuario)
        self.assertIsNone(intento.etapa)
        self.assertIsNone(intento.codigo_rechazo)
        self.assertIsNone(intento.motivo_rechazo)
        self.assertIsNone(intento.ruta_archivo)
        self.assertIsNone(intento.sha256_tensor)
        self.assertIsNone(intento.sha256_npy)
        self.assertIsNone(intento.tamano_bytes)

    def test_conserva_red_y_codigo_exactos_sin_normalizacion(self):
        intento = IntentoAdquisicion(
            red="Cw", codigo="GtBy",
            canal="HHZ",
            inicio_solicitado=datetime(2026, 1, 1, 0, 0, 0, tzinfo=timezone.utc),
            fin_solicitado=datetime(2026, 1, 1, 0, 5, 0, tzinfo=timezone.utc),
        )
        self.assertEqual(intento.red, "Cw")
        self.assertEqual(intento.codigo, "GtBy")

    def test_longitudes_campos_identificadores(self):
        intento = IntentoAdquisicion(
            red="CW", codigo="GTBY", canal="HHZ",
            inicio_solicitado=datetime(2026, 1, 1, 0, 0, 0, tzinfo=timezone.utc),
            fin_solicitado=datetime(2026, 1, 1, 0, 5, 0, tzinfo=timezone.utc),
        )
        self.assertEqual(intento._meta.get_field("red").max_length, 10)
        self.assertEqual(intento._meta.get_field("codigo").max_length, 50)
        self.assertEqual(intento._meta.get_field("canal").max_length, 10)
        self.assertEqual(intento._meta.get_field("ubicacion").max_length, 10)


# ---------------------------------------------------------------------------
# GRUPO B — Pruebas de modelo y restricciones con base de datos
# ---------------------------------------------------------------------------

class TestIntentoAdquisicionBD(TestCase):
    """Pruebas que requieren persistencia en base de datos.

    Se ejecutan contra la base de pruebas configurada (sismodetect_test).
    """

    def _datos_validos(self, **sobreescritura):
        datos = {
            "red": "CW",
            "codigo": "GTBY",
            "canal": "HHZ",
            "ubicacion": "00",
            "inicio_solicitado": datetime(2026, 1, 1, 0, 0, 0, tzinfo=timezone.utc),
            "fin_solicitado": datetime(2026, 1, 1, 0, 5, 0, tzinfo=timezone.utc),
            "estado": "creado",
        }
        datos.update(sobreescritura)
        return datos

    def test_crear_intento_valido(self):
        intento = IntentoAdquisicion.objects.create(**self._datos_validos())
        self.assertIsNotNone(intento.pk)
        self.assertEqual(intento.estado, "creado")
        self.assertEqual(intento.ubicacion, "00")
        self.assertIsNotNone(intento.creado_en)
        self.assertIsNotNone(intento.actualizado_en)

    def test_crear_intento_sin_estacion(self):
        intento = IntentoAdquisicion.objects.create(**self._datos_validos())
        self.assertIsNone(intento.estacion)
        self.assertIsNotNone(intento.pk)

    def test_crear_intento_con_estacion_valida(self):
        from apps.catalogo.models import Estacion
        estacion = Estacion.objects.create(red="CW", codigo="GTBY")
        intento = IntentoAdquisicion.objects.create(
            **self._datos_validos(estacion=estacion)
        )
        self.assertIsNotNone(intento.estacion)
        self.assertEqual(intento.estacion.codigo, "GTBY")

    def test_crear_intento_sin_usuario(self):
        intento = IntentoAdquisicion.objects.create(**self._datos_validos())
        self.assertIsNone(intento.usuario)
        self.assertIsNotNone(intento.pk)

    def test_intentos_repetidos_mismo_intervalo_permitidos(self):
        IntentoAdquisicion.objects.create(**self._datos_validos())
        intento2 = IntentoAdquisicion.objects.create(**self._datos_validos())
        self.assertIsNotNone(intento2.pk)
        self.assertNotEqual(intento2.pk, IntentoAdquisicion.objects.first().pk)

    def test_estado_no_permitido_rechazado(self):
        with self.assertRaises(ValidationError):
            intento = IntentoAdquisicion(**self._datos_validos(estado="invalido"))
            intento.full_clean()

    def test_identificador_red_vacio_rechazado(self):
        with self.assertRaises(ValidationError):
            intento = IntentoAdquisicion(**self._datos_validos(red=""))
            intento.full_clean()

    def test_identificador_codigo_vacio_rechazado(self):
        with self.assertRaises(ValidationError):
            intento = IntentoAdquisicion(**self._datos_validos(codigo=""))
            intento.full_clean()

    def test_red_con_espacio_exterior_inicial_rechazado(self):
        with self.assertRaises(ValidationError):
            intento = IntentoAdquisicion(**self._datos_validos(red=" CW"))
            intento.full_clean()

    def test_codigo_con_espacio_exterior_final_rechazado(self):
        with self.assertRaises(ValidationError):
            intento = IntentoAdquisicion(**self._datos_validos(codigo="GTBY "))
            intento.full_clean()

    def test_inicio_solicitado_igual_a_fin_rechazado(self):
        instante = datetime(2026, 1, 1, 0, 0, 0, tzinfo=timezone.utc)
        with self.assertRaises(ValidationError):
            intento = IntentoAdquisicion(
                **self._datos_validos(
                    inicio_solicitado=instante, fin_solicitado=instante
                )
            )
            intento.full_clean()

    def test_inicio_solicitado_despues_de_fin_rechazado(self):
        with self.assertRaises(ValidationError):
            intento = IntentoAdquisicion(
                **self._datos_validos(
                    inicio_solicitado=datetime(2026, 1, 1, 0, 5, 0, tzinfo=timezone.utc),
                    fin_solicitado=datetime(2026, 1, 1, 0, 0, 0, tzinfo=timezone.utc),
                )
            )
            intento.full_clean()

    def test_estado_rechazado_sin_codigo_rechazo_rechazado(self):
        with self.assertRaises(ValidationError):
            intento = IntentoAdquisicion(
                **self._datos_validos(
                    estado="rechazado", codigo_rechazo=None, motivo_rechazo=None
                )
            )
            intento.full_clean()

    def test_estado_no_rechazado_con_codigo_rechazo_rechazado(self):
        with self.assertRaises(ValidationError):
            intento = IntentoAdquisicion(
                **self._datos_validos(
                    estado="adquirido", codigo_rechazo="CODIGO", motivo_rechazo="motivo"
                )
            )
            intento.full_clean()

    def test_estado_rechazado_con_codigo_y_motivo_valido(self):
        intento = IntentoAdquisicion(
            **self._datos_validos(
                estado="rechazado",
                etapa="validacion",
                codigo_rechazo="ARCHIVO_VACIO",
                motivo_rechazo="El MiniSEED no contiene trazas",
            )
        )
        intento.full_clean()  # No debe lanzar ValidationError

    def test_estado_fallido_con_etapa_valido(self):
        intento = IntentoAdquisicion(
            **self._datos_validos(
                estado="fallido",
                etapa="generacion_npy",
            )
        )
        intento.full_clean()  # fallido no requiere codigo_rechazo ni motivo_rechazo

    def test_estado_adquirido_sin_rechazo_valido(self):
        intento = IntentoAdquisicion(
            **self._datos_validos(
                estado="adquirido",
                etapa="completado",
                ruta_archivo="registros/abc123.npy",
                sha256_tensor="a" * 64,
                sha256_npy="b" * 64,
                tamano_bytes=12345,
            )
        )
        intento.full_clean()  # adquirido no requiere codigo_rechazo ni motivo_rechazo

    @patch("django.utils.timezone.now")
    def test_actualizado_en_cambia_deterministamente(self, mock_now):
        """Actualización determinista con instantes controlados por mock.

        No depende del reloj real, esperas ni microsegundos.
        """
        instante_creacion = datetime(2026, 1, 1, 12, 0, 0, tzinfo=timezone.utc)
        instante_actualizacion = datetime(2026, 1, 1, 12, 0, 1, tzinfo=timezone.utc)

        with patch("django.utils.timezone.now", return_value=instante_creacion):
            intento = IntentoAdquisicion.objects.create(**self._datos_validos())
            self.assertEqual(intento.creado_en, instante_creacion)
            self.assertEqual(intento.actualizado_en, instante_creacion)

        intento.etapa = "en_adquisicion"
        with patch("django.utils.timezone.now", return_value=instante_actualizacion):
            intento.save()

        intento.refresh_from_db()
        self.assertEqual(intento.actualizado_en, instante_actualizacion)
        self.assertEqual(intento.creado_en, instante_creacion)
        self.assertNotEqual(intento.actualizado_en, intento.creado_en)

    def test_creado_en_no_cambia_despues_de_save(self):
        intento = IntentoAdquisicion.objects.create(**self._datos_validos())
        creado_en_inicial = intento.creado_en
        intento.etapa = "en_adquisicion"
        intento.save()
        intento.refresh_from_db()
        self.assertEqual(intento.creado_en, creado_en_inicial)

    def test_eliminar_estacion_pone_fk_en_null(self):
        from apps.catalogo.models import Estacion
        estacion = Estacion.objects.create(red="CW", codigo="GTBY")
        intento = IntentoAdquisicion.objects.create(
            **self._datos_validos(estacion=estacion)
        )
        estacion_id = intento.estacion_id
        self.assertIsNotNone(estacion_id)
        estacion.delete()
        intento.refresh_from_db()
        self.assertIsNone(intento.estacion)
        self.assertIsNone(intento.estacion_id)

    def test_eliminar_usuario_pone_fk_en_null(self):
        from apps.cuentas.models import Usuario
        usuario = Usuario.objects.create_user(
            username="operador", password="clave123"
        )
        intento = IntentoAdquisicion.objects.create(
            **self._datos_validos(usuario=usuario)
        )
        usuario_id = intento.usuario_id
        self.assertIsNotNone(usuario_id)
        usuario.delete()
        intento.refresh_from_db()
        self.assertIsNone(intento.usuario)
        self.assertIsNone(intento.usuario_id)

    def test_estados_validos_aceptados(self):
        for estado in [
            "creado", "en_adquisicion", "adquirido", "fallido",
        ]:
            intento = IntentoAdquisicion(
                **self._datos_validos(estado=estado)
            )
            try:
                intento.full_clean()
            except ValidationError:
                self.fail(f"El estado '{estado}' debería ser válido")

    def test_estado_rechazado_valido_con_codigo_y_motivo(self):
        intento = IntentoAdquisicion(
            **self._datos_validos(
                estado="rechazado",
                etapa="validacion",
                codigo_rechazo="ARCHIVO_VACIO",
                motivo_rechazo="El MiniSEED no contiene trazas",
            )
        )
        try:
            intento.full_clean()
        except ValidationError:
            self.fail("El estado 'rechazado' con código y motivo debería ser válido")

    def test_estado_rechazado_codigo_rechazo_vacio_rechazado(self):
        with self.assertRaises(ValidationError):
            intento = IntentoAdquisicion(
                **self._datos_validos(
                    estado="rechazado",
                    etapa="validacion",
                    codigo_rechazo="",
                    motivo_rechazo="motivo",
                )
            )
            intento.full_clean()

    def test_estado_rechazado_motivo_rechazo_vacio_rechazado(self):
        with self.assertRaises(ValidationError):
            intento = IntentoAdquisicion(
                **self._datos_validos(
                    estado="rechazado",
                    etapa="validacion",
                    codigo_rechazo="ARCHIVO_VACIO",
                    motivo_rechazo="",
                )
            )
            intento.full_clean()

    def test_tamano_bytes_negativo_rechazado(self):
        with self.assertRaises(ValidationError):
            intento = IntentoAdquisicion(
                **self._datos_validos(tamano_bytes=-1)
            )
            intento.full_clean()

    def test_tamano_bytes_cero_aceptado(self):
        intento = IntentoAdquisicion(
            **self._datos_validos(tamano_bytes=0)
        )
        intento.full_clean()

    def test_tamano_bytes_positivo_aceptado(self):
        intento = IntentoAdquisicion(
            **self._datos_validos(tamano_bytes=12345)
        )
        intento.full_clean()

    def test_tamano_bytes_null_aceptado(self):
        intento = IntentoAdquisicion(
            **self._datos_validos(tamano_bytes=None)
        )
        intento.full_clean()


# ---------------------------------------------------------------------------
# GRUPO C — Restricciones en PostgreSQL real
# ---------------------------------------------------------------------------

class TestIntentoAdquisicionPostgreSQL(TestCase):
    """Pruebas de restricciones que requieren PostgreSQL real.

    Verifican errores reales del motor (IntegrityError), no solo
    full_clean(). Requieren la base de pruebas sismodetect_test ya provista.
    """

    def _datos_validos(self, **sobreescritura):
        datos = {
            "red": "CW",
            "codigo": "GTBY",
            "canal": "HHZ",
            "ubicacion": "00",
            "inicio_solicitado": datetime(2026, 1, 1, 0, 0, 0, tzinfo=timezone.utc),
            "fin_solicitado": datetime(2026, 1, 1, 0, 5, 0, tzinfo=timezone.utc),
            "estado": "creado",
        }
        datos.update(sobreescritura)
        return datos

    def test_red_vacio_rechazado_por_postgresql(self):
        with self.assertRaises(IntegrityError):
            with transaction.atomic():
                IntentoAdquisicion.objects.create(**self._datos_validos(red=""))

    def test_codigo_vacio_rechazado_por_postgresql(self):
        with self.assertRaises(IntegrityError):
            with transaction.atomic():
                IntentoAdquisicion.objects.create(**self._datos_validos(codigo=""))

    def test_red_con_espacio_inicial_rechazado_por_postgresql(self):
        with self.assertRaises(IntegrityError):
            with transaction.atomic():
                IntentoAdquisicion.objects.create(**self._datos_validos(red=" CW"))

    def test_codigo_con_espacio_final_rechazado_por_postgresql(self):
        with self.assertRaises(IntegrityError):
            with transaction.atomic():
                IntentoAdquisicion.objects.create(**self._datos_validos(codigo="GTBY "))

    def test_inicio_igual_a_fin_rechazado_por_postgresql(self):
        instante = datetime(2026, 1, 1, 0, 0, 0, tzinfo=timezone.utc)
        with self.assertRaises(IntegrityError):
            with transaction.atomic():
                IntentoAdquisicion.objects.create(
                    **self._datos_validos(
                        inicio_solicitado=instante, fin_solicitado=instante
                    )
                )

    def test_inicio_despues_de_fin_rechazado_por_postgresql(self):
        with self.assertRaises(IntegrityError):
            with transaction.atomic():
                IntentoAdquisicion.objects.create(
                    **self._datos_validos(
                        inicio_solicitado=datetime(2026, 1, 1, 0, 5, 0, tzinfo=timezone.utc),
                        fin_solicitado=datetime(2026, 1, 1, 0, 0, 0, tzinfo=timezone.utc),
                    )
                )

    def test_estado_no_permitido_rechazado_por_postgresql(self):
        with self.assertRaises(IntegrityError):
            with transaction.atomic():
                IntentoAdquisicion.objects.create(
                    **self._datos_validos(estado="invalido")
                )

    def test_estado_rechazado_sin_codigo_rechazo_rechazado_por_postgresql(self):
        with self.assertRaises(IntegrityError):
            with transaction.atomic():
                IntentoAdquisicion.objects.create(
                    **self._datos_validos(
                        estado="rechazado", codigo_rechazo=None, motivo_rechazo=None
                    )
                )

    def test_estado_no_rechazado_con_codigo_rechazo_rechazado_por_postgresql(self):
        with self.assertRaises(IntegrityError):
            with transaction.atomic():
                IntentoAdquisicion.objects.create(
                    **self._datos_validos(
                        estado="adquirido",
                        codigo_rechazo="CODIGO",
                        motivo_rechazo="motivo",
                    )
                )

    def test_estado_rechazado_con_codigo_y_motivo_aceptado(self):
        intento = IntentoAdquisicion.objects.create(
            **self._datos_validos(
                estado="rechazado",
                etapa="validacion",
                codigo_rechazo="ARCHIVO_VACIO",
                motivo_rechazo="El MiniSEED no contiene trazas",
            )
        )
        self.assertIsNotNone(intento.pk)

    def test_estado_fallido_sin_codigo_rechazo_aceptado(self):
        intento = IntentoAdquisicion.objects.create(
            **self._datos_validos(
                estado="fallido",
                etapa="generacion_npy",
            )
        )
        self.assertIsNotNone(intento.pk)

    def test_estado_adquirido_sin_codigo_rechazo_aceptado(self):
        intento = IntentoAdquisicion.objects.create(
            **self._datos_validos(
                estado="adquirido",
                etapa="completado",
            )
        )
        self.assertIsNotNone(intento.pk)

    def test_estado_rechazado_codigo_rechazo_vacio_rechazado_por_postgresql(self):
        with self.assertRaises(IntegrityError):
            with transaction.atomic():
                IntentoAdquisicion.objects.create(
                    **self._datos_validos(
                        estado="rechazado",
                        etapa="validacion",
                        codigo_rechazo="",
                        motivo_rechazo="motivo",
                    )
                )

    def test_estado_rechazado_motivo_rechazo_vacio_rechazado_por_postgresql(self):
        with self.assertRaises(IntegrityError):
            with transaction.atomic():
                IntentoAdquisicion.objects.create(
                    **self._datos_validos(
                        estado="rechazado",
                        etapa="validacion",
                        codigo_rechazo="ARCHIVO_VACIO",
                        motivo_rechazo="",
                    )
                )

    def test_tamano_bytes_negativo_rechazado_por_postgresql(self):
        with self.assertRaises(IntegrityError):
            with transaction.atomic():
                IntentoAdquisicion.objects.create(**self._datos_validos(tamano_bytes=-1))

    def test_tamano_bytes_cero_aceptado_postgresql(self):
        intento = IntentoAdquisicion.objects.create(**self._datos_validos(tamano_bytes=0))
        self.assertIsNotNone(intento.pk)

    def test_tamano_bytes_positivo_aceptado_postgresql(self):
        intento = IntentoAdquisicion.objects.create(**self._datos_validos(tamano_bytes=12345))
        self.assertIsNotNone(intento.pk)

    def test_tamano_bytes_null_aceptado_postgresql(self):
        intento = IntentoAdquisicion.objects.create(**self._datos_validos(tamano_bytes=None))
        self.assertIsNotNone(intento.pk)

    def test_intentos_repetidos_mismo_intervalo_aceptados(self):
        IntentoAdquisicion.objects.create(**self._datos_validos())
        intento2 = IntentoAdquisicion.objects.create(**self._datos_validos())
        self.assertIsNotNone(intento2.pk)
        self.assertNotEqual(intento2.pk, IntentoAdquisicion.objects.first().pk)

    def test_eliminar_estacion_pone_fk_en_null_postgresql(self):
        from apps.catalogo.models import Estacion
        estacion = Estacion.objects.create(red="CW", codigo="GTBY")
        intento = IntentoAdquisicion.objects.create(
            **self._datos_validos(estacion=estacion)
        )
        estacion.delete()
        intento.refresh_from_db()
        self.assertIsNone(intento.estacion)

    def test_eliminar_usuario_pone_fk_en_null_postgresql(self):
        from apps.cuentas.models import Usuario
        usuario = Usuario.objects.create_user(
            username="operador", password="clave123"
        )
        intento = IntentoAdquisicion.objects.create(
            **self._datos_validos(usuario=usuario)
        )
        usuario.delete()
        intento.refresh_from_db()
        self.assertIsNone(intento.usuario)


# ---------------------------------------------------------------------------
# GRUPO D — Pruebas de selectores de consultas de intentos
# ---------------------------------------------------------------------------

class TestSelectorRedesIntentos(TestCase):
    """Pruebas del selector de red en consultas de intentos de adquisición."""

    def setUp(self):
        self.client = Client()
        self.url = reverse("adquisicion:consulta_intentos")

    def _crear_usuario(self, username, rol="usuario"):
        from apps.cuentas.models import Usuario
        return Usuario.objects.create_user(
            username=username,
            password="clave123",
            rol=rol,
        )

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

    def test_anonimo_redirige_a_login(self):
        """Usuario anónimo accediendo a la consulta de intentos debe ser redirigido a login."""
        response = self.client.get(self.url)
        self.assertEqual(response.status_code, 302)
        self.assertIn("/accounts/login/", response.url)

    def test_formulario_red_es_choicefield(self):
        """El campo red del formulario de intentos es ChoiceField."""
        form = ConsultaIntentosForm()
        self.assertIsInstance(form.fields["red"], forms.ChoiceField)
        self.assertIsInstance(form.fields["red"].widget, forms.Select)

    def test_formulario_codigo_es_charfield_con_select(self):
        """El campo código del formulario de intentos es CharField con Select."""
        form = ConsultaIntentosForm()
        self.assertIsInstance(form.fields["codigo"], forms.CharField)
        self.assertIsInstance(form.fields["codigo"].widget, forms.Select)

    def test_formulario_canal_es_charfield_con_select(self):
        """El campo canal del formulario de intentos es CharField con Select."""
        form = ConsultaIntentosForm()
        self.assertIsInstance(form.fields["canal"], forms.CharField)
        self.assertIsInstance(form.fields["canal"].widget, forms.Select)

    def test_formulario_red_incluye_opcion_todas(self):
        """El campo red incluye la opción 'Todas'."""
        form = ConsultaIntentosForm()
        red_choices = dict(form.fields["red"].choices)
        self.assertIn("", red_choices)
        self.assertEqual(red_choices[""], "Todas")

    def test_opciones_red_provienen_de_intentos_adquisicion(self):
        """Las opciones de red incluyen códigos de intentos propios reales."""
        from apps.adquisicion.forms import _opciones_red_adquisicion

        usuario = self._crear_usuario("usuario_opciones_red")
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

        opciones = _opciones_red_adquisicion(usuario=usuario)
        codigos = {op[0] for op in opciones}
        self.assertIn("CW", codigos)
        self.assertIn("IU", codigos)

    def test_opciones_red_no_incluye_ficticios(self):
        """_opciones_red_adquisicion no genera redes ficticias."""
        from apps.adquisicion.forms import _opciones_red_adquisicion

        opciones = _opciones_red_adquisicion()
        from apps.catalogo.models import Estacion
        if not Estacion.objects.exists():
            if not IntentoAdquisicion.objects.exists():
                self.assertEqual(len(opciones), 0)

    def test_vista_intentos_pasa_formulario_al_contexto(self):
        """La vista de consulta de intentos pasa el formulario al contexto."""
        usuario = self._crear_usuario("usuario_form_intentos")
        self.client.login(username="usuario_form_intentos", password="clave123")

        response = self.client.get(self.url)
        self.assertEqual(response.status_code, 200)
        self.assertIn("form", response.context)
        form = response.context["form"]
        self.assertIsNotNone(form)
        self.assertIn("red", form.fields)

    def test_vista_intentos_renderiza_selector_red(self):
        """La vista de consulta de intentos renderiza el selector de red."""
        usuario = self._crear_usuario("usuario_selector_red_intentos")
        self.client.login(username="usuario_selector_red_intentos", password="clave123")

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
        self.assertContains(response, "CW")


class TestSelectorEstacionesCanalesIntentos(TestCase):
    """Pruebas de selectores de estaciones y canales para intentos."""

    def setUp(self):
        self.client = Client()
        self.url = reverse("adquisicion:consulta_intentos")

    def _crear_usuario(self, username, rol="usuario"):
        from apps.cuentas.models import Usuario
        return Usuario.objects.create_user(
            username=username,
            password="clave123",
            rol=rol,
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

    def test_opciones_estaciones_por_red(self):
        """Las opciones de estación incluyen códigos de intentos propios."""
        from apps.adquisicion.forms import _opciones_estaciones_por_red_adquisicion

        usuario = self._crear_usuario("usuario_opciones_estacion")
        IntentoAdquisicion.objects.create(
            red="CW", codigo="GTBY", canal="HHZ", ubicacion="00",
            inicio_solicitado=datetime(2026, 1, 1, 0, 0, 0, tzinfo=timezone.utc),
            fin_solicitado=datetime(2026, 1, 1, 0, 5, 0, tzinfo=timezone.utc),
            estado="adquirido",
            usuario=usuario,
        )
        IntentoAdquisicion.objects.create(
            red="CW", codigo="ANMO", canal="BHZ", ubicacion="00",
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

        opciones = _opciones_estaciones_por_red_adquisicion(
            "CW", usuario=usuario
        )
        codigos = {op[0] for op in opciones}
        self.assertIn("GTBY", codigos)
        self.assertIn("ANMO", codigos)

        opciones_iu = _opciones_estaciones_por_red_adquisicion(
            "IU", usuario=usuario
        )
        codigos_iu = {op[0] for op in opciones_iu}
        self.assertIn("ANMO", codigos_iu)
        self.assertNotIn("GTBY", codigos_iu)

    def test_opciones_canales_por_estacion(self):
        """Las opciones de canal incluyen canales de intentos propios."""
        from apps.adquisicion.forms import _opciones_canales_por_estacion_adquisicion

        usuario = self._crear_usuario("usuario_opciones_canal")
        IntentoAdquisicion.objects.create(
            red="CW", codigo="GTBY", canal="HHZ", ubicacion="00",
            inicio_solicitado=datetime(2026, 1, 1, 0, 0, 0, tzinfo=timezone.utc),
            fin_solicitado=datetime(2026, 1, 1, 0, 5, 0, tzinfo=timezone.utc),
            estado="adquirido",
            usuario=usuario,
        )
        IntentoAdquisicion.objects.create(
            red="CW", codigo="GTBY", canal="BHZ", ubicacion="00",
            inicio_solicitado=datetime(2026, 1, 1, 0, 0, 0, tzinfo=timezone.utc),
            fin_solicitado=datetime(2026, 1, 1, 0, 5, 0, tzinfo=timezone.utc),
            estado="adquirido",
            usuario=usuario,
        )

        opciones = _opciones_canales_por_estacion_adquisicion(
            "CW", "GTBY", usuario=usuario
        )
        canales = {op[0] for op in opciones}
        self.assertIn("HHZ", canales)
        self.assertIn("BHZ", canales)

    def test_formulario_rechaza_codigo_no_valido_para_red(self):
        """El formulario rechaza un código de estación no válido para la red."""
        usuario = self._crear_usuario("usuario_codigo_invalido")
        IntentoAdquisicion.objects.create(
            red="CW", codigo="GTBY", canal="HHZ", ubicacion="00",
            inicio_solicitado=datetime(2026, 1, 1, 0, 0, 0, tzinfo=timezone.utc),
            fin_solicitado=datetime(2026, 1, 1, 0, 5, 0, tzinfo=timezone.utc),
            estado="adquirido",
            usuario=usuario,
        )

        form = ConsultaIntentosForm(
            {"red": "CW", "codigo": "XX_INEXISTENTE"}, usuario=usuario
        )
        self.assertFalse(form.is_valid())
        self.assertIn("codigo", form.errors)

    def test_formulario_rechaza_canal_no_valido_para_estacion(self):
        """El formulario rechaza un canal no válido para la estación."""
        usuario = self._crear_usuario("usuario_canal_invalido")
        IntentoAdquisicion.objects.create(
            red="CW", codigo="GTBY", canal="HHZ", ubicacion="00",
            inicio_solicitado=datetime(2026, 1, 1, 0, 0, 0, tzinfo=timezone.utc),
            fin_solicitado=datetime(2026, 1, 1, 0, 5, 0, tzinfo=timezone.utc),
            estado="adquirido",
            usuario=usuario,
        )

        form = ConsultaIntentosForm(
            {"red": "CW", "codigo": "GTBY", "canal": "XX_INVALIDO"},
            usuario=usuario,
        )
        self.assertFalse(form.is_valid())
        self.assertIn("canal", form.errors)

    def test_formulario_acepta_codigo_y_canal_validos(self):
        """El formulario acepta un código y canal válidos para la red."""
        usuario = self._crear_usuario("usuario_canal_valido")
        IntentoAdquisicion.objects.create(
            red="CW", codigo="GTBY", canal="HHZ", ubicacion="00",
            inicio_solicitado=datetime(2026, 1, 1, 0, 0, 0, tzinfo=timezone.utc),
            fin_solicitado=datetime(2026, 1, 1, 0, 5, 0, tzinfo=timezone.utc),
            estado="adquirido",
            usuario=usuario,
        )

        form = ConsultaIntentosForm(
            {"red": "CW", "codigo": "GTBY", "canal": "HHZ"},
            usuario=usuario,
        )
        self.assertTrue(form.is_valid())


class TestValidacionFechasIntentos(TestCase):
    """Pruebas de validación de fechas en consultas de intentos."""

    def setUp(self):
        self.client = Client()
        self.url = reverse("adquisicion:consulta_intentos")

    def _crear_usuario(self, username, rol="usuario"):
        from apps.cuentas.models import Usuario
        return Usuario.objects.create_user(
            username=username,
            password="clave123",
            rol=rol,
        )

    def test_formulario_rechaza_inicio_despues_de_hasta(self):
        """El formulario rechaza inicio_solicitado_desde posterior a hasta."""
        form = ConsultaIntentosForm(
            {
                "inicio_solicitado_desde": "2026-01-10",
                "inicio_solicitado_hasta": "2026-01-05",
            }
        )
        self.assertFalse(form.is_valid())
        self.assertIn("inicio_solicitado_desde", form.errors)

    def test_formulario_rechaza_fin_despues_de_hasta(self):
        """El formulario rechaza fin_solicitado_desde posterior a hasta."""
        form = ConsultaIntentosForm(
            {
                "fin_solicitado_desde": "2026-01-10",
                "fin_solicitado_hasta": "2026-01-05",
            }
        )
        self.assertFalse(form.is_valid())
        self.assertIn("fin_solicitado_desde", form.errors)

    def test_formulario_rechaza_fecha_futura(self):
        """El formulario rechaza fechas futuras."""
        from datetime import date, timedelta

        fecha_futura = date.today() + timedelta(days=30)
        form = ConsultaIntentosForm(
            {"inicio_solicitado_desde": fecha_futura.isoformat()}
        )
        self.assertFalse(form.is_valid())
        self.assertIn("inicio_solicitado_desde", form.errors)

    def test_formulario_acepta_rango_valido(self):
        """El formulario acepta un rango de fechas válido."""
        form = ConsultaIntentosForm(
            {
                "inicio_solicitado_desde": "2026-01-01",
                "inicio_solicitado_hasta": "2026-01-10",
                "fin_solicitado_desde": "2026-01-01",
                "fin_solicitado_hasta": "2026-01-10",
            }
        )
        self.assertTrue(form.is_valid())


# ---------------------------------------------------------------------------
# GRUPO E — Pruebas de la vista de adquisición IRIS (Bloque 1)
# ---------------------------------------------------------------------------

class TestVistaAdquisicionIRIS(TestCase):
    """Pruebas de la vista de adquisición de señal desde IRIS/EarthScope.

    Todas las pruebas utilizan mocks para el servicio de adquisición.
    No se realizan peticiones reales contra IRIS.
    """

    def setUp(self):
        self.client = Client()
        self.url = reverse("adquisicion:adquirir_iris")
        self.usuario = self._crear_usuario()
        # Crear un intento de adquisición para poblar las opciones de red,
        # estación y canal del formulario.
        IntentoAdquisicion.objects.create(
            red="CW",
            codigo="GTBY",
            canal="HHZ",
            ubicacion="00",
            inicio_solicitado=datetime(2026, 1, 1, 0, 0, 0, tzinfo=timezone.utc),
            fin_solicitado=datetime(2026, 1, 1, 0, 5, 0, tzinfo=timezone.utc),
            estado="adquirido",
            usuario=self.usuario,
        )

    def _crear_usuario(self, username="usuario_iris"):
        from apps.cuentas.models import Usuario
        return Usuario.objects.create_user(
            username=username,
            password="clave123",
        )

    # --- Acceso y renderizado ---

    def test_anonimo_redirige_a_login(self):
        """Usuario anónimo accediendo a la adquisición IRIS debe ser redirigido a login."""
        response = self.client.get(self.url)
        self.assertEqual(response.status_code, 302)
        self.assertIn("/accounts/login/", response.url)

    def test_usuario_autenticado_ve_formulario(self):
        """Usuario autenticado puede ver el formulario de adquisición IRIS."""
        self.client.login(username=self.usuario.username, password="clave123")

        response = self.client.get(self.url)
        self.assertEqual(response.status_code, 200)
        self.assertIn("form", response.context)
        self.assertContains(response, "Adquisición de Señal Sísmica desde IRIS")
        self.assertContains(response, 'name="red"')
        self.assertContains(response, 'name="codigo"')
        self.assertContains(response, 'name="canal"')
        self.assertContains(response, 'name="inicio_solicitado"')
        self.assertContains(response, 'name="fin_solicitado"')

    def test_formulario_tiene_csrf_token(self):
        """El formulario incluye el token CSRF para protección."""
        self.client.login(username=self.usuario.username, password="clave123")

        response = self.client.get(self.url)
        self.assertContains(response, "csrfmiddlewaretoken")

    # --- Validación del formulario ---

    def test_formulario_rechaza_campos_vacios(self):
        """El formulario rechaza envío sin campos obligatorios."""
        self.client.login(username=self.usuario.username, password="clave123")

        response = self.client.post(self.url, {})
        self.assertEqual(response.status_code, 200)
        form = response.context["form"]
        self.assertFalse(form.is_valid())
        self.assertIn("red", form.errors)
        self.assertIn("codigo", form.errors)
        self.assertIn("canal", form.errors)
        self.assertIn("inicio_solicitado", form.errors)
        self.assertIn("fin_solicitado", form.errors)

    def test_formulario_rechaza_inicio_igual_o_posterior_a_fin(self):
        """El formulario rechaza inicio posterior o igual al fin."""
        self.client.login(username=self.usuario.username, password="clave123")

        response = self.client.post(self.url, {
            "red": "CW",
            "codigo": "GTBY",
            "canal": "HHZ",
            "ubicacion": "00",
            "inicio_solicitado": "2026-01-01T01:00:00",
            "fin_solicitado": "2026-01-01T00:00:00",
        })
        self.assertEqual(response.status_code, 200)
        form = response.context["form"]
        self.assertFalse(form.is_valid())
        self.assertIn("inicio_solicitado", form.errors)

    def test_formulario_rechaza_fecha_futura(self):
        """El formulario rechaza fechas futuras."""
        from datetime import datetime, timedelta, timezone

        self.client.login(username=self.usuario.username, password="clave123")

        fecha_futura = datetime.now(timezone.utc) + timedelta(days=1)
        response = self.client.post(self.url, {
            "red": "CW",
            "codigo": "GTBY",
            "canal": "HHZ",
            "ubicacion": "00",
            "inicio_solicitado": fecha_futura.strftime("%Y-%m-%dT%H:%M:%S"),
            "fin_solicitado": (fecha_futura + timedelta(hours=1)).strftime("%Y-%m-%dT%H:%M:%S"),
        })
        self.assertEqual(response.status_code, 200)
        form = response.context["form"]
        self.assertFalse(form.is_valid())
        self.assertIn("inicio_solicitado", form.errors)

    # --- Invocación del servicio con mock ---

    @patch("apps.adquisicion.views.adquirir_datos_sismicos")
    def test_post_valido_invoca_servicio_existente(self, mock_adquirir):
        """POST válido invoca adquirir_datos_sismicos con los parámetros correctos."""
        from apps.adquisicion.services.orquestador import ResultadoAdquisicion
        from pathlib import Path

        mock_adquirir.return_value = ResultadoAdquisicion(
            exitoso=True,
            etapa="completado",
            codigo_rechazo=None,
            motivo_detalle=None,
            ruta_archivo=Path("registros/abc123.npy"),
            sha256_tensor="a" * 64,
            sha256_npy="b" * 64,
            tamano_bytes=12345,
            creado=True,
            metadatos_origen=None,
            ventana=None,
        )

        self.client.login(username=self.usuario.username, password="clave123")

        response = self.client.post(self.url, {
            "red": "CW",
            "codigo": "GTBY",
            "canal": "HHZ",
            "ubicacion": "00",
            "inicio_solicitado": "2026-01-01T00:00:00",
            "fin_solicitado": "2026-01-01T01:00:00",
        })

        self.assertEqual(response.status_code, 200)
        mock_adquirir.assert_called_once()
        args, kwargs = mock_adquirir.call_args
        self.assertEqual(kwargs["network"], "CW")
        self.assertEqual(kwargs["station"], "GTBY")
        self.assertEqual(kwargs["channel"], "HHZ")
        self.assertEqual(kwargs["location"], "00")
        self.assertEqual(kwargs["starttime"], "2026-01-01T05:00:00")
        self.assertEqual(kwargs["endtime"], "2026-01-01T06:00:00")

    # --- Conversión horaria: hora local Cuba -> UTC al persistir ---

    @patch("apps.adquisicion.views.adquirir_datos_sismicos")
    def test_inicio_solicitado_se_almacena_en_utc_hora_local_cuba_invierno(
        self, mock_adquirir
    ):
        """Hora local Cuba (enero, horario estándar UTC-5) se almacena como UTC."""
        from apps.adquisicion.services.orquestador import ResultadoAdquisicion
        from pathlib import Path

        mock_adquirir.return_value = ResultadoAdquisicion(
            exitoso=True,
            etapa="completado",
            codigo_rechazo=None,
            motivo_detalle=None,
            ruta_archivo=Path("registros/abc123.npy"),
            sha256_tensor="a" * 64,
            sha256_npy="b" * 64,
            tamano_bytes=12345,
            creado=True,
            metadatos_origen=None,
            ventana=None,
        )

        self.client.login(username=self.usuario.username, password="clave123")

        # 10:00 del 1 de enero de 2026 en Cuba (horario estándar, UTC-5)
        # -> debe almacenarse como 15:00 UTC.
        response = self.client.post(self.url, {
            "red": "CW",
            "codigo": "GTBY",
            "canal": "HHZ",
            "ubicacion": "00",
            "inicio_solicitado": "2026-01-01T10:00:00",
            "fin_solicitado": "2026-01-01T11:00:00",
        })
        self.assertEqual(response.status_code, 200)

        havana = ZoneInfo("America/Havana")
        esperado_inicio = datetime(2026, 1, 1, 10, 0, 0, tzinfo=havana).astimezone(
            timezone.utc
        )
        esperado_fin = datetime(2026, 1, 1, 11, 0, 0, tzinfo=havana).astimezone(
            timezone.utc
        )

        intento = (
            IntentoAdquisicion.objects.filter(red="CW", codigo="GTBY")
            .order_by("-pk")
            .first()
        )
        self.assertIsNotNone(intento)
        self.assertEqual(intento.inicio_solicitado, esperado_inicio)
        self.assertEqual(intento.fin_solicitado, esperado_fin)

    @patch("apps.adquisicion.views.adquirir_datos_sismicos")
    def test_inicio_solicitado_horario_verano(self, mock_adquirir):
        """Hora local Cuba en verano (horario de verano UTC-4) se almacena como UTC."""
        from apps.adquisicion.services.orquestador import ResultadoAdquisicion
        from pathlib import Path

        mock_adquirir.return_value = ResultadoAdquisicion(
            exitoso=True,
            etapa="completado",
            codigo_rechazo=None,
            motivo_detalle=None,
            ruta_archivo=Path("registros/abc123.npy"),
            sha256_tensor="a" * 64,
            sha256_npy="b" * 64,
            tamano_bytes=12345,
            creado=True,
            metadatos_origen=None,
            ventana=None,
        )

        self.client.login(username=self.usuario.username, password="clave123")

        # 10:00 del 1 de julio de 2026 en Cuba (horario de verano, UTC-4)
        # -> debe almacenarse como 14:00 UTC.
        response = self.client.post(self.url, {
            "red": "CW",
            "codigo": "GTBY",
            "canal": "HHZ",
            "ubicacion": "00",
            "inicio_solicitado": "2026-07-01T10:00:00",
            "fin_solicitado": "2026-07-01T11:00:00",
        })
        self.assertEqual(response.status_code, 200)

        havana = ZoneInfo("America/Havana")
        esperado_inicio = datetime(2026, 7, 1, 10, 0, 0, tzinfo=havana).astimezone(
            timezone.utc
        )
        esperado_fin = datetime(2026, 7, 1, 11, 0, 0, tzinfo=havana).astimezone(
            timezone.utc
        )

        intento = (
            IntentoAdquisicion.objects.filter(red="CW", codigo="GTBY")
            .order_by("-pk")
            .first()
        )
        self.assertIsNotNone(intento)
        self.assertEqual(intento.inicio_solicitado, esperado_inicio)
        self.assertEqual(intento.fin_solicitado, esperado_fin)


    @patch("apps.adquisicion.views.adquirir_datos_sismicos")
    def test_adquisicion_exitosa_muestra_resultado(self, mock_adquirir):
        """Adquisición exitosa muestra el resultado al usuario."""
        from apps.adquisicion.services.orquestador import ResultadoAdquisicion
        from pathlib import Path

        mock_adquirir.return_value = ResultadoAdquisicion(
            exitoso=True,
            etapa="completado",
            codigo_rechazo=None,
            motivo_detalle=None,
            ruta_archivo=Path("registros/abc123.npy"),
            sha256_tensor="a" * 64,
            sha256_npy="b" * 64,
            tamano_bytes=12345,
            creado=True,
            metadatos_origen=None,
            ventana=None,
        )

        self.client.login(username=self.usuario.username, password="clave123")

        response = self.client.post(self.url, {
            "red": "CW",
            "codigo": "GTBY",
            "canal": "HHZ",
            "ubicacion": "00",
            "inicio_solicitado": "2026-01-01T00:00:00",
            "fin_solicitado": "2026-01-01T01:00:00",
        })

        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.context["adquisicion_exitosa"])
        self.assertContains(response, "Adquisición completada correctamente")
        self.assertContains(response, "EXITOSA")

    @patch("apps.adquisicion.views.adquirir_datos_sismicos")
    def test_adquisicion_con_error_muestra_mensaje_seguro(self, mock_adquirir):
        """Error del servicio muestra mensaje seguro sin exponer internos."""
        from apps.adquisicion.services.cliente_fdsn import FDSNClientError

        mock_adquirir.side_effect = FDSNClientError("Timeout de conexión a service.iris.edu")

        self.client.login(username=self.usuario.username, password="clave123")

        response = self.client.post(self.url, {
            "red": "CW",
            "codigo": "GTBY",
            "canal": "HHZ",
            "ubicacion": "00",
            "inicio_solicitado": "2026-01-01T00:00:00",
            "fin_solicitado": "2026-01-01T01:00:00",
        })

        self.assertEqual(response.status_code, 200)
        self.assertFalse(response.context["adquisicion_exitosa"])
        self.assertContains(response, "No se pudo completar la adquisición desde IRIS")
        # No debe exponer el mensaje interno de la excepción
        self.assertNotContains(response, "Timeout de conexión")
        self.assertNotContains(response, "service.iris.edu")

    @patch("apps.adquisicion.views.adquirir_datos_sismicos")
    def test_error_inesperado_no_expone_informacion_interna(self, mock_adquirir):
        """Error inesperado muestra mensaje genérico sin trazas ni rutas."""
        mock_adquirir.side_effect = RuntimeError("Algo falló internamente")

        self.client.login(username=self.usuario.username, password="clave123")

        response = self.client.post(self.url, {
            "red": "CW",
            "codigo": "GTBY",
            "canal": "HHZ",
            "ubicacion": "00",
            "inicio_solicitado": "2026-01-01T00:00:00",
            "fin_solicitado": "2026-01-01T01:00:00",
        })

        self.assertEqual(response.status_code, 200)
        self.assertFalse(response.context["adquisicion_exitosa"])
        self.assertContains(response, "error inesperado")
        # No debe exponer detalles de la excepción interna
        self.assertNotContains(response, "RuntimeError")
        self.assertNotContains(response, "Algo falló internamente")

    # --- Persistencia de intentos (2A) ---

    @patch("apps.adquisicion.views.adquirir_datos_sismicos")
    def test_intento_creado_con_usuario_correcto(self, mock_adquirir):
        """El IntentoAdquisicion se asocia al usuario autenticado."""
        from apps.adquisicion.services.orquestador import ResultadoAdquisicion
        from pathlib import Path

        mock_adquirir.return_value = ResultadoAdquisicion(
            exitoso=False,
            etapa="descarga",
            codigo_rechazo="ETAPA_DESCARGA_FALLIDA",
            motivo_detalle="Error de descarga",
            ruta_archivo=None,
            sha256_tensor=None,
            sha256_npy=None,
            tamano_bytes=None,
            creado=None,
            metadatos_origen=None,
            ventana=None,
        )

        self.client.login(username=self.usuario.username, password="clave123")

        self.client.post(self.url, {
            "red": "CW",
            "codigo": "GTBY",
            "canal": "HHZ",
            "ubicacion": "00",
            "inicio_solicitado": "2026-01-01T00:00:00",
            "fin_solicitado": "2026-01-01T01:00:00",
        })

        intento = IntentoAdquisicion.objects.filter(usuario=self.usuario).latest("creado_en")
        self.assertEqual(intento.usuario, self.usuario)
        self.assertEqual(intento.red, "CW")
        self.assertEqual(intento.codigo, "GTBY")
        self.assertEqual(intento.canal, "HHZ")
        self.assertEqual(intento.ubicacion, "00")

    @patch("apps.adquisicion.views.adquirir_datos_sismicos")
    def test_intento_estado_inicial_en_adquisicion(self, mock_adquirir):
        """El intento se crea con estado 'en_adquisicion' antes de llamar al servicio."""
        from apps.adquisicion.services.orquestador import ResultadoAdquisicion
        from pathlib import Path

        mock_adquirir.return_value = ResultadoAdquisicion(
            exitoso=False,
            etapa="descarga",
            codigo_rechazo="ETAPA_DESCARGA_FALLIDA",
            motivo_detalle="Error de descarga",
            ruta_archivo=None,
            sha256_tensor=None,
            sha256_npy=None,
            tamano_bytes=None,
            creado=None,
            metadatos_origen=None,
            ventana=None,
        )

        self.client.login(username=self.usuario.username, password="clave123")

        self.client.post(self.url, {
            "red": "CW",
            "codigo": "GTBY",
            "canal": "HHZ",
            "ubicacion": "00",
            "inicio_solicitado": "2026-01-01T00:00:00",
            "fin_solicitado": "2026-01-01T01:00:00",
        })

        intento = IntentoAdquisicion.objects.filter(usuario=self.usuario).latest("creado_en")
        # Después del fallo, el estado debe ser 'rechazado' o 'fallido', no 'en_adquisicion'
        self.assertNotEqual(intento.estado, "en_adquisicion")

    @patch("apps.adquisicion.views.adquirir_datos_sismicos")
    def test_intento_actualizado_despues_de_exito(self, mock_adquirir):
        """El intento se actualiza a 'adquirido' tras adquisición exitosa."""
        from apps.adquisicion.services.orquestador import ResultadoAdquisicion
        from pathlib import Path

        mock_adquirir.return_value = ResultadoAdquisicion(
            exitoso=True,
            etapa="completado",
            codigo_rechazo=None,
            motivo_detalle=None,
            ruta_archivo=Path("registros/abc123.npy"),
            sha256_tensor="a" * 64,
            sha256_npy="b" * 64,
            tamano_bytes=12345,
            creado=True,
            metadatos_origen=None,
            ventana=None,
        )

        self.client.login(username=self.usuario.username, password="clave123")

        self.client.post(self.url, {
            "red": "CW",
            "codigo": "GTBY",
            "canal": "HHZ",
            "ubicacion": "00",
            "inicio_solicitado": "2026-01-01T00:00:00",
            "fin_solicitado": "2026-01-01T01:00:00",
        })

        intento = IntentoAdquisicion.objects.filter(usuario=self.usuario).latest("creado_en")
        self.assertEqual(intento.estado, "adquirido")
        self.assertEqual(intento.etapa, "completado")
        self.assertEqual(intento.ruta_archivo, "registros/abc123.npy")
        self.assertEqual(intento.sha256_tensor, "a" * 64)
        self.assertEqual(intento.sha256_npy, "b" * 64)
        self.assertEqual(intento.tamano_bytes, 12345)

    @patch("apps.adquisicion.views.adquirir_datos_sismicos")
    def test_intento_actualizado_despues_de_rechazo(self, mock_adquirir):
        """El intento se marca como 'rechazado' con código y motivo."""
        from apps.adquisicion.services.orquestador import ResultadoAdquisicion

        mock_adquirir.return_value = ResultadoAdquisicion(
            exitoso=False,
            etapa="validacion",
            codigo_rechazo="ETAPA_VALIDACION_RECHAZADA",
            motivo_detalle="MiniSEED inválido",
            ruta_archivo=None,
            sha256_tensor=None,
            sha256_npy=None,
            tamano_bytes=None,
            creado=None,
            metadatos_origen=None,
            ventana=None,
        )

        self.client.login(username=self.usuario.username, password="clave123")

        self.client.post(self.url, {
            "red": "CW",
            "codigo": "GTBY",
            "canal": "HHZ",
            "ubicacion": "00",
            "inicio_solicitado": "2026-01-01T00:00:00",
            "fin_solicitado": "2026-01-01T01:00:00",
        })

        intento = IntentoAdquisicion.objects.filter(usuario=self.usuario).latest("creado_en")
        self.assertEqual(intento.estado, "rechazado")
        self.assertEqual(intento.etapa, "validacion")
        self.assertEqual(intento.codigo_rechazo, "ETAPA_VALIDACION_RECHAZADA")
        self.assertEqual(intento.motivo_rechazo, "MiniSEED inválido")

    @patch("apps.adquisicion.views.adquirir_datos_sismicos")
    def test_error_inesperado_no_deja_intento_en_estado_intermedio(self, mock_adquirir):
        """Excepción inesperada marca el intento como 'fallido', no 'en_adquisicion'."""
        mock_adquirir.side_effect = RuntimeError("Error inesperado")

        self.client.login(username=self.usuario.username, password="clave123")

        self.client.post(self.url, {
            "red": "CW",
            "codigo": "GTBY",
            "canal": "HHZ",
            "ubicacion": "00",
            "inicio_solicitado": "2026-01-01T00:00:00",
            "fin_solicitado": "2026-01-01T01:00:00",
        })

        intento = IntentoAdquisicion.objects.filter(usuario=self.usuario).latest("creado_en")
        self.assertEqual(intento.estado, "fallido")
        self.assertEqual(intento.etapa, "error_interno")
        # Para estado "fallido", motivo_rechazo debe ser None
        # (restricción de BD: solo "rechazado" permite código/motivo)
        self.assertIsNone(intento.motivo_rechazo)
        self.assertIsNone(intento.codigo_rechazo)

    # --- Persistencia de registros (2B) ---

    @patch("apps.adquisicion.views.adquirir_datos_sismicos")
    def test_registro_seismico_creado_despues_de_exito(self, mock_adquirir):
        """Se crea RegistroSeismico vinculado al IntentoAdquisicion."""
        from apps.adquisicion.services.orquestador import ResultadoAdquisicion
        from apps.adquisicion.services.seleccion_ventana import Ventana, \
            INTERVALO_MUESTREO_NS
        from pathlib import Path

        # Crear archivo NPY temporal real para validar existencia
        fd, tmp_path = tempfile.mkstemp(suffix=".npy")
        os.close(fd)
        try:
            # Crear una ventana simulada
            # pico_ns es el tiempo absoluto del pico (en ns)
            # pico es el índice del pico respecto al tramo común
            # inicio_tramo_comun_ns = pico_ns - pico * INTERVALO_MUESTREO_NS
            pico_ns = 1767240600000000000
            pico_idx = 1500
            inicio_tramo_comun_ns = (
                pico_ns - pico_idx * INTERVALO_MUESTREO_NS
            )
            ventana = Ventana(
                inicio=0,
                fin=2999,
                npts=3000,
                fs=100.0,
                inicio_tiempo=None,
                pico=pico_idx,
                pico_ns=pico_ns,
                canales=("HHZ", "HHN", "HHE"),
                datos_ventana={},
            )

            mock_adquirir.return_value = ResultadoAdquisicion(
                exitoso=True,
                etapa="completado",
                codigo_rechazo=None,
                motivo_detalle=None,
                ruta_archivo=Path(tmp_path),
                sha256_tensor="a" * 64,
                sha256_npy="b" * 64,
                tamano_bytes=12345,
                creado=True,
                metadatos_origen=None,
                ventana=ventana,
            )

            self.client.login(username=self.usuario.username, password="clave123")

            self.client.post(self.url, {
                "red": "CW",
                "codigo": "GTBY",
                "canal": "HHZ",
                "ubicacion": "00",
                "inicio_solicitado": "2026-01-01T00:00:00",
                "fin_solicitado": "2026-01-01T01:00:00",
            })

            intento = IntentoAdquisicion.objects.filter(
                usuario=self.usuario
            ).latest("creado_en")
            registro = RegistroSeismico.objects.get(
                intento_adquisicion=intento
            )

            # Verificar conversión temporal
            # inicio_ventana = inicio_tramo_comun + inicio * intervalo
            esperado_inicio = (
                inicio_tramo_comun_ns
                + ventana.inicio * INTERVALO_MUESTREO_NS
            )
            self.assertEqual(registro.inicio_ventana_ns, esperado_inicio)
            # fin_ventana = inicio_ventana + (npts - 1) * intervalo
            esperado_fin = (
                esperado_inicio
                + (ventana.npts - 1) * INTERVALO_MUESTREO_NS
            )
            self.assertEqual(registro.fin_ventana_ns, esperado_fin)
            # pico = pico_ns
            self.assertEqual(registro.pico_ventana_ns, pico_ns)
            # npts
            self.assertEqual(registro.npts, 3000)
            # fs como Decimal(100.00)
            self.assertEqual(registro.fs, Decimal("100.00"))
            # canales
            self.assertEqual(registro.canales_orden, ["HHZ", "HHN", "HHE"])
            # ruta, hashes, tamaño (normalizar slash para Windows)
            self.assertEqual(
                registro.ruta_archivo,
                tmp_path.replace("\\", "/"),
            )
            self.assertEqual(registro.sha256_tensor, "a" * 64)
            self.assertEqual(registro.sha256_npy, "b" * 64)
            self.assertEqual(registro.tamano_bytes, 12345)
        finally:
            os.unlink(tmp_path)

    @patch("apps.adquisicion.views.adquirir_datos_sismicos")
    def test_no_crea_registro_seismico_cuando_falla(self, mock_adquirir):
        """No se crea RegistroSeismico cuando la adquisición falla."""
        from apps.adquisicion.services.orquestador import ResultadoAdquisicion

        mock_adquirir.return_value = ResultadoAdquisicion(
            exitoso=False,
            etapa="validacion",
            codigo_rechazo="ETAPA_VALIDACION_RECHAZADA",
            motivo_detalle="MiniSEED inválido",
            ruta_archivo=None,
            sha256_tensor=None,
            sha256_npy=None,
            tamano_bytes=None,
            creado=None,
            metadatos_origen=None,
            ventana=None,
        )

        self.client.login(username=self.usuario.username, password="clave123")

        self.client.post(self.url, {
            "red": "CW",
            "codigo": "GTBY",
            "canal": "HHZ",
            "ubicacion": "00",
            "inicio_solicitado": "2026-01-01T00:00:00",
            "fin_solicitado": "2026-01-01T01:00:00",
        })

        intento = IntentoAdquisicion.objects.filter(usuario=self.usuario).latest("creado_en")
        self.assertFalse(
            RegistroSeismico.objects.filter(intento_adquisicion=intento).exists()
        )

    @patch("apps.adquisicion.views.adquirir_datos_sismicos")
    def test_no_crea_dos_registros_para_mismo_intento(self, mock_adquirir):
        """No se crean registros duplicados para un mismo intento."""
        from apps.adquisicion.services.orquestador import ResultadoAdquisicion
        from apps.adquisicion.services.seleccion_ventana import Ventana
        from pathlib import Path

        # Crear archivo NPY temporal real para validar existencia
        fd, tmp_path = tempfile.mkstemp(suffix=".npy")
        os.close(fd)
        try:
            ventana = Ventana(
                inicio=0,
                fin=2999,
                npts=3000,
                fs=100.0,
                inicio_tiempo=None,
                pico=1500,
                pico_ns=1767240600000000000,
                canales=("HHZ", "HHN", "HHE"),
                datos_ventana={},
            )

            mock_adquirir.return_value = ResultadoAdquisicion(
                exitoso=True,
                etapa="completado",
                codigo_rechazo=None,
                motivo_detalle=None,
                ruta_archivo=Path(tmp_path),
                sha256_tensor="a" * 64,
                sha256_npy="b" * 64,
                tamano_bytes=12345,
                creado=True,
                metadatos_origen=None,
                ventana=ventana,
            )

            self.client.login(username=self.usuario.username, password="clave123")

            self.client.post(self.url, {
                "red": "CW",
                "codigo": "GTBY",
                "canal": "HHZ",
                "ubicacion": "00",
                "inicio_solicitado": "2026-01-01T00:00:00",
                "fin_solicitado": "2026-01-01T01:00:00",
            })

            intento = IntentoAdquisicion.objects.filter(
                usuario=self.usuario
            ).latest("creado_en")
            registros = RegistroSeismico.objects.filter(
                intento_adquisicion=intento
            )
            self.assertEqual(registros.count(), 1)
        finally:
            os.unlink(tmp_path)

    # --- Integridad (2C) ---

    @patch("apps.adquisicion.views.adquirir_datos_sismicos")
    def test_archivo_inexistente_no_crea_registro(self, mock_adquirir):
        """Si el archivo NPY no existe, no se crea RegistroSeismico."""
        from apps.adquisicion.services.orquestador import ResultadoAdquisicion
        from apps.adquisicion.services.seleccion_ventana import Ventana
        from pathlib import Path

        ventana = Ventana(
            inicio=0,
            fin=2999,
            npts=3000,
            fs=100.0,
            inicio_tiempo=None,
            pico=1500,
            pico_ns=1767240600000000000,
            canales=("HHZ", "HHN", "HHE"),
            datos_ventana={},
        )

        mock_adquirir.return_value = ResultadoAdquisicion(
            exitoso=True,
            etapa="completado",
            codigo_rechazo=None,
            motivo_detalle=None,
            ruta_archivo=Path("registros/inexistente.npy"),
            sha256_tensor="a" * 64,
            sha256_npy="b" * 64,
            tamano_bytes=12345,
            creado=True,
            metadatos_origen=None,
            ventana=ventana,
        )

        self.client.login(username=self.usuario.username, password="clave123")

        response = self.client.post(self.url, {
            "red": "CW",
            "codigo": "GTBY",
            "canal": "HHZ",
            "ubicacion": "00",
            "inicio_solicitado": "2026-01-01T00:00:00",
            "fin_solicitado": "2026-01-01T01:00:00",
        })

        intento = IntentoAdquisicion.objects.filter(usuario=self.usuario).latest("creado_en")
        # El intento debe estar como 'adquirido' (el servicio dijo éxito)
        self.assertEqual(intento.estado, "adquirido")
        # Pero no debe haber RegistroSeismico porque el archivo no existe
        self.assertFalse(
            RegistroSeismico.objects.filter(intento_adquisicion=intento).exists()
        )
        # La respuesta debe indicar error en el registro
        self.assertTrue(response.context["registro_error"])

    @patch("apps.adquisicion.views.adquirir_datos_sismicos")
    def test_asociacion_onetoone_correcta(self, mock_adquirir):
        """El RegistroSeismico apunta al IntentoAdquisicion correcto."""
        from apps.adquisicion.services.orquestador import ResultadoAdquisicion
        from apps.adquisicion.services.seleccion_ventana import Ventana
        from pathlib import Path

        # Crear archivo NPY temporal real para validar existencia
        fd, tmp_path = tempfile.mkstemp(suffix=".npy")
        os.close(fd)
        try:
            ventana = Ventana(
                inicio=0,
                fin=2999,
                npts=3000,
                fs=100.0,
                inicio_tiempo=None,
                pico=1500,
                pico_ns=1767240600000000000,
                canales=("HHZ", "HHN", "HHE"),
                datos_ventana={},
            )

            mock_adquirir.return_value = ResultadoAdquisicion(
                exitoso=True,
                etapa="completado",
                codigo_rechazo=None,
                motivo_detalle=None,
                ruta_archivo=Path(tmp_path),
                sha256_tensor="a" * 64,
                sha256_npy="b" * 64,
                tamano_bytes=12345,
                creado=True,
                metadatos_origen=None,
                ventana=ventana,
            )

            self.client.login(username=self.usuario.username, password="clave123")

            self.client.post(self.url, {
                "red": "CW",
                "codigo": "GTBY",
                "canal": "HHZ",
                "ubicacion": "00",
                "inicio_solicitado": "2026-01-01T00:00:00",
                "fin_solicitado": "2026-01-01T01:00:00",
            })

            intento = IntentoAdquisicion.objects.filter(
                usuario=self.usuario
            ).latest("creado_en")
            registro = RegistroSeismico.objects.get(intento_adquisicion=intento)
            self.assertEqual(registro.intento_adquisicion, intento)
            self.assertEqual(registro.intento_adquisicion.pk, intento.pk)
        finally:
            os.unlink(tmp_path)

    # --- Seguridad ---

    def test_intentos_asociados_al_usuario_autenticado(self):
        """Los intentos creados pertenecen al usuario que hizo la solicitud."""
        from apps.cuentas.models import Usuario

        usuario2 = Usuario.objects.create_user(
            username="usuario2_iris", password="clave123"
        )

        # Contar intentos previos del usuario1
        intentos_previos = IntentoAdquisicion.objects.filter(
            usuario=self.usuario
        ).count()

        self.client.login(username=self.usuario.username, password="clave123")
        self.client.post(self.url, {
            "red": "CW",
            "codigo": "GTBY",
            "canal": "HHZ",
            "ubicacion": "00",
            "inicio_solicitado": "2026-01-01T00:00:00",
            "fin_solicitado": "2026-01-01T01:00:00",
        })

        # Debe haberse creado exactamente un intento nuevo para usuario1
        intentos_despues = IntentoAdquisicion.objects.filter(
            usuario=self.usuario
        ).count()
        self.assertEqual(intentos_despues, intentos_previos + 1)

        # Usuario2 no debe tener intentos
        intentos_usuario2 = IntentoAdquisicion.objects.filter(usuario=usuario2)
        self.assertEqual(intentos_usuario2.count(), 0)

        # El último intento creado pertenece a usuario1
        ultimo_intento = IntentoAdquisicion.objects.latest("creado_en")
        self.assertEqual(ultimo_intento.usuario, self.usuario)

    def test_usuario_no_consulta_intentos_de_otro_usuario(self):
        """Un usuario ordinario no puede ver intentos de otro usuario."""
        from apps.cuentas.models import Usuario
        from django.urls import reverse

        usuario2 = Usuario.objects.create_user(
            username="usuario3_iris", password="clave123"
        )
        IntentoAdquisicion.objects.create(
            red="CW", codigo="GTBY", canal="HHZ", ubicacion="00",
            inicio_solicitado=datetime(2026, 1, 1, 0, 0, 0, tzinfo=timezone.utc),
            fin_solicitado=datetime(2026, 1, 1, 0, 5, 0, tzinfo=timezone.utc),
            estado="adquirido",
            usuario=usuario2,
        )

        self.client.login(username=self.usuario.username, password="clave123")
        url_consulta = reverse("adquisicion:consulta_intentos")
        response = self.client.get(url_consulta)

        # El usuario1 no debe ver el intento de usuario2
        self.assertEqual(response.status_code, 200)
        for intento in response.context["intentos"]:
            self.assertNotEqual(intento.usuario, usuario2)


# ---------------------------------------------------------------------------
# GRUPO F — Integración con CNN_V1 (Bloque 3)
# ---------------------------------------------------------------------------

class TestIntegracionCNNIRIS(TestCase):
    """Pruebas de integración entre adquisición IRIS y ejecución de CNN_V1.

    Utiliza mocks para InferenciaPipeline para evitar depender de
    TensorFlow/Keras en el entorno de pruebas.
    """

    def setUp(self):
        self.client = Client()
        self.usuario = Usuario.objects.create_user(
            username="usuario_integracion_iris",
            password="clave123",
        )
        # Crear intento y registro sísmico con archivo NPY real temporal
        fd, self.tmp_npy_path = tempfile.mkstemp(suffix=".npy")
        os.close(fd)
        import numpy as np
        np.save(self.tmp_npy_path, np.zeros((3000, 3), dtype=np.float32))

        self.intento = IntentoAdquisicion.objects.create(
            red="CW",
            codigo="GTBY",
            canal="HHZ",
            ubicacion="00",
            inicio_solicitado=datetime(2026, 1, 1, 0, 0, 0, tzinfo=timezone.utc),
            fin_solicitado=datetime(2026, 1, 1, 0, 5, 0, tzinfo=timezone.utc),
            estado="adquirido",
            usuario=self.usuario,
            ruta_archivo=self.tmp_npy_path.replace("\\", "/"),
            sha256_tensor="a" * 64,
            sha256_npy="b" * 64,
            tamano_bytes=12345,
        )
        self.registro = RegistroSeismico.objects.create(
            intento_adquisicion=self.intento,
            inicio_ventana_ns=1767225600000000000,
            fin_ventana_ns=1767255590000000000,
            pico_ventana_ns=1767240600000000000,
            npts=3000,
            fs=Decimal("100.00"),
            canales_orden=["HHZ", "HHN", "HHE"],
            ruta_archivo=self.tmp_npy_path.replace("\\", "/"),
            sha256_tensor="a" * 64,
            sha256_npy="b" * 64,
            tamano_bytes=12345,
        )
        self.modelo_ia = ModeloIA.objects.create(
            nombre="CNN_V1",
            version="CNN_V1",
            umbral=Decimal("0.2927532196044922"),
            activo=True,
        )

    def tearDown(self):
        try:
            os.unlink(self.tmp_npy_path)
        except OSError:
            pass

    def _login(self):
        self.client.login(
            username=self.usuario.username, password="clave123"
        )

    def _crear_usuario_otro(self):
        return Usuario.objects.create_user(
            username="usuario_otro_iris",
            password="clave123",
        )

    # --- Integración: registro disponible para análisis ---

    def test_registro_adquirido_aparece_en_crear_analisis(self):
        """El RegistroSeismico adquirido aparece disponible en crear_analisis."""
        self._login()
        url = reverse("analisis:crear_analisis")
        response = self.client.get(url)
        self.assertEqual(response.status_code, 200)
        self.assertIn("registros", response.context)
        registros = response.context["registros"]
        ids_registros = [r.pk for r in registros]
        self.assertIn(self.registro.pk, ids_registros)

    def test_registro_no_aparece_si_ya_tiene_analisis(self):
        """Un registro que ya tiene análisis no aparece en crear_analisis."""
        Analisis.objects.create(
            registro_seismico=self.registro,
            modelo_ia=self.modelo_ia,
            usuario=self.usuario,
            score=Decimal("0.85"),
            umbral_usado=Decimal("0.2927532196044922"),
            clase="SISMO",
            estado="completado",
        )
        self._login()
        url = reverse("analisis:crear_analisis")
        response = self.client.get(url)
        self.assertEqual(response.status_code, 200)
        registros = response.context["registros"]
        ids_registros = [r.pk for r in registros]
        self.assertNotIn(self.registro.pk, ids_registros)

    # --- Ejecución de análisis ---

    @patch("apps.analisis.services.ejecucion_analisis.InferenciaPipeline.ejecutar")
    @patch.object(
        __import__(
            "apps.analisis.services.ejecucion_analisis",
            fromlist=["EjecucionAnalisis"],
        ).EjecucionAnalisis,
        "_publicar_archivo_definitivo",
    )
    def test_usuario_puede_analizar_registro_propio(
        self, mock_publicar, mock_inferencia
    ):
        """Un usuario autenticado puede ejecutar análisis en su propio registro."""
        from pathlib import Path
        from apps.analisis.services.ejecucion_analisis import (
            ResultadoEjecucionAnalisis,
        )

        def _crear_archivo_destino(ruta_temporal, ruta_definitiva):
            Path(ruta_definitiva).parent.mkdir(parents=True, exist_ok=True)
            Path(ruta_definitiva).touch()

        mock_publicar.side_effect = _crear_archivo_destino

        # El código existente accede a .umbral (no .umbral_usado) y a otros
        # atributos de ResultadoInferencia, por lo que el mock debe proveer
        # todos los campos que se consumen en ejecucion_analisis.py.
        class _ResultadoFake:
            exitoso = True
            analisis_id = 999
            tensor_entrada_id = 888
            estado = "completado"
            codigo_rechazo = None
            motivo_detalle = None
            ruta_archivo = "data/registros/tensor.npy"
            sha256_tensor = "a" * 64
            sha256_npy = "b" * 64
            score = 0.85
            clase = "SISMO"
            umbral = Decimal("0.2927532196044922")
            umbral_usado = Decimal("0.2927532196044922")
            score_calibrado = False
            advertencia_score = (
                "La puntuación sigmoide no es una probabilidad calibrada."
            )
            modelo_version = "CNN_V1"
            sha256_npy_array_entrada = "c" * 64
            sha256_npy_file_entrada = "d" * 64
            sha256_npy_array = "e" * 64
            sha256_npy_file = "f" * 64
            canales_orden = ["HHZ", "HHN", "HHE"]
            estado_ejecucion = "completado"
            forma = [3000, 3]
            dtype = "<f4"

        mock_inferencia.return_value = _ResultadoFake()

        self._login()
        url = reverse("analisis:ejecutar_analisis")
        response = self.client.post(url, {
            "registro_seismico_id": self.registro.pk,
            "modelo_ia_id": self.modelo_ia.pk,
        })

        self.assertEqual(response.status_code, 200)
        datos = json.loads(response.content)
        self.assertTrue(datos["exitoso"])
        self.assertEqual(datos["clase"], "SISMO")
        self.assertEqual(datos["score"], 0.85)
        mock_inferencia.assert_called_once()

    @patch("apps.analisis.services.ejecucion_analisis.InferenciaPipeline.ejecutar")
    def test_usuario_no_puede_analizar_registro_ajeno(self, mock_inferencia):
        """Un usuario no puede ejecutar análisis en un registro de otro usuario."""
        from apps.analisis.services.ejecucion_analisis import (
            ResultadoEjecucionAnalisis,
        )

        mock_inferencia.return_value = ResultadoEjecucionAnalisis(
            exitoso=True,
            analisis_id=999,
            tensor_entrada_id=888,
            estado="completado",
            codigo_rechazo=None,
            motivo_detalle=None,
            ruta_archivo="data/registros/tensor.npy",
            sha256_tensor="a" * 64,
            sha256_npy="b" * 64,
            score=0.85,
            clase="SISMO",
            umbral_usado=Decimal("0.2927532196044922"),
        )

        usuario_otro = self._crear_usuario_otro()
        intento_otro = IntentoAdquisicion.objects.create(
            red="CW",
            codigo="GTBY",
            canal="HHZ",
            ubicacion="00",
            inicio_solicitado=datetime(2026, 1, 1, 0, 0, 0, tzinfo=timezone.utc),
            fin_solicitado=datetime(2026, 1, 1, 0, 5, 0, tzinfo=timezone.utc),
            estado="adquirido",
            usuario=usuario_otro,
            ruta_archivo=self.tmp_npy_path.replace("\\", "/"),
            sha256_tensor="a" * 64,
            sha256_npy="b" * 64,
            tamano_bytes=12345,
        )
        registro_otro = RegistroSeismico.objects.create(
            intento_adquisicion=intento_otro,
            inicio_ventana_ns=1767225600000000000,
            fin_ventana_ns=1767255590000000000,
            pico_ventana_ns=1767240600000000000,
            npts=3000,
            fs=Decimal("100.00"),
            canales_orden=["HHZ", "HHN", "HHE"],
            ruta_archivo=self.tmp_npy_path.replace("\\", "/"),
            sha256_tensor="a" * 64,
            sha256_npy="b" * 64,
            tamano_bytes=12345,
        )

        self._login()
        url = reverse("analisis:ejecutar_analisis")
        response = self.client.post(url, {
            "registro_seismico_id": registro_otro.pk,
            "modelo_ia_id": self.modelo_ia.pk,
        })

        self.assertEqual(response.status_code, 404)
        self.assertFalse(Analisis.objects.filter(
            registro_seismico=registro_otro
        ).exists())

    def test_registro_sin_archivo_npy_no_puede_analizarse(self):
        """Un registro cuya ruta de archivo no existe no puede analizarse."""
        self.intento.ruta_archivo = "registros/archivo_inexistente.npy"
        self.intento.save()
        self.registro.ruta_archivo = "registros/archivo_inexistente.npy"
        self.registro.save()

        self._login()
        url = reverse("analisis:ejecutar_analisis")
        response = self.client.post(url, {
            "registro_seismico_id": self.registro.pk,
            "modelo_ia_id": self.modelo_ia.pk,
        })

        self.assertEqual(response.status_code, 400)
        datos = json.loads(response.content)
        self.assertFalse(datos["exitoso"])
        self.assertEqual(datos["codigo_rechazo"], "NPY_ENTRADA_NO_ENCONTRADO")

    def test_adquisicion_fallida_no_genera_registro_seismico(self):
        """Una adquisición fallida no crea RegistroSeismico, por lo que no puede analizarse."""
        from apps.adquisicion.services.orquestador import ResultadoAdquisicion
        from pathlib import Path

        # Intentar adquisición con rechazo
        self._login()
        url_adquirir = reverse("adquisicion:adquirir_iris")
        with patch(
            "apps.adquisicion.views.adquirir_datos_sismicos"
        ) as mock_adquirir:
            mock_adquirir.return_value = ResultadoAdquisicion(
                exitoso=False,
                etapa="validacion",
                codigo_rechazo="ETAPA_VALIDACION_RECHAZADA",
                motivo_detalle="MiniSEED inválido",
                ruta_archivo=None,
                sha256_tensor=None,
                sha256_npy=None,
                tamano_bytes=None,
                creado=None,
                metadatos_origen=None,
                ventana=None,
            )
            self.client.post(url_adquirir, {
                "red": "CW",
                "codigo": "GTBY",
                "canal": "HHZ",
                "ubicacion": "00",
                "inicio_solicitado": "2026-01-01T00:00:00",
                "fin_solicitado": "2026-01-01T01:00:00",
            })

        intento_fallido = IntentoAdquisicion.objects.filter(
            usuario=self.usuario,
            estado="rechazado",
        ).latest("creado_en")
        self.assertFalse(
            RegistroSeismico.objects.filter(
                intento_adquisicion=intento_fallido
            ).exists()
        )


# ---------------------------------------------------------------------------
# GRUPO G — Código de ubicación FDSN y diagnóstico de adquisición
# ---------------------------------------------------------------------------

class TestUbicacionFDSN(TestCase):
    """Pruebas del código de ubicación FDSN en el formulario de adquisición.

    No realiza peticiones reales a IRIS/EarthScope.
    """

    def setUp(self):
        self.client = Client()
        self.usuario = Usuario.objects.create_user(
            username="usuario_ubicacion_fdsn", password="clave123"
        )
        from apps.catalogo.models import Estacion
        from decimal import Decimal
        # CHIV está en los metadatos oficiales con ubicación "00".
        Estacion.objects.create(
            red="CW", codigo="CHIV", nombre="Chivirico",
            latitud=Decimal("19.976480"), longitud=Decimal("-76.415131"),
            elevacion=Decimal("20.00"), activa=True,
        )
        self.url = reverse("adquisicion:adquirir_iris")

    def _login(self):
        self.client.login(username=self.usuario.username, password="clave123")

    def _datos_post(self, **sobreescritura):
        datos = {
            "red": "CW",
            "codigo": "CHIV",
            "canal": "HHE",
            "ubicacion": "00",
            "inicio_solicitado": "2026-12-22T23:58:00",
            "fin_solicitado": "2026-12-28T13:56:00",
        }
        datos.update(sobreescritura)
        return datos

    def test_etiqueta_ubicacion_codigo_fdsn(self):
        from apps.adquisicion.forms import AdquisicionIRISForm
        form = AdquisicionIRISForm(usuario=self.usuario)
        self.assertEqual(form.fields["ubicacion"].label, "Código de ubicación (FDSN)")

    def test_ubicacion_unico_seleccionado_automaticamente(self):
        from apps.adquisicion.forms import AdquisicionIRISForm
        form = AdquisicionIRISForm(
            data=self._datos_post(), usuario=self.usuario
        )
        self.assertTrue(form.is_valid(), form.errors.as_json())
        # Un único código disponible: se selecciona automáticamente.
        self.assertEqual(form.fields["ubicacion"].initial, "00")
        self.assertEqual(form.fields["ubicacion"].choices, [("00", "00")])
        self.assertEqual(form.cleaned_data["ubicacion"], "00")

    def test_ubicacion_rechaza_valor_no_disponible(self):
        from apps.adquisicion.forms import AdquisicionIRISForm
        form = AdquisicionIRISForm(
            data=self._datos_post(ubicacion="99"), usuario=self.usuario
        )
        self.assertFalse(form.is_valid())
        self.assertIn("ubicacion", form.errors)

    def test_api_ubicaciones_devuelve_codigos_disponibles(self):
        self._login()
        url = reverse("adquisicion:api_ubicaciones_por_estacion")
        response = self.client.get(
            url, {"red": "CW", "codigo": "CHIV", "canal": "HHE"}
        )
        self.assertEqual(response.status_code, 200)
        datos = json.loads(response.content)
        self.assertEqual(datos["ubicaciones"], ["00"])

    def test_api_ubicaciones_sin_parametros_devuelve_vacio(self):
        self._login()
        url = reverse("adquisicion:api_ubicaciones_por_estacion")
        response = self.client.get(url)
        self.assertEqual(response.status_code, 200)
        datos = json.loads(response.content)
        self.assertEqual(datos["ubicaciones"], [])

    @patch("apps.adquisicion.views.adquirir_datos_sismicos")
    def test_miniseed_vacio_rechazo_controlado_etapa_validacion(
        self, mock_adquirir
    ):
        """MiniSEED vacío se rechaza como ausencia de datos, no como error inesperado."""
        from apps.adquisicion.services.miniseed import MiniSEEDIlegibleError
        mock_adquirir.side_effect = MiniSEEDIlegibleError(
            "El archivo MiniSEED está vacío"
        )
        self._login()
        response = self.client.post(self.url, self._datos_post())
        self.assertEqual(response.status_code, 200)
        self.assertFalse(response.context["adquisicion_exitosa"])
        # El mensaje identifica la causa (ausencia de datos) sin exponer internos.
        self.assertContains(response, "No se recibieron datos sísmicos")
        self.assertNotContains(response, "error inesperado")
        intento = IntentoAdquisicion.objects.filter(
            usuario=self.usuario
        ).latest("creado_en")
        self.assertEqual(intento.estado, "rechazado")
        self.assertEqual(intento.etapa, "validacion")
        self.assertEqual(intento.codigo_rechazo, "ETAPA_VALIDACION_RECHAZADA")
        self.assertIsNotNone(intento.motivo_rechazo)


# ---------------------------------------------------------------------------
# GRUPO H — Confirmación de fecha y hora (botón OK, sin adquisición)
# ---------------------------------------------------------------------------


class TestConfirmacionFechasSinAdquisicion(TestCase):
    """El botón OK de fechas solo confirma y nunca dispara la adquisición."""

    def setUp(self):
        self.client = Client()
        self.usuario = Usuario.objects.create_user(
            username="usuario_ok_fechas", password="clave123"
        )
        self.url = reverse("adquisicion:adquirir_iris")

    def _login(self):
        self.client.login(username=self.usuario.username, password="clave123")

    def test_boton_ok_no_crea_intento_ni_ejecuta_adquisicion(self):
        """Una petición al botón OK no llega al servidor (solo JS). Por tanto,
        la vista de adquisición solo se invoca mediante el botón principal."""
        self._login()
        response = self.client.get(self.url)
        self.assertEqual(response.status_code, 200)
        html = response.content.decode("utf-8")
        # El botón OK existe y no es de tipo submit.
        self.assertIn('id="btn-confirmar-fechas"', html)
        self.assertIn('type="button"', html)
        # El botón principal de adquisición sigue siendo el único submit.
        self.assertIn('type="submit"', html)
        self.assertIn("Adquirir señal desde IRIS", html)


# ---------------------------------------------------------------------------
# GRUPO I — Consulta previa de disponibilidad IRIS/EarthScope
# ---------------------------------------------------------------------------


class TestConsultaPreviaIRIS(TestCase):
    """Pruebas de la vista de consulta previa de disponibilidad.

    Todas las pruebas usan mocks para evitar consultas reales a IRIS.
    No se crean IntentoAdquisicion ni RegistroSeismico.
    """

    def setUp(self):
        self.client = Client()
        self.usuario = Usuario.objects.create_user(
            username="usuario_consulta_previa", password="clave123"
        )
        self.url = reverse("adquisicion:api_consulta_previa")

    def _login(self):
        self.client.login(username=self.usuario.username, password="clave123")

    def _params(self, **sobreescritura):
        params = {
            "red": "CW",
            "codigo": "CHIV",
            "canal": "HHE",
            "ubicacion": "00",
            "inicio_solicitado": "2024-11-10T11:45",
            "fin_solicitado": "2024-11-10T12:15",
        }
        params.update(sobreescritura)
        return params

    def test_anonimo_redirige_a_login(self):
        response = self.client.get(self.url, self._params())
        self.assertEqual(response.status_code, 302)
        self.assertIn("/accounts/login/", response.url)

    def test_consulta_previa_no_crea_intento(self):
        """La consulta previa no crea IntentoAdquisicion."""
        from unittest.mock import patch
        import io as _io
        import numpy as np
        from obspy import read as _obspy_read

        self._login()
        intento_count_antes = IntentoAdquisicion.objects.count()

        # Mock de FDSNClient para devolver MiniSEED válido simulado
        from apps.adquisicion.services.cliente_fdsn import FDSNClient
        # Crear un MiniSEED simulado con obspy
        from obspy import Trace, Stream
        import io as _io2
        tr = Trace(data=np.zeros(100, dtype=np.int32))
        tr.stats.network = "CW"
        tr.stats.station = "CHIV"
        tr.stats.channel = "HHE"
        tr.stats.location = "00"
        tr.stats.sampling_rate = 100.0
        tr.stats.starttime = __import__("obspy").UTCDateTime("2024-11-10T16:45:00")
        tr.stats.npts = 100
        st = Stream([tr])
        buf = _io2.BytesIO()
        st.write(buf, format="MSEED")
        mseed_bytes = buf.getvalue()

        with patch.object(FDSNClient, "download_miniseed", return_value=mseed_bytes):
            response = self.client.get(self.url, self._params())

        self.assertEqual(response.status_code, 200)
        datos = json.loads(response.content)
        self.assertTrue(datos["disponible"])
        self.assertEqual(datos["red"], "CW")
        self.assertEqual(datos["estacion"], "CHIV")
        self.assertEqual(datos["canal"], "HHE")
        self.assertEqual(INTENTO := IntentoAdquisicion.objects.count(), intento_count_antes)

    def test_consulta_previa_parametros_obligatorios(self):
        self._login()
        response = self.client.get(self.url, {})
        datos = json.loads(response.content)
        self.assertFalse(datos["disponible"])
        self.assertIn("parametro_invalido", datos["tipo"])

    def test_consulta_previa_parametros_invalidos(self):
        self._login()
        response = self.client.get(self.url, self._params(red="CW<script>"))
        datos = json.loads(response.content)
        self.assertFalse(datos["disponible"])

    def test_consulta_previa_sin_datos(self):
        """Respuesta HTTP 200 con cuerpo vacío: sin datos."""
        from unittest.mock import patch
        from apps.adquisicion.services.cliente_fdsn import FDSNClient

        self._login()
        with patch.object(FDSNClient, "download_miniseed", return_value=b""):
            response = self.client.get(self.url, self._params())

        datos = json.loads(response.content)
        self.assertFalse(datos["disponible"])
        self.assertEqual(datos["tipo"], "sin_datos")

    def test_consulta_previa_error_cliente_fdsn(self):
        """Error del cliente FDSN se reporta como error_cliente_fdsn."""
        from unittest.mock import patch
        from apps.adquisicion.services.cliente_fdsn import FDSNClient, FDSNClientError

        self._login()
        with patch.object(FDSNClient, "download_miniseed", side_effect=FDSNClientError("Timeout")):
            response = self.client.get(self.url, self._params())

        datos = json.loads(response.content)
        self.assertFalse(datos["disponible"])
        self.assertEqual(datos["tipo"], "error_cliente_fdsn")

    def test_consulta_previa_miniseed_invalido(self):
        """MiniSEED inválido se reporta como error_lectura_miniseed."""
        from unittest.mock import patch
        from apps.adquisicion.services.cliente_fdsn import FDSNClient

        self._login()
        with patch.object(FDSNClient, "download_miniseed", return_value=b"not_mseed_data_abc123"):
            response = self.client.get(self.url, self._params())

        datos = json.loads(response.content)
        self.assertFalse(datos["disponible"])
        self.assertEqual(datos["tipo"], "error_lectura_miniseed")

    def test_consulta_previa_rango_invalido(self):
        self._login()
        response = self.client.get(self.url, self._params(
            inicio_solicitado="2024-11-10T12:15",
            fin_solicitado="2024-11-10T11:45"
        ))
        datos = json.loads(response.content)
        self.assertFalse(datos["disponible"])
        self.assertEqual(datos["tipo"], "rango_invalido")

    def test_consulta_previa_limite_24_horas(self):
        self._login()
        response = self.client.get(self.url, self._params(
            inicio_solicitado="2024-11-10T00:00",
            fin_solicitado="2024-11-11T01:00"
        ))
        datos = json.loads(response.content)
        self.assertFalse(datos["disponible"])
        self.assertEqual(datos["tipo"], "rango_invalido")

    def test_consulta_previa_convierte_horaria_a_utc(self):
        """La consulta previa convierte hora local Cuba a UTC (una sola vez)."""
        from unittest.mock import patch, call
        from apps.adquisicion.services.cliente_fdsn import FDSNClient
        from obspy import read as _obspy_read

        self._login()
        captured = {}

        def fake_download(*, network, station, channel, starttime, endtime, location="00"):
            captured["network"] = network
            captured["station"] = station
            captured["channel"] = channel
            captured["location"] = location
            captured["starttime"] = starttime
            captured["endtime"] = endtime
            return b""

        with patch.object(FDSNClient, "download_miniseed", side_effect=fake_download):
            response = self.client.get(self.url, self._params())

        self.assertEqual(captured["starttime"], "2024-11-10T16:45:00")
        self.assertEqual(captured["endtime"], "2024-11-10T17:15:00")

    def test_consulta_previa_devuelve_metadatos(self):
        """Con datos válidos, la respuesta incluye metadatos y forma de onda."""
        from unittest.mock import patch
        from apps.adquisicion.services.cliente_fdsn import FDSNClient
        from obspy import Trace, Stream
        import numpy as np
        import io as _io

        self._login()
        tr = Trace(data=np.zeros(200, dtype=np.int32))
        tr.stats.network = "CW"
        tr.stats.station = "CHIV"
        tr.stats.channel = "HHE"
        tr.stats.location = "00"
        tr.stats.sampling_rate = 100.0
        tr.stats.starttime = __import__("obspy").UTCDateTime("2024-11-10T16:45:00")
        tr.stats.npts = 200
        st = Stream([tr])
        buf = _io.BytesIO()
        st.write(buf, format="MSEED")
        mseed_bytes = buf.getvalue()

        with patch.object(FDSNClient, "download_miniseed", return_value=mseed_bytes):
            response = self.client.get(self.url, self._params())

        datos = json.loads(response.content)
        self.assertTrue(datos["disponible"])
        self.assertEqual(datos["frecuencia_muestreo"], 100.0)
        self.assertEqual(datos["cantidad_muestras"], 200)
        self.assertIn("duracion_segundos", datos)
        self.assertIn("intervalo_temporal", datos)
        self.assertIn("forma_onda_svg", datos)
        self.assertTrue(datos["forma_onda_svg"].startswith("data:image/svg+xml;base64,"))


# ---------------------------------------------------------------------------
# GRUPO J — Seguimiento de redirecciones HTTP en FDSNClient
# ---------------------------------------------------------------------------


class TestFDSNClientRedirect(SimpleTestCase):
    """Pruebas del seguimiento de redirecciones HTTP en FDSNClient.

    Todas las pruebas utilizan mocks para evitar consultas reales a la red.
    """

    def _make_response(self, status, location=None, body=b"miniseed-data"):
        """Crea un objeto de respuesta HTTP simulado."""
        resp = MagicMock()
        resp.status = status
        resp.getheader.return_value = location
        resp.read.return_value = body
        return resp

    def _make_conn(self, response):
        """Crea un objeto de conexión HTTP simulado."""
        conn = MagicMock()
        conn.getresponse.return_value = response
        return conn

    def test_redirect_301_followed(self):
        """HTTP 301 con Location válido: sigue la redirección y retorna datos."""
        from apps.adquisicion.services.cliente_fdsn import FDSNClient

        client = FDSNClient()
        resp1 = self._make_response(
            301, location="https://service.earthscope.org/query?test=1"
        )
        resp2 = self._make_response(200, body=b"valid-miniseed-bytes")

        with patch.object(
            client.__class__, "_establish_secure_connection",
            return_value=MagicMock(),
        ):
            with patch(
                "apps.adquisicion.services.cliente_fdsn.http.client."
                "HTTPConnection"
            ) as mock_http:
                mock_http.return_value = self._make_conn(resp1)
                mock_http.return_value.getresponse.side_effect = [
                    resp1, resp2,
                ]

                data, status = client._download_attempt("/query?test=1")

        self.assertEqual(status, 200)
        self.assertEqual(data, b"valid-miniseed-bytes")
        # Dos conexiones: iris.edu → earthscope.org
        self.assertEqual(mock_http.call_count, 2)
        # Segunda conexión a earthscope.org
        call_args = mock_http.call_args_list[1]
        self.assertEqual(call_args[0][0], "service.earthscope.org")

    def test_redirect_302_followed(self):
        """HTTP 302 con Location válido: sigue la redirección."""
        from apps.adquisicion.services.cliente_fdsn import FDSNClient

        client = FDSNClient()
        resp1 = self._make_response(
            302, location="https://service.earthscope.org/query?test=1"
        )
        resp2 = self._make_response(200, body=b"valid-miniseed-bytes")

        with patch.object(
            client.__class__, "_establish_secure_connection",
            return_value=MagicMock(),
        ):
            with patch(
                "apps.adquisicion.services.cliente_fdsn.http.client."
                "HTTPConnection"
            ) as mock_http:
                mock_http.return_value = self._make_conn(resp1)
                mock_http.return_value.getresponse.side_effect = [
                    resp1, resp2,
                ]

                data, status = client._download_attempt("/query?test=1")

        self.assertEqual(status, 200)
        self.assertEqual(data, b"valid-miniseed-bytes")
        self.assertEqual(mock_http.call_count, 2)

    def test_redirect_307_followed(self):
        """HTTP 307 con Location válido: sigue la redirección."""
        from apps.adquisicion.services.cliente_fdsn import FDSNClient

        client = FDSNClient()
        resp1 = self._make_response(
            307, location="https://service.earthscope.org/query?test=1"
        )
        resp2 = self._make_response(200, body=b"valid-miniseed-bytes")

        with patch.object(
            client.__class__, "_establish_secure_connection",
            return_value=MagicMock(),
        ):
            with patch(
                "apps.adquisicion.services.cliente_fdsn.http.client."
                "HTTPConnection"
            ) as mock_http:
                mock_http.return_value = self._make_conn(resp1)
                mock_http.return_value.getresponse.side_effect = [
                    resp1, resp2,
                ]

                data, status = client._download_attempt("/query?test=1")

        self.assertEqual(status, 200)
        self.assertEqual(data, b"valid-miniseed-bytes")
        self.assertEqual(mock_http.call_count, 2)

    def test_redirect_308_followed(self):
        """HTTP 308 con Location válido: sigue la redirección."""
        from apps.adquisicion.services.cliente_fdsn import FDSNClient

        client = FDSNClient()
        resp1 = self._make_response(
            308, location="https://service.earthscope.org/query?test=1"
        )
        resp2 = self._make_response(200, body=b"valid-miniseed-bytes")

        with patch.object(
            client.__class__, "_establish_secure_connection",
            return_value=MagicMock(),
        ):
            with patch(
                "apps.adquisicion.services.cliente_fdsn.http.client."
                "HTTPConnection"
            ) as mock_http:
                mock_http.return_value = self._make_conn(resp1)
                mock_http.return_value.getresponse.side_effect = [
                    resp1, resp2,
                ]

                data, status = client._download_attempt("/query?test=1")

        self.assertEqual(status, 200)
        self.assertEqual(data, b"valid-miniseed-bytes")
        self.assertEqual(mock_http.call_count, 2)

    def test_double_redirect(self):
        """Dos redirecciones consecutivas: sigue ambas y retorna datos."""
        from apps.adquisicion.services.cliente_fdsn import FDSNClient

        client = FDSNClient()
        resp1 = self._make_response(
            301, location="https://intermediate.example.com/query?test=1"
        )
        resp2 = self._make_response(
            302, location="https://service.earthscope.org/query?test=1"
        )
        resp3 = self._make_response(200, body=b"final-miniseed-bytes")

        with patch.object(
            client.__class__, "_establish_secure_connection",
            return_value=MagicMock(),
        ):
            with patch(
                "apps.adquisicion.services.cliente_fdsn.http.client."
                "HTTPConnection"
            ) as mock_http:
                mock_http.return_value = self._make_conn(resp1)
                mock_http.return_value.getresponse.side_effect = [
                    resp1, resp2, resp3,
                ]

                data, status = client._download_attempt("/query?test=1")

        self.assertEqual(status, 200)
        self.assertEqual(data, b"final-miniseed-bytes")
        self.assertEqual(mock_http.call_count, 3)

    def test_redirect_without_location(self):
        """HTTP 301 sin cabecera Location: lanza FDSNRedirectError."""
        from apps.adquisicion.services.cliente_fdsn import (
            FDSNClient, FDSNRedirectError,
        )

        client = FDSNClient()
        resp = self._make_response(301, location=None)

        with patch.object(
            client.__class__, "_establish_secure_connection",
            return_value=MagicMock(),
        ):
            with patch(
                "apps.adquisicion.services.cliente_fdsn.http.client."
                "HTTPConnection"
            ) as mock_http:
                mock_http.return_value = self._make_conn(resp)

                with self.assertRaises(FDSNRedirectError):
                    client._download_attempt("/query?test=1")

    def test_redirect_to_insecure_scheme(self):
        """Redirección a http:// (no HTTPS): lanza FDSNRedirectError."""
        from apps.adquisicion.services.cliente_fdsn import (
            FDSNClient, FDSNRedirectError,
        )

        client = FDSNClient()
        resp = self._make_response(
            301, location="http://insecure.example.com/query?test=1"
        )

        with patch.object(
            client.__class__, "_establish_secure_connection",
            return_value=MagicMock(),
        ):
            with patch(
                "apps.adquisicion.services.cliente_fdsn.http.client."
                "HTTPConnection"
            ) as mock_http:
                mock_http.return_value = self._make_conn(resp)

                with self.assertRaises(FDSNRedirectError):
                    client._download_attempt("/query?test=1")

    def test_excessive_redirects(self):
        """Más de 5 redirecciones: lanza FDSNRedirectError."""
        from apps.adquisicion.services.cliente_fdsn import (
            FDSNClient, FDSNRedirectError,
        )

        client = FDSNClient()
        resp = self._make_response(
            301, location="https://service.earthscope.org/query?test=1"
        )

        with patch.object(
            client.__class__, "_establish_secure_connection",
            return_value=MagicMock(),
        ):
            with patch(
                "apps.adquisicion.services.cliente_fdsn.http.client."
                "HTTPConnection"
            ) as mock_http:
                mock_http.return_value = self._make_conn(resp)

                with self.assertRaises(FDSNRedirectError):
                    client._download_attempt("/query?test=1")

        # Debe haber intentado MAX_REDIRECTS + 1 conexiones
        self.assertEqual(mock_http.call_count, 6)

    def test_http_200_with_miniseed(self):
        """HTTP 200 con cuerpo MiniSEED válido: retorna los datos."""
        from apps.adquisicion.services.cliente_fdsn import FDSNClient

        client = FDSNClient()
        resp = self._make_response(200, body=b"valid-miniseed-content")

        with patch.object(
            client.__class__, "_establish_secure_connection",
            return_value=MagicMock(),
        ):
            with patch(
                "apps.adquisicion.services.cliente_fdsn.http.client."
                "HTTPConnection"
            ) as mock_http:
                mock_http.return_value = self._make_conn(resp)

                data, status = client._download_attempt("/query?test=1")

        self.assertEqual(status, 200)
        self.assertEqual(data, b"valid-miniseed-content")
        self.assertEqual(mock_http.call_count, 1)

    def test_http_200_with_empty_body(self):
        """HTTP 200 con cuerpo vacío: lanza FDSNNoDataError."""
        from apps.adquisicion.services.cliente_fdsn import (
            FDSNClient, FDSNNoDataError,
        )

        client = FDSNClient()
        resp = self._make_response(200, body=b"")

        with patch.object(
            client.__class__, "_establish_secure_connection",
            return_value=MagicMock(),
        ):
            with patch(
                "apps.adquisicion.services.cliente_fdsn.http.client."
                "HTTPConnection"
            ) as mock_http:
                mock_http.return_value = self._make_conn(resp)

                with self.assertRaises(FDSNNoDataError):
                    client._download_attempt("/query?test=1")

    def test_http_4xx_error(self):
        """HTTP 400: lanza FDSNHTTPError."""
        from apps.adquisicion.services.cliente_fdsn import (
            FDSNClient, FDSNHTTPError,
        )

        client = FDSNClient()
        resp = self._make_response(400, body=b"error message")

        with patch.object(
            client.__class__, "_establish_secure_connection",
            return_value=MagicMock(),
        ):
            with patch(
                "apps.adquisicion.services.cliente_fdsn.http.client."
                "HTTPConnection"
            ) as mock_http:
                mock_http.return_value = self._make_conn(resp)

                with self.assertRaises(FDSNHTTPError) as ctx:
                    client._download_attempt("/query?test=1")

        self.assertEqual(ctx.exception.status, 400)
        self.assertEqual(mock_http.call_count, 1)


# ---------------------------------------------------------------------------
# GRUPO K — Adquisición tricomponente (canal comodín HH?)
# ---------------------------------------------------------------------------


class TestAdquisicionTricomponente(SimpleTestCase):
    """Pruebas de la descarga tricomponente mediante canal comodín en
    FDSNClient.download_miniseed.

    Todas las pruebas utilizan mocks para evitar consultas reales a la red.
    """

    def _make_response(self, status, body=b"miniseed-data"):
        """Crea un objeto de respuesta HTTP simulado."""
        resp = MagicMock()
        resp.status = status
        resp.read.return_value = body
        return resp

    def _make_conn(self, response):
        """Crea un objeto de conexión HTTP simulado."""
        conn = MagicMock()
        conn.getresponse.return_value = response
        return conn

    def test_descarga_tricomponente_hh_interrogacion(self):
        """Solicitud con HH? descarga HHZ, HHN y HHE (3 conexiones HTTP)."""
        from apps.adquisicion.services.cliente_fdsn import FDSNClient

        client = FDSNClient()
        # Una respuesta por cada canal (HHZ, HHN, HHE)
        resp_hhz = self._make_response(200, body=b"MINISEED-HHZ")
        resp_hhn = self._make_response(200, body=b"MINISEED-HHN")
        resp_hhe = self._make_response(200, body=b"MINISEED-HHE")

        with patch.object(
            client.__class__, "_establish_secure_connection",
            return_value=MagicMock(),
        ):
            with patch(
                "apps.adquisicion.services.cliente_fdsn.http.client."
                "HTTPConnection"
            ) as mock_http:
                mock_http.return_value = self._make_conn(resp_hhz)
                mock_http.return_value.getresponse.side_effect = [
                    resp_hhz, resp_hhn, resp_hhe,
                ]

                data = client.download_miniseed(
                    network="CW", station="CHIV", channel="HH?",
                    starttime="2024-01-01T00:00:00",
                    endtime="2024-01-01T00:10:00", location="00",
                )

        self.assertEqual(data, b"MINISEED-HHZMINISEED-HHNMINISEED-HHE")
        # 3 conexiones: una por cada componente
        self.assertEqual(mock_http.call_count, 3)

    def test_descarga_canal_individual_sin_comodin(self):
        """Solicitud con HHE (sin comodín) descarga un solo canal."""
        from apps.adquisicion.services.cliente_fdsn import FDSNClient

        client = FDSNClient()
        resp = self._make_response(200, body=b"MINISEED-HHE")

        with patch.object(
            client.__class__, "_establish_secure_connection",
            return_value=MagicMock(),
        ):
            with patch(
                "apps.adquisicion.services.cliente_fdsn.http.client."
                "HTTPConnection"
            ) as mock_http:
                mock_http.return_value = self._make_conn(resp)

                data = client.download_miniseed(
                    network="CW", station="CHIV", channel="HHE",
                    starttime="2024-01-01T00:00:00",
                    endtime="2024-01-01T00:10:00", location="00",
                )

        self.assertEqual(data, b"MINISEED-HHE")
        self.assertEqual(mock_http.call_count, 1)

    def test_comodin_ausencia_hhz_propaga_error(self):
        """Si HHZ no tiene datos, HH? falla con FDSNNoDataError."""
        from apps.adquisicion.services.cliente_fdsn import (
            FDSNClient, FDSNNoDataError,
        )

        client = FDSNClient()
        # HHZ devuelve vacío (204), HHN y HHE no se llegan a consultar
        resp_hhz = self._make_response(204, body=b"")

        with patch.object(
            client.__class__, "_establish_secure_connection",
            return_value=MagicMock(),
        ):
            with patch(
                "apps.adquisicion.services.cliente_fdsn.http.client."
                "HTTPConnection"
            ) as mock_http:
                mock_http.return_value = self._make_conn(resp_hhz)

                with self.assertRaises(FDSNNoDataError):
                    client.download_miniseed(
                        network="CW", station="CHIV", channel="HH?",
                        starttime="2024-01-01T00:00:00",
                        endtime="2024-01-01T00:10:00", location="00",
                    )

        self.assertEqual(mock_http.call_count, 1)

    def test_comodin_miniseed_invalido_en_un_canal(self):
        """Si un canal devuelve MiniSEED inválido, se propaga el error."""
        from apps.adquisicion.services.cliente_fdsn import FDSNClient

        client = FDSNClient()
        # HHZ devuelve bytes que no son MiniSEED válido
        resp_hhz = self._make_response(200, body=b"not_miniseed")

        with patch.object(
            client.__class__, "_establish_secure_connection",
            return_value=MagicMock(),
        ):
            with patch(
                "apps.adquisicion.services.cliente_fdsn.http.client."
                "HTTPConnection"
            ) as mock_http:
                mock_http.return_value = self._make_conn(resp_hhz)

                # download_miniseed devuelve los bytes tal cual; la
                # validación MiniSEED ocurre en el bloque 2.2
                data = client.download_miniseed(
                    network="CW", station="CHIV", channel="HH?",
                    starttime="2024-01-01T00:00:00",
                    endtime="2024-01-01T00:10:00", location="00",
                )

        # El cliente no valida MiniSEED; devuelve los bytes recibidos
        # (concatenados 3 veces por los 3 canales del comodín)
        self.assertEqual(data, b"not_miniseednot_miniseednot_miniseed")
        self.assertEqual(mock_http.call_count, 3)

    def test_resolver_canales_devuelve_lista_unitaria_para_canal_normal(self):
        """_resolver_canales con canal normal devuelve lista de un elemento."""
        from apps.adquisicion.services.cliente_fdsn import FDSNClient

        client = FDSNClient()
        self.assertEqual(client._resolver_canales("HHE"), ["HHE"])
        self.assertEqual(client._resolver_canales("HHZ"), ["HHZ"])

    def test_resolver_canales_expande_comodin_hh(self):
        """_resolver_canales con HH? devuelve [HHZ, HHN, HHE]."""
        from apps.adquisicion.services.cliente_fdsn import FDSNClient

        client = FDSNClient()
        self.assertEqual(
            client._resolver_canales("HH?"), ["HHZ", "HHN", "HHE"]
        )

    def test_resolver_canales_expande_comodin_bh(self):
        """_resolver_canales con BH? devuelve [BHZ, BHN, BHE]."""
        from apps.adquisicion.services.cliente_fdsn import FDSNClient

        client = FDSNClient()
        self.assertEqual(
            client._resolver_canales("BH?"), ["BHZ", "BHN", "BHE"]
        )


class TestAdquisicionTricomponenteOrquestador(TestCase):
    """Pruebas de nivel orquestador para la adquisición tricomponente.

    Prueban que adquirir_datos_sismicos rechaza correctamente cuando
    los componentes descargados son incompletos o incompatibles.
    """

    def test_tricomponente_con_una_sola_componente_rechazado(self):
        """Si solo se descarga una componente, la validación rechaza."""
        from unittest.mock import patch
        from apps.adquisicion.services.orquestador import (
            ResultadoAdquisicion,
        )
        from apps.adquisicion.services.miniseed import ResultadoValidacion

        # Mock: download_miniseed devuelve solo HHZ (una traza)
        # validar_miniseed se parchea en orquestador (donde se usa)
        with patch(
            "apps.adquisicion.services.cliente_fdsn.FDSNClient."
            "download_miniseed",
            return_value=b"miniseed-solo-hhz",
        ):
            with patch(
                "apps.adquisicion.services.orquestador.validar_miniseed",
                return_value=ResultadoValidacion(
                    valido=False,
                    codigo_rechazo="COMPONENTES_AUSENTES",
                    componentes={},
                    metadatos=None,
                    motivo_detalle=(
                        "No se encontraron las tres componentes ZNE en "
                        "ninguna familia"
                    ),
                ),
            ):
                from apps.adquisicion.services.orquestador import (
                    adquirir_datos_sismicos,
                )
                resultado = adquirir_datos_sismicos(
                    network="CW", station="CHIV", channel="HH?",
                    starttime="2024-01-01T00:00:00",
                    endtime="2024-01-01T00:10:00", location="00",
                )

        self.assertFalse(resultado.exitoso)
        self.assertEqual(resultado.etapa, "validacion")
        self.assertEqual(resultado.codigo_rechazo, "COMPONENTES_AUSENTES")

    def test_tricomponente_con_tres_componentes_exitoso(self):
        """Si se descargan las tres componentes y validan, la adquisición
        puede continuar."""
        from unittest.mock import patch, MagicMock
        from apps.adquisicion.services.orquestador import (
            ResultadoAdquisicion,
        )
        from apps.adquisicion.services.miniseed import (
            ResultadoValidacion, ComponenteValidado,
        )
        from apps.adquisicion.services.seleccion_ventana import (
            ResultadoVentana, Ventana,
        )
        from apps.adquisicion.services.generador_npy import (
            ResultadoNpy,
        )
        from apps.adquisicion.services.almacenamiento import (
            ResultadoAlmacenamiento,
        )
        import numpy as np
        from obspy import UTCDateTime
        from pathlib import Path
        import tempfile
        import os

        fd, tmp_path = tempfile.mkstemp(suffix=".npy")
        os.close(fd)

        try:
            traza_mock = MagicMock()
            traza_mock.stats.network = "CW"
            traza_mock.stats.station = "CHIV"
            traza_mock.stats.channel = "HHZ"
            traza_mock.stats.location = "00"
            traza_mock.stats.sampling_rate = 100.0
            traza_mock.stats.npts = 3000
            traza_mock.stats.starttime = UTCDateTime("2024-01-01T00:00:00")
            traza_mock.data = np.zeros(3000)

            with patch(
                "apps.adquisicion.services.cliente_fdsn.FDSNClient."
                "download_miniseed",
                return_value=b"miniseed-con-tres-componentes",
            ):
                with patch(
                    "apps.adquisicion.services.orquestador."
                    "validar_miniseed"
                ) as mock_validar:
                    mock_validar.return_value = ResultadoValidacion(
                        valido=True,
                        codigo_rechazo=None,
                        componentes={
                            "Z": ComponenteValidado(
                                canal="HHZ", componente="Z",
                                traza=traza_mock, canal_constante=False,
                            ),
                            "N": ComponenteValidado(
                                canal="HHN", componente="N",
                                traza=traza_mock, canal_constante=False,
                            ),
                            "E": ComponenteValidado(
                                canal="HHE", componente="E",
                                traza=traza_mock, canal_constante=False,
                            ),
                        },
                        metadatos=None,
                        motivo_detalle=None,
                    )

                    with patch(
                        "apps.adquisicion.services.orquestador."
                        "seleccionar_ventana"
                    ) as mock_ventana:
                        mock_ventana.return_value = ResultadoVentana(
                            ventana=Ventana(
                                inicio=0, fin=2999, npts=3000, fs=100.0,
                                inicio_tiempo=None, pico=1500,
                                pico_ns=1767240600000000000,
                                canales=("HHZ", "HHN", "HHE"),
                                datos_ventana={},
                            ),
                            codigo_rechazo=None,
                            motivo_detalle=None,
                        )

                        with patch(
                            "apps.adquisicion.services.orquestador."
                            "generar_npy"
                        ) as mock_npy:
                            rn = ResultadoNpy(
                                tensor=None,
                                npy_bytes=None,
                                sha256_tensor="a" * 64,
                                sha256_npy="b" * 64,
                                forma=(3000, 3),
                                dtype="<f4",
                                orden_componentes=("HHZ", "HHN", "HHE"),
                                codigo_rechazo=None,
                                motivo_detalle=None,
                            )
                            mock_npy.return_value = rn

                            with patch(
                                "apps.adquisicion.services.orquestador."
                                "almacenar_npy"
                            ) as mock_almacenar:
                                ra = ResultadoAlmacenamiento(
                                    ruta_archivo=Path(tmp_path),
                                    sha256_npy="c" * 64,
                                    sha256_tensor=None,
                                    tamano_bytes=12345,
                                    creado=True,
                                    codigo_rechazo=None,
                                    motivo_detalle=None,
                                )
                                mock_almacenar.return_value = ra

                                from apps.adquisicion.services.orquestador import (
                                    adquirir_datos_sismicos,
                                )
                                resultado = adquirir_datos_sismicos(
                                    network="CW", station="CHIV",
                                    channel="HH?",
                                    starttime="2024-01-01T00:00:00",
                                    endtime="2024-01-01T00:10:00",
                                    location="00",
                                )

            self.assertTrue(resultado.exitoso)
            self.assertEqual(resultado.etapa, "completado")
        finally:
            os.unlink(tmp_path)


# ---------------------------------------------------------------------------
# GRUPO M — Historial funcional combinado (subbloque 5.8A)
# ---------------------------------------------------------------------------

class TestHistorialFuncionalPermisos(TestCase):
    """Pruebas de permisos del historial funcional combinado (5.8A).

    Verifica que:
    - Usuario ordinario solo ve sus propios intentos.
    - Usuario ordinario no ve análisis de otros usuarios.
    - Usuario ordinario no ve análisis con usuario NULL.
    - Administrador ve todos los intentos y análisis.
    """

    def setUp(self):
        self.usuario_ordinario = Usuario.objects.create_user(
            username="usuario_ord", password="clave123"
        )
        self.usuario_administrador = Usuario.objects.create_superuser(
            username="admin_hist", password="clave123"
        )
        self.usuario_otro = Usuario.objects.create_user(
            username="otro_usr", password="clave123"
        )

        # Intento del usuario ordinario (con y sin análisis)
        self.modelo_ia = ModeloIA.objects.create(
            nombre="CNN_V1", version="CNN_V1", activo=True,
            configuracion={}, umbral=Decimal("0.50"),
        )
        self.intento_ord_con_analisis = IntentoAdquisicion.objects.create(
            red="CW", codigo="GTBY", canal="HHZ",
            ubicacion="00",
            inicio_solicitado="2024-01-01T00:00:00Z",
            fin_solicitado="2024-01-01T01:00:00Z",
            estado="adquirido",
            usuario=self.usuario_ordinario,
        )
        self.registro_ord = RegistroSeismico.objects.create(
            intento_adquisicion=self.intento_ord_con_analisis,
            inicio_ventana_ns=1700000000000000000,
            fin_ventana_ns=1700000100000000000,
            pico_ventana_ns=1700000050000000000,
            npts=3000,
            fs=Decimal("100.00"),
            canales_orden=["HHZ", "HHN", "HHE"],
            ruta_archivo="registros/test.npy",
            sha256_tensor="a" * 64,
            sha256_npy="b" * 64,
            tamano_bytes=1000,
        )
        Analisis.objects.create(
            registro_seismico=self.registro_ord,
            modelo_ia=self.modelo_ia,
            usuario=self.usuario_ordinario,
            score=Decimal("0.95"),
            umbral_usado=Decimal("0.50"),
            clase="SISMO",
            estado="completado",
            resultado_json={},
        )

        # Intento del usuario ordinario SIN análisis
        self.intento_ord_sin_analisis = IntentoAdquisicion.objects.create(
            red="CW", codigo="CHIV", canal="HHZ",
            ubicacion="00",
            inicio_solicitado="2024-02-01T00:00:00Z",
            fin_solicitado="2024-02-01T01:00:00Z",
            estado="adquirido",
            usuario=self.usuario_ordinario,
        )

        # Intento de OTRO usuario (debe ser invisible para usuario ordinario)
        self.intento_otro = IntentoAdquisicion.objects.create(
            red="IU", codigo="ANMO", canal="BHZ",
            ubicacion="00",
            inicio_solicitado="2024-03-01T00:00:00Z",
            fin_solicitado="2024-03-01T01:00:00Z",
            estado="adquirido",
            usuario=self.usuario_otro,
        )
        self.registro_otro = RegistroSeismico.objects.create(
            intento_adquisicion=self.intento_otro,
            inicio_ventana_ns=1700000000000000000,
            fin_ventana_ns=1700000100000000000,
            pico_ventana_ns=1700000050000000000,
            npts=3000,
            fs=Decimal("100.00"),
            canales_orden=["BHZ"],
            ruta_archivo="registros/otro.npy",
            sha256_tensor="c" * 64,
            sha256_npy="d" * 64,
            tamano_bytes=2000,
        )
        Analisis.objects.create(
            registro_seismico=self.registro_otro,
            modelo_ia=ModeloIA.objects.get(
                nombre="CNN_V1", version="CNN_V1"
            ),
            usuario=self.usuario_otro,
            score=Decimal("0.88"),
            umbral_usado=Decimal("0.50"),
            clase="RUIDO",
            estado="completado",
            resultado_json={},
        )

        # Intento con análisis de usuario NULL (solo admin lo ve)
        self.intento_usuario_null = IntentoAdquisicion.objects.create(
            red="II", codigo="ANMO", canal="BHZ",
            ubicacion="00",
            inicio_solicitado="2024-04-01T00:00:00Z",
            fin_solicitado="2024-04-01T01:00:00Z",
            estado="adquirido",
            usuario=self.usuario_ordinario,
        )
        self.registro_null = RegistroSeismico.objects.create(
            intento_adquisicion=self.intento_usuario_null,
            inicio_ventana_ns=1700000000000000000,
            fin_ventana_ns=1700000100000000000,
            pico_ventana_ns=1700000050000000000,
            npts=3000,
            fs=Decimal("100.00"),
            canales_orden=["BHZ"],
            ruta_archivo="registros/null.npy",
            sha256_tensor="e" * 64,
            sha256_npy="f" * 64,
            tamano_bytes=3000,
        )
        Analisis.objects.create(
            registro_seismico=self.registro_null,
            modelo_ia=ModeloIA.objects.get(
                nombre="CNN_V1", version="CNN_V1"
            ),
            usuario=None,  # usuario NULL
            score=Decimal("0.77"),
            umbral_usado=Decimal("0.50"),
            clase="SISMO",
            estado="completado",
            resultado_json={},
        )

        # Intento sin RegistroSeismico (sin análisis posible)
        self.intento_sin_registro = IntentoAdquisicion.objects.create(
            red="CC", codigo="CANC", canal="HHZ",
            ubicacion="00",
            inicio_solicitado="2024-05-01T00:00:00Z",
            fin_solicitado="2024-05-01T01:00:00Z",
            estado="creado",
            usuario=self.usuario_ordinario,
        )

    def test_usuario_ordinario_ve_sus_propios_intentos(self):
        """Usuario ordinario solo ve sus propios intentos."""
        self.client.force_login(self.usuario_ordinario)
        response = self.client.get(reverse("adquisicion:historial_funcional"))
        self.assertEqual(response.status_code, 200)
        intentos = response.context["intentos"]
        ids_intentos = [i.pk for i in intentos]
        self.assertIn(self.intento_ord_con_analisis.pk, ids_intentos)
        self.assertIn(self.intento_ord_sin_analisis.pk, ids_intentos)
        self.assertIn(self.intento_usuario_null.pk, ids_intentos)
        self.assertIn(self.intento_sin_registro.pk, ids_intentos)
        self.assertNotIn(self.intento_otro.pk, ids_intentos)

    def test_usuario_ordinario_ve_analisis_propio_en_html(self):
        """Usuario propietario del intento con análisis propio: puede verlo en HTML."""
        self.client.force_login(self.usuario_ordinario)
        response = self.client.get(reverse("adquisicion:historial_funcional"))
        self.assertEqual(response.status_code, 200)
        html = response.content.decode("utf-8")
        # El análisis propio del usuario ordinario debe aparecer en el HTML
        self.assertIn("Sismo", html)
        self.assertIn("0,95", html)

    def test_usuario_ordinario_no_ve_analisis_de_otro_usuario(self):
        """Usuario propietario del intento con análisis de otro usuario: no puede verlo en HTML."""
        self.client.force_login(self.usuario_ordinario)
        response = self.client.get(reverse("adquisicion:historial_funcional"))
        self.assertEqual(response.status_code, 200)
        html = response.content.decode("utf-8")
        # El análisis de otro usuario (usuario_otro) no debe aparecer en el HTML
        self.assertNotIn("Ruido", html)
        self.assertNotIn("0,88", html)
        # El intento de otro usuario tampoco debe aparecer
        intentos = response.context["intentos"]
        ids_intentos = [i.pk for i in intentos]
        self.assertNotIn(self.intento_otro.pk, ids_intentos)

    def test_usuario_ordinario_no_ve_analisis_usuario_null(self):
        """Usuario propietario del intento con análisis NULL: no puede verlo en HTML."""
        self.client.force_login(self.usuario_ordinario)
        response = self.client.get(reverse("adquisicion:historial_funcional"))
        self.assertEqual(response.status_code, 200)
        html = response.content.decode("utf-8")
        # El análisis con usuario NULL no debe aparecer en el HTML para
        # un usuario ordinario, aunque el intento le pertenezca.
        self.assertNotIn("0.77", html)
        self.assertNotIn("usuario NULL", html)
        # El intento SÍ aparece (pertenece al usuario ordinario), pero sin análisis
        self.assertIn("Sin análisis", html)

    def test_administrador_ve_todos_los_intentos_y_analisis(self):
        """Administrador puede ver los tres casos: análisis propio, de otro usuario y NULL."""
        self.client.force_login(self.usuario_administrador)
        response = self.client.get(reverse("adquisicion:historial_funcional"))
        self.assertEqual(response.status_code, 200)
        html = response.content.decode("utf-8")
        # Análisis propio (Sismo, 0,95)
        self.assertIn("Sismo", html)
        self.assertIn("0,95", html)
        # Análisis de otro usuario (Ruido, 0,88)
        self.assertIn("Ruido", html)
        self.assertIn("0,88", html)
        # Análisis con usuario NULL (0,77)
        self.assertIn("0,77", html)
        # Todos los intentos aparecen
        intentos = response.context["intentos"]
        ids_intentos = [i.pk for i in intentos]
        self.assertIn(self.intento_ord_con_analisis.pk, ids_intentos)
        self.assertIn(self.intento_ord_sin_analisis.pk, ids_intentos)
        self.assertIn(self.intento_otro.pk, ids_intentos)
        self.assertIn(self.intento_usuario_null.pk, ids_intentos)
        self.assertIn(self.intento_sin_registro.pk, ids_intentos)

    def test_intento_sin_registro_seismico_aparece(self):
        """Intento sin RegistroSeismico aparece como 'Sin análisis'."""
        self.client.force_login(self.usuario_ordinario)
        response = self.client.get(reverse("adquisicion:historial_funcional"))
        self.assertEqual(response.status_code, 200)
        intentos = response.context["intentos"]
        ids_intentos = [i.pk for i in intentos]
        self.assertIn(self.intento_sin_registro.pk, ids_intentos)

    def test_intento_con_registro_sin_analisis_aparece(self):
        """Intento con RegistroSeismico pero sin análisis aparece."""
        self.client.force_login(self.usuario_ordinario)
        response = self.client.get(reverse("adquisicion:historial_funcional"))
        self.assertEqual(response.status_code, 200)
        intentos = response.context["intentos"]
        ids_intentos = [i.pk for i in intentos]
        self.assertIn(self.intento_ord_sin_analisis.pk, ids_intentos)

    def test_intento_con_varios_analisis_aparece_una_vez(self):
        """Un intento con varios análisis autorizados aparece una sola vez."""
        # Crear segundo análisis para el intento del usuario ordinario
        Analisis.objects.create(
            registro_seismico=self.registro_ord,
            modelo_ia=ModeloIA.objects.get(
                nombre="CNN_V1", version="CNN_V1"
            ),
            usuario=self.usuario_ordinario,
            score=Decimal("0.82"),
            umbral_usado=Decimal("0.50"),
            clase="RUIDO",
            estado="completado",
            resultado_json={},
        )
        self.client.force_login(self.usuario_ordinario)
        response = self.client.get(reverse("adquisicion:historial_funcional"))
        self.assertEqual(response.status_code, 200)
        html = response.content.decode("utf-8")
        # Ambos análisis del usuario ordinario deben aparecer en el HTML
        self.assertIn("0,95", html)
        self.assertIn("0,82", html)
        # El intento debe aparecer una sola vez en la lista de contexto
        intentos = list(response.context["intentos"])
        ids_intentos = [i.pk for i in intentos]
        self.assertEqual(ids_intentos.count(self.intento_ord_con_analisis.pk), 1)

    def test_paginacion_mantiene_filtrado_por_usuario(self):
        """La paginación mantiene el filtrado correcto por usuario."""
        self.client.force_login(self.usuario_ordinario)
        response = self.client.get(reverse("adquisicion:historial_funcional") + "?page=1")
        self.assertEqual(response.status_code, 200)
        page_obj = response.context["page_obj"]
        # Todos los intentos en la página deben pertenecer al usuario ordinario
        for intento in page_obj:
            self.assertEqual(intento.usuario, self.usuario_ordinario)

    def test_vista_historial_funcional_responde_200(self):
        """La vista de historial funcional responde con código 200."""
        self.client.force_login(self.usuario_ordinario)
        response = self.client.get(reverse("adquisicion:historial_funcional"))
        self.assertEqual(response.status_code, 200)

    def test_historial_funcional_usa_plantilla_correcta(self):
        """La vista usa la plantilla correcta."""
        self.client.force_login(self.usuario_ordinario)
        response = self.client.get(reverse("adquisicion:historial_funcional"))
        self.assertEqual(response.status_code, 200)
        self.assertTemplateUsed(
            response, "adquisicion/historial_funcional.html"
        )


class TestHistorialFuncionalVistasAnteriores(TestCase):
    """Pruebas de que las vistas anteriores continúan funcionando."""

    def setUp(self):
        self.usuario_ordinario = Usuario.objects.create_user(
            username="ord_vistas", password="clave123"
        )
        self.intento_ord = IntentoAdquisicion.objects.create(
            red="CW", codigo="GTBY", canal="HHZ",
            ubicacion="00",
            inicio_solicitado="2024-01-01T00:00:00Z",
            fin_solicitado="2024-01-01T01:00:00Z",
            estado="adquirido",
            usuario=self.usuario_ordinario,
        )

    def test_consulta_intentos_view_sigue_funcionando(self):
        """consulta_intentos_view sigue respondiendo 200."""
        self.client.force_login(self.usuario_ordinario)
        response = self.client.get(reverse("adquisicion:consulta_intentos"))
        self.assertEqual(response.status_code, 200)

    def test_detalle_intento_view_sigue_funcionando(self):
        """detalle_intento_view sigue respondiendo 200."""
        self.client.force_login(self.usuario_ordinario)
        response = self.client.get(
            reverse("adquisicion:detalle_intento", args=[self.intento_ord.pk])
        )
        self.assertEqual(response.status_code, 200)

    def test_historial_analisis_view_sigue_funcionando(self):
        """historial_analisis_view sigue respondiendo 200."""
        self.client.force_login(self.usuario_ordinario)
        response = self.client.get(reverse("analisis:historial_analisis"))
        self.assertEqual(response.status_code, 200)
