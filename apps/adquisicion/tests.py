from datetime import datetime, timezone
from unittest.mock import patch

from django.core.exceptions import ValidationError
from django.db import IntegrityError, transaction
from django.test import SimpleTestCase, TestCase

from apps.adquisicion.models import IntentoAdquisicion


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
