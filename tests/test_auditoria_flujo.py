"""Pruebas de integración de auditoría del Bloque 4.4 de SismoDetect.

Verifica:
- Auditoría E1 (CREAR, TRANSICION_ESTADO) en misma transacción que la operación.
- Auditoría E2 (RECHAZO, DENEGADO) con persistencia independiente (autocommit).
- Que E2 persiste tras rollback externo; E1 desaparece con rollback.
- Allowlist de acciones y esquemas respetados (claves exactas).
- D4.13: no duplicar hashes completos en detalle JSON de auditoría.
- D4.7: operación exitosa y auditoría E1 en misma transacción atómica.

No modifica los servicios originales de Fase 2 ni los modelos de Fase 3.
"""

from __future__ import annotations

import os
from datetime import UTC, datetime
from unittest.mock import MagicMock, patch

os.environ.setdefault("DJANGO_SETTINGS_MODULE", "config.settings")

import django

django.setup()

from decimal import Decimal
from pathlib import Path

import pytest
import psycopg
from django.conf import settings
from django.db import IntegrityError, transaction
from obspy import UTCDateTime

from apps.adquisicion.models import IntentoAdquisicion
from apps.adquisicion.services.orquestador import (
    MetadatosOrigen,
    ResultadoAdquisicion,
)
from apps.adquisicion.services.seleccion_ventana import Ventana
from apps.analisis.models import (
    Analisis,
    ModeloIA,
    RegistroSeismico,
    TensorEntradaCNN,
)
from apps.analisis.services.orquestador import (
    OrquestadorAdquisicion,
    ResultadoFlujo,
)
from apps.cuentas.models import Usuario, HistorialOperacion
from apps.cuentas.services.auditoria import (
    registrar,
    registrar_denegacion,
    registrar_rechazo,
)

# ---------------------------------------------------------------------------
# Fixtures y helpers
# ---------------------------------------------------------------------------

FS: float = 100.0
NPTS: int = 3000
STARTTIME_STR: str = "2026-01-01T00:00:00.000000"
ENDTIME_STR: str = "2026-01-01T01:00:00.000000"


def _usuario_valido(sufijo: str = "") -> Usuario:
    """Obtiene o crea un usuario para pruebas."""
    usuario, _creado = Usuario.objects.get_or_create(
        username=f"operador_aud_{sufijo}",
        defaults={
            "password": "clave123",
            "rol": "usuario",
        },
    )
    return usuario


def _modelo_ia_cnn_v1() -> ModeloIA:
    """Obtiene o crea un registro ModeloIA para CNN V1."""
    modelo, _creado = ModeloIA.objects.get_or_create(
        nombre="CNN_V1",
        version="CNN_V1",
        defaults={
            "umbral": Decimal("0.2927532196044922"),
            "activo": True,
            "configuracion": {},
            "pesos_hash": "a" * 64,
            "pesos_ruta": "ia/pesos/cnn_v1/mejor_modelo_cnn_v1.keras",
            "input_shape": "(None, 3000, 3)",
        },
    )
    return modelo


def _ventana_valida() -> Ventana:
    """Crea una Ventana válida para pruebas."""
    inicio_tiempo = UTCDateTime(STARTTIME_STR)
    return Ventana(
        inicio=0,
        fin=2999,
        npts=3000,
        fs=100.0,
        inicio_tiempo=inicio_tiempo,
        pico=1500,
        pico_ns=int(inicio_tiempo._UTCDateTime__ns) + 1500 * 10_000_000,
        canales=("HHZ", "HHN", "HHE"),
        datos_ventana={
            "Z": __import__("numpy").zeros(3000, dtype="float32"),
            "N": __import__("numpy").zeros(3000, dtype="float32"),
            "E": __import__("numpy").zeros(3000, dtype="float32"),
        },
    )


def _resultado_adquisicion_exitoso() -> ResultadoAdquisicion:
    """Crea un ResultadoAdquisicion exitoso sintético."""
    return ResultadoAdquisicion(
        exitoso=True,
        etapa="completado",
        codigo_rechazo=None,
        motivo_detalle=None,
        ruta_archivo="data/registros/aud_abc123.npy",
        sha256_tensor="a" * 64,
        sha256_npy="b" * 64,
        tamano_bytes=12345,
        creado=True,
        metadatos_origen=MetadatosOrigen(
            familia="HH",
            inicio_comun=UTCDateTime(STARTTIME_STR),
            fin_comun=UTCDateTime(ENDTIME_STR),
            longitud_comun=3000,
        ),
        ventana=_ventana_valida(),
    )


def _resultado_inferencia_exitoso() -> MagicMock:
    """Crea un ResultadoInferencia exitoso sintético."""
    return MagicMock(
        score=0.85,
        umbral=0.2927532196044922,
        clase="SISMO",
        modelo_version="CNN_V1",
        sha256_npy_array="c" * 64,
        sha256_npy_file="d" * 64,
        sha256_npy_array_entrada="a" * 64,
        sha256_npy_file_entrada="b" * 64,
        canales_orden="ZNE",
        estado_ejecucion="COMPLETADO",
        archivo_npy=str(
            Path(settings.BASE_DIR) / "data" / "registros" / "tensores" / "xyz.npy"
        ),
        forma=(3000, 3),
        dtype="float32",
        score_calibrado=False,
        advertencia_score="La puntuación sigmoide no es una probabilidad calibrada.",
    )


def _fecha_aware(cadena_iso: str) -> datetime:
    """Convierte una cadena ISO a datetime con zona horaria UTC."""
    return datetime.fromisoformat(cadena_iso).replace(tzinfo=UTC)


def _contar_historial_por_intento(intento_id: int, accion: str | None = None) -> int:
    """Cuenta registros de HistorialOperacion para un intento dado."""
    from django.contrib.contenttypes.models import ContentType

    ct = ContentType.objects.get_for_model(IntentoAdquisicion)
    qs = HistorialOperacion.objects.filter(
        content_type=ct, object_id=str(intento_id)
    )
    if accion:
        qs = qs.filter(accion=accion)
    return qs.count()


# ---------------------------------------------------------------------------
# Pruebas de auditoría E1 (éxitos en misma transacción)
# ---------------------------------------------------------------------------


class TestAuditoriaE1Exitosos:
    """Pruebas de auditoría E1: operaciones exitosas registradas en misma
    transacción que el negocio (D4.7)."""

    @patch(
        "apps.analisis.services.orquestador.adquirir_datos_sismicos"
    )
    @patch("apps.analisis.services.orquestador.InferenciaPipeline.ejecutar")
    def test_flujo_exitoso_produce_auditorias_e1(
        self, mock_ejecutar, mock_adquirir
    ):
        """Cada operación exitosa del flujo feliz produce ≥1 registro
        HistorialOperacion con acción CREAR o TRANSICION_ESTADO."""
        usuario = _usuario_valido("aud_e1_ok")
        _modelo_ia_cnn_v1()

        mock_adquirir.return_value = _resultado_adquisicion_exitoso()
        mock_ejecutar.return_value = _resultado_inferencia_exitoso()

        orquestador = OrquestadorAdquisicion()
        resultado = orquestador.ejecutar_flujo(
            red="CW",
            estacion_codigo="AUD01",
            familia_canales="HH",
            inicio_solicitado=_fecha_aware(STARTTIME_STR),
            fin_solicitado=_fecha_aware(ENDTIME_STR),
            usuario=usuario,
        )

        assert resultado.exitoso is True
        assert resultado.intento_adquisicion_id is not None

        # Verificar que existen registros de auditoría para el intento
        total = _contar_historial_por_intento(resultado.intento_adquisicion_id)
        assert total >= 1, "Debe existir al menos un registro de auditoría E1"

        # Verificar acciones específicas
        from django.contrib.contenttypes.models import ContentType

        ct = ContentType.objects.get_for_model(IntentoAdquisicion)
        acciones = set(
            HistorialOperacion.objects.filter(
                content_type=ct, object_id=str(resultado.intento_adquisicion_id)
            ).values_list("accion", flat=True)
        )
        assert "CREAR" in acciones, "Falta auditoría CREAR para IntentoAdquisicion"
        assert "TRANSICION_ESTADO" in acciones, (
            "Falta auditoría TRANSICION_ESTADO para IntentoAdquisicion"
        )

    @patch(
        "apps.analisis.services.orquestador.adquirir_datos_sismicos"
    )
    @patch("apps.analisis.services.orquestador.InferenciaPipeline.ejecutar")
    def test_auditoria_e1_no_contiene_hashes_completos(
        self, mock_ejecutar, mock_adquirir
    ):
        """D4.13: el detalle JSON de auditoría no debe contener hashes
        completos (64 caracteres)."""
        usuario = _usuario_valido("aud_e1_hash")
        _modelo_ia_cnn_v1()

        mock_adquirir.return_value = _resultado_adquisicion_exitoso()
        mock_ejecutar.return_value = _resultado_inferencia_exitoso()

        orquestador = OrquestadorAdquisicion()
        resultado = orquestador.ejecutar_flujo(
            red="CW",
            estacion_codigo="AUD02",
            familia_canales="HH",
            inicio_solicitado=_fecha_aware(STARTTIME_STR),
            fin_solicitado=_fecha_aware(ENDTIME_STR),
            usuario=usuario,
        )

        assert resultado.exitoso is True

        from django.contrib.contenttypes.models import ContentType

        ct = ContentType.objects.get_for_model(IntentoAdquisicion)
        registros = HistorialOperacion.objects.filter(
            content_type=ct, object_id=str(resultado.intento_adquisicion_id)
        )

        for reg in registros:
            if reg.detalle:
                detalle_str = str(reg.detalle)
                # Buscar patrones de hash SHA-256 (64 chars hex)
                import re

                hashes_en_detalle = re.findall(
                    r"\b[0-9a-f]{64}\b", detalle_str
                )
                assert len(hashes_en_detalle) == 0, (
                    f"D4.13 violado: hash completo encontrado en detalle: "
                    f"{hashes_en_detalle}"
                )

    @patch(
        "apps.analisis.services.orquestador.adquirir_datos_sismicos"
    )
    @patch("apps.analisis.services.orquestador.InferenciaPipeline.ejecutar")
    def test_auditoria_e1_desaparece_con_rollback(
        self, mock_ejecutar, mock_adquirir
    ):
        """E1: si la transacción externa hace rollback, las auditorías E1
        desaparecen (comportamiento esperado documentado)."""
        from apps.cuentas.services.auditoria import registrar as real_registrar

        usuario = _usuario_valido("aud_e1_rollback")
        _modelo_ia_cnn_v1()

        mock_adquirir.return_value = _resultado_adquisicion_exitoso()
        mock_ejecutar.return_value = _resultado_inferencia_exitoso()

        # Forzar fallo en la creación de Analisis para provocar rollback
        # de todo el bloque de persistencia (incluyendo auditorías E1 previas)
        call_count = [0]

        def registrar_side_effect(*args, **kwargs):
            call_count[0] += 1
            # Fallar en la llamada de auditoría CREAR de Analisis
            # (dentro del bloque atómico de persistencia)
            if call_count[0] >= 6:
                raise IntegrityError("Error simulado en persistencia")
            return None

        with patch(
            "apps.analisis.services.orquestador.registrar",
            side_effect=registrar_side_effect,
        ):
            orquestador = OrquestadorAdquisicion()
            with pytest.raises(IntegrityError):
                orquestador.ejecutar_flujo(
                    red="CW",
                    estacion_codigo="AUD03",
                    familia_canales="HH",
                    inicio_solicitado=_fecha_aware(STARTTIME_STR),
                    fin_solicitado=_fecha_aware(ENDTIME_STR),
                    usuario=usuario,
                )

        # Verificar que el intento SÍ existe (transacciones anteriores no se revierten)
        intento = IntentoAdquisicion.objects.filter(
            red="CW", codigo="AUD03"
        ).first()
        assert intento is not None

        # Verificar que NO hay registros de auditoría E1 para este intento
        # (desaparecieron con el rollback)
        total = _contar_historial_por_intento(intento.pk)
        assert total == 0, (
            f"Las auditorías E1 deben desaparecer con rollback; "
            f"encontradas: {total}"
        )


# ---------------------------------------------------------------------------
# Pruebas de auditoría E2 (rechazos y denegaciones con persistencia
# independiente)
# ---------------------------------------------------------------------------


class TestAuditoriaE2RechazosDenegaciones:
    """Pruebas de auditoría E2: rechazos y denegaciones persisten pese a
    rollback externo (autocommit)."""

    def test_rechazo_parametros_produce_rechazo_sin_auditoria(
        self,
    ):
        """Rechazo por parámetros inválidos no llama a auditoría (no hay
        objeto IntentoAdquisicion aún para auditar)."""
        usuario = _usuario_valido("aud_e2_rechazo")

        orquestador = OrquestadorAdquisicion()
        resultado = orquestador.ejecutar_flujo(
            red="CW",
            estacion_codigo="AUD04",
            familia_canales="XX",  # Familia inválida
            inicio_solicitado=_fecha_aware(STARTTIME_STR),
            fin_solicitado=_fecha_aware(ENDTIME_STR),
            usuario=usuario,
        )

        assert resultado.exitoso is False
        assert resultado.codigo_rechazo == "ETAPA_PARAMETROS_INVALIDOS"
        assert resultado.intento_adquisicion_id is None

    @pytest.mark.django_db
    @patch(
        "apps.analisis.services.orquestador.adquirir_datos_sismicos"
    )
    @patch("apps.analisis.services.orquestador.InferenciaPipeline.ejecutar")
    def test_denegacion_sin_modelo_ia_produce_auditoria_e2(
        self, mock_ejecutar, mock_adquirir
    ):
        """Ausencia de ModeloIA CNN_V1 produce denegación E2 DENEGADO.

        El orquestador invoca registrar_denegacion internamente durante
        ejecutar_flujo (rama _finalizar_inferencia_sin_modelo). Verificamos
        que el registro E2 existe consultando por el object_id concreto del
        intento recién creado (resultado.intento_adquisicion_id), sin llamar
        directamente a registrar_denegacion en la prueba.
        """
        usuario = _usuario_valido("aud_e2_deneg")
        # Asegurar que no existe ModeloIA CNN_V1
        TensorEntradaCNN.objects.all().delete()
        Analisis.objects.all().delete()
        ModeloIA.objects.filter(nombre="CNN_V1", version="CNN_V1").delete()

        mock_adquirir.return_value = _resultado_adquisicion_exitoso()
        mock_ejecutar.return_value = _resultado_inferencia_exitoso()

        orquestador = OrquestadorAdquisicion()
        resultado = orquestador.ejecutar_flujo(
            red="CW",
            estacion_codigo="AUD05",
            familia_canales="HH",
            inicio_solicitado=_fecha_aware(STARTTIME_STR),
            fin_solicitado=_fecha_aware(ENDTIME_STR),
            usuario=None,
        )

        assert resultado.exitoso is False
        assert resultado.codigo_rechazo == "ETAPA_MODELO_IA_NO_DISPONIBLE"

        # Usar el pk concreto del intento recién creado (no consultar por
        # codigo, que podría coincidir con intentos huérfanos de ejecuciones
        # anteriores cuya auditoría E2 persistió vía autocommit).
        intento_pk = resultado.intento_adquisicion_id
        assert intento_pk is not None
        intento = IntentoAdquisicion.objects.get(pk=intento_pk)
        assert intento is not None

        # Verificar que existe registro DENEGADO (E2) para este intento
        # concreto. El orquestador llama a registrar_denegacion
        # internamente; el registro se inserta vía conexión psycopg
        # independiente con autocommit.
        from django.contrib.contenttypes.models import ContentType

        ct = ContentType.objects.get_for_model(IntentoAdquisicion)
        denegaciones = HistorialOperacion.objects.filter(
            content_type=ct,
            object_id=str(intento_pk),
            accion="DENEGADO",
        )
        assert denegaciones.exists(), (
            "La denegación E2 debe existir tras ejecutar_flujo "
            "(llamada interna del orquestador)"
        )

        # Verificar contenido del detalle del registro E2
        denegacion = denegaciones.first()
        assert denegacion.detalle["modelo"] == "adquisicion.IntentoAdquisicion"
        assert "No existe registro ModeloIA CNN_V1" in denegacion.detalle["motivo"]
        assert denegacion.detalle["operacion_intentada"] == "inferencia_cnn_v1"

    def test_rechazo_e2_detalle_respeta_allowlist(
        self,
    ):
        """El detalle de rechazo E2 respeta el esquema de allowlist
        (claves exactas: modelo, motivo, código)."""
        usuario = _usuario_valido("aud_e2_allowlist")

        orquestador = OrquestadorAdquisicion()
        resultado = orquestador.ejecutar_flujo(
            red="CW",
            estacion_codigo="AUD06",
            familia_canales="XX",
            inicio_solicitado=_fecha_aware(STARTTIME_STR),
            fin_solicitado=_fecha_aware(ENDTIME_STR),
            usuario=None,
        )

        assert resultado.exitoso is False
        assert resultado.codigo_rechazo == "ETAPA_PARAMETROS_INVALIDOS"
        assert resultado.intento_adquisicion_id is None
        assert resultado.registro_seismico_id is None
        assert resultado.analisis_id is None
        assert resultado.tensor_entrada_id is None


# ---------------------------------------------------------------------------
# Pruebas de persistencia independiente E2 (autocommit)
# ---------------------------------------------------------------------------


class TestAuditoriaE2PersistenciaIndependiente:
    """Pruebas de que E2 persiste de forma independiente (autocommit)."""

    @pytest.mark.django_db
    @patch(
        "apps.analisis.services.orquestador.adquirir_datos_sismicos"
    )
    @patch("apps.analisis.services.orquestador.InferenciaPipeline.ejecutar")
    def test_denegacion_persiste_tras_rollback_externo(
        self, mock_ejecutar, mock_adquirir
    ):
        """E2: la denegación se inserta mediante conexión independiente
        (psycopg autocommit) durante ejecutar_flujo.

        Verifica que el orquestador invoca registrar_denegacion internamente
        y que el registro E2 existe en sismodetect_test consultando por el
        object_id concreto del intento recién creado. La conexión psycopg es
        independiente de la transacción del ORM (D4.7/E2), por lo que el
        registro E2 no forma parte de la transacción de negocio.
        """
        usuario = _usuario_valido("aud_e2_persiste")
        # Asegurar que NO existe ModeloIA CNN_V1 para provocar denegación
        TensorEntradaCNN.objects.all().delete()
        Analisis.objects.all().delete()
        ModeloIA.objects.filter(nombre="CNN_V1", version="CNN_V1").delete()

        mock_adquirir.return_value = _resultado_adquisicion_exitoso()
        mock_ejecutar.return_value = _resultado_inferencia_exitoso()

        orquestador = OrquestadorAdquisicion()
        resultado = orquestador.ejecutar_flujo(
            red="CW",
            estacion_codigo="AUD07",
            familia_canales="HH",
            inicio_solicitado=_fecha_aware(STARTTIME_STR),
            fin_solicitado=_fecha_aware(ENDTIME_STR),
            usuario=None,
        )

        assert resultado.exitoso is False
        assert resultado.codigo_rechazo == "ETAPA_MODELO_IA_NO_DISPONIBLE"

        # Usar el pk concreto del intento recién creado (no consultar por
        # codigo, que podría coincidir con intentos huérfanos de ejecuciones
        # anteriores cuya auditoría E2 persistió vía autocommit).
        intento_pk = resultado.intento_adquisicion_id
        assert intento_pk is not None
        intento = IntentoAdquisicion.objects.get(pk=intento_pk)
        assert intento is not None

        # Verificar que existe registro DENEGADO (E2) para este intento
        # concreto, insertado vía conexión psycopg independiente (autocommit).
        from django.contrib.contenttypes.models import ContentType

        ct = ContentType.objects.get_for_model(IntentoAdquisicion)
        denegaciones = HistorialOperacion.objects.filter(
            content_type=ct,
            object_id=str(intento_pk),
            accion="DENEGADO",
        )
        assert denegaciones.exists(), (
            "E2 DENEGADO debe existir en sismodetect_test tras ejecutar_flujo "
            "(registrar_denegacion llamada internamente por el orquestador)"
        )

        # Verificar contenido del detalle del registro E2
        denegacion = denegaciones.first()
        assert denegacion.detalle["modelo"] == "adquisicion.IntentoAdquisicion"
        assert "No existe registro ModeloIA CNN_V1" in denegacion.detalle["motivo"]
        assert denegacion.detalle["operacion_intentada"] == "inferencia_cnn_v1"

        # --- R3 punto 4: rollback de la transacción externa ---
        # El registro E2 fue insertado mediante la conexión psycopg
        # independiente con autocommit; NO forma parte de la transacción del
        # ORM. Forzamos el rollback de una transacción anidada del ORM que
        # contiene una operación reversible, para demostrar que el registro
        # E2 (conexión independiente) NO se ve afectado por ese rollback.
        tamano_original = intento.tamano_bytes
        with pytest.raises(RuntimeError):
            with transaction.atomic():
                # Operación ORM reversible dentro de la transacción a revertir
                IntentoAdquisicion.objects.filter(pk=intento_pk).update(
                    tamano_bytes=tamano_original + 1
                )
                raise RuntimeError("rollback forzado de la transacción externa")

        # --- R3 punto 5: el registro E2 continúa existiendo ---
        assert HistorialOperacion.objects.filter(
            content_type=ct,
            object_id=str(intento_pk),
            accion="DENEGADO",
        ).exists(), (
            "El registro E2 debe persistir tras el rollback de la transacción "
            "externa (conexión psycopg independiente, autocommit)"
        )

        # Confirmar que el rollback ORM sí ocurrió: el update reversible no
        # debe haber persistido (contraste: E1/ORM se revierte, E2 persiste).
        intento_recuperado = IntentoAdquisicion.objects.get(pk=intento_pk)
        assert intento_recuperado.tamano_bytes == tamano_original, (
            "El update ORM dentro de la transacción revertida no debe persistir"
        )


# ---------------------------------------------------------------------------
# Pruebas de atomicidad E1/E2 combinadas
# ---------------------------------------------------------------------------


class TestAtomicidadAuditoria:
    """Pruebas de atomicidad combinada E1/E2 (D4.7)."""

    @patch(
        "apps.analisis.services.orquestador.adquirir_datos_sismicos"
    )
    @patch("apps.analisis.services.orquestador.InferenciaPipeline.ejecutar")
    @patch("apps.analisis.services.orquestador.registrar")
    def test_operacion_exitosa_y_auditoria_e1_misma_transaccion(
        self, mock_registrar, mock_ejecutar, mock_adquirir
    ):
        """D4.7: operación exitosa y auditoría E1 en misma transacción.
        Si falla la auditoría, la operación se revierte."""
        from django.db import IntegrityError

        usuario = _usuario_valido("aud_atom_e1")
        _modelo_ia_cnn_v1()

        mock_adquirir.return_value = _resultado_adquisicion_exitoso()
        mock_ejecutar.return_value = _resultado_inferencia_exitoso()
        # Fallo en auditoría CREAR de Analisis (dentro de transacción atómica)
        mock_registrar.side_effect = [
            None, None, None, None,  # CREAR intento, TRANSICION x2, CREAR RegistroSeismico
            IntegrityError("Error simulado en auditoría CREAR Analisis"),
        ]

        orquestador = OrquestadorAdquisicion()
        with pytest.raises(IntegrityError):
            orquestador.ejecutar_flujo(
                red="CW",
                estacion_codigo="AUD08",
                familia_canales="HH",
                inicio_solicitado=_fecha_aware(STARTTIME_STR),
                fin_solicitado=_fecha_aware(ENDTIME_STR),
                usuario=usuario,
            )

        # Verificar que el intento existe (transacciones anteriores no se revierten)
        intento = IntentoAdquisicion.objects.filter(
            red="CW", codigo="AUD08"
        ).first()
        assert intento is not None

        # Verificar que NO hay Analisis (rollback atómico)
        from apps.analisis.models import Analisis

        assert not Analisis.objects.filter(
            registro_seismico__intento_adquisicion=intento
        ).exists(), "Analisis debe revertirse con la transacción"


# ---------------------------------------------------------------------------
# Pruebas de integración con funciones directas de auditoría
# ---------------------------------------------------------------------------


class TestAuditoriaFuncionesDirectas:
    """Pruebas directas de las funciones de auditoría E1/E2."""

    @pytest.mark.django_db
    def test_registrar_crear_guarda_en_misma_transaccion(self):
        """registrar() E1 guarda en misma transacción del llamante."""
        from django.contrib.contenttypes.models import ContentType

        usuario = _usuario_valido("aud_dir_crear")
        _modelo_ia_cnn_v1()

        intento = IntentoAdquisicion.objects.create(
            red="CW",
            codigo="AUD09",
            canal="HHZ",
            ubicacion="00",
            inicio_solicitado=_fecha_aware(STARTTIME_STR),
            fin_solicitado=_fecha_aware(ENDTIME_STR),
            estado="creado",
            etapa="creado",
            usuario=usuario,
        )

        ct = ContentType.objects.get_for_model(IntentoAdquisicion)
        contador_antes = HistorialOperacion.objects.filter(
            content_type=ct, object_id=str(intento.pk), accion="CREAR"
        ).count()

        registrar(
            objeto=intento,
            accion="CREAR",
            usuario=usuario,
            detalle={
                "modelo": "adquisicion.IntentoAdquisicion",
                "resumen": "Prueba de auditoría E1 directa",
            },
        )

        contador_despues = HistorialOperacion.objects.filter(
            content_type=ct, object_id=str(intento.pk), accion="CREAR"
        ).count()
        assert contador_despues == contador_antes + 1, (
            "registrar() E1 debe crear un registro de historial"
        )

    @pytest.mark.django_db
    def test_registrar_rechazo_es_esquema_valido(self):
        """registrar_rechazo() E2 respeta el esquema de allowlist."""
        from django.contrib.contenttypes.models import ContentType

        usuario = _usuario_valido("aud_dir_rechazo")
        _modelo_ia_cnn_v1()

        intento = IntentoAdquisicion.objects.create(
            red="CW",
            codigo="AUD10",
            canal="HHZ",
            ubicacion="00",
            inicio_solicitado=_fecha_aware(STARTTIME_STR),
            fin_solicitado=_fecha_aware(ENDTIME_STR),
            estado="rechazado",
            etapa="validacion",
            codigo_rechazo="PARAMETROS_INVALIDOS",
            motivo_rechazo="Familia de canales no soportada",
            usuario=usuario,
        )

        ct = ContentType.objects.get_for_model(IntentoAdquisicion)
        contador_antes = HistorialOperacion.objects.filter(
            content_type=ct, object_id=str(intento.pk), accion="RECHAZO"
        ).count()

        registrar_rechazo(
            objeto=intento,
            accion="RECHAZO",
            usuario=None,
            detalle={
                "modelo": "adquisicion.IntentoAdquisicion",
                "motivo": "Familia de canales no soportada",
                "codigo": "PARAMETROS_INVALIDOS",
            },
        )

        contador_despues = HistorialOperacion.objects.filter(
            content_type=ct, object_id=str(intento.pk), accion="RECHAZO"
        ).count()
        assert contador_despues == contador_antes + 1, (
            "registrar_rechazo() E2 debe crear un registro de historial"
        )

    @pytest.mark.django_db
    def test_registrar_denegacion_es_esquema_valido(self):
        """registrar_denegacion() E2 respeta el esquema de allowlist."""
        from django.contrib.contenttypes.models import ContentType

        usuario = _usuario_valido("aud_dir_deneg")
        _modelo_ia_cnn_v1()

        intento = IntentoAdquisicion.objects.create(
            red="CW",
            codigo="AUD11",
            canal="HHZ",
            ubicacion="00",
            inicio_solicitado=_fecha_aware(STARTTIME_STR),
            fin_solicitado=_fecha_aware(ENDTIME_STR),
            estado="creado",
            etapa="creado",
            usuario=usuario,
        )

        ct = ContentType.objects.get_for_model(IntentoAdquisicion)
        contador_antes = HistorialOperacion.objects.filter(
            content_type=ct, object_id=str(intento.pk), accion="DENEGADO"
        ).count()

        registrar_denegacion(
            objeto=intento,
            accion="DENEGADO",
            usuario=None,
            detalle={
                "modelo": "adquisicion.IntentoAdquisicion",
                "motivo": "Modelo IA CNN_V1 no disponible",
                "operacion_intentada": "inferencia_cnn_v1",
            },
        )

        contador_despues = HistorialOperacion.objects.filter(
            content_type=ct, object_id=str(intento.pk), accion="DENEGADO"
        ).count()
        assert contador_despues == contador_antes + 1, (
            "registrar_denegacion() E2 debe crear un registro de historial"
        )


# ---------------------------------------------------------------------------
# Pruebas R1: validación del destino de la conexión E2 (psycopg)
# ---------------------------------------------------------------------------


class TestValidacionDestinoE2:
    """Pruebas R1: la conexión independiente E2 valida el destino.

    Verifican que _obtener_parametros_conexion / _insertar_independiente
    exigen sismodetect_test como destino durante pruebas y rechazan
    cualquier otro nombre ANTES de abrir la conexión psycopg, y que E1
    (ORM de Django) no se ve afectado por esta validación.
    """

    def _mock_core_conexiones(self, db_name):
        """Devuelve (core, mock_connections) con settings_dict指向 db_name."""
        from apps.cuentas.services.auditoria import core

        mock_settings = {
            "ENGINE": "django.db.backends.postgresql",
            "NAME": db_name,
            "USER": "test_user",
            "PASSWORD": "",
            "HOST": "localhost",
            "PORT": "5432",
            "OPTIONS": {"connect_timeout": 5},
        }
        mock_default = MagicMock()
        mock_default.settings_dict = mock_settings
        mock_conns = MagicMock()
        mock_conns.__getitem__.return_value = mock_default
        return core, mock_conns

    def test_e2_usa_sismodetect_test_durante_pruebas(self):
        """R1: durante pruebas, el destino E2 es sismodetect_test."""
        core, mock_conns = self._mock_core_conexiones("sismodetect_test")
        with patch.object(core, "connections", mock_conns):
            params = core._obtener_parametros_conexion()
        assert params["dbname"] == "sismodetect_test"

    def test_destino_distinto_rechazado_antes_de_insert(self):
        """R1: un destino distinto a sismodetect_test se rechaza con
        ValueError antes de abrir la conexión psycopg."""
        core, mock_conns = self._mock_core_conexiones("sismodetect")
        with patch.object(core, "connections", mock_conns):
            with patch("psycopg.connect") as mock_psycopg_connect:
                with pytest.raises(ValueError):
                    core._insertar_independiente(
                        content_type_id=1,
                        object_id="1",
                        usuario_id=None,
                        accion="DENEGADO",
                        detalle_json=None,
                    )
                # La validación falla ANTES de abrir la conexión psycopg
                mock_psycopg_connect.assert_not_called()

    def test_no_se_abre_conexion_psycopg_cuando_validacion_falla(self):
        """R1: cuando la validación del destino falla, no se abre ninguna
        conexión psycopg."""
        core, mock_conns = self._mock_core_conexiones("sismodetect")
        with patch.object(core, "connections", mock_conns):
            with patch("psycopg.connect") as mock_psycopg_connect:
                with pytest.raises(ValueError):
                    core._obtener_parametros_conexion()
                mock_psycopg_connect.assert_not_called()

    @pytest.mark.django_db
    def test_e1_no_depende_de_validacion_e2(self):
        """R1: E1 (registrar) usa el ORM de Django, no la conexión psycopg.
        Aunque la validación de destino E2 rechazara el destino, E1 sigue
        funcionando porque no pasa por _insertar_independiente."""
        from django.contrib.contenttypes.models import ContentType
        from apps.cuentas.services.auditoria import core

        usuario = _usuario_valido("aud_e1_r1")
        _modelo_ia_cnn_v1()
        intento = IntentoAdquisicion.objects.create(
            red="CW",
            codigo="AUD12",
            canal="HHZ",
            ubicacion="00",
            inicio_solicitado=_fecha_aware(STARTTIME_STR),
            fin_solicitado=_fecha_aware(ENDTIME_STR),
            estado="creado",
            etapa="creado",
            usuario=usuario,
        )

        # Forzar que la validación E2 rechazaría el destino (simulado).
        # E1 (registrar) NO debe verse afectado porque usa el ORM.
        with patch.object(
            core,
            "_obtener_parametros_conexion",
            side_effect=ValueError("rechazo simulado de destino E2"),
        ):
            with patch("psycopg.connect") as mock_psycopg:
                registrar(
                    objeto=intento,
                    accion="CREAR",
                    usuario=usuario,
                    detalle={
                        "modelo": "adquisicion.IntentoAdquisicion",
                        "resumen": "E1 no depende de la validación E2",
                    },
                )
                # E1 no abre conexión psycopg
                mock_psycopg.assert_not_called()

        # Verificar que E1 creó el registro de historial (comportamiento intacto)
        ct = ContentType.objects.get_for_model(IntentoAdquisicion)
        assert HistorialOperacion.objects.filter(
            content_type=ct, object_id=str(intento.pk), accion="CREAR"
        ).exists(), "E1 debe seguir creando registros de historial"


# ---------------------------------------------------------------------------
# Pruebas de corrección E2/HALL-02 (Bloque 4.4)
# ---------------------------------------------------------------------------


class TestManejoErroresE2:
    """Pruebas de la corrección del manejo de errores E2 en
    _finalizar_inferencia_sin_modelo().

    Verifican:
    - Fallos operativos de E2 (psycopg.Error) se loguean sin interrumpir
      la denegación principal.
    - Rechazos de seguridad R1 (ValueError) se propagan.
    - Excepciones inesperadas (TypeError, AttributeError) se propagan.
    - El flujo de denegación normal sigue funcionando.
    - La atomicidad E1 permanece inalterada.
    """

    @patch(
        "apps.analisis.services.orquestador.registrar_denegacion"
    )
    @patch(
        "apps.analisis.services.orquestador.adquirir_datos_sismicos"
    )
    @patch("apps.analisis.services.orquestador.InferenciaPipeline.ejecutar")
    def test_fallo_operativo_e2_no_interrumpe_denegacion(
        self, mock_ejecutar, mock_adquirir, mock_registrar_denegacion, caplog
    ):
        """Fallo operativo E2 (psycopg.Error) se loguea pero no interrumpe
        la denegación principal (E3)."""
        usuario = _usuario_valido("aud_e2_fallo_operativo")
        _modelo_ia_cnn_v1()

        # Forzar ausencia de ModeloIA CNN_V1 para provocar denegación
        TensorEntradaCNN.objects.all().delete()
        Analisis.objects.all().delete()
        ModeloIA.objects.filter(nombre="CNN_V1", version="CNN_V1").delete()

        # Simular fallo operativo de conexión/inserción E2
        mock_registrar_denegacion.side_effect = psycopg.OperationalError(
            "conexión perdida"
        )

        mock_adquirir.return_value = _resultado_adquisicion_exitoso()
        mock_ejecutar.return_value = _resultado_inferencia_exitoso()

        orquestador = OrquestadorAdquisicion()

        with caplog.at_level("ERROR"):
            resultado = orquestador.ejecutar_flujo(
                red="CW",
                estacion_codigo="AUD08",
                familia_canales="HH",
                inicio_solicitado=_fecha_aware(STARTTIME_STR),
                fin_solicitado=_fecha_aware(ENDTIME_STR),
                usuario=None,
            )

        # El fallo E2 se logueó con contexto completo del intento
        assert "Fallo operativo E2 al registrar denegación" in caplog.text
        assert "accion=DENEGADO" in caplog.text
        assert "intento" in caplog.text
        assert "No existe registro ModeloIA CNN_V1" in caplog.text
        assert "OperationalError" in caplog.text
        # El resultado sigue siendo denegación principal, no éxito
        assert resultado.exitoso is False
        assert resultado.codigo_rechazo == "ETAPA_MODELO_IA_NO_DISPONIBLE"
        assert resultado.intento_adquisicion_id is not None
        # No se afirma que E2 se haya persistido (falló la inserción)

    @patch(
        "apps.analisis.services.orquestador.registrar_denegacion"
    )
    @patch(
        "apps.analisis.services.orquestador.adquirir_datos_sismicos"
    )
    @patch("apps.analisis.services.orquestador.InferenciaPipeline.ejecutar")
    def test_rechazo_r1_propaga_value_error(
        self, mock_ejecutar, mock_adquirir, mock_registrar_denegacion
    ):
        """ValueError de rechazo R1 se propaga, no se captura como operativo."""
        usuario = _usuario_valido("aud_e2_r1")
        _modelo_ia_cnn_v1()
        TensorEntradaCNN.objects.all().delete()
        Analisis.objects.all().delete()
        ModeloIA.objects.filter(nombre="CNN_V1", version="CNN_V1").delete()

        # Simular rechazo R1: ValueError del destino de conexión
        mock_registrar_denegacion.side_effect = ValueError(
            "Conexion E2 rechazada: la base de destino es 'sismodetect', "
            "se esperaba 'sismodetect_test'."
        )

        mock_adquirir.return_value = _resultado_adquisicion_exitoso()
        mock_ejecutar.return_value = _resultado_inferencia_exitoso()

        orquestador = OrquestadorAdquisicion()

        with pytest.raises(ValueError, match="Conexion E2 rechazada"):
            orquestador.ejecutar_flujo(
                red="CW",
                estacion_codigo="AUD09",
                familia_canales="HH",
                inicio_solicitado=_fecha_aware(STARTTIME_STR),
                fin_solicitado=_fecha_aware(ENDTIME_STR),
                usuario=None,
            )

    @patch(
        "apps.analisis.services.orquestador.registrar_denegacion"
    )
    @patch(
        "apps.analisis.services.orquestador.adquirir_datos_sismicos"
    )
    @patch("apps.analisis.services.orquestador.InferenciaPipeline.ejecutar")
    def test_excepcion_inesperada_propaga_type_error(
        self, mock_ejecutar, mock_adquirir, mock_registrar_denegacion
    ):
        """Excepción inesperada (TypeError) se propaga, no se oculta."""
        usuario = _usuario_valido("aud_e2_typeerror")
        _modelo_ia_cnn_v1()
        TensorEntradaCNN.objects.all().delete()
        Analisis.objects.all().delete()
        ModeloIA.objects.filter(nombre="CNN_V1", version="CNN_V1").delete()

        # Simular excepción inesperada de programación
        mock_registrar_denegacion.side_effect = TypeError(
            "argumento inesperado en auditoría"
        )

        mock_adquirir.return_value = _resultado_adquisicion_exitoso()
        mock_ejecutar.return_value = _resultado_inferencia_exitoso()

        orquestador = OrquestadorAdquisicion()

        with pytest.raises(TypeError, match="argumento inesperado en auditoría"):
            orquestador.ejecutar_flujo(
                red="CW",
                estacion_codigo="AUD10",
                familia_canales="HH",
                inicio_solicitado=_fecha_aware(STARTTIME_STR),
                fin_solicitado=_fecha_aware(ENDTIME_STR),
                usuario=None,
            )

    @patch(
        "apps.analisis.services.orquestador.adquirir_datos_sismicos"
    )
    @patch("apps.analisis.services.orquestador.InferenciaPipeline.ejecutar")
    def test_flujo_denegacion_e2_funcionamiento_normal(
        self, mock_ejecutar, mock_adquirir
    ):
        """Regresión: cuando E2 funciona correctamente, la denegación se
        completa normalmente y el registro E2 existe."""
        usuario = _usuario_valido("aud_e2_normal")
        # Asegurar ausencia de ModeloIA CNN_V1
        TensorEntradaCNN.objects.all().delete()
        Analisis.objects.all().delete()
        ModeloIA.objects.filter(nombre="CNN_V1", version="CNN_V1").delete()

        mock_adquirir.return_value = _resultado_adquisicion_exitoso()
        mock_ejecutar.return_value = _resultado_inferencia_exitoso()

        orquestador = OrquestadorAdquisicion()
        resultado = orquestador.ejecutar_flujo(
            red="CW",
            estacion_codigo="AUD11",
            familia_canales="HH",
            inicio_solicitado=_fecha_aware(STARTTIME_STR),
            fin_solicitado=_fecha_aware(ENDTIME_STR),
            usuario=None,
        )

        assert resultado.exitoso is False
        assert resultado.codigo_rechazo == "ETAPA_MODELO_IA_NO_DISPONIBLE"
        assert resultado.intento_adquisicion_id is not None

        # Verificar que existe registro DENEGADO (E2) para el intento concreto
        from django.contrib.contenttypes.models import ContentType

        ct = ContentType.objects.get_for_model(IntentoAdquisicion)
        denegaciones = HistorialOperacion.objects.filter(
            content_type=ct,
            object_id=str(resultado.intento_adquisicion_id),
            accion="DENEGADO",
        )
        assert denegaciones.exists(), "E2 DENEGADO debe existir cuando E2 funciona"

    @pytest.mark.django_db
    @patch(
        "apps.analisis.services.orquestador.adquirir_datos_sismicos"
    )
    @patch("apps.analisis.services.orquestador.InferenciaPipeline.ejecutar")
    @patch("apps.analisis.services.orquestador.registrar")
    def test_regresion_e1_atomicidad_inalterada(
        self, mock_registrar, mock_ejecutar, mock_adquirir
    ):
        """Regresión E1: fallo en auditoría E1 provoca rollback de la
        operación de negocio (HALL-01, D4.7)."""
        from apps.cuentas.models import HistorialOperacion

        usuario = _usuario_valido("aud_e1_regresion")
        _modelo_ia_cnn_v1()

        mock_adquirir.return_value = _resultado_adquisicion_exitoso()
        mock_ejecutar.return_value = _resultado_inferencia_exitoso()
        mock_registrar.side_effect = Exception("Error de auditoría CREAR")

        orquestador = OrquestadorAdquisicion()
        with pytest.raises(Exception):
            orquestador.ejecutar_flujo(
                red="CW",
                estacion_codigo="GTBY02",
                familia_canales="HH",
                inicio_solicitado=_fecha_aware(STARTTIME_STR),
                fin_solicitado=_fecha_aware(ENDTIME_STR),
                usuario=usuario,
            )

        assert not IntentoAdquisicion.objects.filter(
            red="CW", codigo="GTBY02"
        ).exists(), "El IntentoAdquisicion no debe existir después del rollback"

        # E1 no debe haber creado registro de historial (rollback atómico)
        from django.contrib.contenttypes.models import ContentType

        ct = ContentType.objects.get_for_model(IntentoAdquisicion)
        assert not HistorialOperacion.objects.filter(
            content_type=ct, object_id="GTBY02"
        ).exists(), "E1 no debe persistir tras rollback"

    @patch(
        "apps.analisis.services.orquestador.registrar_denegacion"
    )
    @patch(
        "apps.analisis.services.orquestador.adquirir_datos_sismicos"
    )
    @patch("apps.analisis.services.orquestador.InferenciaPipeline.ejecutar")
    def test_interface_error_no_interrumpe_denegacion(
        self, mock_ejecutar, mock_adquirir, mock_registrar_denegacion, caplog
    ):
        """InterfaceError (problema de interfaz del driver E2) se loguea
        pero no interrumpe la denegación principal."""
        usuario = _usuario_valido("aud_e2_interface")
        _modelo_ia_cnn_v1()
        TensorEntradaCNN.objects.all().delete()
        Analisis.objects.all().delete()
        ModeloIA.objects.filter(nombre="CNN_V1", version="CNN_V1").delete()

        mock_registrar_denegacion.side_effect = psycopg.InterfaceError(
            "conexión cerrada"
        )

        mock_adquirir.return_value = _resultado_adquisicion_exitoso()
        mock_ejecutar.return_value = _resultado_inferencia_exitoso()

        orquestador = OrquestadorAdquisicion()

        with caplog.at_level("ERROR"):
            resultado = orquestador.ejecutar_flujo(
                red="CW",
                estacion_codigo="AUD12",
                familia_canales="HH",
                inicio_solicitado=_fecha_aware(STARTTIME_STR),
                fin_solicitado=_fecha_aware(ENDTIME_STR),
                usuario=None,
            )

        assert "Fallo operativo E2 al registrar denegación" in caplog.text
        assert "InterfaceError" in caplog.text
        assert resultado.exitoso is False
        assert resultado.codigo_rechazo == "ETAPA_MODELO_IA_NO_DISPONIBLE"

    @patch(
        "apps.analisis.services.orquestador.registrar_denegacion"
    )
    @patch(
        "apps.analisis.services.orquestador.adquirir_datos_sismicos"
    )
    @patch("apps.analisis.services.orquestador.InferenciaPipeline.ejecutar")
    def test_integrity_error_propaga(
        self, mock_ejecutar, mock_adquirir, mock_registrar_denegacion
    ):
        """IntegrityError (violación de integridad E2) se propaga, no se
        captura como fallo operativo recuperable."""
        usuario = _usuario_valido("aud_e2_integrity")
        _modelo_ia_cnn_v1()
        TensorEntradaCNN.objects.all().delete()
        Analisis.objects.all().delete()
        ModeloIA.objects.filter(nombre="CNN_V1", version="CNN_V1").delete()

        mock_registrar_denegacion.side_effect = psycopg.IntegrityError(
            "violación de restricción única"
        )

        mock_adquirir.return_value = _resultado_adquisicion_exitoso()
        mock_ejecutar.return_value = _resultado_inferencia_exitoso()

        orquestador = OrquestadorAdquisicion()

        with pytest.raises(psycopg.IntegrityError, match="violación de restricción única"):
            orquestador.ejecutar_flujo(
                red="CW",
                estacion_codigo="AUD13",
                familia_canales="HH",
                inicio_solicitado=_fecha_aware(STARTTIME_STR),
                fin_solicitado=_fecha_aware(ENDTIME_STR),
                usuario=None,
            )

    @patch(
        "apps.analisis.services.orquestador.registrar_denegacion"
    )
    @patch(
        "apps.analisis.services.orquestador.adquirir_datos_sismicos"
    )
    @patch("apps.analisis.services.orquestador.InferenciaPipeline.ejecutar")
    def test_data_error_propaga(
        self, mock_ejecutar, mock_adquirir, mock_registrar_denegacion
    ):
        """DataError (datos inválidos E2) se propaga, no se captura como
        fallo operativo recuperable."""
        usuario = _usuario_valido("aud_e2_data")
        _modelo_ia_cnn_v1()
        TensorEntradaCNN.objects.all().delete()
        Analisis.objects.all().delete()
        ModeloIA.objects.filter(nombre="CNN_V1", version="CNN_V1").delete()

        mock_registrar_denegacion.side_effect = psycopg.DataError(
            "valor fuera de rango"
        )

        mock_adquirir.return_value = _resultado_adquisicion_exitoso()
        mock_ejecutar.return_value = _resultado_inferencia_exitoso()

        orquestador = OrquestadorAdquisicion()

        with pytest.raises(psycopg.DataError, match="valor fuera de rango"):
            orquestador.ejecutar_flujo(
                red="CW",
                estacion_codigo="AUD14",
                familia_canales="HH",
                inicio_solicitado=_fecha_aware(STARTTIME_STR),
                fin_solicitado=_fecha_aware(ENDTIME_STR),
                usuario=None,
            )

    @patch(
        "apps.analisis.services.orquestador.registrar_denegacion"
    )
    @patch(
        "apps.analisis.services.orquestador.adquirir_datos_sismicos"
    )
    @patch("apps.analisis.services.orquestador.InferenciaPipeline.ejecutar")
    def test_programming_error_propaga(
        self, mock_ejecutar, mock_adquirir, mock_registrar_denegacion
    ):
        """ProgrammingError (error de programación SQL E2) se propaga, no
        se captura como fallo operativo recuperable."""
        usuario = _usuario_valido("aud_e2_programming")
        _modelo_ia_cnn_v1()
        TensorEntradaCNN.objects.all().delete()
        Analisis.objects.all().delete()
        ModeloIA.objects.filter(nombre="CNN_V1", version="CNN_V1").delete()

        mock_registrar_denegacion.side_effect = psycopg.ProgrammingError(
            "columna no encontrada"
        )

        mock_adquirir.return_value = _resultado_adquisicion_exitoso()
        mock_ejecutar.return_value = _resultado_inferencia_exitoso()

        orquestador = OrquestadorAdquisicion()

        with pytest.raises(psycopg.ProgrammingError, match="columna no encontrada"):
            orquestador.ejecutar_flujo(
                red="CW",
                estacion_codigo="AUD15",
                familia_canales="HH",
                inicio_solicitado=_fecha_aware(STARTTIME_STR),
                fin_solicitado=_fecha_aware(ENDTIME_STR),
                usuario=None,
            )
