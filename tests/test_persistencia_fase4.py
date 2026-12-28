"""Pruebas de persistencia integrada del Bloque 4.3 de SismoDetect.

Verifica la persistencia atómica de Analisis + TensorEntradaCNN,
el mapeo exacto de ResultadoInferencia, la doble comprobación de
hashes (DA-09), la inmutabilidad y el tratamiento de errores.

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
        username=f"operador_pers_{sufijo}",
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
        ruta_archivo="data/registros/pers_abc123.npy",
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
        sha256_npy_array_entrada="a" * 64,  # Debe coincidir con sha256_tensor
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


def _resultado_inferencia_hash_mal() -> MagicMock:
    """Crea un ResultadoInferencia con hash de entrada incorrecto."""
    return MagicMock(
        score=0.85,
        umbral=0.2927532196044922,
        clase="SISMO",
        modelo_version="CNN_V1",
        sha256_npy_array="c" * 64,
        sha256_npy_file="d" * 64,
        sha256_npy_array_entrada="z" * 64,  # NO coincide con sha256_tensor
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


# ---------------------------------------------------------------------------
# Pruebas de persistencia exitosa (4.3-T2, 4.3-T3, 4.3-T4, 4.3-T8)
# ---------------------------------------------------------------------------


class TestPersistenciaExitosa:
    """Pruebas de persistencia atómica de Analisis + TensorEntradaCNN."""

    @pytest.mark.django_db
    @patch(
        "apps.analisis.services.orquestador.adquirir_datos_sismicos"
    )
    @patch("apps.analisis.services.orquestador.InferenciaPipeline.ejecutar")
    def test_crear_analisis_y_tensor_atomico(
        self, mock_ejecutar, mock_adquirir
    ):
        """Persistencia exitosa: Analisis y TensorEntradaCNN creados
        atómicamente con valores exactos (4.3-T2, 4.3-T3, 4.3-T4)."""
        usuario = _usuario_valido("pers_ok")
        _modelo_ia_cnn_v1()

        mock_adquirir.return_value = _resultado_adquisicion_exitoso()
        mock_ejecutar.return_value = _resultado_inferencia_exitoso()

        orquestador = OrquestadorAdquisicion()
        resultado = orquestador.ejecutar_flujo(
            red="CW",
            estacion_codigo="PERS01",
            familia_canales="HH",
            inicio_solicitado=_fecha_aware(STARTTIME_STR),
            fin_solicitado=_fecha_aware(ENDTIME_STR),
            usuario=usuario,
        )

        assert resultado.exitoso is True
        assert resultado.etapa == "completado"
        assert resultado.analisis_id is not None
        assert resultado.tensor_entrada_id is not None

        # Verificar Analisis creado con valores exactos
        analisis = Analisis.objects.get(pk=resultado.analisis_id)
        assert analisis.estado == "completado"
        assert analisis.score == Decimal("0.85")
        assert analisis.umbral_usado == Decimal("0.2927532196044922")
        assert analisis.clase == "SISMO"
        assert analisis.modelo_ia.nombre == "CNN_V1"
        assert analisis.registro_seismico_id == resultado.registro_seismico_id
        assert analisis.resultado_json["score_calibrado"] is False
        assert analisis.resultado_json["modelo_version"] == "CNN_V1"

        # Verificar TensorEntradaCNN creado con valores exactos (4.3-T3)
        # ResultadoInferencia.canales_orden es "ZNE" (string), list() da ['Z','N','E']
        tensor = TensorEntradaCNN.objects.get(pk=resultado.tensor_entrada_id)
        assert tensor.analisis_id == resultado.analisis_id
        assert tensor.sha256_tensor == "c" * 64
        assert tensor.sha256_npy == "d" * 64
        assert tensor.forma == [3000, 3]
        assert tensor.dtype == "<f4"
        assert tensor.canales_orden == ["Z", "N", "E"]

    @patch(
        "apps.analisis.services.orquestador.adquirir_datos_sismicos"
    )
    @patch("apps.analisis.services.orquestador.InferenciaPipeline.ejecutar")
    @patch("apps.analisis.services.orquestador.registrar")
    def test_auditoria_crear_analisis_y_tensor(
        self, mock_registrar, mock_ejecutar, mock_adquirir
    ):
        """Auditoría CREAR E1 para Analisis y TensorEntradaCNN (4.3-T8)."""
        usuario = _usuario_valido("pers_aud")
        _modelo_ia_cnn_v1()

        mock_adquirir.return_value = _resultado_adquisicion_exitoso()
        mock_ejecutar.return_value = _resultado_inferencia_exitoso()

        orquestador = OrquestadorAdquisicion()
        resultado = orquestador.ejecutar_flujo(
            red="CW",
            estacion_codigo="PERS02",
            familia_canales="HH",
            inicio_solicitado=_fecha_aware(STARTTIME_STR),
            fin_solicitado=_fecha_aware(ENDTIME_STR),
            usuario=usuario,
        )

        assert resultado.exitoso is True

        # Verificar que se llamó a registrar con CREAR para Analisis y TensorEntradaCNN
        assert mock_registrar.call_count >= 2
        llamadas_crear = [
            c for c in mock_registrar.call_args_list
            if c.kwargs.get("accion") == "CREAR"
        ]
        modelos_crear = {
            c.kwargs.get("detalle", {}).get("modelo")
            for c in llamadas_crear
        }
        assert "analisis.Analisis" in modelos_crear
        assert "analisis.TensorEntradaCNN" in modelos_crear


# ---------------------------------------------------------------------------
# Pruebas de doble comprobación de hash (4.3-T5, DA-09)
# ---------------------------------------------------------------------------


class TestDobleComprobacionHash:
    """Pruebas de la doble comprobación de hashes de entrada (DA-09)."""

    @pytest.mark.django_db
    @patch(
        "apps.analisis.services.orquestador.adquirir_datos_sismicos"
    )
    @patch("apps.analisis.services.orquestador.InferenciaPipeline.ejecutar")
    def test_hash_entrada_no_coincide_analisis_fallido(
        self, mock_ejecutar, mock_adquirir
    ):
        """Hash de entrada no coincide → Analisis fallido, sin TensorEntradaCNN
        (4.3-T5, DA-09)."""
        usuario = _usuario_valido("pers_hash")
        _modelo_ia_cnn_v1()

        mock_adquirir.return_value = _resultado_adquisicion_exitoso()
        mock_ejecutar.return_value = _resultado_inferencia_hash_mal()

        orquestador = OrquestadorAdquisicion()
        resultado = orquestador.ejecutar_flujo(
            red="CW",
            estacion_codigo="PERS03",
            familia_canales="HH",
            inicio_solicitado=_fecha_aware(STARTTIME_STR),
            fin_solicitado=_fecha_aware(ENDTIME_STR),
            usuario=usuario,
        )

        assert resultado.exitoso is False
        assert resultado.codigo_rechazo == "ERROR_HASH_ENTRADA"
        assert resultado.analisis_id is not None  # Analisis fallido creado
        assert resultado.tensor_entrada_id is None  # No tensor

        # Verificar Analisis con estado fallido
        analisis = Analisis.objects.get(pk=resultado.analisis_id)
        assert analisis.estado == "fallido"
        assert analisis.score is None
        assert analisis.umbral_usado is None
        assert analisis.clase is None
        assert analisis.resultado_json["codigo_rechazo"] == "ERROR_HASH_ENTRADA"

        # Verificar que no hay TensorEntradaCNN
        assert not TensorEntradaCNN.objects.filter(
            analisis_id=resultado.analisis_id
        ).exists()

    @patch(
        "apps.analisis.services.orquestador.adquirir_datos_sismicos"
    )
    @patch("apps.analisis.services.orquestador.InferenciaPipeline.ejecutar")
    @patch("apps.analisis.services.orquestador.registrar_rechazo")
    def test_hash_no_coincide_auditoria_rechazo_e2(
        self, mock_registrar_rechazo, mock_ejecutar, mock_adquirir
    ):
        """Hash no coincide → auditoría RECHAZO E2 persiste (4.3-T5)."""
        usuario = _usuario_valido("pers_hash_e2")
        _modelo_ia_cnn_v1()

        mock_adquirir.return_value = _resultado_adquisicion_exitoso()
        mock_ejecutar.return_value = _resultado_inferencia_hash_mal()

        orquestador = OrquestadorAdquisicion()
        resultado = orquestador.ejecutar_flujo(
            red="CW",
            estacion_codigo="PERS04",
            familia_canales="HH",
            inicio_solicitado=_fecha_aware(STARTTIME_STR),
            fin_solicitado=_fecha_aware(ENDTIME_STR),
            usuario=usuario,
        )

        assert resultado.exitoso is False
        # Verificar que se llamó a registrar_rechazo (E2)
        assert mock_registrar_rechazo.call_count >= 1


# ---------------------------------------------------------------------------
# Pruebas de atomicidad de persistencia (4.3-T4)
# ---------------------------------------------------------------------------


class TestAtomicidadPersistencia:
    """Pruebas de atomicidad en persistencia de Analisis + TensorEntradaCNN."""

    @pytest.mark.django_db
    @patch(
        "apps.analisis.services.orquestador.adquirir_datos_sismicos"
    )
    @patch("apps.analisis.services.orquestador.InferenciaPipeline.ejecutar")
    @patch("apps.analisis.services.orquestador.Analisis.objects.create")
    def test_rollback_analisis_y_tensor(
        self, mock_analisis_create, mock_ejecutar, mock_adquirir
    ):
        """Fallo al crear Analisis → rollback de Analisis y TensorEntradaCNN
        (4.3-T4, HALL-04).

        Cuando Analisis.objects.create() falla dentro del bloque
        transaction.atomic(), tanto Analisis como TensorEntradaCNN se
        revierten, sin registros huérfanos OneToOne.
        """
        from django.db import IntegrityError

        usuario = _usuario_valido("pers_rollback")
        _modelo_ia_cnn_v1()

        mock_adquirir.return_value = _resultado_adquisicion_exitoso()
        mock_ejecutar.return_value = _resultado_inferencia_exitoso()
        # Fallo al crear Analisis dentro del bloque atómico de persistencia
        mock_analisis_create.side_effect = IntegrityError(
            "Error al crear Analisis"
        )

        orquestador = OrquestadorAdquisicion()
        with pytest.raises(IntegrityError):
            orquestador.ejecutar_flujo(
                red="CW",
                estacion_codigo="PERS05",
                familia_canales="HH",
                inicio_solicitado=_fecha_aware(STARTTIME_STR),
                fin_solicitado=_fecha_aware(ENDTIME_STR),
                usuario=usuario,
            )

        # Verificar que el intento SÍ se persistió (no se revirtió)
        intento = IntentoAdquisicion.objects.filter(
            red="CW", codigo="PERS05"
        ).first()
        assert intento is not None
        # El intento puede estar en "creado", "en_adquisicion" o "adquirido"
        # según el punto exacto donde ocurra el fallo en el bloque
        assert intento.estado in ("creado", "en_adquisicion", "adquirido")

        # Verificar que NO hay Analisis ni TensorEntradaCNN (rollback real)
        assert not Analisis.objects.filter(
            registro_seismico__intento_adquisicion=intento
        ).exists(), "No debe haber Analisis después del rollback"
        assert not TensorEntradaCNN.objects.filter(
            analisis__registro_seismico__intento_adquisicion=intento
        ).exists(), \
            "No debe haber TensorEntradaCNN después del rollback"


# ---------------------------------------------------------------------------
# Pruebas de inmutabilidad (4.3-T7)
# ---------------------------------------------------------------------------


class TestInmutabilidad:
    """Pruebas de inmutabilidad de Analisis y TensorEntradaCNN."""

    @pytest.mark.django_db
    @patch(
        "apps.analisis.services.orquestador.adquirir_datos_sismicos"
    )
    @patch("apps.analisis.services.orquestador.InferenciaPipeline.ejecutar")
    def test_analisis_inmutable_no_update(
        self, mock_ejecutar, mock_adquirir
    ):
        """Inmutabilidad: no se puede usar QuerySet.update() en Analisis
        post-creación (4.3-T7)."""
        usuario = _usuario_valido("pers_inmut")
        _modelo_ia_cnn_v1()

        mock_adquirir.return_value = _resultado_adquisicion_exitoso()
        mock_ejecutar.return_value = _resultado_inferencia_exitoso()

        orquestador = OrquestadorAdquisicion()
        resultado = orquestador.ejecutar_flujo(
            red="CW",
            estacion_codigo="PERS06",
            familia_canales="HH",
            inicio_solicitado=_fecha_aware(STARTTIME_STR),
            fin_solicitado=_fecha_aware(ENDTIME_STR),
            usuario=usuario,
        )

        assert resultado.exitoso is True
        assert resultado.analisis_id is not None

        # Intentar update() en Analisis - debe fallar por inmutabilidad
        with pytest.raises(Exception):
            Analisis.objects.filter(pk=resultado.analisis_id).update(
                score=Decimal("0.99")
            )

        # Verificar que el Analisis no cambió
        analisis = Analisis.objects.get(pk=resultado.analisis_id)
        assert analisis.score == Decimal("0.85")


# ---------------------------------------------------------------------------
# Pruebas de ModeloIA CNN_V1 no disponible (4.3-T1, D4.6)
# ---------------------------------------------------------------------------


class TestModeloIANoDisponible:
    """Pruebas de comportamiento cuando no existe ModeloIA CNN_V1."""

    @pytest.mark.django_db
    @patch(
        "apps.analisis.services.orquestador.adquirir_datos_sismicos"
    )
    @patch("apps.analisis.services.orquestador.InferenciaPipeline.ejecutar")
    def test_sin_modelo_ia_cnn_v1(
        self, mock_ejecutar, mock_adquirir
    ):
        """Sin registro ModeloIA CNN_V1 → error ETAPA_MODELO_IA_NO_DISPONIBLE
        (4.3-T1, D4.6)."""
        usuario = _usuario_valido("pers_nomodelo")
        # Asegurar que no existe ModeloIA CNN_V1 (borrar dependencias primero por PROTECT)
        TensorEntradaCNN.objects.all().delete()
        Analisis.objects.all().delete()
        ModeloIA.objects.filter(nombre="CNN_V1", version="CNN_V1").delete()

        mock_adquirir.return_value = _resultado_adquisicion_exitoso()
        mock_ejecutar.return_value = _resultado_inferencia_exitoso()

        orquestador = OrquestadorAdquisicion()
        resultado = orquestador.ejecutar_flujo(
            red="CW",
            estacion_codigo="PERS07",
            familia_canales="HH",
            inicio_solicitado=_fecha_aware(STARTTIME_STR),
            fin_solicitado=_fecha_aware(ENDTIME_STR),
            usuario=usuario,
        )

        assert resultado.exitoso is False
        assert resultado.codigo_rechazo == "ETAPA_MODELO_IA_NO_DISPONIBLE"
        assert resultado.analisis_id is None
        assert resultado.tensor_entrada_id is None

        # Verificar que no se creó Analisis ni TensorEntradaCNN
        assert not Analisis.objects.exists()
        assert not TensorEntradaCNN.objects.exists()


# ---------------------------------------------------------------------------
# Pruebas de regresión HALL-04 (error al persistir análisis fallido)
# ---------------------------------------------------------------------------


class TestRegresionHALL04:
    """Pruebas de regresión para HALL-04 en contexto de Block 4.3."""

    @pytest.mark.django_db
    @patch(
        "apps.analisis.services.orquestador.adquirir_datos_sismicos"
    )
    @patch("apps.analisis.services.orquestador.InferenciaPipeline.ejecutar")
    def test_error_al_crear_analisis_fallido_se_propaga(
        self, mock_ejecutar, mock_adquirir
    ):
        """Fallo al crear Analisis fallido → error se propaga, no registros
        parciales (HALL-04, 4.3-T6)."""
        from django.db import IntegrityError

        usuario = _usuario_valido("pers_hall04")
        _modelo_ia_cnn_v1()

        mock_adquirir.return_value = _resultado_adquisicion_exitoso()
        mock_ejecutar.return_value = _resultado_inferencia_exitoso()

        # Forzar IntegrityError al crear Analisis fallido
        with patch(
            "apps.analisis.services.orquestador.Analisis.objects.create",
            side_effect=IntegrityError("violación de restricción CHECK"),
        ):
            orquestador = OrquestadorAdquisicion()
            with pytest.raises(IntegrityError):
                orquestador.ejecutar_flujo(
                    red="CW",
                    estacion_codigo="PERS08",
                    familia_canales="HH",
                    inicio_solicitado=_fecha_aware(STARTTIME_STR),
                    fin_solicitado=_fecha_aware(ENDTIME_STR),
                    usuario=usuario,
                )
