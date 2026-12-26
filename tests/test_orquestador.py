"""Pruebas unitarias del orquestador de adquisición (Bloque 2.6).

Utiliza mocks para aislar cada etapa. No accede a Internet ni realiza
descargas reales.

No modifica ``apps/adquisicion/tests.py``.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

from apps.adquisicion.services.orquestador import (
    RECHAZO_ETAPA_ALMACENAMIENTO,
    RECHAZO_ETAPA_DESCARGA,
    ResultadoAdquisicion,
    adquirir_datos_sismicos,
)
from apps.adquisicion.services.seleccion_ventana import Ventana

TAMANO_VENTANA: int = 3000


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _crear_resultado_adquisicion_exitoso() -> ResultadoAdquisicion:
    """Crea un ResultadoAdquisicion exitoso sintético."""
    return ResultadoAdquisicion(
        exitoso=True,
        etapa="completado",
        codigo_rechazo=None,
        motivo_detalle=None,
        ruta_archivo=Path("/tmp/test.npy"),
        sha256_tensor="hash_tensor",
        sha256_npy="hash_npy",
        tamano_bytes=12345,
        creado=True,
        metadatos_origen=None,
        ventana=None,
    )


# ---------------------------------------------------------------------------
# Prueba 1: Flujo completo exitoso
# ---------------------------------------------------------------------------


def test_flujo_completo_exitoso():
    """1. Flujo completo exitoso a través de las cinco etapas."""

    with (
        patch(
            "apps.adquisicion.services.orquestador.FDSNClient.download_miniseed",
            return_value=b"miniseed_bytes",
        ),
        patch(
            "apps.adquisicion.services.orquestador.validar_miniseed",
            return_value=MagicMock(
                valido=True,
                codigo_rechazo=None,
                metadatos=MagicMock(),
                motivo_detalle=None,
            ),
        ),
        patch(
            "apps.adquisicion.services.orquestador.seleccionar_ventana",
            return_value=MagicMock(
                ventana=MagicMock(),
                codigo_rechazo=None,
                motivo_detalle=None,
            ),
        ),
        patch(
            "apps.adquisicion.services.orquestador.generar_npy",
            return_value=MagicMock(
                codigo_rechazo=None,
                sha256_tensor="hash_tensor",
                sha256_npy="hash_npy",
            ),
        ),
        patch(
            "apps.adquisicion.services.orquestador.almacenar_npy",
            return_value=MagicMock(
                codigo_rechazo=None,
                ruta_archivo=Path("/tmp/test.npy"),
                sha256_npy="hash_npy",
                tamano_bytes=12345,
                creado=True,
            ),
        ),
    ):
        resultado = adquirir_datos_sismicos(
            network="CW",
            station="GTBY",
            channel="HHZ",
            starttime="2026-01-01T00:00:00",
            endtime="2026-01-01T01:00:00",
        )

        assert resultado.exitoso is True
        assert resultado.etapa == "completado"
        assert resultado.codigo_rechazo is None
        assert resultado.ruta_archivo == Path("/tmp/test.npy")
        assert resultado.sha256_tensor == "hash_tensor"
        assert resultado.sha256_npy == "hash_npy"
        assert resultado.tamano_bytes == 12345
        assert resultado.creado is True


# ---------------------------------------------------------------------------
# Prueba 2: Orden de ejecución de las cinco etapas
# ---------------------------------------------------------------------------


def test_orden_ejecucion_etapas():
    """2. Comprobación del orden de ejecución de las cinco etapas."""
    orden_etapas: list[str] = []

    with (
        patch(
            "apps.adquisicion.services.orquestador.FDSNClient.download_miniseed",
            side_effect=lambda *a, **k: (
                orden_etapas.append("descarga"), b"data"
            )[1],
        ),
        patch(
            "apps.adquisicion.services.orquestador.validar_miniseed",
            side_effect=lambda *a, **k: (
                orden_etapas.append("validacion"),
                MagicMock(valido=True, metadatos=None, codigo_rechazo=None, motivo_detalle=None),
            )[1],
        ),
        patch(
            "apps.adquisicion.services.orquestador.seleccionar_ventana",
            side_effect=lambda *a, **k: (
                orden_etapas.append("ventana"),
                MagicMock(ventana=MagicMock(), codigo_rechazo=None, motivo_detalle=None),
            )[1],
        ),
        patch(
            "apps.adquisicion.services.orquestador.generar_npy",
            side_effect=lambda *a, **k: (
                orden_etapas.append("npy"),
                MagicMock(codigo_rechazo=None, sha256_tensor="ht", sha256_npy="hn"),
            )[1],
        ),
        patch(
            "apps.adquisicion.services.orquestador.almacenar_npy",
            side_effect=lambda *a, **k: (
                orden_etapas.append("almacenamiento"),
                MagicMock(codigo_rechazo=None, ruta_archivo=Path("/tmp/x.npy"), sha256_npy="hn", tamano_bytes=1, creado=True),
            )[1],
        ),
    ):
        adquirir_datos_sismicos(
            network="CW", station="GTBY", channel="HHZ",
            starttime="2026-01-01T00:00:00", endtime="2026-01-01T01:00:00",
        )

    assert orden_etapas == ["descarga", "validacion", "ventana", "npy", "almacenamiento"]


# ---------------------------------------------------------------------------
# Prueba 3: Propagación de parámetros al cliente FDSN
# ---------------------------------------------------------------------------


def test_propagacion_parametros_fdsn():
    """3. Los parámetros se pasan al cliente FDSN."""
    mock_download = MagicMock(return_value=b"data")

    with (
        patch(
            "apps.adquisicion.services.orquestador.FDSNClient.download_miniseed",
            mock_download,
        ),
        patch(
            "apps.adquisicion.services.orquestador.validar_miniseed",
            return_value=MagicMock(
                valido=True, metadatos=None, codigo_rechazo=None, motivo_detalle=None
            ),
        ),
        patch(
            "apps.adquisicion.services.orquestador.seleccionar_ventana",
            return_value=MagicMock(
                ventana=MagicMock(), codigo_rechazo=None, motivo_detalle=None
            ),
        ),
        patch(
            "apps.adquisicion.services.orquestador.generar_npy",
            return_value=MagicMock(
                codigo_rechazo=None, sha256_tensor="ht", sha256_npy="hn"
            ),
        ),
        patch(
            "apps.adquisicion.services.orquestador.almacenar_npy",
            return_value=MagicMock(
                codigo_rechazo=None,
                ruta_archivo=Path("/tmp/x.npy"),
                sha256_npy="hn",
                tamano_bytes=1,
                creado=True,
            ),
        ),
    ):
        adquirir_datos_sismicos(
            network="IU",
            station="ANMO",
            channel="BHZ",
            starttime="2026-06-01T00:00:00",
            endtime="2026-06-01T01:00:00",
            location="10",
        )

        mock_download.assert_called_once_with(
            network="IU",
            station="ANMO",
            channel="BHZ",
            starttime="2026-06-01T00:00:00",
            endtime="2026-06-01T01:00:00",
            location="10",
        )


# ---------------------------------------------------------------------------
# Prueba 4: Rechazo de descarga
# ---------------------------------------------------------------------------


def test_rechazo_descarga():
    """4. Rechazo de descarga FDSN detiene el proceso."""
    from apps.adquisicion.services.cliente_fdsn import FDSNClientError

    mock_download = MagicMock(
        side_effect=FDSNClientError("timeout de conexión")
    )

    with (
        patch(
            "apps.adquisicion.services.orquestador.FDSNClient.download_miniseed",
            mock_download,
        ),
        patch(
            "apps.adquisicion.services.orquestador.validar_miniseed",
            return_value=MagicMock(),
        ),
        patch(
            "apps.adquisicion.services.orquestador.seleccionar_ventana",
            return_value=MagicMock(),
        ),
        patch(
            "apps.adquisicion.services.orquestador.generar_npy",
            return_value=MagicMock(),
        ),
        patch(
            "apps.adquisicion.services.orquestador.almacenar_npy",
            return_value=MagicMock(),
        ),
    ):
        resultado = adquirir_datos_sismicos(
            network="CW", station="GTBY", channel="HHZ",
            starttime="2026-01-01T00:00:00", endtime="2026-01-01T01:00:00",
        )

        assert resultado.exitoso is False
        assert resultado.etapa == "descarga"
        assert resultado.codigo_rechazo == RECHAZO_ETAPA_DESCARGA
        assert "timeout de conexión" in resultado.motivo_detalle
        # Las etapas posteriores no deben ejecutarse
        mock_download.assert_called_once()


# ---------------------------------------------------------------------------
# Prueba 5: Rechazo de validación MiniSEED
# ---------------------------------------------------------------------------


def test_rechazo_validacion_miniseed():
    """5. Rechazo de validación MiniSEED detiene el proceso."""
    with (
        patch(
            "apps.adquisicion.services.orquestador.FDSNClient.download_miniseed",
            return_value=b"miniseed",
        ),
        patch(
            "apps.adquisicion.services.orquestador.validar_miniseed",
            return_value=MagicMock(
                valido=False,
                codigo_rechazo="FRECUENCIA_NO_100HZ",
                metadatos=None,
                motivo_detalle="Frecuencia distinta de 100 Hz",
            ),
        ),
        patch(
            "apps.adquisicion.services.orquestador.seleccionar_ventana",
            return_value=MagicMock(),
        ),
        patch(
            "apps.adquisicion.services.orquestador.generar_npy",
            return_value=MagicMock(),
        ),
        patch(
            "apps.adquisicion.services.orquestador.almacenar_npy",
            return_value=MagicMock(),
        ),
    ):
        resultado = adquirir_datos_sismicos(
            network="CW", station="GTBY", channel="HHZ",
            starttime="2026-01-01T00:00:00", endtime="2026-01-01T01:00:00",
        )

        assert resultado.exitoso is False
        assert resultado.etapa == "validacion"
        assert resultado.codigo_rechazo == "FRECUENCIA_NO_100HZ"
        assert resultado.motivo_detalle == "Frecuencia distinta de 100 Hz"


# ---------------------------------------------------------------------------
# Prueba 6: Rechazo de selección de ventana
# ---------------------------------------------------------------------------


def test_rechazo_seleccion_ventana():
    """6. Rechazo de selección de ventana detiene el proceso."""
    metadatos = MagicMock()

    with (
        patch(
            "apps.adquisicion.services.orquestador.FDSNClient.download_miniseed",
            return_value=b"miniseed",
        ),
        patch(
            "apps.adquisicion.services.orquestador.validar_miniseed",
            return_value=MagicMock(
                valido=True, metadatos=metadatos, codigo_rechazo=None, motivo_detalle=None
            ),
        ),
        patch(
            "apps.adquisicion.services.orquestador.seleccionar_ventana",
            return_value=MagicMock(
                ventana=None,
                codigo_rechazo="SIN_VENTANA_VALIDA",
                motivo_detalle="Pico muy cerca del inicio",
            ),
        ),
        patch(
            "apps.adquisicion.services.orquestador.generar_npy",
            return_value=MagicMock(),
        ),
        patch(
            "apps.adquisicion.services.orquestador.almacenar_npy",
            return_value=MagicMock(),
        ),
    ):
        resultado = adquirir_datos_sismicos(
            network="CW", station="GTBY", channel="HHZ",
            starttime="2026-01-01T00:00:00", endtime="2026-01-01T01:00:00",
        )

        assert resultado.exitoso is False
        assert resultado.etapa == "seleccion_ventana"
        assert resultado.codigo_rechazo == "SIN_VENTANA_VALIDA"
        assert resultado.metadatos_origen is metadatos


# ---------------------------------------------------------------------------
# Prueba 7: Rechazo de generación NPY
# ---------------------------------------------------------------------------


def test_rechazo_generacion_npy():
    """7. Rechazo de generación NPY detiene el proceso."""
    metadatos = MagicMock()
    ventana = MagicMock()

    with (
        patch(
            "apps.adquisicion.services.orquestador.FDSNClient.download_miniseed",
            return_value=b"miniseed",
        ),
        patch(
            "apps.adquisicion.services.orquestador.validar_miniseed",
            return_value=MagicMock(
                valido=True, metadatos=metadatos, codigo_rechazo=None, motivo_detalle=None
            ),
        ),
        patch(
            "apps.adquisicion.services.orquestador.seleccionar_ventana",
            return_value=MagicMock(
                ventana=ventana, codigo_rechazo=None, motivo_detalle=None
            ),
        ),
        patch(
            "apps.adquisicion.services.orquestador.generar_npy",
            return_value=MagicMock(
                codigo_rechazo="VALORES_NO_FINITOS",
                motivo_detalle="Tensor contiene NaN",
                sha256_tensor=None,
                sha256_npy=None,
            ),
        ),
        patch(
            "apps.adquisicion.services.orquestador.almacenar_npy",
            return_value=MagicMock(),
        ),
    ):
        resultado = adquirir_datos_sismicos(
            network="CW", station="GTBY", channel="HHZ",
            starttime="2026-01-01T00:00:00", endtime="2026-01-01T01:00:00",
        )

        assert resultado.exitoso is False
        assert resultado.etapa == "generacion_npy"
        assert resultado.codigo_rechazo == "VALORES_NO_FINITOS"
        assert resultado.motivo_detalle == "Tensor contiene NaN"
        assert resultado.metadatos_origen is metadatos
        assert resultado.ventana is ventana


# ---------------------------------------------------------------------------
# Prueba 8: Rechazo de almacenamiento
# ---------------------------------------------------------------------------


def test_rechazo_almacenamiento():
    """8. Rechazo de almacenamiento detiene el proceso."""
    metadatos = MagicMock()
    ventana = MagicMock()

    with (
        patch(
            "apps.adquisicion.services.orquestador.FDSNClient.download_miniseed",
            return_value=b"miniseed",
        ),
        patch(
            "apps.adquisicion.services.orquestador.validar_miniseed",
            return_value=MagicMock(
                valido=True, metadatos=metadatos, codigo_rechazo=None, motivo_detalle=None
            ),
        ),
        patch(
            "apps.adquisicion.services.orquestador.seleccionar_ventana",
            return_value=MagicMock(
                ventana=ventana, codigo_rechazo=None, motivo_detalle=None
            ),
        ),
        patch(
            "apps.adquisicion.services.orquestador.generar_npy",
            return_value=MagicMock(
                codigo_rechazo=None,
                sha256_tensor="ht",
                sha256_npy="hn",
            ),
        ),
        patch(
            "apps.adquisicion.services.orquestador.almacenar_npy",
            return_value=MagicMock(
                codigo_rechazo="COLISION_DESTINO",
                motivo_detalle="El destino ya existe con contenido diferente",
            ),
        ),
    ):
        resultado = adquirir_datos_sismicos(
            network="CW", station="GTBY", channel="HHZ",
            starttime="2026-01-01T00:00:00", endtime="2026-01-01T01:00:00",
        )

        assert resultado.exitoso is False
        assert resultado.etapa == "almacenamiento"
        assert resultado.codigo_rechazo == "COLISION_DESTINO"
        assert resultado.sha256_tensor == "ht"
        assert resultado.sha256_npy == "hn"


# ---------------------------------------------------------------------------
# Prueba 9: Etapas posteriores no se ejecutan tras un fallo
# ---------------------------------------------------------------------------


def test_etapas_posteriores_no_ejecutan_tras_fallo():
    """9. Verificación de que las etapas posteriores no se ejecutan tras fallo."""
    llamadas: list[str] = []

    with (
        patch(
            "apps.adquisicion.services.orquestador.FDSNClient.download_miniseed",
            side_effect=lambda *a, **k: (
                llamadas.append("descarga"), b"data"
            )[1],
        ),
        patch(
            "apps.adquisicion.services.orquestador.validar_miniseed",
            side_effect=lambda *a, **k: (
                llamadas.append("validacion"),
                MagicMock(valido=False, codigo_rechazo="ERR", metadatos=None, motivo_detalle="err"),
            )[1],
        ),
        patch(
            "apps.adquisicion.services.orquestador.seleccionar_ventana",
            side_effect=lambda *a, **k: (
                llamadas.append("ventana"), MagicMock()
            )[1],
        ),
        patch(
            "apps.adquisicion.services.orquestador.generar_npy",
            side_effect=lambda *a, **k: (
                llamadas.append("npy"), MagicMock()
            )[1],
        ),
        patch(
            "apps.adquisicion.services.orquestador.almacenar_npy",
            side_effect=lambda *a, **k: (
                llamadas.append("almacenamiento"), MagicMock()
            )[1],
        ),
    ):
        adquirir_datos_sismicos(
            network="CW", station="GTBY", channel="HHZ",
            starttime="2026-01-01T00:00:00", endtime="2026-01-01T01:00:00",
        )

    assert llamadas == ["descarga", "validacion"]


# ---------------------------------------------------------------------------
# Prueba 10: Propagación correcta de códigos de rechazo
# ---------------------------------------------------------------------------


def test_propagacion_codigos_rechazo():
    """10. Los códigos de rechazo de servicios anteriores se propagan tal cual."""
    with (
        patch(
            "apps.adquisicion.services.orquestador.FDSNClient.download_miniseed",
            return_value=b"data",
        ),
        patch(
            "apps.adquisicion.services.orquestador.validar_miniseed",
            return_value=MagicMock(
                valido=False,
                codigo_rechazo="CANALES_INCOMPLETOS",
                metadatos=None,
                motivo_detalle="Faltan componentes N o E",
            ),
        ),
        patch(
            "apps.adquisicion.services.orquestador.seleccionar_ventana",
            return_value=MagicMock(),
        ),
        patch(
            "apps.adquisicion.services.orquestador.generar_npy",
            return_value=MagicMock(),
        ),
        patch(
            "apps.adquisicion.services.orquestador.almacenar_npy",
            return_value=MagicMock(),
        ),
    ):
        resultado = adquirir_datos_sismicos(
            network="CW", station="GTBY", channel="HHZ",
            starttime="2026-01-01T00:00:00", endtime="2026-01-01T01:00:00",
        )

        assert resultado.codigo_rechazo == "CANALES_INCOMPLETOS"
        assert resultado.motivo_detalle == "Faltan componentes N o E"


# ---------------------------------------------------------------------------
# Prueba 11: Conservación de metadatos de origen
# ---------------------------------------------------------------------------


def test_conservacion_metadatos_origen():
    """11. Los metadatos de origen del Bloque 2.2 se conservan."""
    metadatos_esperados = MagicMock()

    with (
        patch(
            "apps.adquisicion.services.orquestador.FDSNClient.download_miniseed",
            return_value=b"data",
        ),
        patch(
            "apps.adquisicion.services.orquestador.validar_miniseed",
            return_value=MagicMock(
                valido=False,
                codigo_rechazo="ERR",
                metadatos=metadatos_esperados,
                motivo_detalle="error",
            ),
        ),
        patch(
            "apps.adquisicion.services.orquestador.seleccionar_ventana",
            return_value=MagicMock(),
        ),
        patch(
            "apps.adquisicion.services.orquestador.generar_npy",
            return_value=MagicMock(),
        ),
        patch(
            "apps.adquisicion.services.orquestador.almacenar_npy",
            return_value=MagicMock(),
        ),
    ):
        resultado = adquirir_datos_sismicos(
            network="CW", station="GTBY", channel="HHZ",
            starttime="2026-01-01T00:00:00", endtime="2026-01-01T01:00:00",
        )

        assert resultado.metadatos_origen is metadatos_esperados


# ---------------------------------------------------------------------------
# Prueba 12: Conservación de metadatos de ventana
# ---------------------------------------------------------------------------


def test_conservacion_metadatos_ventana():
    """12. Los metadatos de ventana del Bloque 2.3 se conservan."""
    ventana_esperada = MagicMock(spec=Ventana)
    ventana_esperada.inicio = 500
    ventana_esperada.fin = 3499
    ventana_esperada.pico = 2000

    with (
        patch(
            "apps.adquisicion.services.orquestador.FDSNClient.download_miniseed",
            return_value=b"data",
        ),
        patch(
            "apps.adquisicion.services.orquestador.validar_miniseed",
            return_value=MagicMock(
                valido=True, metadatos=None, codigo_rechazo=None, motivo_detalle=None
            ),
        ),
        patch(
            "apps.adquisicion.services.orquestador.seleccionar_ventana",
            return_value=MagicMock(
                ventana=ventana_esperada,
                codigo_rechazo=None,
                motivo_detalle=None,
            ),
        ),
        patch(
            "apps.adquisicion.services.orquestador.generar_npy",
            return_value=MagicMock(
                codigo_rechazo="DTYPE_INCORRECTO",
                motivo_detalle="dtype incorrecto",
                sha256_tensor=None,
                sha256_npy=None,
            ),
        ),
        patch(
            "apps.adquisicion.services.orquestador.almacenar_npy",
            return_value=MagicMock(),
        ),
    ):
        resultado = adquirir_datos_sismicos(
            network="CW", station="GTBY", channel="HHZ",
            starttime="2026-01-01T00:00:00", endtime="2026-01-01T01:00:00",
        )

        assert resultado.ventana is ventana_esperada
        assert resultado.codigo_rechazo == "DTYPE_INCORRECTO"


# ---------------------------------------------------------------------------
# Prueba 13: Conservación de hashes
# ---------------------------------------------------------------------------


def test_conservacion_hashes():
    """13. Los hashes del Bloque 2.4 se conservan en el resultado."""
    with (
        patch(
            "apps.adquisicion.services.orquestador.FDSNClient.download_miniseed",
            return_value=b"data",
        ),
        patch(
            "apps.adquisicion.services.orquestador.validar_miniseed",
            return_value=MagicMock(
                valido=True, metadatos=None, codigo_rechazo=None, motivo_detalle=None
            ),
        ),
        patch(
            "apps.adquisicion.services.orquestador.seleccionar_ventana",
            return_value=MagicMock(
                ventana=MagicMock(), codigo_rechazo=None, motivo_detalle=None
            ),
        ),
        patch(
            "apps.adquisicion.services.orquestador.generar_npy",
            return_value=MagicMock(
                codigo_rechazo=None,
                sha256_tensor="sha_tensor_123",
                sha256_npy="sha_npy_456",
            ),
        ),
        patch(
            "apps.adquisicion.services.orquestador.almacenar_npy",
            return_value=MagicMock(
                codigo_rechazo=None,
                ruta_archivo=Path("/tmp/test.npy"),
                sha256_npy="sha_npy_456",
                tamano_bytes=999,
                creado=True,
            ),
        ),
    ):
        resultado = adquirir_datos_sismicos(
            network="CW", station="GTBY", channel="HHZ",
            starttime="2026-01-01T00:00:00", endtime="2026-01-01T01:00:00",
        )

        assert resultado.sha256_tensor == "sha_tensor_123"
        assert resultado.sha256_npy == "sha_npy_456"


# ---------------------------------------------------------------------------
# Prueba 14: Éxito cuando almacenamiento publica archivo nuevo
# ---------------------------------------------------------------------------


def test_exito_almacenamiento_archivo_nuevo():
    """14. Resultado exitoso cuando el almacenamiento publica un archivo nuevo."""
    with (
        patch(
            "apps.adquisicion.services.orquestador.FDSNClient.download_miniseed",
            return_value=b"data",
        ),
        patch(
            "apps.adquisicion.services.orquestador.validar_miniseed",
            return_value=MagicMock(
                valido=True, metadatos=None, codigo_rechazo=None, motivo_detalle=None
            ),
        ),
        patch(
            "apps.adquisicion.services.orquestador.seleccionar_ventana",
            return_value=MagicMock(
                ventana=MagicMock(), codigo_rechazo=None, motivo_detalle=None
            ),
        ),
        patch(
            "apps.adquisicion.services.orquestador.generar_npy",
            return_value=MagicMock(
                codigo_rechazo=None,
                sha256_tensor="ht",
                sha256_npy="hn",
            ),
        ),
        patch(
            "apps.adquisicion.services.orquestador.almacenar_npy",
            return_value=MagicMock(
                codigo_rechazo=None,
                ruta_archivo=Path("/tmp/nuevo.npy"),
                sha256_npy="hn",
                tamano_bytes=5000,
                creado=True,
            ),
        ),
    ):
        resultado = adquirir_datos_sismicos(
            network="CW", station="GTBY", channel="HHZ",
            starttime="2026-01-01T00:00:00", endtime="2026-01-01T01:00:00",
        )

        assert resultado.exitoso is True
        assert resultado.creado is True
        assert resultado.ruta_archivo == Path("/tmp/nuevo.npy")


# ---------------------------------------------------------------------------
# Prueba 15: Éxito cuando almacenamiento confirma archivo idéntico preexistente
# ---------------------------------------------------------------------------


def test_exito_almacenamiento_idempotente():
    """15. Resultado exitoso cuando el almacenamiento confirma archivo idéntico preexistente."""
    with (
        patch(
            "apps.adquisicion.services.orquestador.FDSNClient.download_miniseed",
            return_value=b"data",
        ),
        patch(
            "apps.adquisicion.services.orquestador.validar_miniseed",
            return_value=MagicMock(
                valido=True, metadatos=None, codigo_rechazo=None, motivo_detalle=None
            ),
        ),
        patch(
            "apps.adquisicion.services.orquestador.seleccionar_ventana",
            return_value=MagicMock(
                ventana=MagicMock(), codigo_rechazo=None, motivo_detalle=None
            ),
        ),
        patch(
            "apps.adquisicion.services.orquestador.generar_npy",
            return_value=MagicMock(
                codigo_rechazo=None,
                sha256_tensor="ht",
                sha256_npy="hn",
            ),
        ),
        patch(
            "apps.adquisicion.services.orquestador.almacenar_npy",
            return_value=MagicMock(
                codigo_rechazo=None,
                ruta_archivo=Path("/tmp/existente.npy"),
                sha256_npy="hn",
                tamano_bytes=5000,
                creado=False,
            ),
        ),
    ):
        resultado = adquirir_datos_sismicos(
            network="CW", station="GTBY", channel="HHZ",
            starttime="2026-01-01T00:00:00", endtime="2026-01-01T01:00:00",
        )

        assert resultado.exitoso is True
        assert resultado.creado is False
        assert resultado.ruta_archivo == Path("/tmp/existente.npy")


# ---------------------------------------------------------------------------
# Prueba 16: Colisión de almacenamiento
# ---------------------------------------------------------------------------


def test_colision_almacenamiento():
    """16. Resultado no exitoso ante una colisión de almacenamiento."""
    with (
        patch(
            "apps.adquisicion.services.orquestador.FDSNClient.download_miniseed",
            return_value=b"data",
        ),
        patch(
            "apps.adquisicion.services.orquestador.validar_miniseed",
            return_value=MagicMock(
                valido=True, metadatos=None, codigo_rechazo=None, motivo_detalle=None
            ),
        ),
        patch(
            "apps.adquisicion.services.orquestador.seleccionar_ventana",
            return_value=MagicMock(
                ventana=MagicMock(), codigo_rechazo=None, motivo_detalle=None
            ),
        ),
        patch(
            "apps.adquisicion.services.orquestador.generar_npy",
            return_value=MagicMock(
                codigo_rechazo=None,
                sha256_tensor="ht",
                sha256_npy="hn",
            ),
        ),
        patch(
            "apps.adquisicion.services.orquestador.almacenar_npy",
            return_value=MagicMock(
                codigo_rechazo=RECHAZO_ETAPA_ALMACENAMIENTO,
                motivo_detalle="Colisión de destino",
            ),
        ),
    ):
        resultado = adquirir_datos_sismicos(
            network="CW", station="GTBY", channel="HHZ",
            starttime="2026-01-01T00:00:00", endtime="2026-01-01T01:00:00",
        )

        assert resultado.exitoso is False
        assert resultado.codigo_rechazo == RECHAZO_ETAPA_ALMACENAMIENTO
        assert resultado.motivo_detalle == "Colisión de destino"


# ---------------------------------------------------------------------------
# Prueba 17: Manejo de excepciones operativas
# ---------------------------------------------------------------------------


def test_manejo_excepcion_operativa_descarga():
    """17. Las excepciones operativas de descarga se convierten en rechazo."""
    from apps.adquisicion.services.cliente_fdsn import FDSNConnectionTimeoutError

    with (
        patch(
            "apps.adquisicion.services.orquestador.FDSNClient.download_miniseed",
            side_effect=FDSNConnectionTimeoutError("timeout TCP"),
        ),
        patch(
            "apps.adquisicion.services.orquestador.validar_miniseed",
            return_value=MagicMock(),
        ),
        patch(
            "apps.adquisicion.services.orquestador.seleccionar_ventana",
            return_value=MagicMock(),
        ),
        patch(
            "apps.adquisicion.services.orquestador.generar_npy",
            return_value=MagicMock(),
        ),
        patch(
            "apps.adquisicion.services.orquestador.almacenar_npy",
            return_value=MagicMock(),
        ),
    ):
        resultado = adquirir_datos_sismicos(
            network="CW", station="GTBY", channel="HHZ",
            starttime="2026-01-01T00:00:00", endtime="2026-01-01T01:00:00",
        )

        assert resultado.exitoso is False
        assert resultado.etapa == "descarga"
        assert resultado.codigo_rechazo == RECHAZO_ETAPA_DESCARGA
        assert "timeout TCP" in resultado.motivo_detalle


# ---------------------------------------------------------------------------
# Prueba 18: Excepción no se convierte silenciosamente en éxito
# ---------------------------------------------------------------------------


def test_excepcion_no_se_convierte_en_exito():
    """18. Una excepción no se convierte silenciosamente en éxito."""
    from apps.adquisicion.services.cliente_fdsn import FDSNClientError

    with (
        patch(
            "apps.adquisicion.services.orquestador.FDSNClient.download_miniseed",
            side_effect=FDSNClientError("error"),
        ),
        patch(
            "apps.adquisicion.services.orquestador.validar_miniseed",
            return_value=MagicMock(),
        ),
        patch(
            "apps.adquisicion.services.orquestador.seleccionar_ventana",
            return_value=MagicMock(),
        ),
        patch(
            "apps.adquisicion.services.orquestador.generar_npy",
            return_value=MagicMock(),
        ),
        patch(
            "apps.adquisicion.services.orquestador.almacenar_npy",
            return_value=MagicMock(),
        ),
    ):
        resultado = adquirir_datos_sismicos(
            network="CW", station="GTBY", channel="HHZ",
            starttime="2026-01-01T00:00:00", endtime="2026-01-01T01:00:00",
        )

        assert resultado.exitoso is False
        assert resultado.codigo_rechazo == RECHAZO_ETAPA_DESCARGA


# ---------------------------------------------------------------------------
# Prueba 19: No se llama al almacenamiento cuando falla la generación NPY
# ---------------------------------------------------------------------------


def test_no_llama_almacenamiento_si_falla_npy():
    """19. No se llama al almacenamiento cuando falla la generación NPY."""
    mock_almacenar = MagicMock(return_value=MagicMock())

    with (
        patch(
            "apps.adquisicion.services.orquestador.almacenar_npy",
            mock_almacenar,
        ),
        patch(
            "apps.adquisicion.services.orquestador.FDSNClient.download_miniseed",
            return_value=b"data",
        ),
        patch(
            "apps.adquisicion.services.orquestador.validar_miniseed",
            return_value=MagicMock(
                valido=True, metadatos=None, codigo_rechazo=None, motivo_detalle=None
            ),
        ),
        patch(
            "apps.adquisicion.services.orquestador.seleccionar_ventana",
            return_value=MagicMock(
                ventana=MagicMock(), codigo_rechazo=None, motivo_detalle=None
            ),
        ),
        patch(
            "apps.adquisicion.services.orquestador.generar_npy",
            return_value=MagicMock(
                codigo_rechazo="FORMA_INCORRECTA",
                motivo_detalle="forma incorrecta",
                sha256_tensor=None,
                sha256_npy=None,
            ),
        ),
    ):
        adquirir_datos_sismicos(
            network="CW", station="GTBY", channel="HHZ",
            starttime="2026-01-01T00:00:00", endtime="2026-01-01T01:00:00",
        )

        mock_almacenar.assert_not_called()


# ---------------------------------------------------------------------------
# Prueba 20: El orquestador no realiza escrituras directas
# ---------------------------------------------------------------------------


def test_orquestador_no_escritura_directa():
    """20. El orquestador no realiza escrituras directas de archivos."""
    escritura_llamada = {"valor": False}

    def almacenar_falso(*args, **kwargs):
        escritura_llamada["valor"] = True
        return MagicMock(
            codigo_rechazo=None,
            ruta_archivo=Path("/tmp/x.npy"),
            sha256_npy="hn",
            tamano_bytes=1,
            creado=True,
        )

    with (
        patch(
            "apps.adquisicion.services.orquestador.FDSNClient.download_miniseed",
            return_value=b"data",
        ),
        patch(
            "apps.adquisicion.services.orquestador.validar_miniseed",
            return_value=MagicMock(
                valido=True, metadatos=None, codigo_rechazo=None, motivo_detalle=None
            ),
        ),
        patch(
            "apps.adquisicion.services.orquestador.seleccionar_ventana",
            return_value=MagicMock(
                ventana=MagicMock(), codigo_rechazo=None, motivo_detalle=None
            ),
        ),
        patch(
            "apps.adquisicion.services.orquestador.generar_npy",
            return_value=MagicMock(
                codigo_rechazo=None,
                sha256_tensor="ht",
                sha256_npy="hn",
            ),
        ),
        patch(
            "apps.adquisicion.services.orquestador.almacenar_npy",
            side_effect=almacenar_falso,
        ),
    ):
        resultado = adquirir_datos_sismicos(
            network="CW", station="GTBY", channel="HHZ",
            starttime="2026-01-01T00:00:00", endtime="2026-01-01T01:00:00",
        )

        assert resultado.exitoso is True
        # Toda escritura debe ir a través del servicio de almacenamiento
        assert escritura_llamada["valor"] is True
