"""Pruebas integrales de adquisición para el Bloque 2.7 de SismoDetect.

Verifica el recorrido completo desde la descarga simulada hasta la
publicación del archivo NPY definitivo, usando los servicios reales de
los bloques 2.2 a 2.6.

No accede a Internet. No modifica los servicios anteriores.
No utiliza la carpeta real de producción ``data/registros``.
"""

from __future__ import annotations

import hashlib
import threading
from io import BytesIO

import numpy as np
import pytest
from obspy import Stream, Trace, UTCDateTime

from apps.adquisicion.services.generador_npy import (
    ResultadoNpy,
)
from apps.adquisicion.services.orquestador import (
    RECHAZO_ETAPA_DESCARGA,
    ResultadoAdquisicion,
    adquirir_datos_sismicos,
)

# ---------------------------------------------------------------------------
# Constantes y helpers
# ---------------------------------------------------------------------------

FS: float = 100.0
NPTS: int = 6000  # Suficiente para ventana de 3000 con pico en el centro
STARTTIME_STR: str = "2026-01-01T00:00:00.000000"
ENDTIME_STR: str = "2026-01-01T01:00:00.000000"


def _generar_miniseed_valido(
    pico_idx: int | None = None,
    valor_pico: float = 500.0,
    familia: str = "HH",
) -> bytes:
    """Genera bytes MiniSEED válidos con tres componentes ZNE.

    Crea una traza por componente con la misma frecuencia (100 Hz), misma
    longitud (NPTS muestras) y mismo inicio. Los valores son nulos salvo un
    pico opcional en ``pico_idx`` para controlar el resultado de la
    selección de ventana.
    """
    starttime = UTCDateTime(STARTTIME_STR)
    datos_z = np.zeros(NPTS, dtype=np.float32)
    datos_n = np.zeros(NPTS, dtype=np.float32)
    datos_e = np.zeros(NPTS, dtype=np.float32)

    if pico_idx is not None:
        datos_e[pico_idx] = valor_pico

    stream = Stream(
        [
            Trace(
                data=datos_z,
                header={
                    "network": "CW",
                    "station": "GTBY",
                    "location": "00",
                    "channel": f"{familia}Z",
                    "npts": NPTS,
                    "sampling_rate": FS,
                    "starttime": starttime,
                },
            ),
            Trace(
                data=datos_n,
                header={
                    "network": "CW",
                    "station": "GTBY",
                    "location": "00",
                    "channel": f"{familia}N",
                    "npts": NPTS,
                    "sampling_rate": FS,
                    "starttime": starttime,
                },
            ),
            Trace(
                data=datos_e,
                header={
                    "network": "CW",
                    "station": "GTBY",
                    "location": "00",
                    "channel": f"{familia}E",
                    "npts": NPTS,
                    "sampling_rate": FS,
                    "starttime": starttime,
                },
            ),
        ]
    )

    buffer = BytesIO()
    stream.write(buffer, format="MSEED")
    return buffer.getvalue()


class _ClienteFDSNSimulado:
    """Cliente FDSN simulado para pruebas integrales.

    Devuelve los bytes MiniSEED configurados sin realizar conexión de red.
    """

    def __init__(self, bytes_miniseed: bytes):
        self._bytes = bytes_miniseed
        self.llamadas: list[dict] = []

    def download_miniseed(
        self,
        network: str,
        station: str,
        channel: str,
        starttime: str,
        endtime: str,
        location: str = "00",
    ) -> bytes:
        self.llamadas.append(
            {
                "network": network,
                "station": station,
                "channel": channel,
                "starttime": starttime,
                "endtime": endtime,
                "location": location,
            }
        )
        return self._bytes


# ---------------------------------------------------------------------------
# Prueba integral de éxito
# ---------------------------------------------------------------------------


def test_flujo_integral_exitoso(tmp_path):
    """Flujo completo exitoso: descarga → validación → ventana → NPY → almacenamiento."""
    # Pico en índice 3000 (centro de 6000), válido para ventana de 3000
    valor_pico = 500.0
    bytes_miniseed = _generar_miniseed_valido(pico_idx=3000, valor_pico=valor_pico)
    cliente = _ClienteFDSNSimulado(bytes_miniseed)

    resultado = adquirir_datos_sismicos(
        network="CW",
        station="GTBY",
        channel="HHZ",
        starttime=STARTTIME_STR,
        endtime=ENDTIME_STR,
        raiz=tmp_path,
        cliente_fdsn=cliente,
    )

    # Verificar éxito
    assert resultado.exitoso is True
    assert resultado.etapa == "completado"
    assert resultado.codigo_rechazo is None
    assert resultado.motivo_detalle is None

    # Verificar archivo publicado
    assert resultado.ruta_archivo is not None
    assert resultado.ruta_archivo.exists()
    assert resultado.ruta_archivo.suffix == ".npy"
    assert resultado.tamano_bytes is not None
    assert resultado.tamano_bytes > 0
    assert resultado.creado is True

    # Verificar hashes
    assert resultado.sha256_tensor is not None
    assert resultado.sha256_npy is not None
    hash_npy_archivo = hashlib.sha256(
        resultado.ruta_archivo.read_bytes()
    ).hexdigest()
    assert resultado.sha256_npy == hash_npy_archivo

    # Verificar recuperación del NPY
    recuperado = np.load(resultado.ruta_archivo, allow_pickle=False)
    assert recuperado.shape == (3000, 3)
    assert recuperado.dtype == np.float32
    assert np.all(np.isfinite(recuperado))

    # Verificar orden ZNE
    assert np.all(recuperado[:, 0] == 0.0)  # Z: sin pico
    assert np.all(recuperado[:, 1] == 0.0)  # N: sin pico
    # El pico está en índice 3000 del original, ventana empieza en 1500,
    # así que el pico está en posición relativa 1500 de la ventana
    assert recuperado[1500, 2] == valor_pico  # E: pico en posición relativa 1500

    # Verificar parámetros pasados al cliente
    assert len(cliente.llamadas) == 1
    assert cliente.llamadas[0]["network"] == "CW"
    assert cliente.llamadas[0]["station"] == "GTBY"
    assert cliente.llamadas[0]["channel"] == "HHZ"


# ---------------------------------------------------------------------------
# Casos de rechazo — Descarga
# ---------------------------------------------------------------------------


def test_rechazo_descarga(tmp_path):
    """Error de descarga detiene el flujo; no se ejecutan etapas posteriores."""

    class _ClienteError:
        def download_miniseed(self, *args, **kwargs):
            from apps.adquisicion.services.cliente_fdsn import (
                FDSNConnectionTimeoutError,
            )

            raise FDSNConnectionTimeoutError("Timeout de conexión")

    resultado = adquirir_datos_sismicos(
        network="CW",
        station="GTBY",
        channel="HHZ",
        starttime=STARTTIME_STR,
        endtime=ENDTIME_STR,
        raiz=tmp_path,
        cliente_fdsn=_ClienteError(),
    )

    assert resultado.exitoso is False
    assert resultado.etapa == "descarga"
    assert resultado.codigo_rechazo == RECHAZO_ETAPA_DESCARGA
    assert resultado.ruta_archivo is None
    assert resultado.sha256_tensor is None
    assert resultado.sha256_npy is None


# ---------------------------------------------------------------------------
# Casos de rechazo — Validación MiniSEED
# ---------------------------------------------------------------------------


def test_rechazo_miniseed_corrupto(tmp_path):
    """MiniSEED corrupto produce un error operativo en la etapa de validación."""
    cliente = _ClienteFDSNSimulado(b"no es miniseed valido")

    from apps.adquisicion.services.miniseed import MiniSEEDIlegibleError

    with pytest.raises(MiniSEEDIlegibleError):
        adquirir_datos_sismicos(
            network="CW",
            station="GTBY",
            channel="HHZ",
            starttime=STARTTIME_STR,
            endtime=ENDTIME_STR,
            raiz=tmp_path,
            cliente_fdsn=cliente,
        )


def test_rechazo_miniseed_sin_componentes_zne(tmp_path):
    """MiniSEED sin componentes ZNE es rechazado en validación."""
    # MiniSEED con un solo canal que no es ZNE (p. ej. HHX)
    starttime = UTCDateTime(STARTTIME_STR)
    datos = np.zeros(NPTS, dtype=np.float32)
    stream = Stream(
        [
            Trace(
                data=datos,
                header={
                    "network": "CW",
                    "station": "GTBY",
                    "location": "00",
                    "channel": "HHX",
                    "npts": NPTS,
                    "sampling_rate": FS,
                    "starttime": starttime,
                },
            )
        ]
    )
    buffer = BytesIO()
    stream.write(buffer, format="MSEED")
    bytes_miniseed = buffer.getvalue()

    cliente = _ClienteFDSNSimulado(bytes_miniseed)
    resultado = adquirir_datos_sismicos(
        network="CW",
        station="GTBY",
        channel="HHZ",
        starttime=STARTTIME_STR,
        endtime=ENDTIME_STR,
        raiz=tmp_path,
        cliente_fdsn=cliente,
    )

    assert resultado.exitoso is False
    assert resultado.etapa == "validacion"
    assert resultado.ruta_archivo is None


# ---------------------------------------------------------------------------
# Casos de rechazo — Selección de ventana
# ---------------------------------------------------------------------------


def test_rechazo_ventana_pico_demasiado_cerca_inicio(tmp_path):
    """Pico demasiado cerca del inicio no permite ventana de 3000 muestras."""
    # Pico en índice 1000: no cabe ventana de 3000 (necesita >= 1500)
    bytes_miniseed = _generar_miniseed_valido(pico_idx=1000)
    cliente = _ClienteFDSNSimulado(bytes_miniseed)

    resultado = adquirir_datos_sismicos(
        network="CW",
        station="GTBY",
        channel="HHZ",
        starttime=STARTTIME_STR,
        endtime=ENDTIME_STR,
        raiz=tmp_path,
        cliente_fdsn=cliente,
    )

    assert resultado.exitoso is False
    assert resultado.etapa == "seleccion_ventana"
    assert resultado.codigo_rechazo is not None
    assert resultado.ruta_archivo is None

    # Verificar que no se ejecutaron etapas posteriores
    assert resultado.sha256_tensor is None
    assert resultado.sha256_npy is None


# ---------------------------------------------------------------------------
# Casos de rechazo — Generación NPY
# ---------------------------------------------------------------------------


def test_rechazo_generacion_npy_simulado(tmp_path):
    """Rechazo controlado del generador NPY detiene el flujo."""
    bytes_miniseed = _generar_miniseed_valido(pico_idx=3000)
    cliente = _ClienteFDSNSimulado(bytes_miniseed)

    # Mock del generador para forzar un rechazo
    with _mock_generar_npy_rechazo():
        resultado = adquirir_datos_sismicos(
            network="CW",
            station="GTBY",
            channel="HHZ",
            starttime=STARTTIME_STR,
            endtime=ENDTIME_STR,
            raiz=tmp_path,
            cliente_fdsn=cliente,
        )

    assert resultado.exitoso is False
    assert resultado.etapa == "generacion_npy"
    assert resultado.ruta_archivo is None


# ---------------------------------------------------------------------------
# Casos de rechazo — Almacenamiento
# ---------------------------------------------------------------------------


def test_rechazo_almacenamiento_colision(tmp_path):
    """Colisión de almacenamiento no sobrescribe el archivo existente."""
    bytes_miniseed = _generar_miniseed_valido(pico_idx=3000)
    cliente = _ClienteFDSNSimulado(bytes_miniseed)

    # Primera adquisición exitosa
    resultado1 = adquirir_datos_sismicos(
        network="CW",
        station="GTBY",
        channel="HHZ",
        starttime=STARTTIME_STR,
        endtime=ENDTIME_STR,
        raiz=tmp_path,
        cliente_fdsn=cliente,
    )
    assert resultado1.exitoso is True
    assert resultado1.ruta_archivo is not None
    contenido_original = resultado1.ruta_archivo.read_bytes()

    # Segundo intento con mismo contenido: idempotente, no debe sobrescribir
    resultado2 = adquirir_datos_sismicos(
        network="CW",
        station="GTBY",
        channel="HHZ",
        starttime=STARTTIME_STR,
        endtime=ENDTIME_STR,
        raiz=tmp_path,
        cliente_fdsn=cliente,
    )
    assert resultado2.exitoso is True
    assert resultado2.ruta_archivo == resultado1.ruta_archivo
    assert resultado2.creado is False
    assert resultado1.ruta_archivo.read_bytes() == contenido_original


# ---------------------------------------------------------------------------
# Pruebas de idempotencia y concurrencia en el flujo completo
# ---------------------------------------------------------------------------


def test_dos_adquisiciones_mismo_contenido_idempotente(tmp_path):
    """Dos adquisiciones con datos idénticos producen un único archivo."""
    bytes_miniseed = _generar_miniseed_valido(pico_idx=3000)
    cliente = _ClienteFDSNSimulado(bytes_miniseed)

    r1 = adquirir_datos_sismicos(
        network="CW", station="GTBY", channel="HHZ",
        starttime=STARTTIME_STR, endtime=ENDTIME_STR, raiz=tmp_path,
        cliente_fdsn=cliente,
    )
    r2 = adquirir_datos_sismicos(
        network="CW", station="GTBY", channel="HHZ",
        starttime=STARTTIME_STR, endtime=ENDTIME_STR, raiz=tmp_path,
        cliente_fdsn=cliente,
    )

    assert r1.exitoso is True
    assert r2.exitoso is True
    assert r1.ruta_archivo == r2.ruta_archivo
    assert r1.creado is True
    assert r2.creado is False
    # El contenido del archivo publicado es idéntico entre ambas operaciones
    assert r1.ruta_archivo.read_bytes() == r2.ruta_archivo.read_bytes()


def test_dos_contenidos_diferentes_no_sobrescriben(tmp_path):
    """Dos contenidos diferentes generan archivos distintos."""
    # Usar valores de pico distintos para producir tensores diferentes
    bytes_a = _generar_miniseed_valido(pico_idx=3000, valor_pico=100.0)
    bytes_b = _generar_miniseed_valido(pico_idx=3000, valor_pico=999.0)
    cliente_a = _ClienteFDSNSimulado(bytes_a)
    cliente_b = _ClienteFDSNSimulado(bytes_b)

    r1 = adquirir_datos_sismicos(
        network="CW", station="GTBY", channel="HHZ",
        starttime=STARTTIME_STR, endtime=ENDTIME_STR, raiz=tmp_path,
        cliente_fdsn=cliente_a,
    )
    r2 = adquirir_datos_sismicos(
        network="CW", station="GTBY", channel="HHZ",
        starttime=STARTTIME_STR, endtime=ENDTIME_STR, raiz=tmp_path,
        cliente_fdsn=cliente_b,
    )

    assert r1.exitoso is True
    assert r2.exitoso is True
    assert r1.ruta_archivo != r2.ruta_archivo
    assert r1.ruta_archivo.exists()
    assert r2.ruta_archivo.exists()


def test_concurrencia_mismo_contenido(tmp_path):
    """Dos operaciones concurrentes con mismo contenido no corrompen el archivo."""
    bytes_miniseed = _generar_miniseed_valido(pico_idx=3000)
    resultados: list[ResultadoAdquisicion] = []
    errores: list[Exception] = []

    def operar():
        try:
            cliente = _ClienteFDSNSimulado(bytes_miniseed)
            r = adquirir_datos_sismicos(
                network="CW", station="GTBY", channel="HHZ",
                starttime=STARTTIME_STR, endtime=ENDTIME_STR,
                raiz=tmp_path, cliente_fdsn=cliente,
            )
            resultados.append(r)
        except Exception as exc:  # noqa: BLE001
            errores.append(exc)

    h1 = threading.Thread(target=operar)
    h2 = threading.Thread(target=operar)
    h1.start()
    h2.start()
    h1.join()
    h2.join()

    assert len(errores) == 0, f"Errores inesperados: {errores}"
    assert len(resultados) == 2
    assert resultados[0].exitoso is True
    assert resultados[1].exitoso is True
    assert resultados[0].ruta_archivo == resultados[1].ruta_archivo
    assert resultados[0].ruta_archivo is not None
    contenido = resultados[0].ruta_archivo.read_bytes()
    assert len(contenido) > 0


# ---------------------------------------------------------------------------
# Pruebas de integridad de extremo a extremo
# ---------------------------------------------------------------------------


def test_integridad_orden_zne(tmp_path):
    """Las columnas del NPY final mantienen el orden Z, N, E."""
    datos_z = np.zeros(NPTS, dtype=np.float32)
    datos_n = np.zeros(NPTS, dtype=np.float32)
    datos_e = np.zeros(NPTS, dtype=np.float32)
    datos_e[3000] = 999.0  # Pico único en E

    stream = Stream(
        [
            Trace(
                data=datos_z,
                header={
                    "network": "CW", "station": "GTBY", "location": "00",
                    "channel": "HHZ", "npts": NPTS, "sampling_rate": FS,
                    "starttime": UTCDateTime(STARTTIME_STR),
                },
            ),
            Trace(
                data=datos_n,
                header={
                    "network": "CW", "station": "GTBY", "location": "00",
                    "channel": "HHN", "npts": NPTS, "sampling_rate": FS,
                    "starttime": UTCDateTime(STARTTIME_STR),
                },
            ),
            Trace(
                data=datos_e,
                header={
                    "network": "CW", "station": "GTBY", "location": "00",
                    "channel": "HHE", "npts": NPTS, "sampling_rate": FS,
                    "starttime": UTCDateTime(STARTTIME_STR),
                },
            ),
        ]
    )
    buffer = BytesIO()
    stream.write(buffer, format="MSEED")
    bytes_miniseed = buffer.getvalue()

    cliente = _ClienteFDSNSimulado(bytes_miniseed)
    resultado = adquirir_datos_sismicos(
        network="CW", station="GTBY", channel="HHZ",
        starttime=STARTTIME_STR, endtime=ENDTIME_STR,
        raiz=tmp_path, cliente_fdsn=cliente,
    )

    assert resultado.exitoso is True
    assert resultado.ruta_archivo is not None
    recuperado = np.load(resultado.ruta_archivo, allow_pickle=False)

    # Columna Z: todos ceros
    assert np.all(recuperado[:, 0] == 0.0)
    # Columna N: todos ceros
    assert np.all(recuperado[:, 1] == 0.0)
    # Columna E: pico en posición 1500 (3000 - 1500 del inicio común)
    assert recuperado[1500, 2] == 999.0
    assert np.sum(recuperado[:, 2] == 999.0) == 1


def test_integridad_hash_tensor_y_archivo(tmp_path):
    """El hash del tensor y el hash del archivo NPY coinciden con los reales."""
    bytes_miniseed = _generar_miniseed_valido(pico_idx=3000)
    cliente = _ClienteFDSNSimulado(bytes_miniseed)

    resultado = adquirir_datos_sismicos(
        network="CW", station="GTBY", channel="HHZ",
        starttime=STARTTIME_STR, endtime=ENDTIME_STR,
        raiz=tmp_path, cliente_fdsn=cliente,
    )

    assert resultado.exitoso is True
    assert resultado.ruta_archivo is not None

    # Hash del archivo NPY
    hash_archivo = hashlib.sha256(
        resultado.ruta_archivo.read_bytes()
    ).hexdigest()
    assert resultado.sha256_npy == hash_archivo

    # Hash del tensor: cargar NPY y verificar
    tensor = np.load(resultado.ruta_archivo, allow_pickle=False)
    hash_tensor_real = hashlib.sha256(
        tensor.tobytes(order="C")
    ).hexdigest()
    assert resultado.sha256_tensor == hash_tensor_real


# ---------------------------------------------------------------------------
# Helper para mock del generador NPY
# ---------------------------------------------------------------------------


class _mock_generar_npy_rechazo:
    """Context manager que reemplaza generar_npy por uno que rechaza."""

    def __enter__(self):
        import apps.adquisicion.services.orquestador as mod

        self._original = mod.generar_npy

        def _generar_npy_falso(resultado_ventana):
            return ResultadoNpy(
                tensor=None,
                npy_bytes=None,
                sha256_tensor=None,
                sha256_npy=None,
                forma=None,
                dtype=None,
                orden_componentes=None,
                codigo_rechazo="VALORES_NO_FINITOS",
                motivo_detalle="Simulado: tensor contiene NaN",
            )

        mod.generar_npy = _generar_npy_falso
        return self

    def __exit__(self, *args):
        import apps.adquisicion.services.orquestador as mod

        mod.generar_npy = self._original
