"""Pruebas de contrato de entrega para el Bloque 2.8 de SismoDetect.

Verifica la compatibilidad entre los artefactos reales de la Fase 2
(adquisición) y las interfaces de entrada de la Fase 1 (preprocesamiento
e inferencia), utilizando los contratos aprobados y los servicios reales
de la Fase 2.

IMPORTANTE:
- documentacion/CONTRATO_ENTRADA.md v0.2 es BORRADOR NO APROBADO. Se usa
  solo como referencia para detectar posibles incompatibilidades, no como
  autoridad para imponer requisitos no aprobados.
- No se modifican los bloques anteriores ni se añaden dependencias.
- No se ejecuta la CNN ni se importa `ia` desde los servicios de adquisición.
"""

from __future__ import annotations

import hashlib
import threading
from io import BytesIO
from pathlib import Path

import numpy as np
from obspy import Stream, Trace, UTCDateTime

from apps.adquisicion.services.orquestador import (
    ResultadoAdquisicion,
    adquirir_datos_sismicos,
)

# ---------------------------------------------------------------------------
# Constantes
# ---------------------------------------------------------------------------

FS: float = 100.0
NPTS: int = 6000
STARTTIME_STR: str = "2026-01-01T00:00:00.000000"
ENDTIME_STR: str = "2026-01-01T01:00:00.000000"


# ---------------------------------------------------------------------------
# Helpers para datos sintéticos deterministas
# ---------------------------------------------------------------------------


def _generar_miniseed_valido(
    pico_idx: int = 3000, valor_pico: float = 500.0
) -> bytes:
    """Genera bytes MiniSEED válidos con tres componentes ZNE."""
    starttime = UTCDateTime(STARTTIME_STR)
    datos_z = np.zeros(NPTS, dtype=np.float32)
    datos_n = np.zeros(NPTS, dtype=np.float32)
    datos_e = np.zeros(NPTS, dtype=np.float32)
    datos_e[pico_idx] = valor_pico

    stream = Stream(
        [
            Trace(
                data=datos_z,
                header={
                    "network": "CW",
                    "station": "GTBY",
                    "location": "00",
                    "channel": "HHZ",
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
                    "channel": "HHN",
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
                    "channel": "HHE",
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
    """Cliente FDSN simulado que devuelve bytes MiniSEED sin red."""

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
# Pruebas de contrato
# ---------------------------------------------------------------------------


def test_contrato_flujo_real_produce_npy_valido(tmp_path):
    """1. Generación de un NPY válido mediante el flujo real de adquisición."""
    valor_pico = 500.0
    bytes_miniseed = _generar_miniseed_valido(
        pico_idx=3000, valor_pico=valor_pico
    )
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

    assert resultado.exitoso is True
    assert resultado.etapa == "completado"
    assert resultado.codigo_rechazo is None
    assert resultado.ruta_archivo is not None
    assert resultado.ruta_archivo.exists()


def test_contrato_recuperacion_archivo_definitivo(tmp_path):
    """2. Recuperación del archivo NPY definitivo."""
    bytes_miniseed = _generar_miniseed_valido(pico_idx=3000)
    cliente = _ClienteFDSNSimulado(bytes_miniseed)

    resultado = adquirir_datos_sismicos(
        network="CW", station="GTBY", channel="HHZ",
        starttime=STARTTIME_STR, endtime=ENDTIME_STR,
        raiz=tmp_path, cliente_fdsn=cliente,
    )

    assert resultado.exitoso is True
    assert resultado.ruta_archivo is not None
    bytes_archivo = resultado.ruta_archivo.read_bytes()
    assert len(bytes_archivo) > 0

    cargado = np.load(resultado.ruta_archivo, allow_pickle=False)
    assert isinstance(cargado, np.ndarray)


def test_contrato_forma_3000x3(tmp_path):
    """3. Verificación de forma (3000, 3)."""
    bytes_miniseed = _generar_miniseed_valido(pico_idx=3000)
    cliente = _ClienteFDSNSimulado(bytes_miniseed)

    resultado = adquirir_datos_sismicos(
        network="CW", station="GTBY", channel="HHZ",
        starttime=STARTTIME_STR, endtime=ENDTIME_STR,
        raiz=tmp_path, cliente_fdsn=cliente,
    )

    assert resultado.exitoso is True
    assert resultado.ruta_archivo is not None
    tensor = np.load(resultado.ruta_archivo, allow_pickle=False)
    assert tensor.shape == (3000, 3)


def test_contrato_dtype_float32_menos_endian(tmp_path):
    """4. Verificación de dtype <f4 (float32 little-endian)."""
    bytes_miniseed = _generar_miniseed_valido(pico_idx=3000)
    cliente = _ClienteFDSNSimulado(bytes_miniseed)

    resultado = adquirir_datos_sismicos(
        network="CW", station="GTBY", channel="HHZ",
        starttime=STARTTIME_STR, endtime=ENDTIME_STR,
        raiz=tmp_path, cliente_fdsn=cliente,
    )

    assert resultado.exitoso is True
    assert resultado.ruta_archivo is not None
    tensor = np.load(resultado.ruta_archivo, allow_pickle=False)
    assert tensor.dtype == np.dtype("<f4")


def test_contrato_memoria_c_contigua(tmp_path):
    """5. Verificación de C-contiguous."""
    bytes_miniseed = _generar_miniseed_valido(pico_idx=3000)
    cliente = _ClienteFDSNSimulado(bytes_miniseed)

    resultado = adquirir_datos_sismicos(
        network="CW", station="GTBY", channel="HHZ",
        starttime=STARTTIME_STR, endtime=ENDTIME_STR,
        raiz=tmp_path, cliente_fdsn=cliente,
    )

    assert resultado.exitoso is True
    assert resultado.ruta_archivo is not None
    tensor = np.load(resultado.ruta_archivo, allow_pickle=False)
    assert bool(tensor.flags.c_contiguous) is True


def test_contrato_valores_finitos(tmp_path):
    """6. Verificación de valores finitos."""
    bytes_miniseed = _generar_miniseed_valido(pico_idx=3000)
    cliente = _ClienteFDSNSimulado(bytes_miniseed)

    resultado = adquirir_datos_sismicos(
        network="CW", station="GTBY", channel="HHZ",
        starttime=STARTTIME_STR, endtime=ENDTIME_STR,
        raiz=tmp_path, cliente_fdsn=cliente,
    )

    assert resultado.exitoso is True
    assert resultado.ruta_archivo is not None
    tensor = np.load(resultado.ruta_archivo, allow_pickle=False)
    assert np.all(np.isfinite(tensor))


def test_contrato_orden_zne(tmp_path):
    """7. Verificación del orden ZNE."""
    datos_z = np.zeros(NPTS, dtype=np.float32)
    datos_n = np.zeros(NPTS, dtype=np.float32)
    datos_e = np.zeros(NPTS, dtype=np.float32)
    datos_e[3000] = 999.0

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

    assert np.all(recuperado[:, 0] == 0.0)  # Z
    assert np.all(recuperado[:, 1] == 0.0)  # N
    assert recuperado[1500, 2] == 999.0    # E: pico en posición relativa 1500


def test_contrato_compatibilidad_fase1_preprocesamiento(tmp_path):
    """8. Verificación de compatibilidad con entrada aprobada de Fase 1.

    La salida de la Fase 2 debe pasar la validación estricta de
    ia.procesamiento.preprocesamiento.validar_entrada sin alteración.
    """
    bytes_miniseed = _generar_miniseed_valido(pico_idx=3000)
    cliente = _ClienteFDSNSimulado(bytes_miniseed)

    resultado = adquirir_datos_sismicos(
        network="CW", station="GTBY", channel="HHZ",
        starttime=STARTTIME_STR, endtime=ENDTIME_STR,
        raiz=tmp_path, cliente_fdsn=cliente,
    )

    assert resultado.exitoso is True
    assert resultado.ruta_archivo is not None

    tensor = np.load(resultado.ruta_archivo, allow_pickle=False)

    # Debe pasar la validación estricta de Fase 1
    from ia.procesamiento.preprocesamiento import (
        DTYPE_ENTRADA_ESPERADO,
        FORMA_ENTRADA_ESPERADA,
        validar_entrada,
        verificar_orden_zne,
    )

    validado = validar_entrada(tensor)
    assert validado.shape == FORMA_ENTRADA_ESPERADA
    assert validado.dtype == DTYPE_ENTRADA_ESPERADO
    assert bool(validado.flags.c_contiguous) is True
    assert np.all(np.isfinite(validado))

    # Orden ZNE válido como metadato opcional
    verificar_orden_zne("ZNE")
    verificar_orden_zne(("Z", "N", "E"))
    verificar_orden_zne(("HHZ", "HHN", "HHE"))


def test_contrato_ausencia_alteraciones_valores(tmp_path):
    """9. Verificación de ausencia de alteraciones de valores.

    Los valores del NPY publicado deben ser exactamente los del tensor
    generado por el Bloque 2.4, sin normalización ni filtrado.
    """
    datos_e = np.zeros(NPTS, dtype=np.float32)
    datos_e[3000] = 42.5

    stream = Stream(
        [
            Trace(
                data=np.zeros(NPTS, dtype=np.float32),
                header={
                    "network": "CW", "station": "GTBY", "location": "00",
                    "channel": "HHZ", "npts": NPTS, "sampling_rate": FS,
                    "starttime": UTCDateTime(STARTTIME_STR),
                },
            ),
            Trace(
                data=np.zeros(NPTS, dtype=np.float32),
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

    # Z y N deben ser exactamente ceros
    assert np.all(recuperado[:, 0] == 0.0)
    assert np.all(recuperado[:, 1] == 0.0)
    # E debe tener exactamente 42.5 en posición relativa 1500
    assert recuperado[1500, 2] == 42.5
    # Sin valores inesperados
    assert np.count_nonzero(recuperado[:, 2]) == 1


def test_contrato_sha256_tensor(tmp_path):
    """10. Verificación del SHA-256 del tensor."""
    bytes_miniseed = _generar_miniseed_valido(pico_idx=3000)
    cliente = _ClienteFDSNSimulado(bytes_miniseed)

    resultado = adquirir_datos_sismicos(
        network="CW", station="GTBY", channel="HHZ",
        starttime=STARTTIME_STR, endtime=ENDTIME_STR,
        raiz=tmp_path, cliente_fdsn=cliente,
    )

    assert resultado.exitoso is True
    assert resultado.ruta_archivo is not None
    assert resultado.sha256_tensor is not None

    tensor = np.load(resultado.ruta_archivo, allow_pickle=False)
    hash_esperado = hashlib.sha256(tensor.tobytes(order="C")).hexdigest()
    assert resultado.sha256_tensor == hash_esperado


def test_contrato_sha256_archivo_completo(tmp_path):
    """11. Verificación del SHA-256 del archivo NPY completo (con cabecera)."""
    bytes_miniseed = _generar_miniseed_valido(pico_idx=3000)
    cliente = _ClienteFDSNSimulado(bytes_miniseed)

    resultado = adquirir_datos_sismicos(
        network="CW", station="GTBY", channel="HHZ",
        starttime=STARTTIME_STR, endtime=ENDTIME_STR,
        raiz=tmp_path, cliente_fdsn=cliente,
    )

    assert resultado.exitoso is True
    assert resultado.ruta_archivo is not None
    assert resultado.sha256_npy is not None

    bytes_archivo = resultado.ruta_archivo.read_bytes()
    hash_esperado = hashlib.sha256(bytes_archivo).hexdigest()
    assert resultado.sha256_npy == hash_esperado


def test_contrato_conservacion_hashes_orquestador(tmp_path):
    """12. Verificación de conservación de hashes en el resultado del orquestador."""
    bytes_miniseed = _generar_miniseed_valido(pico_idx=3000)
    cliente = _ClienteFDSNSimulado(bytes_miniseed)

    resultado = adquirir_datos_sismicos(
        network="CW", station="GTBY", channel="HHZ",
        starttime=STARTTIME_STR, endtime=ENDTIME_STR,
        raiz=tmp_path, cliente_fdsn=cliente,
    )

    assert resultado.exitoso is True
    assert resultado.sha256_tensor is not None
    assert resultado.sha256_npy is not None
    assert isinstance(resultado.sha256_tensor, str)
    assert isinstance(resultado.sha256_npy, str)
    assert len(resultado.sha256_tensor) == 64
    assert len(resultado.sha256_npy) == 64


def test_contrato_metadatos_origen(tmp_path):
    """13. Verificación de metadatos de origen."""
    bytes_miniseed = _generar_miniseed_valido(pico_idx=3000)
    cliente = _ClienteFDSNSimulado(bytes_miniseed)

    resultado = adquirir_datos_sismicos(
        network="CW", station="GTBY", channel="HHZ",
        starttime=STARTTIME_STR, endtime=ENDTIME_STR,
        raiz=tmp_path, cliente_fdsn=cliente,
    )

    assert resultado.exitoso is True
    assert resultado.metadatos_origen is not None
    # Los metadatos de origen deben tener los campos del contrato
    assert hasattr(resultado.metadatos_origen, "familia")
    assert hasattr(resultado.metadatos_origen, "inicio_comun")
    assert hasattr(resultado.metadatos_origen, "fin_comun")
    assert hasattr(resultado.metadatos_origen, "longitud_comun")
    assert resultado.metadatos_origen.familia == "HH"
    assert resultado.metadatos_origen.longitud_comun >= 3000


def test_contrato_metadatos_ventana(tmp_path):
    """14. Verificación de metadatos de ventana."""
    bytes_miniseed = _generar_miniseed_valido(pico_idx=3000)
    cliente = _ClienteFDSNSimulado(bytes_miniseed)

    resultado = adquirir_datos_sismicos(
        network="CW", station="GTBY", channel="HHZ",
        starttime=STARTTIME_STR, endtime=ENDTIME_STR,
        raiz=tmp_path, cliente_fdsn=cliente,
    )

    assert resultado.exitoso is True
    assert resultado.ventana is not None
    assert resultado.ventana.inicio == 1500
    assert resultado.ventana.fin == 4499
    assert resultado.ventana.npts == 3000
    assert resultado.ventana.pico == 3000
    assert resultado.ventana.fs == 100.0
    assert resultado.ventana.canales == ("HHZ", "HHN", "HHE")
    assert isinstance(resultado.ventana.inicio_tiempo, UTCDateTime)
    assert isinstance(resultado.ventana.pico_ns, int)


def test_contrato_adquisicion_rechazada_no_produce_artefacto_valido(tmp_path):
    """15. Verificación de que una adquisición rechazada no produce un
    artefacto final presentado como válido."""
    # Pico demasiado cerca del inicio: no hay ventana válida
    bytes_miniseed = _generar_miniseed_valido(pico_idx=1000)
    cliente = _ClienteFDSNSimulado(bytes_miniseed)

    resultado = adquirir_datos_sismicos(
        network="CW", station="GTBY", channel="HHZ",
        starttime=STARTTIME_STR, endtime=ENDTIME_STR,
        raiz=tmp_path, cliente_fdsn=cliente,
    )

    assert resultado.exitoso is False
    assert resultado.etapa == "seleccion_ventana"
    assert resultado.codigo_rechazo is not None
    assert resultado.ruta_archivo is None
    assert resultado.sha256_tensor is None
    assert resultado.sha256_npy is None
    assert resultado.tamano_bytes is None
    assert resultado.creado is None


# ---------------------------------------------------------------------------
# Pruebas de compatibilidad con interfaces de Fase 1 (sin ejecutar CNN)
# ---------------------------------------------------------------------------


def test_contrato_fase1_no_importa_cnn_desde_adquisicion():
    """Verificación de separación: la Fase 2 no importa ni ejecuta la CNN."""
    import importlib

    # Los módulos de adquisición no deben importar ia
    modulos_adquisicion = [
        "apps.adquisicion.services.cliente_fdsn",
        "apps.adquisicion.services.miniseed",
        "apps.adquisicion.services.seleccion_ventana",
        "apps.adquisicion.services.generador_npy",
        "apps.adquisicion.services.almacenamiento",
        "apps.adquisicion.services.orquestador",
    ]

    for nombre_modulo in modulos_adquisicion:
        modulo = importlib.import_module(nombre_modulo)
        # Verificar que no haya referencias a 'ia' en el código fuente del módulo
        ruta_archivo = Path(modulo.__file__)
        contenido = ruta_archivo.read_text(encoding="utf-8")
        assert "import ia" not in contenido, (
            f"{nombre_modulo} importa 'ia', violando separación de fases"
        )
        assert "from ia" not in contenido, (
            f"{nombre_modulo} importa desde 'ia', violando separación de fases"
        )


def test_contrato_fase1_no_usa_orm_desde_adquisicion():
    """Verificación de separación: la Fase 2 no usa ORM ni modelos Django."""
    import importlib

    modulos_adquisicion = [
        "apps.adquisicion.services.cliente_fdsn",
        "apps.adquisicion.services.miniseed",
        "apps.adquisicion.services.seleccion_ventana",
        "apps.adquisicion.services.generador_npy",
        "apps.adquisicion.services.almacenamiento",
        "apps.adquisicion.services.orquestador",
    ]

    for nombre_modulo in modulos_adquisicion:
        modulo = importlib.import_module(nombre_modulo)
        ruta_archivo = Path(modulo.__file__)
        contenido = ruta_archivo.read_text(encoding="utf-8")
        assert "django.db" not in contenido, (
            f"{nombre_modulo} referencia 'django.db', acoplando a ORM"
        )
        assert "django.models" not in contenido, (
            f"{nombre_modulo} referencia 'django.models', acoplando a ORM"
        )


def test_contrato_firma_inferencia_pipeline():
    """Verificación de la firma lógica de InferenciaPipeline.ejecutar.

    Fase 1 espera: ejecutar(ruta_npy_crudo, hashes_esperados) con
    hashes_esperados = {"sha256_npy_array", "sha256_npy_file"}.
    """
    from ia.inferencia.pipeline import (
        CLAVES_HASHES_ESPERADOS,
        InferenciaPipeline,
    )

    assert "sha256_npy_array" in CLAVES_HASHES_ESPERADOS
    assert "sha256_npy_file" in CLAVES_HASHES_ESPERADOS
    assert len(CLAVES_HASHES_ESPERADOS) == 2

    # Verificar que la firma pública existe y acepta los parámetros esperados
    import inspect

    firma = inspect.signature(InferenciaPipeline.ejecutar)
    assert "ruta_npy_crudo" in firma.parameters
    assert "hashes_esperados" in firma.parameters


def test_contrato_nombres_campo_hash_observados(tmp_path):
    """Verificación de los nombres reales de campo de hash en Fase 2.

    El Bloque 2.4 utiliza `sha256_tensor` y `sha256_npy`.
    El contrato borrador v0.2 menciona `sha256_npy_array` y `sha256_npy_file`.
    Ambos son válidos dentro de sus respectivos contextos; la diferencia de
    nomenclatura se documenta como observación, no como error de implementación.
    """
    bytes_miniseed = _generar_miniseed_valido(pico_idx=3000)
    cliente = _ClienteFDSNSimulado(bytes_miniseed)

    resultado = adquirir_datos_sismicos(
        network="CW", station="GTBY", channel="HHZ",
        starttime=STARTTIME_STR, endtime=ENDTIME_STR,
        raiz=tmp_path, cliente_fdsn=cliente,
    )

    assert resultado.exitoso is True
    # Nombres reales de Fase 2
    assert hasattr(resultado, "sha256_tensor")
    assert hasattr(resultado, "sha256_npy")
    assert resultado.sha256_tensor is not None
    assert resultado.sha256_npy is not None


# ---------------------------------------------------------------------------
# Prueba de compatibilidad con preprocesamiento Fase 1 (sin ejecutar CNN)
# ---------------------------------------------------------------------------


def test_contrato_pipeline_completo_fase1_acepta_tensor_fase2(tmp_path):
    """Verificación de que el tensor de Fase 2 pasa pipeline_completo de Fase 1.

    No ejecuta la CNN, solo valida que el tensor recuperado del NPY
    publicado sea aceptado por el preprocesamiento de Fase 1.
    """
    bytes_miniseed = _generar_miniseed_valido(pico_idx=3000)
    cliente = _ClienteFDSNSimulado(bytes_miniseed)

    resultado = adquirir_datos_sismicos(
        network="CW", station="GTBY", channel="HHZ",
        starttime=STARTTIME_STR, endtime=ENDTIME_STR,
        raiz=tmp_path, cliente_fdsn=cliente,
    )

    assert resultado.exitoso is True
    assert resultado.ruta_archivo is not None

    tensor = np.load(resultado.ruta_archivo, allow_pickle=False)

    from ia.procesamiento.preprocesamiento import (
        pipeline_completo,
    )

    # pipeline_completo valida forma, dtype, contigüidad, finitos, orden ZNE
    # y ejecuta normalización (media + estandarización congelada)
    tensor_final = pipeline_completo(tensor, canales_orden="ZNE")

    assert tensor_final.shape == (3000, 3)
    assert tensor_final.dtype == np.float32
    assert bool(tensor_final.flags.c_contiguous) is True
    assert np.all(np.isfinite(tensor_final))


# ---------------------------------------------------------------------------
# Pruebas de concurrencia e idempotencia en contexto de contrato
# ---------------------------------------------------------------------------


def test_contrato_idempotencia_mismo_contenido(tmp_path):
    """Dos adquisiciones con mismo contenido producen un único archivo íntegro."""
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
    assert r1.ruta_archivo.read_bytes() == r2.ruta_archivo.read_bytes()


def test_contrato_concurrencia_no_corrompe_archivo(tmp_path):
    """Dos operaciones concurrentes con mismo contenido no corrompen el archivo."""
    bytes_miniseed = _generar_miniseed_valido(pico_idx=3000)
    resultados: list[ResultadoAdquisicion] = []
    errores: list[BaseException] = []

    def operar():
        try:
            cliente = _ClienteFDSNSimulado(bytes_miniseed)
            r = adquirir_datos_sismicos(
                network="CW", station="GTBY", channel="HHZ",
                starttime=STARTTIME_STR, endtime=ENDTIME_STR,
                raiz=tmp_path, cliente_fdsn=cliente,
            )
            resultados.append(r)
        except BaseException as exc:  # noqa: BLE001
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
    assert len(resultados[0].ruta_archivo.read_bytes()) > 0


# ---------------------------------------------------------------------------
# Limpieza: no usar la carpeta de producción
# ---------------------------------------------------------------------------


def test_contrato_no_usa_carpeta_produccion(tmp_path):
    """Verificación de que las pruebas no tocan data/registros de producción."""
    from apps.adquisicion.services.almacenamiento import (
        _directorio_predeterminado,
    )

    directorio_pred = _directorio_predeterminado()
    # Verificar que el directorio predeterminado termina en data/registros
    # usando partes de Path para ser multiplataforma
    partes_pred = directorio_pred.parts
    assert partes_pred[-2:] == ("data", "registros"), (
        f"El directorio predeterminado debería terminar en data/registros, "
        f"pero es {directorio_pred}"
    )
    # Las pruebas usan tmp_path, no el directorio de producción
    assert tmp_path != directorio_pred
