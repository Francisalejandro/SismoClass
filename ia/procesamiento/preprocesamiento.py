"""Preprocesamiento congelado de señales sísmicas para CNN V1.

Este módulo implementa el procedimiento aprobado para preparar una ventana
cruda ``(3000, 3)``, ``float32``, canales ZNE, antes de entregarla al
``CNNV1Adapter``:

1. Validar estrictamente la entrada.
2. Restar la media temporal por canal con cálculos intermedios ``float64``.
3. Estandarizar con las estadísticas congeladas de TRAIN.
4. Convertir el resultado final a ``float32``.

No carga el modelo, no aplica el umbral, no verifica hashes de la señal de
entrada y no incorpora controles QC adicionales. Tampoco recalcula ni
modifica las estadísticas congeladas.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

VERSION_PREPROCESAMIENTO = "CNN_V1"
MUESTRAS_ESPERADAS = 3000
CANALES_ESPERADOS: tuple[str, ...] = ("Z", "N", "E")
FRECUENCIA_HZ_ESPERADA = 100
FORMA_ENTRADA_ESPERADA: tuple[int, int] = (
    MUESTRAS_ESPERADAS,
    len(CANALES_ESPERADOS),
)

DTYPE_ENTRADA_ESPERADO = np.dtype("<f4")
DTYPE_INTERMEDIO_ESPERADO = np.dtype("<f8")

DIRECTORIO_ARTEFACTOS: Path = (
    Path(__file__).resolve().parent.parent / "pesos" / "cnn_v1"
)
RUTA_ESTADISTICAS: Path = DIRECTORIO_ARTEFACTOS / "estadisticas_normalizacion.npz"

CLAVES_ESTADISTICAS: frozenset[str] = frozenset(
    {
        "media_train",
        "desviacion_train",
        "canales",
        "frecuencia_hz",
        "muestras",
    }
)

MEDIA_TRAIN_ESPERADA: tuple[float, float, float] = (
    0.0006783410790376365,
    0.0007371546817012131,
    3.24415486829821e-05,
)
DESVIACION_TRAIN_ESPERADA: tuple[float, float, float] = (
    14287.1103515625,
    15959.3994140625,
    13554.525390625,
)

ORDENES_CANALES_ZNE: tuple[Any, ...] = (
    "ZNE",
    ("Z", "N", "E"),
    ("HHZ", "HHN", "HHE"),
)


class ErrorPreprocesamiento(Exception):
    """Error base del preprocesamiento CNN V1."""


class EntradaInvalidaError(ErrorPreprocesamiento, ValueError):
    """La entrada no cumple el contrato estricto de CNN V1."""


class OrdenCanalesInvalidoError(EntradaInvalidaError):
    """El metadato de orden de canales no representa el orden ZNE."""


class EstadisticasNoEncontradasError(ErrorPreprocesamiento, FileNotFoundError):
    """No se encontró el artefacto de estadísticas congeladas."""


class EstadisticasInvalidasError(ErrorPreprocesamiento, ValueError):
    """El artefacto de estadísticas no cumple el contrato congelado."""


class ResultadoNoFinitoError(ErrorPreprocesamiento, ValueError):
    """El tensor final contiene valores NaN o Inf."""


def validar_entrada(entrada: Any) -> np.ndarray:
    """Valida estrictamente una ventana cruda para CNN V1.

    Acepta exclusivamente un ``numpy.ndarray`` con forma ``(3000, 3)``,
    ``dtype`` ``float32`` little-endian (``<f4``), memoria C-contigua y todos
    los valores finitos. Devuelve el mismo array sin copiarlo ni modificarlo.
    """

    if type(entrada) is not np.ndarray:
        raise EntradaInvalidaError(
            "Entrada incompatible: se esperaba numpy.ndarray y se recibió "
            f"{type(entrada).__name__}."
        )
    if entrada.shape != FORMA_ENTRADA_ESPERADA:
        raise EntradaInvalidaError(
            "Entrada incompatible: se esperaba forma "
            f"{FORMA_ENTRADA_ESPERADA} y se recibió {entrada.shape}."
        )
    if entrada.dtype != DTYPE_ENTRADA_ESPERADO:
        raise EntradaInvalidaError(
            "Entrada incompatible: se esperaba dtype float32 little-endian "
            f"(<f4) y se recibió {entrada.dtype.str!r}."
        )
    if not entrada.flags.c_contiguous:
        raise EntradaInvalidaError(
            "Entrada incompatible: se esperaba un array C-contiguo."
        )
    if not np.isfinite(entrada).all():
        raise EntradaInvalidaError(
            "Entrada incompatible: contiene valores NaN o Inf."
        )
    return entrada


def verificar_orden_zne(canales_orden: Any = None) -> None:
    """Verifica el metadato opcional de orden de canales.

    Si ``canales_orden`` es ``None`` no se realiza comprobación ni se intenta
    adivinar o reordenar canales. Cuando se proporciona, solo se aceptan las
    representaciones acordadas de ZNE: ``"ZNE"``, ``("Z", "N", "E")`` y
    ``("HHZ", "HHN", "HHE")``.
    """

    if canales_orden is None:
        return

    es_valido = False
    if isinstance(canales_orden, str):
        es_valido = canales_orden == "ZNE"
    elif type(canales_orden) is tuple and all(
        isinstance(canal, str) for canal in canales_orden
    ):
        es_valido = canales_orden in ORDENES_CANALES_ZNE

    if not es_valido:
        raise OrdenCanalesInvalidoError(
            "Orden de canales incompatible: se esperaba 'ZNE', "
            "('Z', 'N', 'E') o ('HHZ', 'HHN', 'HHE') y se recibió "
            f"{canales_orden!r}."
        )


def _validar_estadisticas(media_train: Any, desviacion_train: Any) -> None:
    for nombre, arreglo in (
        ("media_train", media_train),
        ("desviacion_train", desviacion_train),
    ):
        if type(arreglo) is not np.ndarray:
            raise EstadisticasInvalidasError(
                f"La estadística '{nombre}' debe ser un numpy.ndarray."
            )
        if arreglo.shape != (len(CANALES_ESPERADOS),):
            raise EstadisticasInvalidasError(
                f"La estadística '{nombre}' debe tener forma "
                f"{(len(CANALES_ESPERADOS),)} y se recibió {arreglo.shape}."
            )
        if arreglo.dtype != DTYPE_ENTRADA_ESPERADO:
            raise EstadisticasInvalidasError(
                f"La estadística '{nombre}' debe tener dtype float32 "
                f"little-endian (<f4) y se recibió {arreglo.dtype.str!r}."
            )
        if not np.isfinite(arreglo).all():
            raise EstadisticasInvalidasError(
                f"La estadística '{nombre}' contiene valores NaN o Inf."
            )

    media_esperada = np.asarray(MEDIA_TRAIN_ESPERADA, dtype=np.float32)
    if not np.array_equal(media_train, media_esperada):
        raise EstadisticasInvalidasError(
            "La estadística 'media_train' no coincide con los valores "
            "congelados de CNN V1."
        )

    desviacion_esperada = np.asarray(
        DESVIACION_TRAIN_ESPERADA, dtype=np.float32
    )
    if not np.array_equal(desviacion_train, desviacion_esperada):
        raise EstadisticasInvalidasError(
            "La estadística 'desviacion_train' no coincide con los valores "
            "congelados de CNN V1."
        )
    if np.any(desviacion_train <= 0):
        raise EstadisticasInvalidasError(
            "La estadística 'desviacion_train' debe contener valores positivos."
        )


def cargar_estadisticas() -> tuple[np.ndarray, np.ndarray]:
    """Carga y valida las estadísticas congeladas de CNN V1.

    Lee ``ia/pesos/cnn_v1/estadisticas_normalizacion.npz`` con
    ``allow_pickle=False`` y verifica claves, dimensiones, dtypes, valores
    congelados y metadatos compatibles con ZNE, 100 Hz y 3000 muestras.
    No recalcula ni modifica el artefacto.
    """

    ruta = RUTA_ESTADISTICAS
    if not ruta.is_file():
        raise EstadisticasNoEncontradasError(
            f"No se encontró el artefacto de estadísticas congeladas: {ruta}"
        )

    try:
        with np.load(ruta, allow_pickle=False) as archivo:
            claves = set(archivo.files)
            if claves != CLAVES_ESTADISTICAS:
                faltantes = sorted(CLAVES_ESTADISTICAS - claves)
                inesperadas = sorted(claves - CLAVES_ESTADISTICAS)
                raise EstadisticasInvalidasError(
                    "El artefacto de estadísticas no contiene exactamente las "
                    f"claves esperadas. Faltantes={faltantes}, "
                    f"inesperadas={inesperadas}."
                )
            media_train = np.array(archivo["media_train"], copy=True)
            desviacion_train = np.array(
                archivo["desviacion_train"], copy=True
            )
            canales = np.array(archivo["canales"], copy=True)
            frecuencia_hz = np.array(archivo["frecuencia_hz"], copy=True)
            muestras = np.array(archivo["muestras"], copy=True)
    except ErrorPreprocesamiento:
        raise
    except Exception as exc:
        raise EstadisticasInvalidasError(
            f"No se pudo leer el artefacto de estadísticas '{ruta}': {exc}"
        ) from exc

    _validar_estadisticas(media_train, desviacion_train)

    if canales.shape != (len(CANALES_ESPERADOS),) or canales.dtype.kind != "U":
        raise EstadisticasInvalidasError(
            "El metadato 'canales' debe ser un array de texto con forma "
            f"{(len(CANALES_ESPERADOS),)}."
        )
    canales_leidos = tuple(str(canal) for canal in canales.tolist())
    if canales_leidos != CANALES_ESPERADOS:
        raise EstadisticasInvalidasError(
            "El metadato 'canales' debe declarar el orden ZNE "
            f"{CANALES_ESPERADOS} y se recibió {canales_leidos}."
        )

    for nombre, valor, esperado in (
        ("frecuencia_hz", frecuencia_hz, FRECUENCIA_HZ_ESPERADA),
        ("muestras", muestras, MUESTRAS_ESPERADAS),
    ):
        if (
            type(valor) is not np.ndarray
            or valor.ndim != 0
            or valor.dtype.kind not in ("i", "u")
        ):
            raise EstadisticasInvalidasError(
                f"El metadato '{nombre}' debe ser un entero escalar."
            )
        if valor.item() != esperado:
            raise EstadisticasInvalidasError(
                f"El metadato '{nombre}' debe ser {esperado} y se recibió "
                f"{valor.item()}."
            )

    return media_train, desviacion_train


def restar_media_temporal(entrada: np.ndarray) -> np.ndarray:
    """Resta la media temporal por canal a una entrada cruda válida.

    Devuelve el intermedio centrado ``x1`` en ``float64`` con forma
    ``(3000, 3)``. No modifica la entrada original.
    """

    x = validar_entrada(entrada)
    x64 = x.astype(np.float64)
    media_temporal = np.mean(x64, axis=0, dtype=np.float64)
    return x64 - media_temporal[None, :]


def _validar_datos_centrados(datos_centrados: Any) -> np.ndarray:
    if type(datos_centrados) is not np.ndarray:
        raise EntradaInvalidaError(
            "Datos centrados incompatibles: se esperaba numpy.ndarray y se "
            f"recibió {type(datos_centrados).__name__}."
        )
    if datos_centrados.shape != FORMA_ENTRADA_ESPERADA:
        raise EntradaInvalidaError(
            "Datos centrados incompatibles: se esperaba forma "
            f"{FORMA_ENTRADA_ESPERADA} y se recibió {datos_centrados.shape}."
        )
    if datos_centrados.dtype != DTYPE_INTERMEDIO_ESPERADO:
        raise EntradaInvalidaError(
            "Datos centrados incompatibles: se esperaba dtype float64 "
            f"({DTYPE_INTERMEDIO_ESPERADO}) y se recibió "
            f"{datos_centrados.dtype.str!r}."
        )
    if not np.isfinite(datos_centrados).all():
        raise EntradaInvalidaError(
            "Datos centrados incompatibles: contienen valores NaN o Inf."
        )
    return datos_centrados


def estandarizar(
    datos_centrados: np.ndarray,
    media_train: np.ndarray | None = None,
    desviacion_train: np.ndarray | None = None,
) -> np.ndarray:
    """Estandariza un intermedio centrado con las estadísticas congeladas.

    Recibe ``datos_centrados`` en ``float64`` con forma ``(3000, 3)``.
    Si no se proporcionan estadísticas, las carga del artefacto congelado.
    Devuelve ``z`` en ``float64``; la conversión final a ``float32`` la
    realiza ``pipeline_completo``.
    """

    x1 = _validar_datos_centrados(datos_centrados)

    if media_train is None and desviacion_train is None:
        media_train, desviacion_train = cargar_estadisticas()
    elif media_train is None or desviacion_train is None:
        raise EstadisticasInvalidasError(
            "Debe proporcionar 'media_train' y 'desviacion_train' juntos o "
            "omitir ambos para cargar las estadísticas congeladas."
        )

    _validar_estadisticas(media_train, desviacion_train)

    media64 = media_train.astype(np.float64)
    desviacion64 = desviacion_train.astype(np.float64)

    return (x1 - media64[None, :]) / desviacion64[None, :]


def pipeline_completo(
    entrada: Any,
    canales_orden: Any = None,
) -> np.ndarray:
    """Ejecuta el preprocesamiento congelado completo para CNN V1.

    No es el pipeline de inferencia: no carga el modelo, no verifica hashes
    del archivo de entrada y no aplica el umbral. Devuelve el tensor final
    ``float32``, C-contiguo, finito y con forma ``(3000, 3)`` en orden ZNE.
    """

    validar_entrada(entrada)
    verificar_orden_zne(canales_orden)

    media_train, desviacion_train = cargar_estadisticas()
    x1 = restar_media_temporal(entrada)
    z = estandarizar(x1, media_train, desviacion_train)
    tensor = z.astype(np.float32)

    if not np.isfinite(tensor).all():
        raise ResultadoNoFinitoError(
            "El tensor preprocesado contiene valores NaN o Inf."
        )

    return tensor
