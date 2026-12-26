"""Generador NPY crudo + hashes para el Bloque 2.4 de SismoDetect.

Recibe un ResultadoVentana válido del Bloque 2.3 y genera una
representación NPY de la ventana sísmica seleccionada, conservando las
tres componentes ZNE y su orden.

No descarga datos. No lee MiniSEED. No valida señales originales.
No selecciona ventanas. No ejecuta la CNN. No usa ORM de Django.
No guarda archivos en almacenamiento definitivo.
No publica archivos de forma atómica.
"""

from __future__ import annotations

import hashlib
import io
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from apps.adquisicion.services.seleccion_ventana import (
    ResultadoVentana,
    Ventana,
)

# --- Constantes ---

TAMANO_VENTANA: int = 3000
NUM_COMPONENTES: int = 3
DTYPE_TENSOR: np.dtype = np.dtype("<f4")
ORDEN_COMPONENTES: tuple[str, str, str] = ("Z", "N", "E")

# --- Códigos de rechazo propios del Bloque 2.4 ---

RECHAZO_VENTANA_NULA: str = "VENTANA_NULA"
RECHAZO_COMPONENTE_FALTANTE: str = "COMPONENTE_FALTANTE"
RECHAZO_FORMA_INCORRECTA: str = "FORMA_INCORRECTA"
RECHAZO_DTYPE_INCORRECTO: str = "DTYPE_INCORRECTO"
RECHAZO_VALORES_NO_FINITOS: str = "VALORES_NO_FINITOS"


def _proteger_array(datos: np.ndarray) -> np.ndarray:
    """Crea una copia inmutable del array usando bytes como respaldo.

    Usa un objeto bytes inmutable para garantizar que el array entregado
    no pueda modificarse, ni siquiera mediante setflags(write=True).
    """
    arr = np.ascontiguousarray(datos, dtype=DTYPE_TENSOR)
    bytes_inmutables = arr.tobytes()
    copia = np.frombuffer(bytes_inmutables, dtype=DTYPE_TENSOR)
    return copia.reshape(arr.shape)


# --- Estructuras de datos ---


@dataclass(frozen=True)
class ResultadoNpy:
    """Resultado del generador NPY del Bloque 2.4.

    Cuando la operación tiene éxito, los campos de datos están poblados
    y los campos de rechazo son None. Cuando hay rechazo, los campos de
    datos son None y los campos de rechazo contienen el código y motivo.
    """

    tensor: np.ndarray | None
    npy_bytes: bytes | None
    sha256_tensor: str | None
    sha256_npy: str | None
    forma: tuple[int, int] | None
    dtype: str | None
    orden_componentes: tuple[str, str, str] | None
    codigo_rechazo: str | None
    motivo_detalle: str | None


# --- Validación ---


def _validar_ventana(
    ventana: Ventana,
) -> tuple[str, str] | None:
    """Valida que la ventana cumpla el contrato del Bloque 2.4.

    Retorna None si la ventana es válida, o una tupla
    (codigo_rechazo, motivo_detalle) si hay un error. No realiza
    conversiones silenciosas de forma, tipo ni valores.
    """
    if ventana.npts != TAMANO_VENTANA:
        return (
            RECHAZO_FORMA_INCORRECTA,
            (
                f"npts incorrecto: {ventana.npts}, se esperaba "
                f"{TAMANO_VENTANA}"
            ),
        )

    datos: Mapping[str, np.ndarray] = ventana.datos_ventana

    for comp in ORDEN_COMPONENTES:
        if comp not in datos:
            return (
                RECHAZO_COMPONENTE_FALTANTE,
                f"Componente faltante en datos_ventana: {comp}",
            )

        arr = datos[comp]

        if arr.shape != (TAMANO_VENTANA,):
            return (
                RECHAZO_FORMA_INCORRECTA,
                (
                    f"Componente {comp}: forma incorrecta "
                    f"{arr.shape}, se esperaba {(TAMANO_VENTANA,)}"
                ),
            )

        if arr.dtype != DTYPE_TENSOR:
            return (
                RECHAZO_DTYPE_INCORRECTO,
                (
                    f"Componente {comp}: dtype incorrecto "
                    f"{arr.dtype}, se esperaba {DTYPE_TENSOR}"
                ),
            )

        if not bool(np.all(np.isfinite(arr))):
            return (
                RECHAZO_VALORES_NO_FINITOS,
                (
                    f"Componente {comp}: contiene valores no finitos "
                    f"(NaN o Inf)"
                ),
            )

    return None


# --- Generación ---


def generar_npy(
    resultado_ventana: ResultadoVentana,
) -> ResultadoNpy:
    """Genera el tensor NPY y sus hashes a partir de una ventana válida.

    Parámetros
    ----------
    resultado_ventana : ResultadoVentana
        Resultado válido del Bloque 2.3 con una ventana seleccionada.

    Retorna
    -------
    ResultadoNpy
        Estructura con el tensor, el contenido NPY serializado, ambos
        hashes SHA-256 y metadatos. Si la entrada representa un
        rechazo, se propaga el código y motivo de rechazo.
    """
    # Propagar rechazo del Bloque 2.3
    if resultado_ventana.ventana is None:
        return ResultadoNpy(
            tensor=None,
            npy_bytes=None,
            sha256_tensor=None,
            sha256_npy=None,
            forma=None,
            dtype=None,
            orden_componentes=None,
            codigo_rechazo=resultado_ventana.codigo_rechazo,
            motivo_detalle=resultado_ventana.motivo_detalle,
        )

    ventana = resultado_ventana.ventana

    # Validar estructura de la ventana
    validacion = _validar_ventana(ventana)
    if validacion is not None:
        codigo_rechazo, motivo_detalle = validacion
        return ResultadoNpy(
            tensor=None,
            npy_bytes=None,
            sha256_tensor=None,
            sha256_npy=None,
            forma=None,
            dtype=None,
            orden_componentes=None,
            codigo_rechazo=codigo_rechazo,
            motivo_detalle=motivo_detalle,
        )

    # Construir tensor (3000, 3) con orden Z, N, E
    datos_z = np.asarray(ventana.datos_ventana["Z"], dtype=np.float32)
    datos_n = np.asarray(ventana.datos_ventana["N"], dtype=np.float32)
    datos_e = np.asarray(ventana.datos_ventana["E"], dtype=np.float32)

    tensor = np.column_stack([datos_z, datos_n, datos_e])
    tensor = np.ascontiguousarray(tensor, dtype=DTYPE_TENSOR)

    # Verificar forma exacta del tensor construido
    if tensor.shape != (TAMANO_VENTANA, NUM_COMPONENTES):
        return ResultadoNpy(
            tensor=None,
            npy_bytes=None,
            sha256_tensor=None,
            sha256_npy=None,
            forma=None,
            dtype=None,
            orden_componentes=None,
            codigo_rechazo=RECHAZO_FORMA_INCORRECTA,
            motivo_detalle=(
                f"Forma del tensor incorrecta: {tensor.shape}, "
                f"se esperaba {(TAMANO_VENTANA, NUM_COMPONENTES)}"
            ),
        )

    # Proteger el tensor contra escritura
    tensor = _proteger_array(tensor)

    # Calcular hash del tensor (sin cabecera NPY)
    sha256_tensor = hashlib.sha256(
        tensor.tobytes(order="C")
    ).hexdigest()

    # Serializar a NPY en memoria
    buffer = io.BytesIO()
    np.save(buffer, tensor, allow_pickle=False)
    npy_bytes = buffer.getvalue()

    # Calcular hash del archivo NPY completo (con cabecera)
    sha256_npy = hashlib.sha256(npy_bytes).hexdigest()

    return ResultadoNpy(
        tensor=tensor,
        npy_bytes=npy_bytes,
        sha256_tensor=sha256_tensor,
        sha256_npy=sha256_npy,
        forma=tensor.shape,
        dtype=str(tensor.dtype),
        orden_componentes=ORDEN_COMPONENTES,
        codigo_rechazo=None,
        motivo_detalle=None,
    )
