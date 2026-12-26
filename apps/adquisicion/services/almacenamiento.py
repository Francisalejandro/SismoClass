"""Almacenamiento y publicación atómica para el Bloque 2.5 de SismoDetect.

Recibe un ResultadoNpy del Bloque 2.4 y almacena su archivo NPY de forma
segura, garantizando publicación atómica, integridad mediante SHA-256,
protección frente a colisiones y comportamiento correcto bajo concurrencia.

No utiliza ORM, modelos Django, migraciones ni inferencia CNN.
No descarga, lee MiniSEED, selecciona ventanas ni regenera NPY.
"""

from __future__ import annotations

import hashlib
import io
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from apps.adquisicion.services.generador_npy import (
    DTYPE_TENSOR,
    TAMANO_VENTANA,
    ResultadoNpy,
)

# --- Constantes ---

EXTENSION_NPY: str = ".npy"

# --- Códigos de rechazo propios del Bloque 2.5 ---

RECHAZO_ENTRADA_RECHAZADA: str = "RESULTADO_RECHAZADO"
RECHAZO_HASH_NPY_INCORRECTO: str = "HASH_NPY_INCORRECTO"
RECHAZO_HASH_TENSOR_INCORRECTO: str = "HASH_TENSOR_INCORRECTO"
RECHAZO_CONTENIDO_NPY_INVALIDO: str = "CONTENIDO_NPY_INVALIDO"
RECHAZO_FORMA_DTYPE_INCOMPATIBLE: str = "FORMA_DTYPE_INCOMPATIBLE"
RECHAZO_COLISION_DESTINO: str = "COLISION_DESTINO"
RECHAZO_ERROR_ESCRITURA: str = "ERROR_ESCRITURA"
RECHAZO_ERROR_PUBLICACION: str = "ERROR_PUBLICACION"
RECHAZO_ERROR_LIMPIEZA: str = "ERROR_LIMPIEZA"
RECHAZO_RUTA_FUERA_DIRECTORIO: str = "RUTA_FUERA_DIRECTORIO"


def _directorio_predeterminado() -> Path:
    """Directorio predeterminado de almacenamiento de adquisición.

    Sigue la convención del proyecto (BASE_DIR / "data" / "registros"),
    similar a LOG_DIR = BASE_DIR / "logs".
    """
    try:
        from django.conf import settings

        base_dir = getattr(settings, "BASE_DIR", None)
        if base_dir is not None:
            return Path(base_dir) / "data" / "registros"
    except Exception:
        pass
    return (
        Path(__file__).resolve().parent.parent.parent.parent
        / "data"
        / "registros"
    )


# --- Estructuras de datos ---


@dataclass(frozen=True)
class ResultadoAlmacenamiento:
    """Resultado del almacenamiento del Bloque 2.5.

    Cuando la operación tiene éxito, los campos de datos están poblados
    y los campos de rechazo son None. Cuando hay rechazo, los campos de
    datos son None y los campos de rechazo contienen el código y motivo.
    """

    ruta_archivo: Path | None
    sha256_npy: str | None
    sha256_tensor: str | None
    tamano_bytes: int | None
    creado: bool | None
    codigo_rechazo: str | None
    motivo_detalle: str | None


# --- Verificación de integridad ---


def _verificar_integridad(
    resultado: ResultadoNpy,
) -> tuple[str, str] | None:
    """Verifica la integridad del ResultadoNpy antes de almacenar.

    Retorna None si todo está correcto, o (codigo_rechazo, motivo) si
    falla alguna verificación. No modifica el resultado recibido.
    """
    # 1. npy_bytes contiene bytes válidos
    if resultado.npy_bytes is None or len(resultado.npy_bytes) == 0:
        return (
            RECHAZO_CONTENIDO_NPY_INVALIDO,
            "npy_bytes está vacío o es None",
        )

    # 2. SHA-256 de npy_bytes coincide con sha256_npy
    hash_npy_calculado = hashlib.sha256(resultado.npy_bytes).hexdigest()
    if hash_npy_calculado != resultado.sha256_npy:
        return (
            RECHAZO_HASH_NPY_INCORRECTO,
            (
                f"Hash NPY no coincide: calculado {hash_npy_calculado}, "
                f"esperado {resultado.sha256_npy}"
            ),
        )

    # 3. Tensor cumple el contrato
    if resultado.tensor is None:
        return (
            RECHAZO_CONTENIDO_NPY_INVALIDO,
            "El tensor es None",
        )

    if resultado.tensor.shape != (TAMANO_VENTANA, 3):
        return (
            RECHAZO_FORMA_DTYPE_INCOMPATIBLE,
            (
                f"Forma incorrecta: {resultado.tensor.shape}, "
                f"se esperaba {(TAMANO_VENTANA, 3)}"
            ),
        )

    if resultado.tensor.dtype != DTYPE_TENSOR:
        return (
            RECHAZO_FORMA_DTYPE_INCOMPATIBLE,
            (
                f"Dtype incorrecto: {resultado.tensor.dtype}, "
                f"se esperaba {DTYPE_TENSOR}"
            ),
        )

    if not bool(resultado.tensor.flags.c_contiguous):
        return (
            RECHAZO_FORMA_DTYPE_INCOMPATIBLE,
            "El tensor no es C-contiguo",
        )

    # 4. Hash del tensor coincide con SHA-256 de tobytes(order="C")
    hash_tensor_calculado = hashlib.sha256(
        resultado.tensor.tobytes(order="C")
    ).hexdigest()
    if hash_tensor_calculado != resultado.sha256_tensor:
        return (
            RECHAZO_HASH_TENSOR_INCORRECTO,
            (
                f"Hash del tensor no coincide: calculado {hash_tensor_calculado}, "
                f"esperado {resultado.sha256_tensor}"
            ),
        )

    # 5. Cargar los bytes con np.load y verificar forma, dtype y valores
    try:
        buffer = io.BytesIO(resultado.npy_bytes)
        cargado = np.load(buffer, allow_pickle=False)
    except Exception as exc:
        return (
            RECHAZO_CONTENIDO_NPY_INVALIDO,
            f"No se pudo cargar el NPY: {exc}",
        )

    if cargado.shape != (TAMANO_VENTANA, 3):
        return (
            RECHAZO_FORMA_DTYPE_INCOMPATIBLE,
            f"Forma del NPY cargado incorrecta: {cargado.shape}",
        )

    if cargado.dtype != np.float32:
        return (
            RECHAZO_FORMA_DTYPE_INCOMPATIBLE,
            f"Dtype del NPY cargado incorrecto: {cargado.dtype}",
        )

    if not np.array_equal(cargado, resultado.tensor):
        return (
            RECHAZO_CONTENIDO_NPY_INVALIDO,
            "Los valores del NPY cargado no coinciden con el tensor",
        )

    return None


# --- Utilidades de ruta ---


def _nombre_archivo(sha256_npy: str) -> str:
    """Nombre determinista basado en el hash del contenido NPY."""
    return f"{sha256_npy}{EXTENSION_NPY}"


def _ruta_segura(directorio: Path, nombre_archivo: str) -> Path:
    """Comprueba que la ruta final permanece dentro del directorio autorizado.

    No permite escapes mediante rutas manipuladas.
    """
    directorio_resuelto = directorio.resolve()
    destino = (directorio_resuelto / nombre_archivo).resolve()
    try:
        destino.relative_to(directorio_resuelto)
    except ValueError:
        raise ValueError(
            f"Ruta fuera del directorio autorizado: {destino}"
        )
    return destino


# --- Almacenamiento ---


def almacenar_npy(
    resultado_npy: ResultadoNpy,
    raiz: str | Path | None = None,
) -> ResultadoAlmacenamiento:
    """Almacena y publica de forma atómica un archivo NPY.

    Parámetros
    ----------
    resultado_npy : ResultadoNpy
        Resultado del Bloque 2.4 con el NPY y sus hashes.
    raiz : str | Path | None
        Directorio raíz de almacenamiento. Si es None, se usa el
        predeterminado del proyecto.

    Retorna
    -------
    ResultadoAlmacenamiento
        Resultado con la ruta del archivo publicado, hashes, tamaño y
        indicador de creación. Si hay rechazo, propaga código y motivo.
    """
    # Propagar rechazo del Bloque 2.4
    if resultado_npy.codigo_rechazo is not None:
        return ResultadoAlmacenamiento(
            ruta_archivo=None,
            sha256_npy=None,
            sha256_tensor=None,
            tamano_bytes=None,
            creado=None,
            codigo_rechazo=resultado_npy.codigo_rechazo,
            motivo_detalle=resultado_npy.motivo_detalle,
        )

    # Verificar integridad del contenido antes de almacenar
    validacion = _verificar_integridad(resultado_npy)
    if validacion is not None:
        codigo_rechazo, motivo_detalle = validacion
        return ResultadoAlmacenamiento(
            ruta_archivo=None,
            sha256_npy=None,
            sha256_tensor=None,
            tamano_bytes=None,
            creado=None,
            codigo_rechazo=codigo_rechazo,
            motivo_detalle=motivo_detalle,
        )

    # Determinar directorio de destino
    if raiz is None:
        directorio = _directorio_predeterminado()
    else:
        directorio = Path(raiz)

    directorio.mkdir(parents=True, exist_ok=True)

    # Nombre determinista basado en el hash del contenido
    sha256_npy = resultado_npy.sha256_npy
    assert sha256_npy is not None
    nombre_archivo = _nombre_archivo(sha256_npy)

    try:
        destino = _ruta_segura(directorio, nombre_archivo)
    except ValueError as exc:
        return ResultadoAlmacenamiento(
            ruta_archivo=None,
            sha256_npy=None,
            sha256_tensor=None,
            tamano_bytes=None,
            creado=None,
            codigo_rechazo=RECHAZO_RUTA_FUERA_DIRECTORIO,
            motivo_detalle=str(exc),
        )

    # Si el destino ya existe, verificar contenido (idempotencia)
    if destino.exists():
        try:
            destino_bytes = destino.read_bytes()
        except OSError as exc:
            return ResultadoAlmacenamiento(
                ruta_archivo=None,
                sha256_npy=None,
                sha256_tensor=None,
                tamano_bytes=None,
                creado=None,
                codigo_rechazo=RECHAZO_ERROR_ESCRITURA,
                motivo_detalle=f"No se pudo leer destino existente: {exc}",
            )

        hash_destino = hashlib.sha256(destino_bytes).hexdigest()
        if hash_destino == sha256_npy:
            # Idempotente: mismo contenido, devolver referencia existente
            return ResultadoAlmacenamiento(
                ruta_archivo=destino,
                sha256_npy=sha256_npy,
                sha256_tensor=resultado_npy.sha256_tensor,
                tamano_bytes=len(destino_bytes),
                creado=False,
                codigo_rechazo=None,
                motivo_detalle=None,
            )
        else:
            # Colisión: contenido diferente, no sobrescribir
            return ResultadoAlmacenamiento(
                ruta_archivo=None,
                sha256_npy=None,
                sha256_tensor=None,
                tamano_bytes=None,
                creado=None,
                codigo_rechazo=RECHAZO_COLISION_DESTINO,
                motivo_detalle=(
                    f"El destino ya existe con contenido diferente: {destino}"
                ),
            )

    # Escritura temporal en el mismo directorio (mismo sistema de archivos)
    temp_path: Path | None = None
    try:
        fd, temp_path_str = tempfile.mkstemp(
            dir=str(directorio),
            prefix=f".{sha256_npy[:16]}.",
            suffix=".tmp",
        )
        temp_path = Path(temp_path_str)

        # Escribir todos los bytes NPY
        with os.fdopen(fd, "wb") as f:
            f.write(resultado_npy.npy_bytes)
            f.flush()
            os.fsync(f.fileno())

        # Verificar que el temporal contiene exactamente los bytes esperados
        temp_bytes = temp_path.read_bytes()
        if temp_bytes != resultado_npy.npy_bytes:
            raise OSError(
                "El archivo temporal no contiene los bytes esperados"
            )

        hash_temp = hashlib.sha256(temp_bytes).hexdigest()
        if hash_temp != sha256_npy:
            raise OSError(
                f"Hash del temporal no coincide: {hash_temp} != {sha256_npy}"
            )

        # Publicación atómica y exclusiva mediante enlace duro (os.link).
        # os.link falla con FileExistsError si el destino ya existe, lo que
        # garantiza que nunca se sobrescribe un archivo publicado por otra
        # operación.
        try:
            os.link(str(temp_path), str(destino))
        except FileExistsError:
            # Otro proceso publicó entre nuestra comprobación y el enlace.
            if destino.exists():
                destino_bytes = destino.read_bytes()
                hash_destino = hashlib.sha256(destino_bytes).hexdigest()
                if hash_destino == sha256_npy:
                    # Otro proceso publicó el mismo contenido: idempotente
                    temp_path.unlink(missing_ok=True)
                    return ResultadoAlmacenamiento(
                        ruta_archivo=destino,
                        sha256_npy=sha256_npy,
                        sha256_tensor=resultado_npy.sha256_tensor,
                        tamano_bytes=len(destino_bytes),
                        creado=False,
                        codigo_rechazo=None,
                        motivo_detalle=None,
                    )
                else:
                    # Colisión con contenido diferente
                    temp_path.unlink(missing_ok=True)
                    return ResultadoAlmacenamiento(
                        ruta_archivo=None,
                        sha256_npy=None,
                        sha256_tensor=None,
                        tamano_bytes=None,
                        creado=None,
                        codigo_rechazo=RECHAZO_COLISION_DESTINO,
                        motivo_detalle=(
                            f"Colisión durante publicación: {destino}"
                        ),
                    )
            raise OSError(
                f"Fallo en publicación atómica: destino inesperado {destino}"
            )
        except OSError as exc:
            raise OSError(f"Fallo en publicación atómica: {exc}")

        # Publicación exitosa: eliminar temporal
        temp_path_unlink_error: OSError | None = None
        try:
            temp_path.unlink(missing_ok=True)
        except OSError as exc:
            temp_path_unlink_error = exc

        if temp_path_unlink_error is not None:
            return ResultadoAlmacenamiento(
                ruta_archivo=destino,
                sha256_npy=sha256_npy,
                sha256_tensor=resultado_npy.sha256_tensor,
                tamano_bytes=len(resultado_npy.npy_bytes),
                creado=True,
                codigo_rechazo=RECHAZO_ERROR_LIMPIEZA,
                motivo_detalle=(
                    f"Archivo publicado pero falló limpieza del temporal: "
                    f"{temp_path_unlink_error}"
                ),
            )

        return ResultadoAlmacenamiento(
            ruta_archivo=destino,
            sha256_npy=sha256_npy,
            sha256_tensor=resultado_npy.sha256_tensor,
            tamano_bytes=len(resultado_npy.npy_bytes),
            creado=True,
            codigo_rechazo=None,
            motivo_detalle=None,
        )

    except OSError as exc:
        # Error de escritura o publicación: limpiar temporal si existe
        if temp_path is not None:
            try:
                temp_path.unlink(missing_ok=True)
            except OSError:
                pass
        return ResultadoAlmacenamiento(
            ruta_archivo=None,
            sha256_npy=None,
            sha256_tensor=None,
            tamano_bytes=None,
            creado=None,
            codigo_rechazo=RECHAZO_ERROR_ESCRITURA,
            motivo_detalle=str(exc),
        )
