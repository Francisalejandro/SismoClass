"""Pipeline de inferencia CNN V1 congelada de SismoDetect.

Este módulo orquesta, sin depender de Django:

1. Validación de los hashes esperados recibidos de una fuente de confianza.
2. Lectura única del NPY crudo y verificación de sus dos SHA-256.
3. Validación estricta del formato NPY y del array crudo.
4. Preprocesamiento exclusivo mediante ``ia.procesamiento.preprocesamiento``.
5. Inferencia mediante el gestor y el adaptador congelados de CNN V1.
6. Aplicación del umbral congelado sin calibrar ni redondear el score.
7. Conservación verificada del tensor final en un NPY independiente.

La verificación de integridad del NPY crudo siempre ocurre antes de cargar el
modelo y antes de ejecutar ``predict``. Los errores del preprocesamiento y del
gestor/adaptador se propagan explícitamente sin ser ocultados.
"""

from __future__ import annotations

import hashlib
import io
import os
import re
import stat
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ia.gestor_modelos.gestor import ModeloCNNV1
from ia.modelos.cnn_v1 import UMBRAL_CONGELADO, VERSION_CNN_V1
from ia.procesamiento.preprocesamiento import (
    DTYPE_ENTRADA_ESPERADO,
    FORMA_ENTRADA_ESPERADA,
    pipeline_completo,
    verificar_orden_zne,
)

CLAVES_HASHES_ESPERADOS: frozenset[str] = frozenset(
    {"sha256_npy_array", "sha256_npy_file"}
)
_PATRON_SHA256 = re.compile(r"[0-9a-f]{64}")

CLASE_SISMO = "SISMO"
CLASE_RUIDO = "RUIDO"
CANALES_ORDEN_CONTRATO = "ZNE"
ESTADO_COMPLETADO = "COMPLETADO"
DTYPE_RESULTADO = "float32"
ADVERTENCIA_SCORE = (
    "La puntuación sigmoide no es una probabilidad calibrada."
)


class ErrorInferencia(Exception):
    """Error base del pipeline de inferencia CNN V1."""


class ErrorIntegridadNPY(ErrorInferencia, ValueError):
    """El NPY crudo o sus hashes no cumplen el contrato de integridad."""

    codigo = "ERROR_INTEGRIDAD_NPY"


class ErrorRutaSalidaInvalida(ErrorInferencia, ValueError):
    """La ruta del NPY final falta, es inválida o colisiona con la entrada."""


class ErrorDestinoExistente(ErrorRutaSalidaInvalida):
    """La ruta del NPY final ya existe y no se permite sobrescribirla."""

    codigo = "ERROR_DESTINO_EXISTENTE"


@dataclass(frozen=True)
class ResultadoInferencia:
    """Resultado estructurado e independiente de Django de la inferencia."""

    score: float
    umbral: float
    clase: str
    modelo_version: str

    sha256_npy_array: str
    sha256_npy_file: str

    sha256_npy_array_entrada: str
    sha256_npy_file_entrada: str

    canales_orden: str
    estado_ejecucion: str

    archivo_npy: str
    forma: tuple[int, int]
    dtype: str
    score_calibrado: bool
    advertencia_score: str


def _validar_hashes_esperados(hashes_esperados: Any) -> dict[str, str]:
    if not isinstance(hashes_esperados, Mapping):
        raise ErrorIntegridadNPY(
            "Los hashes esperados deben ser un mapeo con las claves "
            "'sha256_npy_array' y 'sha256_npy_file'."
        )

    try:
        claves = set(hashes_esperados.keys())
    except Exception as exc:
        raise ErrorIntegridadNPY(
            f"No se pudieron leer las claves de los hashes esperados: {exc}"
        ) from exc

    if claves != CLAVES_HASHES_ESPERADOS:
        faltantes = sorted(CLAVES_HASHES_ESPERADOS - claves)
        inesperadas = sorted(repr(clave) for clave in claves - CLAVES_HASHES_ESPERADOS)
        raise ErrorIntegridadNPY(
            "Los hashes esperados deben contener exactamente las claves "
            f"{sorted(CLAVES_HASHES_ESPERADOS)}. Faltantes={faltantes}, "
            f"inesperadas={inesperadas}."
        )

    validados: dict[str, str] = {}
    for clave in ("sha256_npy_array", "sha256_npy_file"):
        valor = hashes_esperados[clave]
        if not isinstance(valor, str) or _PATRON_SHA256.fullmatch(valor) is None:
            raise ErrorIntegridadNPY(
                f"El hash esperado '{clave}' debe ser una cadena hexadecimal "
                "SHA-256 de 64 caracteres en minúscula."
            )
        validados[clave] = valor
    return validados


def _convertir_ruta_entrada(ruta_npy_crudo: Any) -> Path:
    if not isinstance(ruta_npy_crudo, (str, os.PathLike)):
        raise ErrorIntegridadNPY(
            "La ruta del NPY crudo debe ser una cadena o un PathLike."
        )
    try:
        return Path(ruta_npy_crudo)
    except (TypeError, ValueError) as exc:
        raise ErrorIntegridadNPY(
            f"La ruta del NPY crudo no es válida: {exc}"
        ) from exc


def _leer_bytes_crudos(ruta: Path) -> bytes:
    try:
        if ruta.is_dir():
            raise ErrorIntegridadNPY(
                f"La ruta del NPY crudo es un directorio: {ruta}"
            )
        with ruta.open("rb") as archivo:
            datos = archivo.read()
    except ErrorIntegridadNPY:
        raise
    except OSError as exc:
        raise ErrorIntegridadNPY(
            f"No se pudo leer el archivo NPY crudo '{ruta}': {exc}"
        ) from exc

    if not datos:
        raise ErrorIntegridadNPY(
            f"El archivo NPY crudo está vacío: {ruta}"
        )
    return datos


def _validar_cabecera_npy(raw: bytes, error_clase: type[Exception], descripcion: str) -> None:
    flujo = io.BytesIO(raw)
    try:
        version = np.lib.format.read_magic(flujo)
        if version == (1, 0):
            forma, fortran_order, dtype = (
                np.lib.format.read_array_header_1_0(flujo)
            )
        elif version == (2, 0):
            forma, fortran_order, dtype = (
                np.lib.format.read_array_header_2_0(flujo)
            )
        else:
            raise error_clase(
                f"Versión de formato NPY no soportada en {descripcion}: "
                f"{version!r}. Solo se admiten los formatos NPY 1.0 y 2.0."
            )
    except Exception as exc:
        if isinstance(exc, error_clase):
            raise
        raise error_clase(
            f"Cabecera NPY inválida en {descripcion}: {exc}"
        ) from exc

    if forma != FORMA_ENTRADA_ESPERADA:
        raise error_clase(
            f"Forma incompatible en {descripcion}: se esperaba "
            f"{FORMA_ENTRADA_ESPERADA} y se encontró {forma}."
        )
    if fortran_order is not False:
        raise error_clase(
            f"Disposición incompatible en {descripcion}: se esperaba "
            "fortran_order=False (C-order)."
        )
    if dtype != DTYPE_ENTRADA_ESPERADO:
        raise error_clase(
            f"Dtype incompatible en {descripcion}: se esperaba float32 "
            f"little-endian (<f4) y se encontró {dtype.str!r}."
        )

    bytes_datos = int(np.prod(forma, dtype=np.int64)) * dtype.itemsize
    if len(raw) != flujo.tell() + bytes_datos:
        raise error_clase(
            f"Tamaño incompatible en {descripcion}: se esperaban "
            f"{flujo.tell() + bytes_datos} bytes y se encontraron "
            f"{len(raw)}."
        )


def _decodificar_y_validar_npy(
    raw: bytes,
    *,
    error_clase: type[Exception] = ErrorIntegridadNPY,
    descripcion: str = "el NPY crudo",
) -> np.ndarray:
    _validar_cabecera_npy(raw, error_clase, descripcion)

    try:
        with io.BytesIO(raw) as flujo:
            arreglo = np.load(flujo, allow_pickle=False)
    except Exception as exc:
        if isinstance(exc, error_clase):
            raise
        raise error_clase(
            f"No se pudo interpretar {descripcion} como NPY válido: {exc}"
        ) from exc

    if type(arreglo) is not np.ndarray:
        raise error_clase(
            f"{descripcion.capitalize()} no contiene un array NumPy válido."
        )
    if arreglo.shape != FORMA_ENTRADA_ESPERADA:
        raise error_clase(
            f"Forma incompatible en {descripcion}: se esperaba "
            f"{FORMA_ENTRADA_ESPERADA} y se encontró {arreglo.shape}."
        )
    if arreglo.dtype != DTYPE_ENTRADA_ESPERADO:
        raise error_clase(
            f"Dtype incompatible en {descripcion}: se esperaba float32 "
            f"little-endian (<f4) y se encontró {arreglo.dtype.str!r}."
        )
    if not arreglo.flags.c_contiguous:
        raise error_clase(
            f"Disposición incompatible en {descripcion}: el array debe ser "
            "C-contiguo."
        )
    if not np.isfinite(arreglo).all():
        raise error_clase(
            f"Datos incompatibles en {descripcion}: contiene valores NaN o Inf."
        )
    return arreglo


def _sha256_bytes(datos: bytes) -> str:
    return hashlib.sha256(datos).hexdigest()


def _sha256_array(arreglo: np.ndarray) -> str:
    return hashlib.sha256(arreglo.tobytes(order="C")).hexdigest()


def _comparar_hashes(
    hashes_esperados: dict[str, str],
    sha256_array_entrada: str,
    sha256_file_entrada: str,
) -> None:
    if sha256_file_entrada != hashes_esperados["sha256_npy_file"]:
        raise ErrorIntegridadNPY(
            "El hash 'sha256_npy_file' del NPY crudo no coincide: "
            f"esperado={hashes_esperados['sha256_npy_file']}, "
            f"real={sha256_file_entrada}."
        )
    if sha256_array_entrada != hashes_esperados["sha256_npy_array"]:
        raise ErrorIntegridadNPY(
            "El hash 'sha256_npy_array' del NPY crudo no coincide: "
            f"esperado={hashes_esperados['sha256_npy_array']}, "
            f"real={sha256_array_entrada}."
        )


def _verificar_no_colision(ruta_entrada: Path, ruta_salida: Path) -> None:
    try:
        entrada_resuelta = ruta_entrada.resolve(strict=False)
        salida_resuelta = ruta_salida.resolve(strict=False)
    except (OSError, RuntimeError) as exc:
        raise ErrorRutaSalidaInvalida(
            f"No se pudo resolver la ruta de salida '{ruta_salida}': {exc}"
        ) from exc

    if entrada_resuelta == salida_resuelta:
        raise ErrorRutaSalidaInvalida(
            "La ruta del tensor de salida no puede coincidir con la ruta "
            f"del NPY crudo de entrada: {ruta_salida}"
        )

    try:
        if (
            ruta_entrada.exists()
            and ruta_salida.exists()
            and os.path.samefile(ruta_entrada, ruta_salida)
        ):
            raise ErrorRutaSalidaInvalida(
                "La ruta del tensor de salida apunta al mismo archivo que "
                f"el NPY crudo de entrada: {ruta_salida}"
            )
    except ErrorRutaSalidaInvalida:
        raise
    except OSError:
        # La comprobación por rutas resueltas sigue siendo la garantía base.
        pass


def _es_enlace_o_union(ruta: Path) -> bool:
    try:
        if ruta.is_symlink():
            return True
        es_junction = getattr(ruta, "is_junction", None)
        if callable(es_junction) and es_junction():
            return True
    except OSError as exc:
        raise ErrorRutaSalidaInvalida(
            f"No se pudo comprobar si la ruta es un enlace: {ruta}: {exc}"
        ) from exc
    return False


def _comprobar_destino_ausente(ruta_salida: Path) -> None:
    try:
        os.lstat(ruta_salida)
    except (FileNotFoundError, NotADirectoryError):
        return
    except OSError as exc:
        raise ErrorRutaSalidaInvalida(
            "No se pudo comprobar si la ruta del tensor de salida existe "
            f"'{ruta_salida}': {exc}"
        ) from exc
    raise ErrorDestinoExistente(
        "La ruta del tensor de salida ya existe y no se permite "
        f"sobrescribirla: {ruta_salida}"
    )


def _validar_ruta_salida(ruta_entrada: Path, ruta_salida: Any) -> Path:
    if ruta_salida is None:
        raise ErrorRutaSalidaInvalida(
            "Debe proporcionar 'ruta_npy_tensor_salida' para conservar el "
            "tensor final en un NPY independiente."
        )
    if not isinstance(ruta_salida, (str, os.PathLike)):
        raise ErrorRutaSalidaInvalida(
            "La ruta del tensor de salida debe ser una cadena o un PathLike."
        )
    try:
        ruta = Path(ruta_salida)
    except (TypeError, ValueError) as exc:
        raise ErrorRutaSalidaInvalida(
            f"La ruta del tensor de salida no es válida: {exc}"
        ) from exc

    if str(ruta_salida) == "":
        raise ErrorRutaSalidaInvalida(
            "La ruta del tensor de salida no puede estar vacía."
        )
    if _es_enlace_o_union(ruta.parent):
        raise ErrorRutaSalidaInvalida(
            "El directorio padre de la ruta del tensor de salida es un enlace "
            "simbólico o unión y no se permite publicar a través de él: "
            f"{ruta.parent}"
        )
    if not ruta.parent.is_dir():
        raise ErrorRutaSalidaInvalida(
            "El directorio padre de la ruta del tensor de salida no existe: "
            f"{ruta.parent}"
        )
    _verificar_no_colision(ruta_entrada, ruta)
    _comprobar_destino_ausente(ruta)
    return ruta


def _validar_tensor_preprocesado(tensor: Any) -> np.ndarray:
    if type(tensor) is not np.ndarray:
        raise ErrorInferencia(
            "El preprocesamiento no devolvió un numpy.ndarray."
        )
    if tensor.shape != FORMA_ENTRADA_ESPERADA:
        raise ErrorInferencia(
            "El tensor preprocesado tiene forma incompatible: "
            f"se esperaba {FORMA_ENTRADA_ESPERADA} y se recibió {tensor.shape}."
        )
    if tensor.dtype != DTYPE_ENTRADA_ESPERADO:
        raise ErrorInferencia(
            "El tensor preprocesado tiene dtype incompatible: se esperaba "
            f"float32 little-endian (<f4) y se recibió {tensor.dtype.str!r}."
        )
    if not tensor.flags.c_contiguous:
        raise ErrorInferencia(
            "El tensor preprocesado debe ser C-contiguo."
        )
    if not np.isfinite(tensor).all():
        raise ErrorInferencia(
            "El tensor preprocesado contiene valores NaN o Inf."
        )
    return tensor


def _extraer_score(salida: Any) -> float:
    try:
        arreglo = np.asarray(salida)
    except Exception as exc:
        raise ErrorInferencia(
            f"No se pudo interpretar la salida del modelo: {exc}"
        ) from exc

    if arreglo.shape != (1, 1):
        raise ErrorInferencia(
            "La salida del modelo debe tener forma (1, 1); se recibió "
            f"{arreglo.shape}."
        )
    try:
        score = float(arreglo[0, 0])
    except (TypeError, ValueError) as exc:
        raise ErrorInferencia(
            f"El score del modelo no es un valor numérico válido: {exc}"
        ) from exc
    if not np.isfinite(score):
        raise ErrorInferencia("El score del modelo no es finito.")
    return score


def _identidad_basica(estado: os.stat_result) -> tuple[int, int]:
    return (int(estado.st_dev), int(estado.st_ino))


def _identidad_completa(
    estado: os.stat_result,
) -> tuple[int, int, int, int]:
    return (
        int(estado.st_dev),
        int(estado.st_ino),
        int(estado.st_size),
        int(estado.st_mtime_ns),
    )


def _escribir_tensor_en_temporal(
    archivo: Any,
    tensor: np.ndarray,
) -> None:
    np.save(archivo, tensor, allow_pickle=False)
    archivo.flush()
    os.fsync(archivo.fileno())


def _leer_bytes_temporales(archivo: Any) -> bytes:
    try:
        archivo.seek(0)
        return archivo.read()
    except OSError as exc:
        raise ErrorInferencia(
            "No se pudo releer el NPY final escrito para verificarlo: "
            f"{exc}"
        ) from exc


def _verificar_igualdad_tensor(
    arreglo_final: np.ndarray,
    tensor: np.ndarray,
) -> None:
    if (
        not np.array_equal(arreglo_final, tensor)
        or arreglo_final.tobytes(order="C") != tensor.tobytes(order="C")
    ):
        raise ErrorInferencia(
            "El tensor releído del NPY final no coincide con el tensor "
            "entregado a la CNN."
        )


def _calcular_hashes_finales(
    arreglo_final: np.ndarray,
    datos_finales: bytes,
) -> tuple[str, str]:
    return (
        _sha256_array(arreglo_final),
        _sha256_bytes(datos_finales),
    )


def _verificar_identidad_temporal(
    ruta_temporal: Path,
    identidad_esperada: tuple[int, int, int, int],
) -> None:
    try:
        estado = os.lstat(ruta_temporal)
    except OSError as exc:
        raise ErrorInferencia(
            "No se pudo revalidar el archivo temporal antes de publicarlo: "
            f"{exc}"
        ) from exc
    if not stat.S_ISREG(estado.st_mode):
        raise ErrorInferencia(
            "El archivo temporal dejó de ser un archivo regular antes de "
            "la publicación."
        )
    if _identidad_completa(estado) != identidad_esperada:
        raise ErrorInferencia(
            "El archivo temporal fue sustituido o modificado antes de la "
            "publicación."
        )


def _publicar_exclusivo(ruta_temporal: Path, ruta_salida: Path) -> None:
    if os.name == "nt":
        # En Windows os.rename no reemplaza el destino: falla si ya existe.
        try:
            os.rename(ruta_temporal, ruta_salida)
        except FileExistsError as exc:
            raise ErrorDestinoExistente(
                "La ruta del tensor de salida ya existe y no se permite "
                f"sobrescribirla: {ruta_salida}"
            ) from exc
        except OSError as exc:
            if os.path.lexists(ruta_salida):
                raise ErrorDestinoExistente(
                    "La ruta del tensor de salida ya existe y no se permite "
                    f"sobrescribirla: {ruta_salida}"
                ) from exc
            raise ErrorInferencia(
                f"No se pudo publicar el NPY final en '{ruta_salida}': {exc}"
            ) from exc
        return

    # En POSIX os.rename reemplaza el destino. os.link crea el nombre final
    # de forma atómica y exclusiva, fallando si el destino ya existe.
    try:
        os.link(ruta_temporal, ruta_salida, follow_symlinks=False)
    except FileExistsError as exc:
        raise ErrorDestinoExistente(
            "La ruta del tensor de salida ya existe y no se permite "
            f"sobrescribirla: {ruta_salida}"
        ) from exc
    except OSError as exc:
        if os.path.lexists(ruta_salida):
            raise ErrorDestinoExistente(
                "La ruta del tensor de salida ya existe y no se permite "
                f"sobrescribirla: {ruta_salida}"
            ) from exc
        raise ErrorInferencia(
            f"No se pudo publicar el NPY final en '{ruta_salida}': {exc}"
        ) from exc
    try:
        os.unlink(ruta_temporal)
    except FileNotFoundError:
        pass
    except OSError as exc:
        raise ErrorInferencia(
            "El NPY final quedó publicado, pero no se pudo retirar el archivo "
            f"temporal '{ruta_temporal}': {exc}"
        ) from exc


def _sincronizar_directorio(ruta_directorio: Path) -> None:
    if os.name == "nt":
        # Python estándar no expone fsync de directorios en Windows.
        return
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
    try:
        descriptor = os.open(str(ruta_directorio), flags)
    except OSError:
        return
    try:
        os.fsync(descriptor)
    except OSError:
        pass
    finally:
        try:
            os.close(descriptor)
        except OSError:
            pass


def _anotar_error_limpieza(
    error_original: BaseException,
    mensaje: str,
) -> None:
    agregar_nota = getattr(error_original, "add_note", None)
    if callable(agregar_nota):
        agregar_nota(mensaje)


def _limpiar_temporal(
    ruta_temporal: Path,
    identidad_archivo: tuple[int, int] | None,
    error_original: BaseException,
) -> None:
    try:
        estado = os.lstat(ruta_temporal)
    except FileNotFoundError:
        return
    except OSError as exc:
        _anotar_error_limpieza(
            error_original,
            "No se pudo comprobar el temporal antes de eliminarlo "
            f"'{ruta_temporal}': {exc}",
        )
        return

    if (
        identidad_archivo is not None
        and _identidad_basica(estado) != identidad_archivo
    ):
        _anotar_error_limpieza(
            error_original,
            "No se eliminó el temporal porque su identidad cambió y ya no "
            f"pertenece a esta ejecución: {ruta_temporal}",
        )
        return
    if not stat.S_ISREG(estado.st_mode):
        _anotar_error_limpieza(
            error_original,
            "No se eliminó el temporal porque dejó de ser un archivo "
            f"regular: {ruta_temporal}",
        )
        return

    try:
        os.unlink(ruta_temporal)
    except FileNotFoundError:
        return
    except OSError as exc:
        _anotar_error_limpieza(
            error_original,
            f"No se pudo eliminar el temporal '{ruta_temporal}': {exc}",
        )


def _guardar_tensor_y_verificar(
    tensor: np.ndarray,
    ruta_salida: Path,
    ruta_entrada: Path,
) -> tuple[str, str]:
    _verificar_no_colision(ruta_entrada, ruta_salida)
    _comprobar_destino_ausente(ruta_salida)

    descriptor: int | None = None
    ruta_temporal: Path | None = None
    identidad_archivo: tuple[int, int] | None = None
    identidad_temporal: tuple[int, int, int, int] | None = None
    publicacion_exitosa = False

    try:
        descriptor, nombre_temporal = tempfile.mkstemp(
            prefix=f".{ruta_salida.name}.",
            suffix=".tmp",
            dir=str(ruta_salida.parent),
        )
        ruta_temporal = Path(nombre_temporal)
        identidad_archivo = _identidad_basica(os.fstat(descriptor))

        archivo = os.fdopen(descriptor, "w+b")
        descriptor = None
        with archivo:
            _escribir_tensor_en_temporal(archivo, tensor)
            identidad_temporal = _identidad_completa(
                os.fstat(archivo.fileno())
            )
            datos_finales = _leer_bytes_temporales(archivo)

        arreglo_final = _decodificar_y_validar_npy(
            datos_finales,
            error_clase=ErrorInferencia,
            descripcion="el NPY final",
        )
        _verificar_igualdad_tensor(arreglo_final, tensor)
        sha256_array_final, sha256_file_final = _calcular_hashes_finales(
            arreglo_final,
            datos_finales,
        )

        _verificar_no_colision(ruta_entrada, ruta_salida)
        _comprobar_destino_ausente(ruta_salida)
        if identidad_temporal is None:  # pragma: no cover - defensivo
            raise ErrorInferencia(
                "No se registró la identidad del archivo temporal."
            )
        _verificar_identidad_temporal(ruta_temporal, identidad_temporal)
        _publicar_exclusivo(ruta_temporal, ruta_salida)
        publicacion_exitosa = True
        _sincronizar_directorio(ruta_salida.parent)
        return sha256_array_final, sha256_file_final
    except BaseException as exc:
        if descriptor is not None:
            try:
                os.close(descriptor)
            except OSError as exc_cierre:
                _anotar_error_limpieza(
                    exc,
                    "No se pudo cerrar el descriptor del temporal: "
                    f"{exc_cierre}",
                )
        if ruta_temporal is not None and not publicacion_exitosa:
            _limpiar_temporal(ruta_temporal, identidad_archivo, exc)
        raise


class InferenciaPipeline:
    """Orquestador de inferencia CNN V1 sobre un NPY crudo validado."""

    @staticmethod
    def ejecutar(
        ruta_npy_crudo: str | os.PathLike[str],
        hashes_esperados: Mapping[str, str],
        *,
        canales_orden: Any = None,
        ruta_npy_tensor_salida: str | os.PathLike[str] | None = None,
    ) -> ResultadoInferencia:
        """Ejecuta la inferencia completa y devuelve ``ResultadoInferencia``."""

        hashes = _validar_hashes_esperados(hashes_esperados)

        ruta_entrada = _convertir_ruta_entrada(ruta_npy_crudo)
        datos_entrada = _leer_bytes_crudos(ruta_entrada)
        sha256_file_entrada = _sha256_bytes(datos_entrada)

        arreglo_entrada = _decodificar_y_validar_npy(datos_entrada)
        sha256_array_entrada = _sha256_array(arreglo_entrada)

        _comparar_hashes(
            hashes,
            sha256_array_entrada,
            sha256_file_entrada,
        )
        verificar_orden_zne(canales_orden)
        ruta_salida = _validar_ruta_salida(
            ruta_entrada, ruta_npy_tensor_salida
        )

        tensor = _validar_tensor_preprocesado(
            pipeline_completo(arreglo_entrada, canales_orden=canales_orden)
        )

        modelo = ModeloCNNV1.obtener_instancia()
        adaptador = getattr(modelo, "adaptador", None)
        if adaptador is not None and callable(
            getattr(adaptador, "predecir", None)
        ):
            salida = adaptador.predecir(tensor)
        else:
            salida = modelo.predecir(tensor)

        score = _extraer_score(salida)
        clase = (
            CLASE_SISMO if score >= UMBRAL_CONGELADO else CLASE_RUIDO
        )

        sha256_array_final, sha256_file_final = (
            _guardar_tensor_y_verificar(tensor, ruta_salida, ruta_entrada)
        )

        return ResultadoInferencia(
            score=score,
            umbral=UMBRAL_CONGELADO,
            clase=clase,
            modelo_version=VERSION_CNN_V1,
            sha256_npy_array=sha256_array_final,
            sha256_npy_file=sha256_file_final,
            sha256_npy_array_entrada=sha256_array_entrada,
            sha256_npy_file_entrada=sha256_file_entrada,
            canales_orden=CANALES_ORDEN_CONTRATO,
            estado_ejecucion=ESTADO_COMPLETADO,
            archivo_npy=str(ruta_salida),
            forma=FORMA_ENTRADA_ESPERADA,
            dtype=DTYPE_RESULTADO,
            score_calibrado=False,
            advertencia_score=ADVERTENCIA_SCORE,
        )
