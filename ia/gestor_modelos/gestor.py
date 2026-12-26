"""Gestor del modelo CNN V1 congelado de SismoDetect.

La carga es perezosa: importar este módulo no carga Keras, TensorFlow ni el
modelo. La primera solicitud a ``ModeloCNNV1`` verifica la integridad de los
seis artefactos congelados, valida la correspondencia con CNN V1 y carga el
modelo una única vez de forma thread-safe.
"""

from __future__ import annotations

import hashlib
import json
import threading
from pathlib import Path
from typing import Any, ClassVar, Self

from ia.modelos.cnn_v1 import (
    NOMBRE_ARCHIVO_MODELO,
    VERSION_CNN_V1,
    CNNV1Adapter,
    ErrorCNNV1,
    ModeloIncompatibleError,
    cargar_metadatos_umbral,
)

DIRECTORIO_ARTEFACTOS = Path(__file__).resolve().parent.parent / "pesos" / "cnn_v1"

NOMBRE_INVENTARIO = "inventario_sha256.json"
NOMBRE_MODELO = NOMBRE_ARCHIVO_MODELO
NOMBRE_ESTADISTICAS = "estadisticas_normalizacion.npz"
NOMBRE_MANIFIESTO = "manifiesto_preprocesamiento.json"
NOMBRE_SELECCION_UMBRAL = "seleccion_umbral_v1.json"
NOMBRE_CONFIGURACION = "configuracion_entrenamiento.json"
NOMBRE_INFORME = "INFORME_FINAL_CNN_V1.md"

ARTEFACTOS_ESPERADOS: tuple[str, ...] = (
    NOMBRE_MODELO,
    NOMBRE_ESTADISTICAS,
    NOMBRE_MANIFIESTO,
    NOMBRE_SELECCION_UMBRAL,
    NOMBRE_CONFIGURACION,
    NOMBRE_INFORME,
)


class ErrorGestorModelos(ErrorCNNV1):
    """Error base del gestor de modelos."""


class ArtefactoNoEncontradoError(ErrorGestorModelos, FileNotFoundError):
    """Falta un artefacto congelado o el directorio de artefactos."""


class HashIncoherenteError(ErrorGestorModelos, ValueError):
    """El tamaño o el SHA-256 de un artefacto no coincide con el inventario."""


class InventarioInvalidoError(ErrorGestorModelos, ValueError):
    """El inventario de hashes está ausente, mal formado o incompleto."""


class ErrorCargaModelo(ErrorGestorModelos, RuntimeError):
    """No se pudo cargar el modelo con TensorFlow/Keras."""


def _sha256_archivo(ruta: Path) -> tuple[str, int]:
    digest = hashlib.sha256()
    total = 0
    with ruta.open("rb") as archivo:
        for bloque in iter(lambda: archivo.read(1024 * 1024), b""):
            digest.update(bloque)
            total += len(bloque)
    return digest.hexdigest(), total


def _leer_json(ruta: Path) -> Any:
    if not ruta.is_file():
        raise ArtefactoNoEncontradoError(f"No se encontró el artefacto requerido: {ruta}")
    try:
        with ruta.open("r", encoding="utf-8") as archivo:
            return json.load(archivo)
    except (OSError, json.JSONDecodeError) as exc:
        raise InventarioInvalidoError(
            f"No se pudo interpretar el JSON del artefacto '{ruta}': {exc}"
        ) from exc


def verificar_artefactos(
    directorio_artefactos: str | Path | None = None,
) -> dict[str, str]:
    """Verifica los seis artefactos congelados contra ``inventario_sha256.json``.

    Devuelve un diccionario ``{nombre_archivo: sha256_real}``. No carga el
    modelo ni modifica archivos. Falla de forma explícita ante archivos
    ausentes, inventario inválido, tamaño inesperado o hash incorrecto.
    """

    directorio = (
        Path(directorio_artefactos)
        if directorio_artefactos is not None
        else DIRECTORIO_ARTEFACTOS
    )
    if not directorio.is_dir():
        raise ArtefactoNoEncontradoError(
            f"No se encontró el directorio de artefactos CNN V1: {directorio}"
        )

    ruta_inventario = directorio / NOMBRE_INVENTARIO
    if not ruta_inventario.is_file():
        raise ArtefactoNoEncontradoError(
            f"No se encontró el inventario SHA-256: {ruta_inventario}"
        )
    try:
        with ruta_inventario.open("r", encoding="utf-8") as archivo:
            inventario = json.load(archivo)
    except (OSError, json.JSONDecodeError) as exc:
        raise InventarioInvalidoError(
            f"No se pudo interpretar el inventario '{ruta_inventario}': {exc}"
        ) from exc

    if not isinstance(inventario, dict):
        raise InventarioInvalidoError(
            f"El inventario '{ruta_inventario}' debe contener un objeto JSON."
        )

    claves = set(inventario.keys())
    esperadas = set(ARTEFACTOS_ESPERADOS)
    if claves != esperadas:
        faltantes = sorted(esperadas - claves)
        inesperadas = sorted(claves - esperadas)
        raise InventarioInvalidoError(
            "El inventario de CNN V1 no contiene exactamente los seis "
            f"artefactos esperados. Faltantes={faltantes}, "
            f"inesperados={inesperadas}."
        )

    hashes_reales: dict[str, str] = {}
    for nombre in ARTEFACTOS_ESPERADOS:
        entrada = inventario[nombre]
        if not isinstance(entrada, dict):
            raise InventarioInvalidoError(
                f"La entrada '{nombre}' del inventario debe ser un objeto JSON."
            )
        sha_esperado = entrada.get("sha256")
        bytes_esperados = entrada.get("bytes")
        if not isinstance(sha_esperado, str) or len(sha_esperado.strip()) != 64:
            raise InventarioInvalidoError(
                f"El campo 'sha256' de '{nombre}' no es un SHA-256 hexadecimal válido."
            )
        if isinstance(bytes_esperados, bool) or not isinstance(bytes_esperados, int):
            raise InventarioInvalidoError(
                f"El campo 'bytes' de '{nombre}' debe ser un entero."
            )
        if bytes_esperados < 0:
            raise InventarioInvalidoError(
                f"El campo 'bytes' de '{nombre}' no puede ser negativo."
            )

        ruta = directorio / nombre
        if not ruta.is_file():
            raise ArtefactoNoEncontradoError(
                f"Artefacto ausente: '{nombre}' no existe en '{directorio}'."
            )

        sha_real, bytes_reales = _sha256_archivo(ruta)
        if bytes_reales != bytes_esperados:
            raise HashIncoherenteError(
                f"Tamaño inesperado para '{nombre}': "
                f"se esperaban {bytes_esperados} bytes y se encontraron "
                f"{bytes_reales}."
            )
        if sha_real.lower() != sha_esperado.strip().lower():
            raise HashIncoherenteError(
                f"Hash SHA-256 incorrecto para '{nombre}': "
                f"esperado={sha_esperado.strip().lower()}, "
                f"real={sha_real.lower()}."
            )
        hashes_reales[nombre] = sha_real.lower()

    return hashes_reales


def _validar_configuracion_cnn_v1(directorio: Path) -> None:
    configuracion = _leer_json(directorio / NOMBRE_CONFIGURACION)
    if not isinstance(configuracion, dict):
        raise ModeloIncompatibleError(
            "La configuración de entrenamiento debe contener un objeto JSON."
        )
    if configuracion.get("experimento") != "CNN_Sismica_V1":
        raise ModeloIncompatibleError(
            "La configuración no corresponde al experimento CNN V1: "
            f"experimento={configuracion.get('experimento')!r}."
        )

    arquitectura = configuracion.get("arquitectura")
    if not isinstance(arquitectura, dict):
        raise ModeloIncompatibleError(
            "La configuración de CNN V1 carece del bloque 'arquitectura'."
        )
    if arquitectura.get("entrada") != [3000, 3]:
        raise ModeloIncompatibleError(
            "Entrada de arquitectura incompatible en configuración de "
            f"entrenamiento: {arquitectura.get('entrada')!r}."
        )
    if arquitectura.get("salida") != "sigmoid":
        raise ModeloIncompatibleError(
            "Salida de arquitectura incompatible en configuración de "
            f"entrenamiento: {arquitectura.get('salida')!r}."
        )
    if arquitectura.get("parametros") != 44705:
        raise ModeloIncompatibleError(
            "Número de parámetros incompatible en configuración de "
            f"entrenamiento: {arquitectura.get('parametros')!r}."
        )

    preprocesamiento = configuracion.get("preprocesamiento")
    if not isinstance(preprocesamiento, dict) or preprocesamiento.get("version") != VERSION_CNN_V1:
        raise ModeloIncompatibleError(
            "La configuración de entrenamiento no declara preprocesamiento CNN V1."
        )

    manifiesto = _leer_json(directorio / NOMBRE_MANIFIESTO)
    if not isinstance(manifiesto, dict):
        raise ModeloIncompatibleError(
            "El manifiesto de preprocesamiento debe contener un objeto JSON."
        )
    if manifiesto.get("version") != VERSION_CNN_V1:
        raise ModeloIncompatibleError(
            "El manifiesto de preprocesamiento no corresponde a CNN V1: "
            f"version={manifiesto.get('version')!r}."
        )
    if manifiesto.get("muestras_por_segmento") != 3000:
        raise ModeloIncompatibleError(
            "El manifiesto de preprocesamiento no declara 3000 muestras por segmento."
        )
    if manifiesto.get("canales") != ["Z", "N", "E"]:
        raise ModeloIncompatibleError(
            "El manifiesto de preprocesamiento no declara los canales ZNE."
        )


class ModeloCNNV1:
    """Singleton thread-safe con carga perezosa del modelo CNN V1 congelado."""

    _instancia: ClassVar[ModeloCNNV1 | None] = None
    _lock: ClassVar[threading.Lock] = threading.Lock()

    def __new__(
        cls,
        directorio_artefactos: str | Path | None = None,
    ) -> Self:
        if cls._instancia is not None:
            return cls._instancia
        with cls._lock:
            if cls._instancia is not None:
                return cls._instancia
            instancia = super().__new__(cls)
            instancia._inicializar(directorio_artefactos)
            cls._instancia = instancia
            return instancia

    def __init__(self, directorio_artefactos: str | Path | None = None) -> None:
        # La inicialización real ocurre una sola vez en __new__.
        pass

    @classmethod
    def obtener_instancia(
        cls,
        directorio_artefactos: str | Path | None = None,
    ) -> Self:
        return cls(directorio_artefactos)

    def _inicializar(self, directorio_artefactos: str | Path | None = None) -> None:
        self._directorio = (
            Path(directorio_artefactos)
            if directorio_artefactos is not None
            else DIRECTORIO_ARTEFACTOS
        )

        hashes = verificar_artefactos(self._directorio)
        _validar_configuracion_cnn_v1(self._directorio)

        ruta_umbral = self._directorio / NOMBRE_SELECCION_UMBRAL
        ruta_modelo = self._directorio / NOMBRE_MODELO

        # Validar el umbral antes de cargar el modelo.
        cargar_metadatos_umbral(ruta_umbral, hashes[NOMBRE_MODELO])

        try:
            import keras
        except ImportError as exc:
            raise ErrorCargaModelo(
                "TensorFlow/Keras no está instalado en el entorno; no se puede "
                "cargar la CNN V1."
            ) from exc

        try:
            modelo = keras.models.load_model(
                str(ruta_modelo),
                compile=False,
                safe_mode=True,
            )
        except Exception as exc:
            raise ErrorCargaModelo(
                f"No se pudo cargar el modelo CNN V1 desde '{ruta_modelo}': {exc}"
            ) from exc

        adaptador = CNNV1Adapter(
            modelo,
            ruta_umbral,
            sha256_modelo=hashes[NOMBRE_MODELO],
        )

        self._modelo = modelo
        self._adaptador = adaptador
        self._hashes = hashes

    @property
    def adaptador(self) -> CNNV1Adapter:
        return self._adaptador

    @property
    def version(self) -> str:
        return self._adaptador.version

    @property
    def threshold(self) -> float:
        return self._adaptador.threshold

    @property
    def input_shape(self) -> tuple[Any, ...]:
        return self._adaptador.input_shape

    @property
    def output_shape(self) -> tuple[Any, ...]:
        return self._adaptador.output_shape

    @property
    def hashes_verificados(self) -> dict[str, str]:
        return dict(self._hashes)

    def predecir(self, tensor: Any) -> Any:
        """Predice con la CNN V1 usando un tensor ya preprocesado."""
        return self._adaptador.predecir(tensor)
