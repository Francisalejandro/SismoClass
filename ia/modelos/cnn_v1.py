"""Adaptador de la CNN V1 congelada de SismoDetect.

Expone una interfaz estable sobre el modelo Keras cargado por
``ia.gestor_modelos.gestor``. No realiza normalización ni preprocesamiento
de señales: el tensor debe llegar ya preparado con forma ``(3000, 3)``,
canales ZNE y dtype ``float32``.
"""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

import numpy as np

VERSION_CNN_V1 = "CNN_V1"
NOMBRE_ARCHIVO_MODELO = "mejor_modelo_cnn_v1.keras"
UMBRAL_CONGELADO = 0.2927532196044922

INPUT_SHAPE_ESPERADO = (None, 3000, 3)
OUTPUT_SHAPE_ESPERADO = (None, 1)
PARAMETROS_ESPERADOS = 44705
FORMA_MUESTRA_ESPERADA = (3000, 3)

# Arquitectura congelada de CNN V1 (capas en orden, sin InputLayer).
_ARQUITECTURA_ESPERADA: tuple[tuple[str, dict[str, Any]], ...] = (
    (
        "Conv1D",
        {
            "filters": 32,
            "kernel_size": (7,),
            "padding": "same",
            "activation": "linear",
        },
    ),
    ("BatchNormalization", {}),
    ("ReLU", {}),
    ("MaxPooling1D", {"pool_size": (2,), "strides": (2,), "padding": "valid"}),
    (
        "Conv1D",
        {
            "filters": 64,
            "kernel_size": (5,),
            "padding": "same",
            "activation": "linear",
        },
    ),
    ("BatchNormalization", {}),
    ("ReLU", {}),
    ("MaxPooling1D", {"pool_size": (2,), "strides": (2,), "padding": "valid"}),
    (
        "Conv1D",
        {
            "filters": 128,
            "kernel_size": (3,),
            "padding": "same",
            "activation": "linear",
        },
    ),
    ("BatchNormalization", {}),
    ("ReLU", {}),
    ("MaxPooling1D", {"pool_size": (2,), "strides": (2,), "padding": "valid"}),
    ("GlobalAveragePooling1D", {}),
    ("Dense", {"units": 64, "activation": "relu"}),
    ("Dropout", {"rate": 0.3}),
    ("Dense", {"units": 1, "activation": "sigmoid"}),
)


class ErrorCNNV1(Exception):
    """Error base de la capa de modelos CNN V1."""


class ModeloIncompatibleError(ErrorCNNV1, ValueError):
    """El modelo cargado no coincide con la arquitectura congelada de CNN V1."""


class UmbralIncompatibleError(ErrorCNNV1, ValueError):
    """El artefacto de umbral no es válido o no corresponde al modelo."""


def _normalizar_shape(shape: Any) -> tuple[Any, ...] | None:
    if shape is None:
        return None
    if isinstance(shape, list):
        if len(shape) == 1 and isinstance(shape[0], (list, tuple)):
            return tuple(shape[0])
        return tuple(shape)
    return tuple(shape)


def _normalizar_valor_config(valor: Any, esperado: Any) -> Any:
    if isinstance(valor, list):
        return tuple(valor)
    if isinstance(esperado, tuple) and isinstance(valor, int) and not isinstance(valor, bool):
        return (valor,)
    return valor


def cargar_metadatos_umbral(
    ruta_umbral: str | Path,
    sha256_modelo: str,
) -> tuple[str, float]:
    """Lee y valida ``seleccion_umbral_v1.json`` contra el modelo cargado.

    Devuelve ``(version, umbral)``. El umbral se toma del artefacto, pero se
    exige que coincida exactamente con el valor congelado y que el hash del
    modelo declarado corresponda al archivo verificado.
    """

    ruta = Path(ruta_umbral)
    if not ruta.is_file():
        raise FileNotFoundError(
            f"No se encontró el artefacto de selección de umbral: {ruta}"
        )

    try:
        with ruta.open("r", encoding="utf-8") as archivo:
            datos = json.load(archivo)
    except (OSError, json.JSONDecodeError) as exc:
        raise UmbralIncompatibleError(
            f"No se pudo leer el artefacto de umbral '{ruta}': {exc}"
        ) from exc

    if not isinstance(datos, dict):
        raise UmbralIncompatibleError(
            f"El artefacto de umbral '{ruta}' debe contener un objeto JSON."
        )

    version = datos.get("version")
    if version != VERSION_CNN_V1:
        raise UmbralIncompatibleError(
            "Versión de modelo incompatible en selección de umbral: "
            f"se esperaba {VERSION_CNN_V1!r} y se encontró {version!r}."
        )

    modelo_declarado = datos.get("modelo")
    if modelo_declarado != NOMBRE_ARCHIVO_MODELO:
        raise UmbralIncompatibleError(
            "El artefacto de umbral no corresponde al archivo de modelo CNN V1: "
            f"se esperaba {NOMBRE_ARCHIVO_MODELO!r} y se encontró "
            f"{modelo_declarado!r}."
        )

    umbral = datos.get("umbral")
    if isinstance(umbral, bool) or not isinstance(umbral, (int, float)):
        raise UmbralIncompatibleError(
            "El campo 'umbral' debe ser numérico en seleccion_umbral_v1.json."
        )
    umbral_float = float(umbral)
    if umbral_float != UMBRAL_CONGELADO:
        raise UmbralIncompatibleError(
            "El umbral del artefacto no coincide con el umbral congelado de "
            f"CNN V1: se esperaba {UMBRAL_CONGELADO!r} y se encontró "
            f"{umbral_float!r}."
        )

    sha256_declarado = datos.get("sha256_modelo")
    if not isinstance(sha256_declarado, str):
        raise UmbralIncompatibleError(
            "El campo 'sha256_modelo' es obligatorio en seleccion_umbral_v1.json."
        )
    if sha256_declarado.strip().lower() != str(sha256_modelo).strip().lower():
        raise UmbralIncompatibleError(
            "El hash del modelo en seleccion_umbral_v1.json no coincide con el "
            "archivo verificado: "
            f"declarado={sha256_declarado!r}, "
            f"verificado={sha256_modelo!r}."
        )

    return VERSION_CNN_V1, umbral_float


def _validar_arquitectura(modelo: Any) -> None:
    try:
        input_shape = _normalizar_shape(modelo.input_shape)
        output_shape = _normalizar_shape(modelo.output_shape)
        parametros = int(modelo.count_params())
        capas = list(modelo.layers)
    except Exception as exc:
        raise ModeloIncompatibleError(
            f"No se pudo inspeccionar la arquitectura del modelo: {exc}"
        ) from exc

    if input_shape != INPUT_SHAPE_ESPERADO:
        raise ModeloIncompatibleError(
            "Forma de entrada incompatible con CNN V1: "
            f"se esperaba {INPUT_SHAPE_ESPERADO!r} y se encontró {input_shape!r}."
        )
    if output_shape != OUTPUT_SHAPE_ESPERADO:
        raise ModeloIncompatibleError(
            "Forma de salida incompatible con CNN V1: "
            f"se esperaba {OUTPUT_SHAPE_ESPERADO!r} y se encontró {output_shape!r}."
        )
    if parametros != PARAMETROS_ESPERADOS:
        raise ModeloIncompatibleError(
            "Número de parámetros incompatible con CNN V1: "
            f"se esperaba {PARAMETROS_ESPERADOS} y se encontró {parametros}."
        )

    if len(capas) != len(_ARQUITECTURA_ESPERADA):
        raise ModeloIncompatibleError(
            "Número de capas incompatible con CNN V1: "
            f"se esperaban {len(_ARQUITECTURA_ESPERADA)} y se encontraron "
            f"{len(capas)}."
        )

    for indice, (capa, (tipo_esperado, config_esperada)) in enumerate(
        zip(capas, _ARQUITECTURA_ESPERADA)
    ):
        tipo_actual = capa.__class__.__name__
        if tipo_actual != tipo_esperado:
            raise ModeloIncompatibleError(
                f"Capa {indice} ('{getattr(capa, 'name', '?')}') incompatible: "
                f"se esperaba {tipo_esperado!r} y se encontró {tipo_actual!r}."
            )
        try:
            config_actual = capa.get_config()
        except Exception as exc:
            raise ModeloIncompatibleError(
                f"No se pudo leer la configuración de la capa {indice}: {exc}"
            ) from exc
        for clave, valor_esperado in config_esperada.items():
            valor_actual = _normalizar_valor_config(
                config_actual.get(clave), valor_esperado
            )
            if valor_actual != valor_esperado:
                raise ModeloIncompatibleError(
                    f"Configuración incompatible en la capa {indice} "
                    f"('{getattr(capa, 'name', '?')}'): {clave}={valor_actual!r}; "
                    f"se esperaba {valor_esperado!r}."
                )


class CNNV1Adapter:
    """Wrapper de la CNN V1 con interfaz estable y validada."""

    def __init__(
        self,
        modelo: Any,
        ruta_umbral: str | Path,
        *,
        sha256_modelo: str,
    ) -> None:
        _validar_arquitectura(modelo)
        version, threshold = cargar_metadatos_umbral(ruta_umbral, sha256_modelo)
        self._modelo = modelo
        self._version = version
        self._threshold = threshold
        self._lock_inferencia = threading.Lock()

    @property
    def input_shape(self) -> tuple[Any, ...]:
        return tuple(self._modelo.input_shape)

    @property
    def output_shape(self) -> tuple[Any, ...]:
        return tuple(self._modelo.output_shape)

    @property
    def version(self) -> str:
        return self._version

    @property
    def threshold(self) -> float:
        return self._threshold

    def predecir(self, tensor: np.ndarray) -> np.ndarray:
        """Ejecuta la CNN sobre un tensor ya preprocesado.

        Acepta una muestra con forma ``(3000, 3)`` o un lote
        ``(N, 3000, 3)``, siempre ``float32``. Devuelve la salida sigmoide
        cruda con forma ``(N, 1)``. No modifica el tensor recibido ni aplica
        umbral o preprocesamiento.
        """

        array = np.asarray(tensor)
        if array.dtype != np.float32:
            raise ValueError(
                "Tensor incompatible: se esperaba dtype float32 y se recibió "
                f"{array.dtype}."
            )
        if array.ndim == 2:
            if array.shape != FORMA_MUESTRA_ESPERADA:
                raise ValueError(
                    "Tensor incompatible: se esperaba forma "
                    f"{FORMA_MUESTRA_ESPERADA} o (N, 3000, 3); se recibió "
                    f"{array.shape}."
                )
            lote = array[np.newaxis, :, :]
        elif array.ndim == 3:
            if array.shape[0] < 1 or array.shape[1:] != FORMA_MUESTRA_ESPERADA:
                raise ValueError(
                    "Tensor incompatible: se esperaba forma "
                    f"(N, 3000, 3) o {FORMA_MUESTRA_ESPERADA}; se recibió "
                    f"{array.shape}."
                )
            lote = array
        else:
            raise ValueError(
                "Tensor incompatible: se esperaba forma "
                f"(3000, 3) o (N, 3000, 3); se recibió {array.shape}."
            )

        if not np.isfinite(lote).all():
            raise ValueError("Tensor incompatible: contiene valores NaN o Inf.")

        with self._lock_inferencia:
            resultado = np.asarray(
                self._modelo(lote, training=False),
                dtype=np.float32,
            )

        if resultado.shape != (lote.shape[0], 1):
            raise ModeloIncompatibleError(
                "Salida incompatible con CNN V1: se esperaba "
                f"({lote.shape[0]}, 1) y se recibió {resultado.shape}."
            )
        return resultado
