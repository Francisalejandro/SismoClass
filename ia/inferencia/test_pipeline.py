"""Pruebas del pipeline de inferencia CNN V1.

Las pruebas usan exclusivamente datos sintéticos y archivos temporales. Los
casos de integridad y de orquestación emplean dobles controlados; la prueba de
integración final utiliza el modelo congelado. Ninguna prueba modifica los seis
artefactos originales de ``ia/pesos/cnn_v1`` ni requiere conexión a Internet.
"""

from __future__ import annotations

import hashlib
import io
import multiprocessing
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from dataclasses import FrozenInstanceError, is_dataclass
from pathlib import Path

import numpy as np
import pytest

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

from ia.gestor_modelos.gestor import (
    DIRECTORIO_ARTEFACTOS,
    ErrorCargaModelo,
    ModeloCNNV1,
    verificar_artefactos,
)
from ia.inferencia import pipeline as pl
from ia.inferencia.pipeline import (
    ErrorDestinoExistente,
    ErrorInferencia,
    ErrorIntegridadNPY,
    ErrorRutaSalidaInvalida,
    InferenciaPipeline,
    ResultadoInferencia,
)
from ia.modelos.cnn_v1 import UMBRAL_CONGELADO, VERSION_CNN_V1
from ia.procesamiento.preprocesamiento import (
    OrdenCanalesInvalidoError,
    ResultadoNoFinitoError,
)
from ia.procesamiento.preprocesamiento import (
    pipeline_completo as pipeline_completo_bloque_2,
)

HASHES_ARTEFACTOS = {
    "mejor_modelo_cnn_v1.keras": (
        "cd9e8962d1cdc2977ef15854a416a89c87591d489d870d86f2b64a05e3f2a0d5"
    ),
    "estadisticas_normalizacion.npz": (
        "dea35212ca9e992ef6895e465f331e3ba43ea1e87bee15507ccf83ad16d5b32d"
    ),
    "manifiesto_preprocesamiento.json": (
        "f61217fd1cad73c127993f589160067d7995dd5c81103f3439660f0cb6c6e8ed"
    ),
    "seleccion_umbral_v1.json": (
        "78228b4433efb6cbe5907311003948e9af92e5952dfe6b7cf38e0c9c11680475"
    ),
    "configuracion_entrenamiento.json": (
        "cb7ecf197538ed7e0d7bc4b8b4cc77a22e162324e978eaf480dd10d7f5f4cc45"
    ),
    "INFORME_FINAL_CNN_V1.md": (
        "48cd811353c29a64aa3f9115274dac2c8c659c38280d70717246ac9f7527a772"
    ),
}

ADVERTENCIA_ESPERADA = (
    "La puntuación sigmoide no es una probabilidad calibrada."
)


class _AdaptadorFalso:
    def __init__(self, modelo: _ModeloFalso) -> None:
        self._modelo = modelo

    def predecir(self, tensor: np.ndarray) -> np.ndarray:
        self._modelo.tensores_recibidos.append(tensor)
        if self._modelo.error_predecir is not None:
            raise self._modelo.error_predecir
        salida = self._modelo.salida
        if isinstance(salida, np.ndarray):
            return salida
        return np.asarray([[salida]], dtype=np.float32)


class _ModeloFalso:
    def __init__(
        self,
        salida: object = 0.8,
        error_predecir: BaseException | None = None,
    ) -> None:
        self.salida = salida
        self.error_predecir = error_predecir
        self.tensores_recibidos: list[np.ndarray] = []
        self.adaptador = _AdaptadorFalso(self)


class _GestorFalso:
    def __init__(
        self,
        modelo: _ModeloFalso | None = None,
        error: BaseException | None = None,
    ) -> None:
        self.modelo = modelo
        self.error = error
        self.llamadas = 0

    def obtener_instancia(self) -> _ModeloFalso:
        self.llamadas += 1
        if self.error is not None:
            raise self.error
        assert self.modelo is not None
        return self.modelo


@pytest.fixture(autouse=True)
def _reiniciar_singleton_entre_pruebas():
    with ModeloCNNV1._lock:
        ModeloCNNV1._instancia = None
    yield
    with ModeloCNNV1._lock:
        ModeloCNNV1._instancia = None


def _entrada_sintetica() -> np.ndarray:
    tiempo = np.arange(3000, dtype=np.float32)
    entrada = np.empty((3000, 3), dtype=np.float32)
    entrada[:, 0] = (tiempo % 101 - 50) * 2.0
    entrada[:, 1] = (tiempo % 73 - 36) * 3.0 + 100.0
    entrada[:, 2] = (tiempo % 37 - 18) * 5.0 - 7.0
    return entrada


def _hashes_de(arreglo: np.ndarray, ruta: Path) -> dict[str, str]:
    return {
        "sha256_npy_array": hashlib.sha256(
            arreglo.tobytes(order="C")
        ).hexdigest(),
        "sha256_npy_file": hashlib.sha256(ruta.read_bytes()).hexdigest(),
    }


def _preparar_entrada(
    tmp_path: Path,
    arreglo: np.ndarray | None = None,
) -> tuple[Path, dict[str, str], np.ndarray]:
    if arreglo is None:
        arreglo = _entrada_sintetica()
    ruta = tmp_path / "crudo.npy"
    np.save(ruta, arreglo, allow_pickle=False)
    return ruta, _hashes_de(arreglo, ruta), arreglo


def _configurar_modelo_falso(
    monkeypatch: pytest.MonkeyPatch,
    *,
    salida: object = 0.8,
    error_predecir: BaseException | None = None,
) -> tuple[_GestorFalso, _ModeloFalso]:
    modelo = _ModeloFalso(
        salida=salida,
        error_predecir=error_predecir,
    )
    gestor = _GestorFalso(modelo=modelo)
    monkeypatch.setattr(pl, "ModeloCNNV1", gestor)
    return gestor, modelo


@pytest.fixture
def datos_base(tmp_path, monkeypatch):
    ruta_entrada, hashes, arreglo = _preparar_entrada(tmp_path)
    salida = tmp_path / "tensor_final.npy"
    gestor, modelo = _configurar_modelo_falso(monkeypatch, salida=0.8)
    return {
        "ruta_entrada": ruta_entrada,
        "hashes": hashes,
        "arreglo": arreglo,
        "salida": salida,
        "gestor": gestor,
        "modelo": modelo,
        "tmp_path": tmp_path,
    }


def test_ejecucion_completa_correcta(datos_base):
    ruta_entrada = datos_base["ruta_entrada"]
    hashes = datos_base["hashes"]
    arreglo = datos_base["arreglo"]
    salida = datos_base["salida"]
    gestor = datos_base["gestor"]
    modelo = datos_base["modelo"]

    resultado = InferenciaPipeline.ejecutar(
        ruta_entrada,
        hashes,
        canales_orden="ZNE",
        ruta_npy_tensor_salida=salida,
    )

    assert isinstance(resultado, ResultadoInferencia)
    assert is_dataclass(resultado)
    assert resultado.score == float(np.float32(0.8))
    assert resultado.umbral == UMBRAL_CONGELADO
    assert resultado.umbral == 0.2927532196044922
    assert resultado.clase == "SISMO"
    assert resultado.modelo_version == VERSION_CNN_V1
    assert resultado.canales_orden == "ZNE"
    assert resultado.estado_ejecucion == "COMPLETADO"
    assert resultado.archivo_npy == str(salida)
    assert resultado.forma == (3000, 3)
    assert resultado.dtype == "float32"
    assert resultado.score_calibrado is False
    assert resultado.advertencia_score == ADVERTENCIA_ESPERADA

    assert resultado.sha256_npy_file_entrada == hashlib.sha256(
        ruta_entrada.read_bytes()
    ).hexdigest()
    assert resultado.sha256_npy_array_entrada == hashlib.sha256(
        arreglo.tobytes(order="C")
    ).hexdigest()

    assert salida.is_file()
    datos_salida = salida.read_bytes()
    assert resultado.sha256_npy_file == hashlib.sha256(
        datos_salida
    ).hexdigest()
    arreglo_salida = np.load(salida, allow_pickle=False)
    assert resultado.sha256_npy_array == hashlib.sha256(
        arreglo_salida.tobytes(order="C")
    ).hexdigest()
    assert arreglo_salida.shape == (3000, 3)
    assert arreglo_salida.dtype == np.dtype("<f4")
    assert arreglo_salida.flags.c_contiguous
    assert np.isfinite(arreglo_salida).all()
    assert np.array_equal(arreglo_salida, modelo.tensores_recibidos[0])
    assert arreglo_salida.tobytes(order="C") == modelo.tensores_recibidos[
        0
    ].tobytes(order="C")

    assert gestor.llamadas == 1
    assert len(modelo.tensores_recibidos) == 1

    with pytest.raises(FrozenInstanceError):
        resultado.score = 0.0


@pytest.mark.parametrize(
    "hashes_invalidos",
    [
        None,
        [],
        "hashes",
        {},
        {"sha256_npy_array": "0" * 64},
        {"sha256_npy_file": "0" * 64},
        {
            "sha256_npy_array": "0" * 64,
            "sha256_npy_file": "0" * 64,
            "extra": "0" * 64,
        },
        {
            "sha256_npy_array": "A" * 64,
            "sha256_npy_file": "0" * 64,
        },
        {
            "sha256_npy_array": "0" * 63,
            "sha256_npy_file": "0" * 64,
        },
        {
            "sha256_npy_array": "g" * 64,
            "sha256_npy_file": "0" * 64,
        },
        {
            "sha256_npy_array": " " + "0" * 63,
            "sha256_npy_file": "0" * 64,
        },
        {
            "sha256_npy_array": "0" * 64,
            "sha256_npy_file": "f" * 65,
        },
        {
            "sha256_npy_array": 123,
            "sha256_npy_file": "0" * 64,
        },
        {
            "sha256_npy_array": b"0" * 64,
            "sha256_npy_file": "0" * 64,
        },
        {
            "sha256_npy_array": "0" * 64,
            "sha256_npy_file": "F" * 64,
        },
    ],
)
def test_valida_hashes_esperados(
    tmp_path, monkeypatch, hashes_invalidos
):
    ruta_entrada, _, _ = _preparar_entrada(tmp_path)
    salida = tmp_path / "tensor_final.npy"
    gestor, modelo = _configurar_modelo_falso(monkeypatch)

    with pytest.raises(ErrorIntegridadNPY) as exc_info:
        InferenciaPipeline.ejecutar(
            ruta_entrada,
            hashes_invalidos,
            ruta_npy_tensor_salida=salida,
        )

    assert exc_info.value.codigo == "ERROR_INTEGRIDAD_NPY"
    assert gestor.llamadas == 0
    assert modelo.tensores_recibidos == []
    assert not salida.exists()


def test_hash_array_entrada_correcto(datos_base):
    resultado = InferenciaPipeline.ejecutar(
        datos_base["ruta_entrada"],
        datos_base["hashes"],
        ruta_npy_tensor_salida=datos_base["salida"],
    )
    esperado = hashlib.sha256(
        datos_base["arreglo"].tobytes(order="C")
    ).hexdigest()
    assert resultado.sha256_npy_array_entrada == esperado
    assert resultado.sha256_npy_array_entrada == datos_base["hashes"][
        "sha256_npy_array"
    ]


def test_hash_archivo_entrada_correcto(datos_base):
    resultado = InferenciaPipeline.ejecutar(
        datos_base["ruta_entrada"],
        datos_base["hashes"],
        ruta_npy_tensor_salida=datos_base["salida"],
    )
    esperado = hashlib.sha256(
        datos_base["ruta_entrada"].read_bytes()
    ).hexdigest()
    assert resultado.sha256_npy_file_entrada == esperado
    assert resultado.sha256_npy_file_entrada == datos_base["hashes"][
        "sha256_npy_file"
    ]


def test_rechaza_hash_array_incorrecto(datos_base):
    hashes = dict(datos_base["hashes"])
    hashes["sha256_npy_array"] = "0" * 64
    ruta_entrada = datos_base["ruta_entrada"]
    bytes_antes = ruta_entrada.read_bytes()
    salida = datos_base["salida"]

    with pytest.raises(ErrorIntegridadNPY, match="sha256_npy_array") as exc:
        InferenciaPipeline.ejecutar(
            ruta_entrada,
            hashes,
            ruta_npy_tensor_salida=salida,
        )

    assert exc.value.codigo == "ERROR_INTEGRIDAD_NPY"
    assert datos_base["gestor"].llamadas == 0
    assert datos_base["modelo"].tensores_recibidos == []
    assert not salida.exists()
    assert ruta_entrada.read_bytes() == bytes_antes


def test_rechaza_hash_archivo_incorrecto(datos_base):
    hashes = dict(datos_base["hashes"])
    hashes["sha256_npy_file"] = "0" * 64
    ruta_entrada = datos_base["ruta_entrada"]
    bytes_antes = ruta_entrada.read_bytes()
    salida = datos_base["salida"]

    with pytest.raises(ErrorIntegridadNPY, match="sha256_npy_file") as exc:
        InferenciaPipeline.ejecutar(
            ruta_entrada,
            hashes,
            ruta_npy_tensor_salida=salida,
        )

    assert exc.value.codigo == "ERROR_INTEGRIDAD_NPY"
    assert datos_base["gestor"].llamadas == 0
    assert datos_base["modelo"].tensores_recibidos == []
    assert not salida.exists()
    assert ruta_entrada.read_bytes() == bytes_antes


def test_ante_hash_incorrecto_no_se_carga_modelo(tmp_path, monkeypatch):
    ruta_entrada, hashes, _ = _preparar_entrada(tmp_path)
    hashes["sha256_npy_array"] = "0" * 64
    salida = tmp_path / "tensor_final.npy"
    gestor = _GestorFalso(error=AssertionError("no debe cargar el modelo"))
    monkeypatch.setattr(pl, "ModeloCNNV1", gestor)

    with pytest.raises(ErrorIntegridadNPY):
        InferenciaPipeline.ejecutar(
            ruta_entrada,
            hashes,
            ruta_npy_tensor_salida=salida,
        )

    assert gestor.llamadas == 0
    assert not salida.exists()


def test_ante_hash_incorrecto_no_se_ejecuta_predict(tmp_path, monkeypatch):
    ruta_entrada, hashes, _ = _preparar_entrada(tmp_path)
    hashes["sha256_npy_file"] = "0" * 64
    salida = tmp_path / "tensor_final.npy"
    gestor, modelo = _configurar_modelo_falso(monkeypatch)

    with pytest.raises(ErrorIntegridadNPY):
        InferenciaPipeline.ejecutar(
            ruta_entrada,
            hashes,
            ruta_npy_tensor_salida=salida,
        )

    assert gestor.llamadas == 0
    assert modelo.tensores_recibidos == []
    assert not salida.exists()


@pytest.mark.parametrize(
    "caso",
    [
        "ausente",
        "vacio",
        "magia_invalida",
        "cabecera_truncada",
        "datos_truncados",
        "bytes_extra",
        "fortran_order",
        "forma_incorrecta",
        "dtype_float64",
        "dtype_grande",
        "dtype_objeto",
        "nan",
        "inf",
    ],
)
def test_rechaza_archivo_npy_corrupto_o_incompatible(
    tmp_path, monkeypatch, caso
):
    ruta = tmp_path / "crudo.npy"
    entrada = _entrada_sintetica()

    if caso == "ausente":
        pass
    elif caso == "vacio":
        ruta.write_bytes(b"")
    elif caso == "magia_invalida":
        ruta.write_bytes(b"NO_ES_UN_NPY" + b"\x00" * 128)
    elif caso == "cabecera_truncada":
        np.save(ruta, entrada, allow_pickle=False)
        ruta.write_bytes(ruta.read_bytes()[:20])
    elif caso == "datos_truncados":
        np.save(ruta, entrada, allow_pickle=False)
        ruta.write_bytes(ruta.read_bytes()[:-16])
    elif caso == "bytes_extra":
        np.save(ruta, entrada, allow_pickle=False)
        ruta.write_bytes(ruta.read_bytes() + b"\x00")
    elif caso == "fortran_order":
        np.save(
            ruta,
            np.asfortranarray(entrada),
            allow_pickle=False,
        )
    elif caso == "forma_incorrecta":
        np.save(ruta, np.zeros((2999, 3), dtype=np.float32), allow_pickle=False)
    elif caso == "dtype_float64":
        np.save(ruta, entrada.astype(np.float64), allow_pickle=False)
    elif caso == "dtype_grande":
        np.save(ruta, entrada.astype(">f4"), allow_pickle=False)
    elif caso == "dtype_objeto":
        np.save(
            ruta,
            np.asarray([{"canal": "Z"}], dtype=object),
            allow_pickle=True,
        )
    elif caso == "nan":
        alterada = entrada.copy()
        alterada[0, 0] = np.nan
        np.save(ruta, alterada, allow_pickle=False)
    elif caso == "inf":
        alterada = entrada.copy()
        alterada[-1, 2] = np.inf
        np.save(ruta, alterada, allow_pickle=False)
    else:  # pragma: no cover
        raise AssertionError(caso)

    if ruta.exists():
        hashes = {
            "sha256_npy_array": "0" * 64,
            "sha256_npy_file": hashlib.sha256(
                ruta.read_bytes()
            ).hexdigest(),
        }
    else:
        hashes = {
            "sha256_npy_array": "0" * 64,
            "sha256_npy_file": "0" * 64,
        }

    salida = tmp_path / "tensor_final.npy"
    gestor, modelo = _configurar_modelo_falso(monkeypatch)

    with pytest.raises(ErrorIntegridadNPY) as exc_info:
        InferenciaPipeline.ejecutar(
            ruta,
            hashes,
            ruta_npy_tensor_salida=salida,
        )

    assert exc_info.value.codigo == "ERROR_INTEGRIDAD_NPY"
    assert gestor.llamadas == 0
    assert modelo.tensores_recibidos == []
    assert not salida.exists()


def test_interpretacion_npy_usa_allow_pickle_false(
    datos_base, monkeypatch
):
    np_load_original = np.load
    llamadas: list[dict[str, object]] = []

    def espia_np_load(*args, **kwargs):
        llamadas.append(dict(kwargs))
        return np_load_original(*args, **kwargs)

    monkeypatch.setattr(pl.np, "load", espia_np_load)

    InferenciaPipeline.ejecutar(
        datos_base["ruta_entrada"],
        datos_base["hashes"],
        ruta_npy_tensor_salida=datos_base["salida"],
    )

    assert llamadas
    assert all(
        llamada.get("allow_pickle") is False for llamada in llamadas
    )


def test_lectura_unica_del_npy_crudo(datos_base, monkeypatch):
    ruta_entrada = datos_base["ruta_entrada"]
    aperturas: list[Path] = []
    abrir_original = Path.open

    def espia_open(self, mode="r", *args, **kwargs):
        if mode == "rb" and self.resolve() == ruta_entrada.resolve():
            aperturas.append(self)
        return abrir_original(self, mode, *args, **kwargs)

    monkeypatch.setattr(Path, "open", espia_open)

    InferenciaPipeline.ejecutar(
        ruta_entrada,
        datos_base["hashes"],
        ruta_npy_tensor_salida=datos_base["salida"],
    )

    assert len(aperturas) == 1


def test_usa_preprocesamiento_bloque_2(datos_base, monkeypatch):
    llamadas: list[tuple[np.ndarray, object]] = []

    def espia_pipeline_completo(entrada, canales_orden=None):
        llamadas.append((entrada.copy(), canales_orden))
        return pipeline_completo_bloque_2(
            entrada, canales_orden=canales_orden
        )

    monkeypatch.setattr(pl, "pipeline_completo", espia_pipeline_completo)

    InferenciaPipeline.ejecutar(
        datos_base["ruta_entrada"],
        datos_base["hashes"],
        canales_orden="ZNE",
        ruta_npy_tensor_salida=datos_base["salida"],
    )

    assert len(llamadas) == 1
    assert np.array_equal(llamadas[0][0], datos_base["arreglo"])
    assert llamadas[0][1] == "ZNE"

    tensor_esperado = pipeline_completo_bloque_2(
        datos_base["arreglo"], canales_orden="ZNE"
    )
    assert len(datos_base["modelo"].tensores_recibidos) == 1
    assert np.array_equal(
        datos_base["modelo"].tensores_recibidos[0],
        tensor_esperado,
    )


def test_usa_modelo_del_bloque_1(datos_base):
    resultado = InferenciaPipeline.ejecutar(
        datos_base["ruta_entrada"],
        datos_base["hashes"],
        ruta_npy_tensor_salida=datos_base["salida"],
    )

    assert datos_base["gestor"].llamadas == 1
    assert len(datos_base["modelo"].tensores_recibidos) == 1
    assert resultado.modelo_version == "CNN_V1"


def test_aplicacion_exacta_umbral_congelado(datos_base):
    resultado = InferenciaPipeline.ejecutar(
        datos_base["ruta_entrada"],
        datos_base["hashes"],
        ruta_npy_tensor_salida=datos_base["salida"],
    )
    assert resultado.umbral == 0.2927532196044922
    assert resultado.umbral == UMBRAL_CONGELADO
    assert resultado.score >= resultado.umbral
    assert resultado.clase == "SISMO"


def test_score_igual_al_umbral_es_sismo(tmp_path, monkeypatch):
    ruta_entrada, hashes, _ = _preparar_entrada(tmp_path)
    salida = tmp_path / "tensor_final.npy"
    _configurar_modelo_falso(
        monkeypatch,
        salida=np.asarray([[UMBRAL_CONGELADO]], dtype=np.float32),
    )

    resultado = InferenciaPipeline.ejecutar(
        ruta_entrada,
        hashes,
        ruta_npy_tensor_salida=salida,
    )

    assert resultado.score == UMBRAL_CONGELADO
    assert resultado.clase == "SISMO"


def test_score_inferior_al_umbral_es_ruido(tmp_path, monkeypatch):
    ruta_entrada, hashes, _ = _preparar_entrada(tmp_path)
    salida = tmp_path / "tensor_final.npy"
    _configurar_modelo_falso(monkeypatch, salida=0.2)

    resultado = InferenciaPipeline.ejecutar(
        ruta_entrada,
        hashes,
        ruta_npy_tensor_salida=salida,
    )

    assert resultado.score < resultado.umbral
    assert resultado.clase == "RUIDO"


def test_conserva_score_sin_calibrar_ni_redondear(tmp_path, monkeypatch):
    ruta_entrada, hashes, _ = _preparar_entrada(tmp_path)
    salida = tmp_path / "tensor_final.npy"
    score_crudo = np.nextafter(
        np.float32(UMBRAL_CONGELADO),
        np.float32(0.0),
    )
    _configurar_modelo_falso(
        monkeypatch,
        salida=np.asarray([[score_crudo]], dtype=np.float32),
    )

    resultado = InferenciaPipeline.ejecutar(
        ruta_entrada,
        hashes,
        ruta_npy_tensor_salida=salida,
    )

    assert resultado.score == float(score_crudo)
    assert resultado.score < UMBRAL_CONGELADO
    assert resultado.clase == "RUIDO"
    assert resultado.score_calibrado is False
    assert resultado.advertencia_score == ADVERTENCIA_ESPERADA


def test_escritura_independiente_del_npy_final(datos_base):
    ruta_entrada = datos_base["ruta_entrada"]
    salida = datos_base["salida"]
    bytes_entrada_antes = ruta_entrada.read_bytes()

    resultado = InferenciaPipeline.ejecutar(
        ruta_entrada,
        datos_base["hashes"],
        ruta_npy_tensor_salida=salida,
    )

    assert salida.is_file()
    assert salida != ruta_entrada
    assert salida.resolve() != ruta_entrada.resolve()
    assert ruta_entrada.read_bytes() == bytes_entrada_antes
    assert salida.read_bytes() != ruta_entrada.read_bytes()
    assert resultado.archivo_npy == str(salida)

    arreglo_final = np.load(salida, allow_pickle=False)
    assert arreglo_final.shape == (3000, 3)
    assert arreglo_final.dtype == np.dtype("<f4")
    assert arreglo_final.flags.c_contiguous
    assert np.array_equal(
        arreglo_final,
        datos_base["modelo"].tensores_recibidos[0],
    )


def test_hashes_correctos_del_tensor_final(datos_base):
    salida = datos_base["salida"]
    resultado = InferenciaPipeline.ejecutar(
        datos_base["ruta_entrada"],
        datos_base["hashes"],
        ruta_npy_tensor_salida=salida,
    )

    datos_finales = salida.read_bytes()
    arreglo_final = np.load(salida, allow_pickle=False)
    sha_array_independiente = hashlib.sha256(
        arreglo_final.tobytes(order="C")
    ).hexdigest()
    sha_file_independiente = hashlib.sha256(
        datos_finales
    ).hexdigest()

    assert resultado.sha256_npy_array == sha_array_independiente
    assert resultado.sha256_npy_file == sha_file_independiente
    assert resultado.sha256_npy_array != resultado.sha256_npy_array_entrada
    assert resultado.sha256_npy_file != resultado.sha256_npy_file_entrada


@pytest.mark.parametrize("modo", ["misma_ruta", "ruta_equivalente"])
def test_rechaza_ruta_salida_que_sobrescribe_entrada(
    tmp_path, monkeypatch, modo
):
    ruta_entrada, hashes, _ = _preparar_entrada(tmp_path)
    bytes_antes = ruta_entrada.read_bytes()
    gestor, modelo = _configurar_modelo_falso(monkeypatch)

    if modo == "misma_ruta":
        salida = ruta_entrada
    else:
        subdirectorio = tmp_path / "sub"
        subdirectorio.mkdir()
        salida = tmp_path / "sub" / ".." / ruta_entrada.name

    with pytest.raises(ErrorRutaSalidaInvalida):
        InferenciaPipeline.ejecutar(
            ruta_entrada,
            hashes,
            ruta_npy_tensor_salida=salida,
        )

    assert ruta_entrada.read_bytes() == bytes_antes
    assert gestor.llamadas == 0
    assert modelo.tensores_recibidos == []


def test_rechaza_ruta_salida_ausente(datos_base):
    bytes_antes = datos_base["ruta_entrada"].read_bytes()

    with pytest.raises(ErrorRutaSalidaInvalida):
        InferenciaPipeline.ejecutar(
            datos_base["ruta_entrada"],
            datos_base["hashes"],
        )

    assert datos_base["gestor"].llamadas == 0
    assert datos_base["modelo"].tensores_recibidos == []
    assert datos_base["ruta_entrada"].read_bytes() == bytes_antes


def test_propaga_error_preprocesamiento(datos_base, monkeypatch):
    error = ResultadoNoFinitoError("fallo sintético de preprocesamiento")

    def fallo(*args, **kwargs):
        raise error

    monkeypatch.setattr(pl, "pipeline_completo", fallo)

    with pytest.raises(ResultadoNoFinitoError) as exc_info:
        InferenciaPipeline.ejecutar(
            datos_base["ruta_entrada"],
            datos_base["hashes"],
            ruta_npy_tensor_salida=datos_base["salida"],
        )

    assert exc_info.value is error
    assert datos_base["gestor"].llamadas == 0
    assert not datos_base["salida"].exists()


def test_propaga_error_gestor_modelo(datos_base, monkeypatch):
    error = ErrorCargaModelo("fallo sintético de carga")
    gestor = _GestorFalso(error=error)
    monkeypatch.setattr(pl, "ModeloCNNV1", gestor)

    with pytest.raises(ErrorCargaModelo) as exc_info:
        InferenciaPipeline.ejecutar(
            datos_base["ruta_entrada"],
            datos_base["hashes"],
            ruta_npy_tensor_salida=datos_base["salida"],
        )

    assert exc_info.value is error
    assert gestor.llamadas == 1
    assert not datos_base["salida"].exists()


def test_propaga_error_adaptador_predict(tmp_path, monkeypatch):
    error = ValueError("fallo sintético de predict")
    ruta_entrada, hashes, _ = _preparar_entrada(tmp_path)
    salida = tmp_path / "tensor_final.npy"
    gestor, modelo = _configurar_modelo_falso(
        monkeypatch,
        error_predecir=error,
    )

    with pytest.raises(ValueError) as exc_info:
        InferenciaPipeline.ejecutar(
            ruta_entrada,
            hashes,
            ruta_npy_tensor_salida=salida,
        )

    assert exc_info.value is error
    assert gestor.llamadas == 1
    assert len(modelo.tensores_recibidos) == 1
    assert not salida.exists()


def test_propaga_error_orden_canales_bloque_2(tmp_path, monkeypatch):
    ruta_entrada, hashes, _ = _preparar_entrada(tmp_path)
    salida = tmp_path / "tensor_final.npy"
    gestor, modelo = _configurar_modelo_falso(monkeypatch)

    with pytest.raises(OrdenCanalesInvalidoError):
        InferenciaPipeline.ejecutar(
            ruta_entrada,
            hashes,
            canales_orden="ENZ",
            ruta_npy_tensor_salida=salida,
        )

    assert gestor.llamadas == 0
    assert modelo.tensores_recibidos == []
    assert not salida.exists()


def test_determinismo_misma_entrada(datos_base):
    salida_segunda = datos_base["tmp_path"] / "tensor_final_segunda.npy"

    primera = InferenciaPipeline.ejecutar(
        datos_base["ruta_entrada"],
        datos_base["hashes"],
        canales_orden="ZNE",
        ruta_npy_tensor_salida=datos_base["salida"],
    )
    bytes_primera = datos_base["salida"].read_bytes()

    segunda = InferenciaPipeline.ejecutar(
        datos_base["ruta_entrada"],
        datos_base["hashes"],
        canales_orden="ZNE",
        ruta_npy_tensor_salida=salida_segunda,
    )
    bytes_segunda = salida_segunda.read_bytes()

    assert primera.score == segunda.score
    assert primera.clase == segunda.clase
    assert primera.sha256_npy_array == segunda.sha256_npy_array
    assert primera.sha256_npy_file == segunda.sha256_npy_file
    assert primera.sha256_npy_array_entrada == segunda.sha256_npy_array_entrada
    assert primera.sha256_npy_file_entrada == segunda.sha256_npy_file_entrada
    assert primera.archivo_npy != segunda.archivo_npy
    assert bytes_primera == bytes_segunda
    assert len(datos_base["modelo"].tensores_recibidos) == 2
    assert np.array_equal(
        datos_base["modelo"].tensores_recibidos[0],
        datos_base["modelo"].tensores_recibidos[1],
    )


def test_archivo_original_permanece_inmutable(datos_base):
    ruta_entrada = datos_base["ruta_entrada"]
    bytes_antes = ruta_entrada.read_bytes()
    mtime_antes = ruta_entrada.stat().st_mtime_ns
    arreglo_antes = datos_base["arreglo"].copy(order="C")
    hashes_antes = hashlib.sha256(bytes_antes).hexdigest()

    InferenciaPipeline.ejecutar(
        ruta_entrada,
        datos_base["hashes"],
        canales_orden="ZNE",
        ruta_npy_tensor_salida=datos_base["salida"],
    )

    assert ruta_entrada.read_bytes() == bytes_antes
    assert hashlib.sha256(ruta_entrada.read_bytes()).hexdigest() == hashes_antes
    assert ruta_entrada.stat().st_mtime_ns == mtime_antes
    assert np.array_equal(datos_base["arreglo"], arreglo_antes)


def test_sin_metadato_canales_no_reordena_y_declara_zne(datos_base):
    resultado = InferenciaPipeline.ejecutar(
        datos_base["ruta_entrada"],
        datos_base["hashes"],
        canales_orden=None,
        ruta_npy_tensor_salida=datos_base["salida"],
    )
    assert resultado.canales_orden == "ZNE"

    esperado = pipeline_completo_bloque_2(datos_base["arreglo"])
    assert np.array_equal(
        datos_base["modelo"].tensores_recibidos[0],
        esperado,
    )


def test_verifica_contenido_releido_del_npy_final(
    datos_base, monkeypatch
):
    np_save_original = np.save

    def save_alterado(archivo, arreglo, *args, **kwargs):
        np_save_original(
            archivo,
            np.zeros_like(arreglo),
            *args,
            **kwargs,
        )

    monkeypatch.setattr(pl.np, "save", save_alterado)

    with pytest.raises(ErrorInferencia, match="no coincide"):
        InferenciaPipeline.ejecutar(
            datos_base["ruta_entrada"],
            datos_base["hashes"],
            ruta_npy_tensor_salida=datos_base["salida"],
        )

    assert not datos_base["salida"].exists()


def test_ejecucion_extremo_a_extremo_con_modelo_congelado(tmp_path):
    ruta_entrada, hashes, arreglo = _preparar_entrada(tmp_path)
    salida = tmp_path / "tensor_final_real.npy"

    resultado = InferenciaPipeline.ejecutar(
        ruta_entrada,
        hashes,
        canales_orden="ZNE",
        ruta_npy_tensor_salida=salida,
    )

    tensor_esperado = pipeline_completo_bloque_2(
        arreglo, canales_orden="ZNE"
    )
    arreglo_final = np.load(salida, allow_pickle=False)

    assert resultado.estado_ejecucion == "COMPLETADO"
    assert resultado.modelo_version == "CNN_V1"
    assert resultado.umbral == 0.2927532196044922
    assert resultado.canales_orden == "ZNE"
    assert resultado.forma == (3000, 3)
    assert resultado.dtype == "float32"
    assert resultado.score_calibrado is False
    assert resultado.advertencia_score == ADVERTENCIA_ESPERADA
    assert np.isfinite(resultado.score)
    assert 0.0 <= resultado.score <= 1.0
    assert resultado.clase == (
        "SISMO"
        if resultado.score >= resultado.umbral
        else "RUIDO"
    )
    assert np.array_equal(arreglo_final, tensor_esperado)
    assert arreglo_final.tobytes(order="C") == tensor_esperado.tobytes(
        order="C"
    )


def test_resultado_es_independiente_de_django():
    assert not any(
        isinstance(base, type) and base.__module__.startswith("django")
        for base in ResultadoInferencia.__mro__
    )
    assert ResultadoInferencia.__module__ == "ia.inferencia.pipeline"


def test_seis_artefactos_originales_intactos():
    hashes = verificar_artefactos(DIRECTORIO_ARTEFACTOS)
    assert set(hashes) == set(HASHES_ARTEFACTOS)
    for nombre, esperado in HASHES_ARTEFACTOS.items():
        ruta = DIRECTORIO_ARTEFACTOS / nombre
        assert hashlib.sha256(ruta.read_bytes()).hexdigest() == esperado
        assert hashes[nombre] == esperado


# ---------------------------------------------------------------------------
# Bloque 3.2: pruebas permanentes de las garantías de seguridad (H-01 a H-08)
# ---------------------------------------------------------------------------


def _sin_temporales(tmp_path: Path) -> None:
    temporales = [
        ruta
        for ruta in tmp_path.rglob("*")
        if ruta.name.startswith(".") and ruta.suffix == ".tmp"
    ]
    assert temporales == [], f"temporales residuales: {temporales}"


def _crear_enlace_simbolico(origen: Path, enlace: Path, *, es_dir: bool = False) -> None:
    try:
        os.symlink(origen, enlace, target_is_directory=es_dir)
    except (OSError, NotImplementedError) as exc:
        pytest.skip(f"enlaces simbólicos no disponibles aquí: {exc}")


class _ArchivoProxy:
    """Proxy del archivo temporal para espiar flush y forzar fallos de E/S."""

    def __init__(
        self,
        real,
        *,
        error_flush: bool = False,
        error_seek: bool = False,
    ) -> None:
        self._real = real
        self._error_flush = error_flush
        self._error_seek = error_seek
        self.llamadas_flush = 0

    def __getattr__(self, nombre: str):
        return getattr(self._real, nombre)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self._real.close()
        return False

    def flush(self) -> None:
        self.llamadas_flush += 1
        if self._error_flush:
            raise OSError("fallo sintético de flush")
        return self._real.flush()

    def seek(self, *args, **kwargs):
        if self._error_seek:
            raise OSError("fallo sintético de seek")
        return self._real.seek(*args, **kwargs)


def _instalar_fdopen_proxy(monkeypatch, *, error_flush=False, error_seek=False):
    estado: dict[str, object] = {"proxies": [], "filenos": []}
    fdopen_original = os.fdopen

    def fdopen_proxy(descriptor, modo="r", *args, **kwargs):
        real = fdopen_original(descriptor, modo, *args, **kwargs)
        proxy = _ArchivoProxy(
            real, error_flush=error_flush, error_seek=error_seek
        )
        estado["proxies"].append(proxy)  # type: ignore[attr-defined]
        estado["filenos"].append(real.fileno())  # type: ignore[attr-defined]
        return proxy

    monkeypatch.setattr(pl.os, "fdopen", fdopen_proxy)
    return estado


class _AdaptadorProcesoFalso:
    def predecir(self, tensor: np.ndarray) -> np.ndarray:
        return np.asarray([[0.8]], dtype=np.float32)


class _ModeloProcesoFalso:
    def __init__(self) -> None:
        self.adaptador = _AdaptadorProcesoFalso()


class _GestorProcesoFalso:
    def obtener_instancia(self) -> _ModeloProcesoFalso:
        return _ModeloProcesoFalso()


def _ejecutar_en_proceso(datos):
    ruta_entrada, hashes, ruta_salida = datos
    pl.ModeloCNNV1 = _GestorProcesoFalso()  # type: ignore[misc]
    try:
        resultado = InferenciaPipeline.ejecutar(
            ruta_entrada,
            dict(hashes),
            ruta_npy_tensor_salida=ruta_salida,
        )
        return ("ok", resultado.score, resultado.clase, resultado.sha256_npy_file)
    except ErrorDestinoExistente:
        return ("destino",)
    except BaseException as exc:  # noqa: BLE001 - el niño reporta al padre
        return ("error", type(exc).__name__, str(exc))


# --- H-01: destino existente nunca se sobrescribe --------------------------


@pytest.mark.parametrize(
    "caso",
    [
        "npy_valido",
        "archivo_ajeno",
        "vacio",
        "contenido_coincidente",
        "directorio",
        "enlace_simbolico",
        "enlace_simbolico_colgante",
        "enlace_duro",
    ],
)
def test_h01_destino_existente_rechazado_y_preservado(datos_base, caso):
    tmp_path: Path = datos_base["tmp_path"]
    salida = tmp_path / "tensor_final.npy"
    bytes_entrada_antes = datos_base["ruta_entrada"].read_bytes()
    objetivo_enlace: Path | None = None

    if caso == "npy_valido":
        np.save(
            salida,
            np.zeros((3000, 3), dtype=np.float32),
            allow_pickle=False,
        )
    elif caso == "archivo_ajeno":
        salida.write_bytes(b"contenido ajeno previo\n")
    elif caso == "vacio":
        salida.write_bytes(b"")
    elif caso == "contenido_coincidente":
        tensor_esperado = pipeline_completo_bloque_2(datos_base["arreglo"])
        np.save(salida, tensor_esperado, allow_pickle=False)
    elif caso == "directorio":
        salida.mkdir()
    elif caso == "enlace_simbolico":
        objetivo_enlace = tmp_path / "objetivo_ajeno.npy"
        objetivo_enlace.write_bytes(b"objetivo del enlace\n")
        _crear_enlace_simbolico(objetivo_enlace, salida)
    elif caso == "enlace_simbolico_colgante":
        objetivo_enlace = tmp_path / "objetivo_ausente.npy"
        _crear_enlace_simbolico(objetivo_enlace, salida)
    elif caso == "enlace_duro":
        objetivo_enlace = tmp_path / "original_enlace_duro.npy"
        objetivo_enlace.write_bytes(b"original del enlace duro\n")
        try:
            os.link(objetivo_enlace, salida)
        except (OSError, NotImplementedError) as exc:
            pytest.skip(f"enlaces duros no disponibles aquí: {exc}")
    else:  # pragma: no cover
        raise AssertionError(caso)

    if salida.is_dir() and not salida.is_symlink():
        snapshot = ("directorio", None)
    elif salida.is_symlink() and not salida.exists():
        snapshot = ("colgante", str(salida.resolve(strict=False)))
    else:
        snapshot = ("bytes", salida.read_bytes())

    with pytest.raises(ErrorDestinoExistente) as exc_info:
        InferenciaPipeline.ejecutar(
            datos_base["ruta_entrada"],
            datos_base["hashes"],
            ruta_npy_tensor_salida=salida,
        )

    assert exc_info.value.codigo == "ERROR_DESTINO_EXISTENTE"
    assert isinstance(exc_info.value, ErrorRutaSalidaInvalida)
    assert datos_base["gestor"].llamadas == 0
    assert datos_base["modelo"].tensores_recibidos == []
    assert datos_base["ruta_entrada"].read_bytes() == bytes_entrada_antes
    if snapshot[0] == "directorio":
        assert salida.is_dir() and not salida.is_symlink()
    elif snapshot[0] == "colgante":
        assert salida.is_symlink() and not salida.exists()
    else:
        assert salida.read_bytes() == snapshot[1]
    _sin_temporales(tmp_path)


def test_h01_segunda_ejecucion_sobre_salida_propia_rechazada(datos_base):
    tmp_path: Path = datos_base["tmp_path"]
    salida = datos_base["salida"]

    InferenciaPipeline.ejecutar(
        datos_base["ruta_entrada"],
        datos_base["hashes"],
        ruta_npy_tensor_salida=salida,
    )
    bytes_primera = salida.read_bytes()
    assert datos_base["gestor"].llamadas == 1

    with pytest.raises(ErrorDestinoExistente):
        InferenciaPipeline.ejecutar(
            datos_base["ruta_entrada"],
            datos_base["hashes"],
            ruta_npy_tensor_salida=salida,
        )

    assert salida.read_bytes() == bytes_primera
    assert datos_base["gestor"].llamadas == 1
    assert len(datos_base["modelo"].tensores_recibidos) == 1
    _sin_temporales(tmp_path)


# --- H-06: enlaces y rutas equivalentes ------------------------------------


def test_h06_rechaza_padre_enlace_simbolico(datos_base):
    tmp_path: Path = datos_base["tmp_path"]
    real = tmp_path / "real"
    real.mkdir()
    alias = tmp_path / "alias"
    _crear_enlace_simbolico(real, alias, es_dir=True)
    salida = alias / "tensor_final.npy"
    bytes_antes = datos_base["ruta_entrada"].read_bytes()

    with pytest.raises(ErrorRutaSalidaInvalida) as exc_info:
        InferenciaPipeline.ejecutar(
            datos_base["ruta_entrada"],
            datos_base["hashes"],
            ruta_npy_tensor_salida=salida,
        )

    assert type(exc_info.value) is ErrorRutaSalidaInvalida
    assert datos_base["gestor"].llamadas == 0
    assert not (real / "tensor_final.npy").exists()
    assert datos_base["ruta_entrada"].read_bytes() == bytes_antes
    _sin_temporales(tmp_path)


def test_h06_rechaza_padre_junction(datos_base):
    if os.name != "nt":
        pytest.skip("las junctures son específicas de Windows")
    tmp_path: Path = datos_base["tmp_path"]
    real = tmp_path / "real"
    real.mkdir()
    union = tmp_path / "union"
    proceso = subprocess.run(
        ["cmd", "/c", "mklink", "/J", str(union), str(real)],
        capture_output=True,
        text=True,
        check=False,
    )
    if proceso.returncode != 0 or not union.exists():
        pytest.skip("no se pudo crear una junction en este entorno")
    salida = union / "tensor_final.npy"

    with pytest.raises(ErrorRutaSalidaInvalida) as exc_info:
        InferenciaPipeline.ejecutar(
            datos_base["ruta_entrada"],
            datos_base["hashes"],
            ruta_npy_tensor_salida=salida,
        )

    assert type(exc_info.value) is ErrorRutaSalidaInvalida
    assert datos_base["gestor"].llamadas == 0
    assert not (real / "tensor_final.npy").exists()
    _sin_temporales(tmp_path)


@pytest.mark.parametrize(
    "construccion",
    ["punto_actual", "subida_bajada", "mezcla"],
)
def test_h06_rechaza_rutas_equivalentes_a_entrada(
    datos_base, construccion
):
    tmp_path: Path = datos_base["tmp_path"]
    ruta_entrada: Path = datos_base["ruta_entrada"]
    bytes_antes = ruta_entrada.read_bytes()
    (tmp_path / "sub").mkdir(exist_ok=True)

    if construccion == "punto_actual":
        salida = tmp_path / "." / ruta_entrada.name
    elif construccion == "subida_bajada":
        salida = tmp_path / "sub" / ".." / ruta_entrada.name
    else:
        salida = tmp_path / "sub" / ".." / "." / ruta_entrada.name

    with pytest.raises(ErrorRutaSalidaInvalida) as exc_info:
        InferenciaPipeline.ejecutar(
            ruta_entrada,
            datos_base["hashes"],
            ruta_npy_tensor_salida=salida,
        )

    assert type(exc_info.value) is ErrorRutaSalidaInvalida
    assert datos_base["gestor"].llamadas == 0
    assert ruta_entrada.read_bytes() == bytes_antes
    _sin_temporales(tmp_path)


@pytest.mark.skipif(os.name != "nt", reason="comparación de caso de Windows")
def test_h06_rechaza_ruta_equivalente_por_caso(datos_base):
    ruta_entrada: Path = datos_base["ruta_entrada"]
    bytes_antes = ruta_entrada.read_bytes()
    salida = ruta_entrada.with_name(ruta_entrada.name.upper())

    with pytest.raises(ErrorRutaSalidaInvalida):
        InferenciaPipeline.ejecutar(
            ruta_entrada,
            datos_base["hashes"],
            ruta_npy_tensor_salida=salida,
        )

    assert ruta_entrada.read_bytes() == bytes_antes
    assert datos_base["gestor"].llamadas == 0


def test_h06_rechaza_enlace_duro_a_la_entrada(datos_base):
    tmp_path: Path = datos_base["tmp_path"]
    ruta_entrada: Path = datos_base["ruta_entrada"]
    bytes_antes = ruta_entrada.read_bytes()
    salida = tmp_path / "tensor_final.npy"
    try:
        os.link(ruta_entrada, salida)
    except (OSError, NotImplementedError) as exc:
        pytest.skip(f"enlaces duros no disponibles aquí: {exc}")

    with pytest.raises(ErrorRutaSalidaInvalida) as exc_info:
        InferenciaPipeline.ejecutar(
            ruta_entrada,
            datos_base["hashes"],
            ruta_npy_tensor_salida=salida,
        )

    assert type(exc_info.value) is ErrorRutaSalidaInvalida
    assert not isinstance(exc_info.value, ErrorDestinoExistente)
    assert ruta_entrada.read_bytes() == bytes_antes
    assert salida.read_bytes() == bytes_antes
    assert datos_base["gestor"].llamadas == 0
    _sin_temporales(tmp_path)


def test_h06_rechaza_enlace_simbolico_a_la_entrada(datos_base):
    tmp_path: Path = datos_base["tmp_path"]
    ruta_entrada: Path = datos_base["ruta_entrada"]
    bytes_antes = ruta_entrada.read_bytes()
    salida = tmp_path / "tensor_final.npy"
    _crear_enlace_simbolico(ruta_entrada, salida)

    with pytest.raises(ErrorRutaSalidaInvalida) as exc_info:
        InferenciaPipeline.ejecutar(
            ruta_entrada,
            datos_base["hashes"],
            ruta_npy_tensor_salida=salida,
        )

    assert type(exc_info.value) is ErrorRutaSalidaInvalida
    assert ruta_entrada.read_bytes() == bytes_antes
    assert datos_base["ruta_entrada"].read_bytes() == bytes_antes
    assert datos_base["gestor"].llamadas == 0
    _sin_temporales(tmp_path)


# --- H-02: concurrencia -----------------------------------------------------


def _ejecutar_en_hilo(args):
    ruta_entrada, hashes, salida = args
    try:
        resultado = InferenciaPipeline.ejecutar(
            ruta_entrada,
            dict(hashes),
            ruta_npy_tensor_salida=salida,
        )
        return ("ok", resultado.score, resultado.sha256_npy_file)
    except ErrorDestinoExistente:
        return ("destino",)
    except BaseException as exc:  # noqa: BLE001 - se reporta al hilo principal
        return ("error", type(exc).__name__, str(exc))


def test_h02_hilos_mismo_destino_un_ganador(datos_base):
    tmp_path: Path = datos_base["tmp_path"]
    salida = datos_base["salida"]
    args = (
        datos_base["ruta_entrada"],
        dict(datos_base["hashes"]),
        salida,
    )

    with ThreadPoolExecutor(max_workers=2) as ejecutor:
        resultados = list(ejecutor.map(_ejecutar_en_hilo, [args, args]))

    assert sorted(r[0] for r in resultados) == ["destino", "ok"], resultados
    assert salida.is_file()
    arreglo_final = np.load(salida, allow_pickle=False)
    assert arreglo_final.shape == (3000, 3)
    assert np.isfinite(arreglo_final).all()
    _sin_temporales(tmp_path)


def test_h02_hilos_destinos_independientes_todos_ok(datos_base):
    tmp_path: Path = datos_base["tmp_path"]
    salidas = [tmp_path / f"tensor_{i}.npy" for i in range(4)]
    lista_args = [
        (datos_base["ruta_entrada"], dict(datos_base["hashes"]), salida)
        for salida in salidas
    ]

    with ThreadPoolExecutor(max_workers=4) as ejecutor:
        resultados = list(ejecutor.map(_ejecutar_en_hilo, lista_args))

    assert [r[0] for r in resultados] == ["ok"] * 4, resultados
    hashes_archivo = {r[2] for r in resultados}
    assert len(hashes_archivo) == 1
    for salida in salidas:
        assert salida.is_file()
    _sin_temporales(tmp_path)


def test_h02_procesos_mismo_destino_un_ganador(datos_base):
    tmp_path: Path = datos_base["tmp_path"]
    salida = datos_base["salida"]
    datos = (
        str(datos_base["ruta_entrada"]),
        dict(datos_base["hashes"]),
        str(salida),
    )

    contexto = multiprocessing.get_context("spawn")
    with contexto.Pool(processes=2) as pool:
        resultados = pool.map_async(
            _ejecutar_en_proceso, [datos, datos]
        ).get(timeout=120)

    assert sorted(r[0] for r in resultados) == ["destino", "ok"], resultados
    assert salida.is_file()
    arreglo_final = np.load(salida, allow_pickle=False)
    assert arreglo_final.shape == (3000, 3)
    assert np.isfinite(arreglo_final).all()
    _sin_temporales(tmp_path)


# --- H-03: publicación exclusiva y TOCTOU -----------------------------------


def test_h03_tercero_crea_destino_tras_validacion_antes_de_hashes(
    datos_base, monkeypatch
):
    tmp_path: Path = datos_base["tmp_path"]
    salida: Path = datos_base["salida"]
    hashes_original = pl._calcular_hashes_finales

    def espia_hashes(arreglo_final, datos_finales):
        salida.write_bytes(b"creado por un tercero\n")
        return hashes_original(arreglo_final, datos_finales)

    monkeypatch.setattr(pl, "_calcular_hashes_finales", espia_hashes)

    with pytest.raises(ErrorDestinoExistente):
        InferenciaPipeline.ejecutar(
            datos_base["ruta_entrada"],
            datos_base["hashes"],
            ruta_npy_tensor_salida=salida,
        )

    assert salida.read_bytes() == b"creado por un tercero\n"
    _sin_temporales(tmp_path)


def test_h03_tercero_crea_destino_justo_antes_de_publicar(
    datos_base, monkeypatch
):
    tmp_path: Path = datos_base["tmp_path"]
    salida: Path = datos_base["salida"]
    verificar_original = pl._verificar_identidad_temporal

    def espia_identidad(ruta_temporal, identidad):
        salida.write_bytes(b"creado en la carrera\n")
        return verificar_original(ruta_temporal, identidad)

    monkeypatch.setattr(pl, "_verificar_identidad_temporal", espia_identidad)

    with pytest.raises(ErrorDestinoExistente):
        InferenciaPipeline.ejecutar(
            datos_base["ruta_entrada"],
            datos_base["hashes"],
            ruta_npy_tensor_salida=salida,
        )

    assert salida.read_bytes() == b"creado en la carrera\n"
    _sin_temporales(tmp_path)


def test_h03_tercero_crea_destino_durante_escritura_temporal(
    datos_base, monkeypatch
):
    tmp_path: Path = datos_base["tmp_path"]
    salida: Path = datos_base["salida"]
    save_original = np.save

    def save_con_tercero(archivo, arreglo, *args, **kwargs):
        save_original(archivo, arreglo, *args, **kwargs)
        if isinstance(archivo, (str, os.PathLike)) is False:
            # Escritura temporal: un tercero crea el destino final.
            salida.write_bytes(b"tercero durante la escritura\n")

    monkeypatch.setattr(pl.np, "save", save_con_tercero)

    with pytest.raises(ErrorDestinoExistente):
        InferenciaPipeline.ejecutar(
            datos_base["ruta_entrada"],
            datos_base["hashes"],
            ruta_npy_tensor_salida=salida,
        )

    assert salida.read_bytes() == b"tercero durante la escritura\n"
    _sin_temporales(tmp_path)


# --- H-04: durabilidad (flush + fsync del temporal) -------------------------


def test_h04_flush_y_fsync_del_temporal(datos_base, monkeypatch):
    salida: Path = datos_base["salida"]
    estado = _instalar_fdopen_proxy(monkeypatch)
    fsync_original = os.fsync
    descriptores_fsync: list[int] = []

    def fsync_espia(descriptor):
        descriptores_fsync.append(descriptor)
        return fsync_original(descriptor)

    monkeypatch.setattr(pl.os, "fsync", fsync_espia)

    resultado = InferenciaPipeline.ejecutar(
        datos_base["ruta_entrada"],
        datos_base["hashes"],
        ruta_npy_tensor_salida=salida,
    )

    assert estado["proxies"]
    assert all(
        proxy.llamadas_flush >= 1 for proxy in estado["proxies"]
    )
    assert descriptores_fsync
    assert set(descriptores_fsync) & set(estado["filenos"])
    assert salida.is_file()
    assert resultado.sha256_npy_file == hashlib.sha256(
        salida.read_bytes()
    ).hexdigest()
    _sin_temporales(datos_base["tmp_path"])


def test_h04_error_de_fsync_propaga_y_permite_reintento(
    datos_base, monkeypatch
):
    tmp_path: Path = datos_base["tmp_path"]
    salida: Path = datos_base["salida"]
    fsync_original = os.fsync
    estado_fsync = {"fallar": True}

    def fsync_controlado(descriptor):
        if estado_fsync["fallar"]:
            raise OSError("fallo sintético de fsync")
        return fsync_original(descriptor)

    monkeypatch.setattr(pl.os, "fsync", fsync_controlado)

    with pytest.raises(OSError, match="fallo sintético de fsync"):
        InferenciaPipeline.ejecutar(
            datos_base["ruta_entrada"],
            datos_base["hashes"],
            ruta_npy_tensor_salida=salida,
        )

    assert not salida.exists()
    _sin_temporales(tmp_path)

    estado_fsync["fallar"] = False
    resultado = InferenciaPipeline.ejecutar(
        datos_base["ruta_entrada"],
        datos_base["hashes"],
        ruta_npy_tensor_salida=salida,
    )
    assert resultado.estado_ejecucion == "COMPLETADO"
    assert salida.is_file()
    _sin_temporales(tmp_path)


# --- H-05: fallos propagan y limpieza de temporales -------------------------


def _bytes_npy_con_version(arreglo: np.ndarray, version: tuple[int, int]) -> bytes:
    flujo = io.BytesIO()
    np.lib.format.write_array(flujo, arreglo, version=version)
    return flujo.getvalue()


def _bytes_npy_manual(
    *,
    descr: str = "<f4",
    forma: tuple[int, int] = (3000, 3),
    fortran_order: bool = False,
    datos: bytes = b"",
    version: tuple[int, int] = (1, 0),
    header_text: str | None = None,
) -> bytes:
    if header_text is None:
        header_text = (
            f"{{'descr': {descr!r}, 'fortran_order': {fortran_order!r}, "
            f"'shape': {forma!r}, }}"
        )
    prefijo_len = 10 if version == (1, 0) else 12
    minimo = len(header_text) + 1
    header_len = ((prefijo_len + minimo + 63) // 64) * 64 - prefijo_len
    cabecera = header_text + " " * (header_len - len(header_text) - 1) + "\n"
    magia = b"\x93NUMPY" + bytes(version)
    if version == (1, 0):
        longitud = header_len.to_bytes(2, "little")
    else:
        longitud = header_len.to_bytes(4, "little")
    return magia + longitud + cabecera.encode("latin1") + datos


@pytest.mark.parametrize(
    "fallo,exc_esperado,match",
    [
        ("np_save", RuntimeError, "fallo sintético np.save"),
        ("flush", OSError, "fallo sintético de flush"),
        ("fsync", OSError, "fallo sintético de fsync"),
        ("relectura", ErrorInferencia, "No se pudo releer"),
        ("igualdad", ErrorInferencia, "no coincide"),
        ("hashes", RuntimeError, "fallo sintético hashes"),
        ("publicacion", ErrorInferencia, "No se pudo publicar"),
    ],
)
def test_h05_fallo_propaga_sin_salida_ni_temporales(
    datos_base, monkeypatch, fallo, exc_esperado, match
):
    tmp_path: Path = datos_base["tmp_path"]
    salida: Path = datos_base["salida"]

    if fallo == "np_save":
        def save_fallo(*args, **kwargs):
            raise RuntimeError("fallo sintético np.save")

        monkeypatch.setattr(pl.np, "save", save_fallo)
    elif fallo == "flush":
        _instalar_fdopen_proxy(monkeypatch, error_flush=True)
    elif fallo == "fsync":
        def fsync_fallo(descriptor):
            raise OSError("fallo sintético de fsync")

        monkeypatch.setattr(pl.os, "fsync", fsync_fallo)
    elif fallo == "relectura":
        _instalar_fdopen_proxy(monkeypatch, error_seek=True)
    elif fallo == "igualdad":
        ceros = _bytes_npy_con_version(
            np.zeros((3000, 3), dtype=np.float32), (1, 0)
        )

        def leer_ceros(archivo):
            return ceros

        monkeypatch.setattr(pl, "_leer_bytes_temporales", leer_ceros)
    elif fallo == "hashes":
        def hashes_fallo(arreglo_final, datos_finales):
            raise RuntimeError("fallo sintético hashes")

        monkeypatch.setattr(pl, "_calcular_hashes_finales", hashes_fallo)
    elif fallo == "publicacion":
        if os.name == "nt":
            def rename_fallo(origen, destino):
                raise OSError("fallo sintético de rename")

            monkeypatch.setattr(pl.os, "rename", rename_fallo)
        else:
            def link_fallo(origen, destino, **kwargs):
                raise OSError("fallo sintético de link")

            monkeypatch.setattr(pl.os, "link", link_fallo)
    else:  # pragma: no cover
        raise AssertionError(fallo)

    with pytest.raises(exc_esperado, match=match):
        InferenciaPipeline.ejecutar(
            datos_base["ruta_entrada"],
            datos_base["hashes"],
            ruta_npy_tensor_salida=salida,
        )

    assert not salida.exists()
    _sin_temporales(tmp_path)


def test_h05_publicacion_con_destino_en_rename_es_destino_existente(
    datos_base, monkeypatch
):
    tmp_path: Path = datos_base["tmp_path"]
    salida: Path = datos_base["salida"]

    if os.name == "nt":
        def rename_destino(origen, destino):
            raise FileExistsError("ya existe")

        monkeypatch.setattr(pl.os, "rename", rename_destino)
    else:
        def link_destino(origen, destino, **kwargs):
            raise FileExistsError("ya existe")

        monkeypatch.setattr(pl.os, "link", link_destino)

    with pytest.raises(ErrorDestinoExistente):
        InferenciaPipeline.ejecutar(
            datos_base["ruta_entrada"],
            datos_base["hashes"],
            ruta_npy_tensor_salida=salida,
        )

    assert not salida.exists()
    _sin_temporales(tmp_path)


@pytest.mark.parametrize(
    "excepcion", [KeyboardInterrupt, SystemExit], ids=["KeyboardInterrupt", "SystemExit"]
)
def test_h05_excepcion_base_en_guardado_propaga_y_limpia(
    datos_base, monkeypatch, excepcion
):
    tmp_path: Path = datos_base["tmp_path"]
    salida: Path = datos_base["salida"]

    def save_base(*args, **kwargs):
        raise excepcion("interrupción sintética")

    monkeypatch.setattr(pl.np, "save", save_base)

    with pytest.raises(excepcion):
        InferenciaPipeline.ejecutar(
            datos_base["ruta_entrada"],
            datos_base["hashes"],
            ruta_npy_tensor_salida=salida,
        )

    assert not salida.exists()
    _sin_temporales(tmp_path)


@pytest.mark.parametrize(
    "excepcion", [KeyboardInterrupt, SystemExit], ids=["KeyboardInterrupt", "SystemExit"]
)
def test_h05_excepcion_base_en_predict_propaga_sin_temporales(
    datos_base, excepcion
):
    tmp_path: Path = datos_base["tmp_path"]
    salida: Path = datos_base["salida"]
    datos_base["modelo"].error_predecir = excepcion("interrupción sintética")

    with pytest.raises(excepcion):
        InferenciaPipeline.ejecutar(
            datos_base["ruta_entrada"],
            datos_base["hashes"],
            ruta_npy_tensor_salida=salida,
        )

    assert not salida.exists()
    _sin_temporales(tmp_path)


# --- H-08: formato NPY estricto --------------------------------------------


@pytest.mark.parametrize("version", [(1, 0), (2, 0)], ids=["NPY_1.0", "NPY_2.0"])
def test_h08_versiones_npy_validas_aceptadas(datos_base, version):
    ruta_entrada: Path = datos_base["ruta_entrada"]
    arreglo = datos_base["arreglo"]
    raw = _bytes_npy_con_version(arreglo, version)
    ruta_entrada.write_bytes(raw)
    hashes = dict(datos_base["hashes"])
    hashes["sha256_npy_file"] = hashlib.sha256(raw).hexdigest()
    hashes["sha256_npy_array"] = hashlib.sha256(
        arreglo.tobytes(order="C")
    ).hexdigest()

    resultado = InferenciaPipeline.ejecutar(
        ruta_entrada,
        hashes,
        ruta_npy_tensor_salida=datos_base["salida"],
    )

    assert resultado.estado_ejecucion == "COMPLETADO"
    assert resultado.sha256_npy_array_entrada == hashes["sha256_npy_array"]
    assert resultado.sha256_npy_file_entrada == hashes["sha256_npy_file"]
    assert datos_base["salida"].is_file()


def test_h08_version_npy_3_rechazada(datos_base):
    ruta_entrada: Path = datos_base["ruta_entrada"]
    arreglo = datos_base["arreglo"]
    raw = _bytes_npy_con_version(arreglo, (3, 0))
    ruta_entrada.write_bytes(raw)
    hashes = dict(datos_base["hashes"])
    hashes["sha256_npy_file"] = hashlib.sha256(raw).hexdigest()
    hashes["sha256_npy_array"] = hashlib.sha256(
        arreglo.tobytes(order="C")
    ).hexdigest()
    bytes_antes = ruta_entrada.read_bytes()

    with pytest.raises(ErrorIntegridadNPY, match="Versión de formato NPY") as exc:
        InferenciaPipeline.ejecutar(
            ruta_entrada,
            hashes,
            ruta_npy_tensor_salida=datos_base["salida"],
        )

    assert exc.value.codigo == "ERROR_INTEGRIDAD_NPY"
    assert ruta_entrada.read_bytes() == bytes_antes
    assert datos_base["gestor"].llamadas == 0
    assert not datos_base["salida"].exists()
    _sin_temporales(datos_base["tmp_path"])


@pytest.mark.parametrize(
    "caso,match",
    [
        ("dtype_f8", "Dtype incompatible"),
        ("dtype_objeto", "Dtype incompatible"),
        ("fortran_order", "C-order"),
        ("forma", "Forma incompatible"),
    ],
)
def test_h08_cabecera_incompatible_rechazada(datos_base, caso, match):
    ruta_entrada: Path = datos_base["ruta_entrada"]
    arreglo = datos_base["arreglo"]

    if caso == "dtype_f8":
        raw = _bytes_npy_manual(
            descr="<f8",
            datos=np.zeros((3000, 3), dtype=np.float64).tobytes(order="C"),
        )
    elif caso == "dtype_objeto":
        raw = _bytes_npy_manual(
            descr="|O", datos=arreglo.tobytes(order="C")
        )
    elif caso == "fortran_order":
        raw = _bytes_npy_manual(
            fortran_order=True, datos=arreglo.tobytes(order="C")
        )
    elif caso == "forma":
        raw = _bytes_npy_manual(
            forma=(3, 3000), datos=arreglo.tobytes(order="C")
        )
    else:  # pragma: no cover
        raise AssertionError(caso)

    ruta_entrada.write_bytes(raw)
    hashes = {
        "sha256_npy_array": hashlib.sha256(
            arreglo.tobytes(order="C")
        ).hexdigest(),
        "sha256_npy_file": hashlib.sha256(raw).hexdigest(),
    }

    with pytest.raises(ErrorIntegridadNPY, match=match) as exc:
        InferenciaPipeline.ejecutar(
            ruta_entrada,
            hashes,
            ruta_npy_tensor_salida=datos_base["salida"],
        )

    assert exc.value.codigo == "ERROR_INTEGRIDAD_NPY"
    assert datos_base["gestor"].llamadas == 0
    assert not datos_base["salida"].exists()
    _sin_temporales(datos_base["tmp_path"])


@pytest.mark.parametrize("modo", ["insuficiente", "extra"], ids=["insuficiente", "extra"])
def test_h08_tamano_incompatible_rechazado(datos_base, modo):
    ruta_entrada: Path = datos_base["ruta_entrada"]
    arreglo = datos_base["arreglo"]
    datos = arreglo.tobytes(order="C")
    if modo == "insuficiente":
        datos = datos[:-4]
    else:
        datos = datos + b"\x00"
    raw = _bytes_npy_manual(datos=datos)
    ruta_entrada.write_bytes(raw)
    hashes = {
        "sha256_npy_array": hashlib.sha256(
            arreglo.tobytes(order="C")
        ).hexdigest(),
        "sha256_npy_file": hashlib.sha256(raw).hexdigest(),
    }

    with pytest.raises(ErrorIntegridadNPY, match="Tamaño incompatible"):
        InferenciaPipeline.ejecutar(
            ruta_entrada,
            hashes,
            ruta_npy_tensor_salida=datos_base["salida"],
        )

    assert datos_base["gestor"].llamadas == 0
    assert not datos_base["salida"].exists()


def test_h08_cabecera_corrupta_rechazada(datos_base):
    ruta_entrada: Path = datos_base["ruta_entrada"]
    arreglo = datos_base["arreglo"]
    raw = _bytes_npy_manual(
        header_text="esto no es un diccionario",
        datos=arreglo.tobytes(order="C"),
    )
    ruta_entrada.write_bytes(raw)
    hashes = {
        "sha256_npy_array": hashlib.sha256(
            arreglo.tobytes(order="C")
        ).hexdigest(),
        "sha256_npy_file": hashlib.sha256(raw).hexdigest(),
    }

    with pytest.raises(ErrorIntegridadNPY, match="Cabecera NPY inválida"):
        InferenciaPipeline.ejecutar(
            ruta_entrada,
            hashes,
            ruta_npy_tensor_salida=datos_base["salida"],
        )

    assert datos_base["gestor"].llamadas == 0
    assert not datos_base["salida"].exists()


@pytest.mark.parametrize("valor", [np.nan, np.inf, -np.inf], ids=["nan", "inf", "menos_inf"])
def test_h08_no_finitos_rechazados_con_hashes_correctos(
    tmp_path, monkeypatch, valor
):
    arreglo = _entrada_sintetica()
    arreglo[10, 1] = valor
    ruta = tmp_path / "crudo.npy"
    np.save(ruta, arreglo, allow_pickle=False)
    hashes = {
        "sha256_npy_array": hashlib.sha256(
            arreglo.tobytes(order="C")
        ).hexdigest(),
        "sha256_npy_file": hashlib.sha256(ruta.read_bytes()).hexdigest(),
    }
    salida = tmp_path / "tensor_final.npy"
    gestor, modelo = _configurar_modelo_falso(monkeypatch)

    with pytest.raises(ErrorIntegridadNPY, match="NaN o Inf"):
        InferenciaPipeline.ejecutar(
            ruta,
            hashes,
            ruta_npy_tensor_salida=salida,
        )

    assert gestor.llamadas == 0
    assert modelo.tensores_recibidos == []
    assert not salida.exists()
    _sin_temporales(tmp_path)


def test_h08_objeto_rechazado_antes_de_deserializar(tmp_path, monkeypatch):
    ruta = tmp_path / "crudo.npy"
    np.save(
        ruta,
        np.full((3000, 3), {"canal": "Z"}, dtype=object),
        allow_pickle=True,
    )
    hashes = {
        "sha256_npy_array": "0" * 64,
        "sha256_npy_file": hashlib.sha256(ruta.read_bytes()).hexdigest(),
    }
    salida = tmp_path / "tensor_final.npy"
    gestor, modelo = _configurar_modelo_falso(monkeypatch)
    np_load_original = np.load
    llamadas: list[dict[str, object]] = []

    def espia_np_load(*args, **kwargs):
        llamadas.append(dict(kwargs))
        return np_load_original(*args, **kwargs)

    monkeypatch.setattr(pl.np, "load", espia_np_load)

    with pytest.raises(ErrorIntegridadNPY, match="Dtype incompatible"):
        InferenciaPipeline.ejecutar(
            ruta,
            hashes,
            ruta_npy_tensor_salida=salida,
        )

    # La cabecera se rechaza antes de cualquier np.load: nada se deserializa.
    assert llamadas == []
    assert gestor.llamadas == 0
    assert modelo.tensores_recibidos == []
    assert not salida.exists()
    _sin_temporales(tmp_path)
