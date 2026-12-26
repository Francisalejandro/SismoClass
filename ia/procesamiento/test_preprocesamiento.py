"""Pruebas del preprocesamiento congelado de CNN V1.

Las pruebas usan vectores sintéticos para verificar la fórmula aprobada y el
contrato de entrada/salida. No demuestran paridad numérica histórica con el
entrenamiento ni requieren conexión a Internet. Las pruebas de estadísticas
alteradas trabajan únicamente sobre copias temporales; nunca modifican los
artefactos originales de ``ia/pesos/cnn_v1``.
"""

from __future__ import annotations

import hashlib
import os

import numpy as np
import pytest

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

from ia.gestor_modelos.gestor import (
    DIRECTORIO_ARTEFACTOS,
    ModeloCNNV1,
    verificar_artefactos,
)
from ia.procesamiento import preprocesamiento as pp
from ia.procesamiento.preprocesamiento import (
    DESVIACION_TRAIN_ESPERADA,
    FORMA_ENTRADA_ESPERADA,
    MEDIA_TRAIN_ESPERADA,
    EntradaInvalidaError,
    EstadisticasInvalidasError,
    EstadisticasNoEncontradasError,
    OrdenCanalesInvalidoError,
    ResultadoNoFinitoError,
    cargar_estadisticas,
    estandarizar,
    pipeline_completo,
    restar_media_temporal,
    validar_entrada,
    verificar_orden_zne,
)

HASHES_ESPERADOS = {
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


def _entrada_sintetica() -> np.ndarray:
    tiempo = np.arange(3000, dtype=np.float32)
    entrada = np.empty((3000, 3), dtype=np.float32)
    entrada[:, 0] = (tiempo % 101 - 50) * 2.0
    entrada[:, 1] = (tiempo % 73 - 36) * 3.0 + 100.0
    entrada[:, 2] = (tiempo % 37 - 18) * 5.0 - 7.0
    return entrada


def _formula_con_estadisticas(
    entrada: np.ndarray,
    media_train: np.ndarray,
    desviacion_train: np.ndarray,
) -> np.ndarray:
    x64 = entrada.astype(np.float64)
    media_temporal = np.mean(x64, axis=0, dtype=np.float64)
    x1 = x64 - media_temporal[None, :]
    media64 = media_train.astype(np.float64)
    desviacion64 = desviacion_train.astype(np.float64)
    z = (x1 - media64[None, :]) / desviacion64[None, :]
    return z.astype(np.float32)


def _formula_aprobada(entrada: np.ndarray) -> np.ndarray:
    media_train, desviacion_train = cargar_estadisticas()
    return _formula_con_estadisticas(entrada, media_train, desviacion_train)


@pytest.fixture
def entrada_sintetica() -> np.ndarray:
    return _entrada_sintetica()


def test_entrada_valida_se_acepta(entrada_sintetica):
    resultado = validar_entrada(entrada_sintetica)
    assert resultado is entrada_sintetica
    assert resultado.shape == (3000, 3)
    assert resultado.dtype == np.dtype("<f4")


def test_rechaza_tipo_de_objeto_incorrecto(entrada_sintetica):
    entradas_invalidas = [
        None,
        "ZNE",
        [],
        entrada_sintetica.tolist(),
        object(),
        np.ma.array(entrada_sintetica),
    ]
    for entrada in entradas_invalidas:
        with pytest.raises(EntradaInvalidaError, match="numpy.ndarray"):
            validar_entrada(entrada)

    with pytest.raises(EntradaInvalidaError, match="numpy.ndarray"):
        pipeline_completo(entrada_sintetica.tolist())


@pytest.mark.parametrize(
    "forma",
    [
        (3, 3000),
        (2999, 3),
        (3001, 3),
        (3000, 2),
        (3000, 4),
        (3000,),
        (3000, 3, 1),
        (1, 3000, 3),
        (0, 3),
    ],
)
def test_rechaza_formas_incorrectas(forma):
    entrada = np.zeros(forma, dtype=np.float32)
    with pytest.raises(EntradaInvalidaError, match="forma"):
        validar_entrada(entrada)
    with pytest.raises(EntradaInvalidaError, match="forma"):
        pipeline_completo(entrada)


@pytest.mark.parametrize(
    "dtype",
    [
        np.float64,
        np.float16,
        np.int32,
        np.int16,
        np.uint8,
        np.bool_,
        np.complex64,
    ],
)
def test_rechaza_dtype_incompatible(dtype):
    entrada = np.zeros((3000, 3), dtype=dtype)
    with pytest.raises(EntradaInvalidaError, match="dtype"):
        validar_entrada(entrada)


def test_rechaza_endianess_incorrecto():
    entrada = np.zeros((3000, 3), dtype=">f4")
    assert entrada.dtype.str == ">f4"
    with pytest.raises(EntradaInvalidaError, match="dtype"):
        validar_entrada(entrada)
    with pytest.raises(EntradaInvalidaError, match="dtype"):
        pipeline_completo(entrada)


def test_rechaza_arrays_no_c_contiguos():
    transpuesto = np.zeros((3, 3000), dtype=np.float32).T
    por_salto = np.zeros((6000, 3), dtype=np.float32)[::2]
    invertido = np.zeros((3000, 3), dtype=np.float32)[::-1]

    for entrada in (transpuesto, por_salto, invertido):
        assert entrada.shape == (3000, 3)
        assert entrada.dtype == np.dtype("<f4")
        assert not entrada.flags.c_contiguous
        with pytest.raises(EntradaInvalidaError, match="C-contigu"):
            validar_entrada(entrada)
        with pytest.raises(EntradaInvalidaError, match="C-contigu"):
            pipeline_completo(entrada)


@pytest.mark.parametrize(
    ("posicion", "valor"),
    [
        ((0, 0), np.nan),
        ((1500, 1), np.inf),
        ((2999, 2), -np.inf),
    ],
)
def test_rechaza_nan_e_infinitos(entrada_sintetica, posicion, valor):
    entrada = entrada_sintetica.copy()
    entrada[posicion] = valor
    with pytest.raises(EntradaInvalidaError, match="NaN o Inf"):
        validar_entrada(entrada)
    with pytest.raises(EntradaInvalidaError, match="NaN o Inf"):
        pipeline_completo(entrada)


def test_verifica_orden_canales_cuando_se_proporciona(entrada_sintetica):
    esperado = _formula_aprobada(entrada_sintetica)
    for orden in ("ZNE", ("Z", "N", "E"), ("HHZ", "HHN", "HHE")):
        assert verificar_orden_zne(orden) is None
        tensor = pipeline_completo(entrada_sintetica, canales_orden=orden)
        assert np.array_equal(tensor, esperado)

    tensor_posicional = pipeline_completo(entrada_sintetica, "ZNE")
    assert np.array_equal(tensor_posicional, esperado)


@pytest.mark.parametrize(
    "orden",
    [
        "ENZ",
        "ZEN",
        "zne",
        "",
        ("N", "Z", "E"),
        ("HHN", "HHZ", "HHE"),
        ["Z", "N", "E"],
        123,
        b"ZNE",
    ],
)
def test_rechaza_orden_canales_incompatible(entrada_sintetica, orden):
    with pytest.raises(OrdenCanalesInvalidoError):
        verificar_orden_zne(orden)
    with pytest.raises(OrdenCanalesInvalidoError):
        pipeline_completo(entrada_sintetica, canales_orden=orden)


def test_sin_metadato_de_canales_no_adivina_ni_reordena(entrada_sintetica):
    assert verificar_orden_zne(None) is None

    por_defecto = pipeline_completo(entrada_sintetica)
    explicito_none = pipeline_completo(
        entrada_sintetica, canales_orden=None
    )
    con_zne = pipeline_completo(entrada_sintetica, canales_orden="ZNE")
    esperado = _formula_aprobada(entrada_sintetica)

    assert np.array_equal(por_defecto, explicito_none)
    assert np.array_equal(por_defecto, con_zne)
    assert np.array_equal(por_defecto, esperado)

    permutada = entrada_sintetica[:, [1, 0, 2]].copy()
    tensor_permutado = pipeline_completo(permutada)
    assert not np.array_equal(tensor_permutado, esperado)
    assert np.array_equal(tensor_permutado, _formula_aprobada(permutada))


def test_uso_estadisticas_congeladas_desde_npz(
    monkeypatch, entrada_sintetica
):
    llamadas = []
    np_load_original = np.load

    def espia_np_load(*args, **kwargs):
        llamadas.append(dict(kwargs))
        return np_load_original(*args, **kwargs)

    ruta_stats = (
        DIRECTORIO_ARTEFACTOS / "estadisticas_normalizacion.npz"
    )
    hash_antes = hashlib.sha256(ruta_stats.read_bytes()).hexdigest()

    monkeypatch.setattr(pp.np, "load", espia_np_load)
    media_train, desviacion_train = cargar_estadisticas()
    tensor = pipeline_completo(entrada_sintetica)

    assert llamadas
    assert all(
        llamada.get("allow_pickle") is False for llamada in llamadas
    )
    assert media_train.dtype == np.dtype("<f4")
    assert desviacion_train.dtype == np.dtype("<f4")
    assert media_train.shape == (3,)
    assert desviacion_train.shape == (3,)
    assert np.array_equal(
        media_train,
        np.asarray(MEDIA_TRAIN_ESPERADA, dtype=np.float32),
    )
    assert np.array_equal(
        desviacion_train,
        np.asarray(DESVIACION_TRAIN_ESPERADA, dtype=np.float32),
    )

    with np_load_original(ruta_stats, allow_pickle=False) as archivo:
        assert np.array_equal(media_train, archivo["media_train"])
        assert np.array_equal(
            desviacion_train, archivo["desviacion_train"]
        )

    assert np.array_equal(
        tensor,
        _formula_con_estadisticas(
            entrada_sintetica, media_train, desviacion_train
        ),
    )

    x64 = entrada_sintetica.astype(np.float64)
    media_entrada = np.mean(x64, axis=0, dtype=np.float64)
    desviacion_entrada = np.std(x64, axis=0, dtype=np.float64)
    assert not np.allclose(media_entrada, media_train.astype(np.float64))
    assert not np.allclose(
        desviacion_entrada, desviacion_train.astype(np.float64)
    )

    x1_entrada = x64 - media_entrada[None, :]
    media_centrada = np.mean(x1_entrada, axis=0, dtype=np.float64)
    desviacion_centrada = np.std(x1_entrada, axis=0, dtype=np.float64)
    recalculado = (
        (x1_entrada - media_centrada[None, :])
        / desviacion_centrada[None, :]
    ).astype(np.float32)
    assert not np.array_equal(tensor, recalculado)

    hash_despues = hashlib.sha256(ruta_stats.read_bytes()).hexdigest()
    assert hash_despues == hash_antes


def test_aplicacion_exacta_formula_aprobada(entrada_sintetica):
    media_train, desviacion_train = cargar_estadisticas()
    esperado = _formula_con_estadisticas(
        entrada_sintetica, media_train, desviacion_train
    )
    tensor = pipeline_completo(entrada_sintetica)

    assert np.array_equal(tensor, esperado)
    assert tensor.tobytes(order="C") == esperado.tobytes(order="C")

    x1 = restar_media_temporal(entrada_sintetica)
    x64 = entrada_sintetica.astype(np.float64)
    media_temporal = np.mean(x64, axis=0, dtype=np.float64)
    assert x1.dtype == np.dtype("<f8")
    assert np.array_equal(x1, x64 - media_temporal[None, :])

    z = estandarizar(x1, media_train, desviacion_train)
    media64 = media_train.astype(np.float64)
    desviacion64 = desviacion_train.astype(np.float64)
    z_esperado = (x1 - media64[None, :]) / desviacion64[None, :]
    assert z.dtype == np.dtype("<f8")
    assert np.array_equal(z, z_esperado)
    assert np.array_equal(estandarizar(x1), z)


def test_salida_float32_c_contigua_y_forma_correcta(entrada_sintetica):
    tensor = pipeline_completo(entrada_sintetica)
    assert type(tensor) is np.ndarray
    assert tensor.shape == (3000, 3)
    assert tensor.dtype == np.dtype("<f4")
    assert tensor.flags.c_contiguous
    assert np.isfinite(tensor).all()
    assert not np.shares_memory(tensor, entrada_sintetica)


def test_pipeline_es_determinista(entrada_sintetica):
    primera = pipeline_completo(entrada_sintetica, canales_orden="ZNE")
    segunda = pipeline_completo(entrada_sintetica, canales_orden="ZNE")
    tercera = pipeline_completo(
        entrada_sintetica.copy(), canales_orden="ZNE"
    )
    assert np.array_equal(primera, segunda)
    assert np.array_equal(primera, tercera)
    assert primera.tobytes(order="C") == segunda.tobytes(order="C")
    assert primera.tobytes(order="C") == tercera.tobytes(order="C")


def test_entrada_original_permanece_inmutable(entrada_sintetica):
    antes = entrada_sintetica.copy(order="C")
    bytes_antes = entrada_sintetica.tobytes(order="C")

    validar_entrada(entrada_sintetica)
    restar_media_temporal(entrada_sintetica)
    pipeline_completo(entrada_sintetica, canales_orden="ZNE")

    assert np.array_equal(entrada_sintetica, antes)
    assert entrada_sintetica.tobytes(order="C") == bytes_antes
    assert entrada_sintetica.shape == (3000, 3)
    assert entrada_sintetica.dtype == np.dtype("<f4")


@pytest.mark.parametrize("tipo_constante", ["ceros", "constantes"])
def test_acepta_canales_constantes_sin_qc_adicional(
    tipo_constante,
):
    if tipo_constante == "ceros":
        entrada = np.zeros((3000, 3), dtype=np.float32)
    else:
        entrada = np.empty((3000, 3), dtype=np.float32)
        entrada[:, 0] = 5.0
        entrada[:, 1] = -120.0
        entrada[:, 2] = 0.25

    tensor = pipeline_completo(entrada, canales_orden="ZNE")
    assert tensor.shape == FORMA_ENTRADA_ESPERADA
    assert tensor.dtype == np.dtype("<f4")
    assert np.isfinite(tensor).all()
    assert np.array_equal(tensor, _formula_aprobada(entrada))


@pytest.mark.parametrize("valor_no_finito", [np.inf, np.nan])
def test_rechaza_resultado_final_no_finito(
    monkeypatch, entrada_sintetica, valor_no_finito
):
    def estandarizar_no_finito(*args, **kwargs):
        return np.full(
            FORMA_ENTRADA_ESPERADA,
            valor_no_finito,
            dtype=np.float64,
        )

    monkeypatch.setattr(pp, "estandarizar", estandarizar_no_finito)
    with pytest.raises(ResultadoNoFinitoError, match="NaN o Inf"):
        pipeline_completo(entrada_sintetica)


def test_estadisticas_ausentes_producen_error_explicito(
    tmp_path, monkeypatch
):
    ruta = tmp_path / "no_existe.npz"
    monkeypatch.setattr(pp, "RUTA_ESTADISTICAS", ruta)
    with pytest.raises(EstadisticasNoEncontradasError, match="estadísticas"):
        cargar_estadisticas()


def _estadisticas_base() -> dict[str, np.ndarray]:
    return {
        "media_train": np.asarray(
            MEDIA_TRAIN_ESPERADA, dtype=np.float32
        ),
        "desviacion_train": np.asarray(
            DESVIACION_TRAIN_ESPERADA, dtype=np.float32
        ),
        "canales": np.asarray(["Z", "N", "E"], dtype="<U1"),
        "frecuencia_hz": np.asarray(100, dtype=np.int64),
        "muestras": np.asarray(3000, dtype=np.int64),
    }


def _casos_estadisticas_invalidas() -> list[dict[str, np.ndarray]]:
    media_alterada = np.asarray(
        MEDIA_TRAIN_ESPERADA, dtype=np.float32
    ).copy()
    media_alterada[0] = media_alterada[0] + np.float32(1.0)

    desviacion_alterada = np.asarray(
        DESVIACION_TRAIN_ESPERADA, dtype=np.float32
    ).copy()
    desviacion_alterada[1] = desviacion_alterada[1] + np.float32(1.0)

    desviacion_float64 = np.asarray(
        DESVIACION_TRAIN_ESPERADA, dtype=np.float64
    )

    return [
        {"media_train": media_alterada},
        {"desviacion_train": desviacion_alterada},
        {"desviacion_train": desviacion_float64},
        {"media_train": np.asarray(MEDIA_TRAIN_ESPERADA, dtype=np.float32)[:2]},
        {
            "media_train": np.full(
                (3,), np.nan, dtype=np.float32
            )
        },
        {"canales": np.asarray(["E", "N", "Z"], dtype="<U1")},
        {"canales": np.asarray(["Z", "N"], dtype="<U1")},
        {"frecuencia_hz": np.asarray(50, dtype=np.int64)},
        {"frecuencia_hz": np.asarray(100.0, dtype=np.float64)},
        {"muestras": np.asarray(2999, dtype=np.int64)},
        {"muestras": np.asarray(3000, dtype=np.float64)},
    ]


def test_estadisticas_con_valores_o_metadatos_invalidos_se_rechazan(
    tmp_path, monkeypatch
):
    casos = _casos_estadisticas_invalidas()
    for indice, cambios in enumerate(casos):
        datos = _estadisticas_base()
        datos.update(cambios)
        ruta = tmp_path / f"estadisticas_invalidas_{indice}.npz"
        np.savez(ruta, **datos)
        monkeypatch.setattr(pp, "RUTA_ESTADISTICAS", ruta)
        with pytest.raises(EstadisticasInvalidasError):
            cargar_estadisticas()

    datos_sin_clave = _estadisticas_base()
    del datos_sin_clave["canales"]
    ruta = tmp_path / "estadisticas_sin_canales.npz"
    np.savez(ruta, **datos_sin_clave)
    monkeypatch.setattr(pp, "RUTA_ESTADISTICAS", ruta)
    with pytest.raises(EstadisticasInvalidasError, match="claves"):
        cargar_estadisticas()

    datos_extra = _estadisticas_base()
    datos_extra["extra"] = np.asarray(1, dtype=np.int64)
    ruta = tmp_path / "estadisticas_extra.npz"
    np.savez(ruta, **datos_extra)
    monkeypatch.setattr(pp, "RUTA_ESTADISTICAS", ruta)
    with pytest.raises(EstadisticasInvalidasError, match="claves"):
        cargar_estadisticas()


def test_seis_artefactos_originales_intactos():
    hashes = verificar_artefactos(DIRECTORIO_ARTEFACTOS)
    assert set(hashes) == set(HASHES_ESPERADOS)
    for nombre, esperado in HASHES_ESPERADOS.items():
        ruta = DIRECTORIO_ARTEFACTOS / nombre
        real = hashlib.sha256(ruta.read_bytes()).hexdigest()
        assert real == esperado
        assert hashes[nombre] == esperado


@pytest.fixture(scope="module")
def modelo_cnn_v1():
    with ModeloCNNV1._lock:
        ModeloCNNV1._instancia = None
    instancia = ModeloCNNV1.obtener_instancia()
    yield instancia
    with ModeloCNNV1._lock:
        ModeloCNNV1._instancia = None


def test_salida_preprocesada_compatible_con_cnn_v1(
    modelo_cnn_v1, entrada_sintetica
):
    tensor = pipeline_completo(entrada_sintetica, canales_orden="ZNE")
    adaptador = modelo_cnn_v1.adaptador

    assert adaptador.input_shape[1:] == tensor.shape
    assert tensor.dtype == np.dtype("<f4")
    assert tensor.flags.c_contiguous
    assert np.isfinite(tensor).all()

    salida = adaptador.predecir(tensor)
    assert salida.shape == (1, 1)
    assert salida.dtype == np.dtype("<f4")
    assert np.isfinite(salida).all()
