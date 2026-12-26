"""Pruebas del gestor del modelo CNN V1 congelado.

Las pruebas de integridad alteran únicamente copias temporales de los
artefactos; nunca modifican los archivos originales de ``ia/pesos/cnn_v1``.
No requieren conexión a Internet.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

from ia.gestor_modelos.gestor import (
    DIRECTORIO_ARTEFACTOS,
    ArtefactoNoEncontradoError,
    HashIncoherenteError,
    ModeloCNNV1,
    verificar_artefactos,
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

PESOS_DIGEST_ESPERADO = (
    "740d8c9af0df7272ad8d83e2c358aa27c3c9c076ee6d42ea722995578c1ec9b8"
)


@pytest.fixture(autouse=True)
def _reiniciar_singleton_entre_pruebas():
    with ModeloCNNV1._lock:
        ModeloCNNV1._instancia = None
    yield
    with ModeloCNNV1._lock:
        ModeloCNNV1._instancia = None


@pytest.fixture(scope="module")
def modelo_real():
    """Carga real única del modelo para las pruebas de contrato."""

    with ModeloCNNV1._lock:
        ModeloCNNV1._instancia = None
    instancia = ModeloCNNV1.obtener_instancia()
    yield instancia
    with ModeloCNNV1._lock:
        ModeloCNNV1._instancia = None


def test_importar_modulo_no_carga_modelo():
    raiz = Path(__file__).resolve().parents[2]
    codigo = (
        "import sys; "
        "import ia.gestor_modelos.gestor as gestor; "
        "assert gestor.ModeloCNNV1._instancia is None; "
        "assert 'keras' not in sys.modules; "
        "assert 'tensorflow' not in sys.modules"
    )
    resultado = subprocess.run(
        [sys.executable, "-c", codigo],
        cwd=raiz,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert resultado.returncode == 0, resultado.stderr or resultado.stdout


def test_carga_se_realiza_al_solicitarlo_por_primera_vez(monkeypatch, modelo_real):
    import keras

    with ModeloCNNV1._lock:
        ModeloCNNV1._instancia = None

    llamadas = []

    def cargar_simulado(*args, **kwargs):
        llamadas.append((args, kwargs))
        return modelo_real._modelo

    monkeypatch.setattr(keras.models, "load_model", cargar_simulado)

    assert ModeloCNNV1._instancia is None
    primera = ModeloCNNV1.obtener_instancia()
    assert primera is not None
    assert len(llamadas) == 1
    assert llamadas[0][1].get("compile") is False
    assert llamadas[0][1].get("safe_mode") is True

    segunda = ModeloCNNV1.obtener_instancia()
    assert segunda is primera
    assert len(llamadas) == 1


def test_solicitudes_concurrentes_reutilizan_misma_instancia(
    monkeypatch, modelo_real
):
    import keras

    with ModeloCNNV1._lock:
        ModeloCNNV1._instancia = None

    bloqueo = threading.Lock()
    llamadas = []

    def cargar_simulado(*args, **kwargs):
        with bloqueo:
            llamadas.append(1)
        time.sleep(0.05)
        return modelo_real._modelo

    monkeypatch.setattr(keras.models, "load_model", cargar_simulado)

    barrera = threading.Barrier(8)

    def tarea():
        barrera.wait(timeout=10)
        return ModeloCNNV1.obtener_instancia()

    with ThreadPoolExecutor(max_workers=8) as executor:
        instancias = list(executor.map(lambda _: tarea(), range(8)))

    assert len(llamadas) == 1
    assert all(instancia is instancias[0] for instancia in instancias)


def test_seis_artefactos_coinciden_con_hashes():
    hashes = verificar_artefactos(DIRECTORIO_ARTEFACTOS)
    assert set(hashes) == set(HASHES_ESPERADOS)

    inventario = json.loads(
        (DIRECTORIO_ARTEFACTOS / "inventario_sha256.json").read_text(encoding="utf-8")
    )
    assert set(inventario) == set(HASHES_ESPERADOS)

    for nombre, esperado in HASHES_ESPERADOS.items():
        ruta = DIRECTORIO_ARTEFACTOS / nombre
        real = hashlib.sha256(ruta.read_bytes()).hexdigest()
        assert real == esperado
        assert hashes[nombre] == esperado
        assert inventario[nombre]["sha256"].lower() == esperado
        assert inventario[nombre]["bytes"] == ruta.stat().st_size


def test_hash_alterado_produce_error_explicito(tmp_path, monkeypatch):
    copia = tmp_path / "cnn_v1"
    shutil.copytree(DIRECTORIO_ARTEFACTOS, copia)

    ruta_modelo = copia / "mejor_modelo_cnn_v1.keras"
    contenido = bytearray(ruta_modelo.read_bytes())
    contenido[-1] ^= 0xFF
    ruta_modelo.write_bytes(contenido)

    with pytest.raises(HashIncoherenteError, match="mejor_modelo_cnn_v1.keras"):
        verificar_artefactos(copia)

    import keras

    def fallo_si_carga(*args, **kwargs):
        raise AssertionError("No debe cargarse el modelo si la integridad falla")

    monkeypatch.setattr(keras.models, "load_model", fallo_si_carga)

    with ModeloCNNV1._lock:
        ModeloCNNV1._instancia = None
    with pytest.raises(HashIncoherenteError, match="mejor_modelo_cnn_v1.keras"):
        ModeloCNNV1.obtener_instancia(copia)
    assert ModeloCNNV1._instancia is None


def test_archivo_ausente_produce_error_explicito(tmp_path):
    copia = tmp_path / "cnn_v1"
    shutil.copytree(DIRECTORIO_ARTEFACTOS, copia)
    (copia / "seleccion_umbral_v1.json").unlink()

    with pytest.raises(
        ArtefactoNoEncontradoError, match="seleccion_umbral_v1.json"
    ):
        verificar_artefactos(copia)

    with ModeloCNNV1._lock:
        ModeloCNNV1._instancia = None
    with pytest.raises(
        ArtefactoNoEncontradoError, match="seleccion_umbral_v1.json"
    ):
        ModeloCNNV1.obtener_instancia(copia)
    assert ModeloCNNV1._instancia is None


def test_arquitectura_y_dimensiones_entrada_salida(modelo_real):
    adaptador = modelo_real.adaptador
    assert adaptador.input_shape == (None, 3000, 3)
    assert adaptador.output_shape == (None, 1)
    assert modelo_real._modelo.count_params() == 44705
    assert len(modelo_real._modelo.layers) == 16


def test_adaptador_expone_version_y_umbral(modelo_real):
    assert modelo_real.version == "CNN_V1"
    assert modelo_real.adaptador.version == "CNN_V1"
    assert modelo_real.threshold == 0.2927532196044922
    assert modelo_real.adaptador.threshold == 0.2927532196044922

    seleccion = json.loads(
        (DIRECTORIO_ARTEFACTOS / "seleccion_umbral_v1.json").read_text(
            encoding="utf-8"
        )
    )
    assert seleccion["umbral"] == modelo_real.adaptador.threshold
    assert seleccion["version"] == modelo_real.adaptador.version


def test_predecir_devuelve_forma_1_1_para_una_muestra(modelo_real):
    tensor = np.zeros((3000, 3), dtype=np.float32)
    salida = modelo_real.predecir(tensor)
    assert isinstance(salida, np.ndarray)
    assert salida.shape == (1, 1)
    assert salida.dtype == np.float32

    salida_lote = modelo_real.predecir(
        np.zeros((2, 3000, 3), dtype=np.float32)
    )
    assert salida_lote.shape == (2, 1)


def test_salida_finita_en_rango_sigmoide(modelo_real):
    salida = modelo_real.predecir(np.zeros((3000, 3), dtype=np.float32))
    assert np.isfinite(salida).all()
    assert float(salida.min()) >= 0.0
    assert float(salida.max()) <= 1.0


def test_cnn_conserva_arquitectura_y_pesos_originales(modelo_real):
    ruta_modelo = DIRECTORIO_ARTEFACTOS / "mejor_modelo_cnn_v1.keras"
    assert (
        hashlib.sha256(ruta_modelo.read_bytes()).hexdigest()
        == HASHES_ESPERADOS["mejor_modelo_cnn_v1.keras"]
    )

    modelo = modelo_real._modelo
    assert modelo.count_params() == 44705
    tipos = [capa.__class__.__name__ for capa in modelo.layers]
    assert tipos == [
        "Conv1D",
        "BatchNormalization",
        "ReLU",
        "MaxPooling1D",
        "Conv1D",
        "BatchNormalization",
        "ReLU",
        "MaxPooling1D",
        "Conv1D",
        "BatchNormalization",
        "ReLU",
        "MaxPooling1D",
        "GlobalAveragePooling1D",
        "Dense",
        "Dropout",
        "Dense",
    ]

    digest = hashlib.sha256()
    for capa in modelo.layers:
        for peso in capa.weights:
            arreglo = np.asarray(peso.numpy())
            digest.update(capa.name.encode("utf-8"))
            digest.update(peso.name.encode("utf-8"))
            digest.update(str(arreglo.dtype).encode("ascii"))
            digest.update(str(arreglo.shape).encode("ascii"))
            digest.update(arreglo.tobytes(order="C"))
    assert digest.hexdigest() == PESOS_DIGEST_ESPERADO


def test_predecir_rechaza_tensor_incompatible(modelo_real):
    with pytest.raises(ValueError):
        modelo_real.predecir(np.zeros((10, 3), dtype=np.float32))
    with pytest.raises(ValueError):
        modelo_real.predecir(np.zeros((3000, 3), dtype=np.float64))
    with pytest.raises(ValueError):
        modelo_real.predecir(np.full((3000, 3), np.nan, dtype=np.float32))
