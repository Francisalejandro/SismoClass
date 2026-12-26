"""Pruebas de contrato del adaptador CNN V1 y del umbral congelado."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

from ia.gestor_modelos.gestor import DIRECTORIO_ARTEFACTOS, ModeloCNNV1
from ia.modelos.cnn_v1 import (
    UMBRAL_CONGELADO,
    ModeloIncompatibleError,
    UmbralIncompatibleError,
    cargar_metadatos_umbral,
)


@pytest.fixture(scope="module")
def modelo_cnn():
    with ModeloCNNV1._lock:
        ModeloCNNV1._instancia = None
    instancia = ModeloCNNV1.obtener_instancia()
    yield instancia
    with ModeloCNNV1._lock:
        ModeloCNNV1._instancia = None


def test_adaptador_expone_interfaz_contrato(modelo_cnn):
    adaptador = modelo_cnn.adaptador
    assert adaptador.input_shape == (None, 3000, 3)
    assert adaptador.output_shape == (None, 1)
    assert adaptador.version == "CNN_V1"
    assert adaptador.threshold == 0.2927532196044922


def test_umbral_coincide_con_artefacto_y_hash_del_modelo():
    seleccion = json.loads(
        (DIRECTORIO_ARTEFACTOS / "seleccion_umbral_v1.json").read_text(
            encoding="utf-8"
        )
    )
    hashes = modelo_cnn_hashes_esperados()
    version, umbral = cargar_metadatos_umbral(
        DIRECTORIO_ARTEFACTOS / "seleccion_umbral_v1.json",
        hashes,
    )
    assert version == "CNN_V1"
    assert umbral == UMBRAL_CONGELADO
    assert seleccion["sha256_modelo"] == hashes


def test_umbral_rechaza_hash_de_modelo_distinto(tmp_path):
    seleccion = json.loads(
        (DIRECTORIO_ARTEFACTOS / "seleccion_umbral_v1.json").read_text(
            encoding="utf-8"
        )
    )
    ruta = tmp_path / "seleccion_umbral_v1.json"
    ruta.write_text(json.dumps(seleccion), encoding="utf-8")
    with pytest.raises(UmbralIncompatibleError, match="hash del modelo"):
        cargar_metadatos_umbral(ruta, "0" * 64)


def test_umbral_rechaza_valor_distinto(tmp_path):
    seleccion = json.loads(
        (DIRECTORIO_ARTEFACTOS / "seleccion_umbral_v1.json").read_text(
            encoding="utf-8"
        )
    )
    seleccion["umbral"] = 0.5
    ruta = tmp_path / "seleccion_umbral_v1.json"
    ruta.write_text(json.dumps(seleccion), encoding="utf-8")
    with pytest.raises(UmbralIncompatibleError, match="umbral congelado"):
        cargar_metadatos_umbral(ruta, seleccion["sha256_modelo"])


def test_adaptador_rechaza_modelo_de_arquitectura_incompatible():
    from ia.modelos.cnn_v1 import CNNV1Adapter

    class ModeloFalso:
        input_shape = (None, 10, 3)
        output_shape = (None, 1)
        layers = ()

        def count_params(self):
            return 0

    with pytest.raises(ModeloIncompatibleError, match="Forma de entrada"):
        CNNV1Adapter(
            ModeloFalso(),
            DIRECTORIO_ARTEFACTOS / "seleccion_umbral_v1.json",
            sha256_modelo="0" * 64,
        )


def modelo_cnn_hashes_esperados() -> str:
    import hashlib

    ruta = DIRECTORIO_ARTEFACTOS / "mejor_modelo_cnn_v1.keras"
    return hashlib.sha256(Path(ruta).read_bytes()).hexdigest()
