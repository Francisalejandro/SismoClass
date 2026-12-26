"""Pruebas unitarias del generador NPY (Bloque 2.4).

Todas las pruebas funcionan sin acceso a Internet, construyendo objetos
de ventana sintéticos directamente.

No modifica ``apps/adquisicion/tests.py``.
"""

from __future__ import annotations

import hashlib
from io import BytesIO

import numpy as np
import pytest
from obspy import UTCDateTime

from apps.adquisicion.services.generador_npy import (
    DTYPE_TENSOR,
    RECHAZO_DTYPE_INCORRECTO,
    RECHAZO_FORMA_INCORRECTA,
    RECHAZO_VALORES_NO_FINITOS,
    RECHAZO_VENTANA_NULA,
    TAMANO_VENTANA,
    generar_npy,
)
from apps.adquisicion.services.seleccion_ventana import (
    ResultadoVentana,
    Ventana,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _crear_ventana_valida(
    datos_z=None,
    datos_n=None,
    datos_e=None,
    npts: int = TAMANO_VENTANA,
    inicio: int = 0,
    fin: int = TAMANO_VENTANA - 1,
    fs: float = 100.0,
    pico: int = 1500,
    canales: tuple[str, str, str] = ("HHZ", "HHN", "HHE"),
) -> Ventana:
    """Crea una Ventana válida para pruebas."""
    if datos_z is None:
        datos_z = np.zeros(npts, dtype=np.float32)
    if datos_n is None:
        datos_n = np.zeros(npts, dtype=np.float32)
    if datos_e is None:
        datos_e = np.zeros(npts, dtype=np.float32)

    return Ventana(
        inicio=inicio,
        fin=fin,
        npts=npts,
        fs=fs,
        inicio_tiempo=UTCDateTime("2026-01-01T00:00:00.000000"),
        pico=pico,
        pico_ns=0,
        canales=canales,
        datos_ventana={
            "Z": np.asarray(datos_z, dtype=np.float32),
            "N": np.asarray(datos_n, dtype=np.float32),
            "E": np.asarray(datos_e, dtype=np.float32),
        },
    )


def _crear_resultado_valido(ventana: Ventana) -> ResultadoVentana:
    return ResultadoVentana(
        ventana=ventana,
        codigo_rechazo=None,
        motivo_detalle=None,
    )


def _crear_resultado_rechazado(
    codigo: str = "VENTANA_NULA_PRUEBA",
    motivo: str = "Ventana nula para prueba",
) -> ResultadoVentana:
    return ResultadoVentana(
        ventana=None,
        codigo_rechazo=codigo,
        motivo_detalle=motivo,
    )


# ---------------------------------------------------------------------------
# Pruebas de generación correcta
# ---------------------------------------------------------------------------


def test_generacion_correcta():
    """1. Generación correcta del tensor a partir de una ventana válida."""
    ventana = _crear_ventana_valida()
    resultado = _crear_resultado_valido(ventana)
    npy_result = generar_npy(resultado)

    assert npy_result.codigo_rechazo is None
    assert npy_result.tensor is not None
    assert npy_result.npy_bytes is not None


def test_forma_exacta():
    """2. Forma exacta (3000, 3)."""
    ventana = _crear_ventana_valida()
    resultado = _crear_resultado_valido(ventana)
    npy_result = generar_npy(resultado)

    assert npy_result.tensor is not None
    assert npy_result.tensor.shape == (TAMANO_VENTANA, 3)


def test_orden_zne():
    """3. Orden ZNE en las columnas del tensor."""
    datos_z = np.full(TAMANO_VENTANA, 1.0, dtype=np.float32)
    datos_n = np.full(TAMANO_VENTANA, 2.0, dtype=np.float32)
    datos_e = np.full(TAMANO_VENTANA, 3.0, dtype=np.float32)

    ventana = _crear_ventana_valida(
        datos_z=datos_z, datos_n=datos_n, datos_e=datos_e
    )
    resultado = _crear_resultado_valido(ventana)
    npy_result = generar_npy(resultado)

    assert npy_result.tensor is not None
    assert np.all(npy_result.tensor[:, 0] == 1.0)  # Z
    assert np.all(npy_result.tensor[:, 1] == 2.0)  # N
    assert np.all(npy_result.tensor[:, 2] == 3.0)  # E


def test_dtype_float32():
    """4. Dtype float32."""
    ventana = _crear_ventana_valida()
    resultado = _crear_resultado_valido(ventana)
    npy_result = generar_npy(resultado)

    assert npy_result.tensor is not None
    assert npy_result.tensor.dtype == np.float32


def test_endianess_little_endian():
    """5. Endianess little-endian <f4."""
    ventana = _crear_ventana_valida()
    resultado = _crear_resultado_valido(ventana)
    npy_result = generar_npy(resultado)

    assert npy_result.tensor is not None
    assert npy_result.tensor.dtype == DTYPE_TENSOR
    assert npy_result.tensor.dtype.byteorder == "<" or npy_result.tensor.dtype.byteorder == "="


def test_memoria_c_contigua():
    """6. Memoria C-contigua."""
    ventana = _crear_ventana_valida()
    resultado = _crear_resultado_valido(ventana)
    npy_result = generar_npy(resultado)

    assert npy_result.tensor is not None
    assert npy_result.tensor.flags.c_contiguous


def test_valores_idénticos_ventana_original():
    """7. Valores idénticos a la ventana original."""
    datos_z = np.arange(TAMANO_VENTANA, dtype=np.float32) * 0.5
    datos_n = np.arange(TAMANO_VENTANA, dtype=np.float32) * 0.25
    datos_e = np.arange(TAMANO_VENTANA, dtype=np.float32) * 0.75

    ventana = _crear_ventana_valida(
        datos_z=datos_z, datos_n=datos_n, datos_e=datos_e
    )
    resultado = _crear_resultado_valido(ventana)
    npy_result = generar_npy(resultado)

    assert npy_result.tensor is not None
    np.testing.assert_array_equal(npy_result.tensor[:, 0], datos_z)
    np.testing.assert_array_equal(npy_result.tensor[:, 1], datos_n)
    np.testing.assert_array_equal(npy_result.tensor[:, 2], datos_e)


def test_independencia_arrays_originales():
    """8. Independencia respecto a los arrays originales."""
    datos_z = np.arange(TAMANO_VENTANA, dtype=np.float32).copy()
    datos_n = np.arange(TAMANO_VENTANA, dtype=np.float32).copy()
    datos_e = np.arange(TAMANO_VENTANA, dtype=np.float32).copy()

    ventana = _crear_ventana_valida(
        datos_z=datos_z, datos_n=datos_n, datos_e=datos_e
    )
    resultado = _crear_resultado_valido(ventana)
    npy_result = generar_npy(resultado)

    assert npy_result.tensor is not None
    # El tensor no debe compartir memoria con los arrays originales
    assert not np.shares_memory(npy_result.tensor, datos_z)
    assert not np.shares_memory(npy_result.tensor, datos_n)
    assert not np.shares_memory(npy_result.tensor, datos_e)


def test_serializacion_npy_correcta():
    """9. Serialización NPY correcta."""
    ventana = _crear_ventana_valida()
    resultado = _crear_resultado_valido(ventana)
    npy_result = generar_npy(resultado)

    assert npy_result.npy_bytes is not None
    assert isinstance(npy_result.npy_bytes, bytes)
    assert len(npy_result.npy_bytes) > 0


def test_lectura_npy_despues_de_cargar():
    """10. Lectura posterior mediante np.load(allow_pickle=False)."""
    ventana = _crear_ventana_valida()
    resultado = _crear_resultado_valido(ventana)
    npy_result = generar_npy(resultado)

    assert npy_result.npy_bytes is not None
    buffer = BytesIO(npy_result.npy_bytes)
    cargado = np.load(buffer, allow_pickle=False)

    assert isinstance(cargado, np.ndarray)


def test_conservacion_forma_dtype_despues_cargar():
    """11. Conservación de forma y dtype después de cargar."""
    ventana = _crear_ventana_valida()
    resultado = _crear_resultado_valido(ventana)
    npy_result = generar_npy(resultado)

    assert npy_result.npy_bytes is not None
    buffer = BytesIO(npy_result.npy_bytes)
    cargado = np.load(buffer, allow_pickle=False)

    assert cargado.shape == (TAMANO_VENTANA, 3)
    assert cargado.dtype == np.float32


def test_conservacion_valores_despues_cargar():
    """12. Conservación de valores después de cargar."""
    datos_z = np.arange(TAMANO_VENTANA, dtype=np.float32) * 1.5
    datos_n = np.arange(TAMANO_VENTANA, dtype=np.float32) * 2.5
    datos_e = np.arange(TAMANO_VENTANA, dtype=np.float32) * 3.5

    ventana = _crear_ventana_valida(
        datos_z=datos_z, datos_n=datos_n, datos_e=datos_e
    )
    resultado = _crear_resultado_valido(ventana)
    npy_result = generar_npy(resultado)

    assert npy_result.npy_bytes is not None
    buffer = BytesIO(npy_result.npy_bytes)
    cargado = np.load(buffer, allow_pickle=False)

    np.testing.assert_array_equal(cargado[:, 0], datos_z)
    np.testing.assert_array_equal(cargado[:, 1], datos_n)
    np.testing.assert_array_equal(cargado[:, 2], datos_e)


def test_hash_tensor_correcto():
    """13. Hash SHA-256 del tensor correcto."""
    ventana = _crear_ventana_valida()
    resultado = _crear_resultado_valido(ventana)
    npy_result = generar_npy(resultado)

    assert npy_result.tensor is not None
    assert npy_result.sha256_tensor is not None

    hash_esperado = hashlib.sha256(
        npy_result.tensor.tobytes(order="C")
    ).hexdigest()
    assert npy_result.sha256_tensor == hash_esperado


def test_hash_npy_correcto():
    """14. Hash SHA-256 del archivo NPY correcto."""
    ventana = _crear_ventana_valida()
    resultado = _crear_resultado_valido(ventana)
    npy_result = generar_npy(resultado)

    assert npy_result.npy_bytes is not None
    assert npy_result.sha256_npy is not None

    hash_esperado = hashlib.sha256(npy_result.npy_bytes).hexdigest()
    assert npy_result.sha256_npy == hash_esperado


def test_dos_hashes_diferentes():
    """15. Los dos hashes son diferentes cuando corresponda."""
    ventana = _crear_ventana_valida()
    resultado = _crear_resultado_valido(ventana)
    npy_result = generar_npy(resultado)

    assert npy_result.sha256_tensor is not None
    assert npy_result.sha256_npy is not None
    assert npy_result.sha256_tensor != npy_result.sha256_npy


def test_proteccion_tensor_contra_escritura():
    """16. Protección del tensor contra escritura."""
    ventana = _crear_ventana_valida()
    resultado = _crear_resultado_valido(ventana)
    npy_result = generar_npy(resultado)

    assert npy_result.tensor is not None
    assert npy_result.tensor.flags.writeable is False


def test_proteccion_contra_setflags_write_true():
    """17. Protección contra setflags(write=True)."""
    ventana = _crear_ventana_valida()
    resultado = _crear_resultado_valido(ventana)
    npy_result = generar_npy(resultado)

    assert npy_result.tensor is not None
    with pytest.raises(ValueError):
        npy_result.tensor.setflags(write=True)


def test_proteccion_contenido_npy():
    """18. Protección del contenido NPY (bytes inmutables)."""
    ventana = _crear_ventana_valida()
    resultado = _crear_resultado_valido(ventana)
    npy_result = generar_npy(resultado)

    assert npy_result.npy_bytes is not None
    assert isinstance(npy_result.npy_bytes, bytes)
    # bytes es inmutable en Python; verificar que no se puede modificar
    with pytest.raises(TypeError):
        npy_result.npy_bytes[0] = 0


# ---------------------------------------------------------------------------
# Pruebas de rechazo
# ---------------------------------------------------------------------------


def test_rechazo_ventana_invalida():
    """19. Rechazo de un resultado de ventana inválido."""
    resultado_entrada = _crear_resultado_rechazado(
        codigo=RECHAZO_VENTANA_NULA, motivo="Ventana nula"
    )
    npy_result = generar_npy(resultado_entrada)

    assert npy_result.tensor is None
    assert npy_result.npy_bytes is None
    assert npy_result.codigo_rechazo == RECHAZO_VENTANA_NULA
    assert npy_result.motivo_detalle == "Ventana nula"


def test_rechazo_forma_incorrecta():
    """20. Rechazo de forma incorrecta."""
    datos_z = np.zeros(2000, dtype=np.float32)  # Solo 2000 muestras
    datos_n = np.zeros(TAMANO_VENTANA, dtype=np.float32)
    datos_e = np.zeros(TAMANO_VENTANA, dtype=np.float32)

    ventana = _crear_ventana_valida(
        datos_z=datos_z, datos_n=datos_n, datos_e=datos_e, npts=2000
    )
    resultado = _crear_resultado_valido(ventana)
    npy_result = generar_npy(resultado)

    assert npy_result.tensor is None
    assert npy_result.codigo_rechazo == RECHAZO_FORMA_INCORRECTA
    assert npy_result.motivo_detalle is not None


def test_rechazo_dtype_incorrecto():
    """21. Rechazo de dtype incorrecto."""
    datos_z = np.zeros(TAMANO_VENTANA, dtype=np.float64)  # float64 en vez de float32
    datos_n = np.zeros(TAMANO_VENTANA, dtype=np.float32)
    datos_e = np.zeros(TAMANO_VENTANA, dtype=np.float32)

    ventana = Ventana(
        inicio=0,
        fin=TAMANO_VENTANA - 1,
        npts=TAMANO_VENTANA,
        fs=100.0,
        inicio_tiempo=UTCDateTime("2026-01-01T00:00:00.000000"),
        pico=1500,
        pico_ns=0,
        canales=("HHZ", "HHN", "HHE"),
        datos_ventana={
            "Z": datos_z,
            "N": datos_n,
            "E": datos_e,
        },
    )
    resultado = _crear_resultado_valido(ventana)
    npy_result = generar_npy(resultado)

    assert npy_result.tensor is None
    assert npy_result.codigo_rechazo == RECHAZO_DTYPE_INCORRECTO
    assert npy_result.motivo_detalle is not None


def test_rechazo_valores_no_finitos():
    """22. Rechazo de valores NaN o Inf."""
    datos_z = np.zeros(TAMANO_VENTANA, dtype=np.float32)
    datos_z[100] = np.nan  # Valor NaN
    datos_n = np.zeros(TAMANO_VENTANA, dtype=np.float32)
    datos_e = np.zeros(TAMANO_VENTANA, dtype=np.float32)

    ventana = _crear_ventana_valida(
        datos_z=datos_z, datos_n=datos_n, datos_e=datos_e
    )
    resultado = _crear_resultado_valido(ventana)
    npy_result = generar_npy(resultado)

    assert npy_result.tensor is None
    assert npy_result.codigo_rechazo == RECHAZO_VALORES_NO_FINITOS
    assert npy_result.motivo_detalle is not None


def test_no_modificacion_ventana_original():
    """23. Verificación de que el tensor generado no modifica la ventana original."""
    datos_z = np.arange(TAMANO_VENTANA, dtype=np.float32).copy()
    datos_n = np.arange(TAMANO_VENTANA, dtype=np.float32).copy()
    datos_e = np.arange(TAMANO_VENTANA, dtype=np.float32).copy()

    datos_z_original = datos_z.copy()
    datos_n_original = datos_n.copy()
    datos_e_original = datos_e.copy()

    ventana = _crear_ventana_valida(
        datos_z=datos_z, datos_n=datos_n, datos_e=datos_e
    )
    resultado = _crear_resultado_valido(ventana)
    npy_result = generar_npy(resultado)

    assert npy_result.tensor is not None
    np.testing.assert_array_equal(datos_z, datos_z_original)
    np.testing.assert_array_equal(datos_n, datos_n_original)
    np.testing.assert_array_equal(datos_e, datos_e_original)
    # La ventana original tampoco debe cambiar
    np.testing.assert_array_equal(
        ventana.datos_ventana["Z"], datos_z_original
    )
    np.testing.assert_array_equal(
        ventana.datos_ventana["N"], datos_n_original
    )
    np.testing.assert_array_equal(
        ventana.datos_ventana["E"], datos_e_original
    )
