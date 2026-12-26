"""Pruebas unitarias del almacenamiento y publicación atómica (Bloque 2.5).

Todas las pruebas funcionan sin acceso a Internet, construyendo objetos
ResultadoNpy sintéticos directamente y usando tmp_path para el almacenamiento.

No modifica ``apps/adquisicion/tests.py``.
"""

from __future__ import annotations

import hashlib
import os
import tempfile
import threading
from io import BytesIO

import numpy as np
import pytest

from apps.adquisicion.services.almacenamiento import (
    RECHAZO_COLISION_DESTINO,
    RECHAZO_CONTENIDO_NPY_INVALIDO,
    RECHAZO_ERROR_ESCRITURA,
    RECHAZO_FORMA_DTYPE_INCOMPATIBLE,
    RECHAZO_HASH_NPY_INCORRECTO,
    RECHAZO_HASH_TENSOR_INCORRECTO,
    _ruta_segura,
    almacenar_npy,
)
from apps.adquisicion.services.generador_npy import ResultadoNpy

TAMANO_VENTANA: int = 3000


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _crear_resultado_npy_valido(
    datos: np.ndarray | None = None,
) -> ResultadoNpy:
    """Crea un ResultadoNpy válido con datos sintéticos."""
    if datos is None:
        datos = np.zeros((TAMANO_VENTANA, 3), dtype=np.float32)
    tensor = np.ascontiguousarray(datos, dtype=np.float32)

    sha256_tensor = hashlib.sha256(
        tensor.tobytes(order="C")
    ).hexdigest()

    buffer = BytesIO()
    np.save(buffer, tensor, allow_pickle=False)
    npy_bytes = buffer.getvalue()

    sha256_npy = hashlib.sha256(npy_bytes).hexdigest()

    return ResultadoNpy(
        tensor=tensor,
        npy_bytes=npy_bytes,
        sha256_tensor=sha256_tensor,
        sha256_npy=sha256_npy,
        forma=(TAMANO_VENTANA, 3),
        dtype="<f4",
        orden_componentes=("Z", "N", "E"),
        codigo_rechazo=None,
        motivo_detalle=None,
    )


def _crear_resultado_rechazado(
    codigo: str = "VENTANA_NULA_PRUEBA",
    motivo: str = "Resultado rechazado para prueba",
) -> ResultadoNpy:
    return ResultadoNpy(
        tensor=None,
        npy_bytes=None,
        sha256_tensor=None,
        sha256_npy=None,
        forma=None,
        dtype=None,
        orden_componentes=None,
        codigo_rechazo=codigo,
        motivo_detalle=motivo,
    )


# ---------------------------------------------------------------------------
# Pruebas de almacenamiento exitoso
# ---------------------------------------------------------------------------


def test_almacenamiento_exitoso(tmp_path):
    """1. Almacenamiento exitoso de un NPY válido."""
    resultado_npy = _crear_resultado_npy_valido()
    resultado = almacenar_npy(resultado_npy, raiz=tmp_path)

    assert resultado.codigo_rechazo is None
    assert resultado.ruta_archivo is not None
    assert resultado.ruta_archivo.exists()
    assert resultado.creado is True


def test_extension_npy(tmp_path):
    """2. Archivo final con extensión .npy."""
    resultado_npy = _crear_resultado_npy_valido()
    resultado = almacenar_npy(resultado_npy, raiz=tmp_path)

    assert resultado.ruta_archivo is not None
    assert resultado.ruta_archivo.suffix == ".npy"


def test_contenido_final_identico(tmp_path):
    """3. Contenido final idéntico a npy_bytes."""
    resultado_npy = _crear_resultado_npy_valido()
    resultado = almacenar_npy(resultado_npy, raiz=tmp_path)

    assert resultado.ruta_archivo is not None
    contenido_final = resultado.ruta_archivo.read_bytes()
    assert contenido_final == resultado_npy.npy_bytes


def test_hash_sha256_final_correcto(tmp_path):
    """4. Hash SHA-256 final correcto."""
    resultado_npy = _crear_resultado_npy_valido()
    resultado = almacenar_npy(resultado_npy, raiz=tmp_path)

    assert resultado.ruta_archivo is not None
    assert resultado.sha256_npy is not None
    contenido_final = resultado.ruta_archivo.read_bytes()
    hash_esperado = hashlib.sha256(contenido_final).hexdigest()
    assert resultado.sha256_npy == hash_esperado


def test_tamano_correcto(tmp_path):
    """5. Tamaño correcto en bytes."""
    resultado_npy = _crear_resultado_npy_valido()
    resultado = almacenar_npy(resultado_npy, raiz=tmp_path)

    assert resultado.tamano_bytes is not None
    assert resultado.tamano_bytes == len(resultado_npy.npy_bytes)
    assert resultado.tamano_bytes == resultado.ruta_archivo.stat().st_size


def test_carga_posterior_np_load(tmp_path):
    """6. Carga posterior con np.load(allow_pickle=False)."""
    resultado_npy = _crear_resultado_npy_valido()
    resultado = almacenar_npy(resultado_npy, raiz=tmp_path)

    assert resultado.ruta_archivo is not None
    cargado = np.load(resultado.ruta_archivo, allow_pickle=False)
    assert isinstance(cargado, np.ndarray)


def test_conservacion_forma_dtype_valores(tmp_path):
    """7. Conservación de forma, dtype y valores después de cargar."""
    datos = np.arange(TAMANO_VENTANA * 3, dtype=np.float32).reshape(
        TAMANO_VENTANA, 3
    )
    resultado_npy = _crear_resultado_npy_valido(datos=datos)
    resultado = almacenar_npy(resultado_npy, raiz=tmp_path)

    assert resultado.ruta_archivo is not None
    cargado = np.load(resultado.ruta_archivo, allow_pickle=False)
    assert cargado.shape == (TAMANO_VENTANA, 3)
    assert cargado.dtype == np.float32
    np.testing.assert_array_equal(cargado, datos)


# ---------------------------------------------------------------------------
# Pruebas de rechazo
# ---------------------------------------------------------------------------


def test_propagacion_resultado_rechazado(tmp_path):
    """8. Propagación de un resultado rechazado del Bloque 2.4."""
    resultado_entrada = _crear_resultado_rechazado()
    resultado = almacenar_npy(resultado_entrada, raiz=tmp_path)

    assert resultado.ruta_archivo is None
    assert resultado.codigo_rechazo == "VENTANA_NULA_PRUEBA"
    assert resultado.motivo_detalle == "Resultado rechazado para prueba"


def test_rechazo_hash_npy_incorrecto(tmp_path):
    """9. Rechazo de hash NPY incorrecto."""
    resultado_npy = _crear_resultado_npy_valido()
    # Corromper el sha256_npy sin cambiar npy_bytes
    resultado_npy = ResultadoNpy(
        tensor=resultado_npy.tensor,
        npy_bytes=resultado_npy.npy_bytes,
        sha256_tensor=resultado_npy.sha256_tensor,
        sha256_npy="hash_incorrecto_xyz",
        forma=resultado_npy.forma,
        dtype=resultado_npy.dtype,
        orden_componentes=resultado_npy.orden_componentes,
        codigo_rechazo=None,
        motivo_detalle=None,
    )
    resultado = almacenar_npy(resultado_npy, raiz=tmp_path)

    assert resultado.ruta_archivo is None
    assert resultado.codigo_rechazo == RECHAZO_HASH_NPY_INCORRECTO
    assert resultado.motivo_detalle is not None


def test_rechazo_hash_tensor_incorrecto(tmp_path):
    """10. Rechazo de hash del tensor incorrecto."""
    resultado_npy = _crear_resultado_npy_valido()
    resultado_npy = ResultadoNpy(
        tensor=resultado_npy.tensor,
        npy_bytes=resultado_npy.npy_bytes,
        sha256_tensor="hash_tensor_incorrecto_xyz",
        sha256_npy=resultado_npy.sha256_npy,
        forma=resultado_npy.forma,
        dtype=resultado_npy.dtype,
        orden_componentes=resultado_npy.orden_componentes,
        codigo_rechazo=None,
        motivo_detalle=None,
    )
    resultado = almacenar_npy(resultado_npy, raiz=tmp_path)

    assert resultado.ruta_archivo is None
    assert resultado.codigo_rechazo == RECHAZO_HASH_TENSOR_INCORRECTO
    assert resultado.motivo_detalle is not None


def test_rechazo_contenido_npy_invalido(tmp_path):
    """11. Rechazo de contenido NPY inválido."""
    resultado_npy = _crear_resultado_npy_valido()
    # npy_bytes no es un NPY válido
    resultado_npy = ResultadoNpy(
        tensor=resultado_npy.tensor,
        npy_bytes=b"no es un npy valido",
        sha256_tensor=resultado_npy.sha256_tensor,
        sha256_npy=hashlib.sha256(b"no es un npy valido").hexdigest(),
        forma=resultado_npy.forma,
        dtype=resultado_npy.dtype,
        orden_componentes=resultado_npy.orden_componentes,
        codigo_rechazo=None,
        motivo_detalle=None,
    )
    resultado = almacenar_npy(resultado_npy, raiz=tmp_path)

    assert resultado.ruta_archivo is None
    assert resultado.codigo_rechazo == RECHAZO_CONTENIDO_NPY_INVALIDO


def test_rechazo_forma_o_dtype_incompatible(tmp_path):
    """12. Rechazo de forma o dtype incompatible."""
    # Tensor con forma incorrecta
    datos_mal = np.zeros((2000, 3), dtype=np.float32)
    tensor = np.ascontiguousarray(datos_mal, dtype=np.float32)
    sha256_tensor = hashlib.sha256(
        tensor.tobytes(order="C")
    ).hexdigest()
    buffer = BytesIO()
    np.save(buffer, tensor, allow_pickle=False)
    npy_bytes = buffer.getvalue()

    resultado_npy = ResultadoNpy(
        tensor=tensor,
        npy_bytes=npy_bytes,
        sha256_tensor=sha256_tensor,
        sha256_npy=hashlib.sha256(npy_bytes).hexdigest(),
        forma=(2000, 3),
        dtype="<f4",
        orden_componentes=("Z", "N", "E"),
        codigo_rechazo=None,
        motivo_detalle=None,
    )
    resultado = almacenar_npy(resultado_npy, raiz=tmp_path)

    assert resultado.ruta_archivo is None
    assert resultado.codigo_rechazo == RECHAZO_FORMA_DTYPE_INCOMPATIBLE


# ---------------------------------------------------------------------------
# Pruebas de idempotencia y colisión
# ---------------------------------------------------------------------------


def test_reutilizacion_idempotente_mismo_contenido(tmp_path):
    """13. Reutilización idempotente del mismo contenido."""
    resultado_npy = _crear_resultado_npy_valido()
    resultado1 = almacenar_npy(resultado_npy, raiz=tmp_path)
    resultado2 = almacenar_npy(resultado_npy, raiz=tmp_path)

    assert resultado1.creado is True
    assert resultado2.creado is False
    assert resultado1.ruta_archivo == resultado2.ruta_archivo
    assert resultado1.sha256_npy == resultado2.sha256_npy


def test_no_sobrescritura_ante_colision(tmp_path):
    """14. No sobrescritura ante colisión de contenido diferente."""
    resultado_npy_a = _crear_resultado_npy_valido(
        datos=np.zeros((TAMANO_VENTANA, 3), dtype=np.float32)
    )

    # Forzar que ambos tengan el mismo nombre de archivo (mismo sha256_npy)
    # Esto no es posible con datos diferentes ya que el nombre es el hash,
    # así que simulamos una colisión creando manualmente un archivo con
    # el mismo nombre pero contenido diferente.
    resultado1 = almacenar_npy(resultado_npy_a, raiz=tmp_path)
    assert resultado1.creado is True

    # Crear un archivo con el mismo nombre pero contenido diferente
    destino = resultado1.ruta_archivo
    destino.write_bytes(b"contenido diferente y falso")

    resultado2 = almacenar_npy(resultado_npy_a, raiz=tmp_path)
    assert resultado2.codigo_rechazo == RECHAZO_COLISION_DESTINO
    assert resultado2.ruta_archivo is None
    # El archivo original no debe haberse sobrescrito
    assert destino.read_bytes() == b"contenido diferente y falso"


# ---------------------------------------------------------------------------
# Pruebas de concurrencia
# ---------------------------------------------------------------------------


def test_dos_operaciones_concurrentes_mismo_contenido(tmp_path):
    """15. Dos operaciones concurrentes con el mismo contenido."""
    resultado_npy = _crear_resultado_npy_valido()
    resultados = []
    errores = []

    def operar():
        try:
            r = almacenar_npy(resultado_npy, raiz=tmp_path)
            resultados.append(r)
        except Exception as exc:  # noqa: BLE001
            errores.append(exc)

    t1 = threading.Thread(target=operar)
    t2 = threading.Thread(target=operar)
    t1.start()
    t2.start()
    t1.join()
    t2.join()

    assert len(errores) == 0, f"Errores inesperados: {errores}"
    assert len(resultados) == 2
    # Ambos deben apuntar al mismo archivo
    assert resultados[0].ruta_archivo == resultados[1].ruta_archivo
    # Uno debe ser creado y el otro idempotente (o ambos creados si hubo
    # race condition pero el archivo final es el mismo)
    creados = sum(1 for r in resultados if r.creado is True)
    idempotentes = sum(1 for r in resultados if r.creado is False)
    assert creados + idempotentes == 2
    # El archivo final debe existir y tener el contenido correcto
    assert resultados[0].ruta_archivo is not None
    contenido_final = resultados[0].ruta_archivo.read_bytes()
    assert contenido_final == resultado_npy.npy_bytes


def test_dos_contenidos_distintos_sin_sobrescritura(tmp_path):
    """16. Dos contenidos distintos no sobrescriben el mismo archivo."""
    datos_a = np.zeros((TAMANO_VENTANA, 3), dtype=np.float32)
    datos_b = np.ones((TAMANO_VENTANA, 3), dtype=np.float32)

    resultado_a = _crear_resultado_npy_valido(datos=datos_a)
    resultado_b = _crear_resultado_npy_valido(datos=datos_b)

    r1 = almacenar_npy(resultado_a, raiz=tmp_path)
    r2 = almacenar_npy(resultado_b, raiz=tmp_path)

    assert r1.creado is True
    assert r2.creado is True
    assert r1.ruta_archivo != r2.ruta_archivo
    # Cada archivo tiene su propio contenido
    assert r1.ruta_archivo is not None
    assert r2.ruta_archivo is not None
    assert r1.ruta_archivo.read_bytes() == resultado_a.npy_bytes
    assert r2.ruta_archivo.read_bytes() == resultado_b.npy_bytes


def test_archivo_no_cambia_durante_publicacion_concurrente(tmp_path):
    """22. Verificación de que el archivo final no cambia durante publicación concurrente."""
    resultado_npy = _crear_resultado_npy_valido()
    r1 = almacenar_npy(resultado_npy, raiz=tmp_path)
    assert r1.creado is True
    contenido_original = r1.ruta_archivo.read_bytes()

    def sobreescribir_intento():
        # Intento de publicar el mismo contenido (no debe cambiar nada)
        almacenar_npy(resultado_npy, raiz=tmp_path)

    hilos = [threading.Thread(target=sobreescribir_intento) for _ in range(5)]
    for h in hilos:
        h.start()
    for h in hilos:
        h.join()

    # El archivo no debe haber cambiado
    assert r1.ruta_archivo is not None
    assert r1.ruta_archivo.read_bytes() == contenido_original


# ---------------------------------------------------------------------------
# Pruebas de temporales y errores
# ---------------------------------------------------------------------------


def test_no_publicacion_archivos_parciales(tmp_path, monkeypatch):
    """17. No publicación de archivos parciales."""
    resultado_npy = _crear_resultado_npy_valido()

    # Monkeypatch os.link para que falle tras escribir el temporal
    def link_falla(src, dst):
        raise OSError("Simulado: fallo de enlace duro")

    monkeypatch.setattr(os, "link", link_falla)

    resultado = almacenar_npy(resultado_npy, raiz=tmp_path)

    assert resultado.codigo_rechazo == RECHAZO_ERROR_ESCRITURA
    assert resultado.ruta_archivo is None
    # No debe existir ningún archivo .npy final en el directorio
    npy_files = list(tmp_path.glob("*.npy"))
    assert len(npy_files) == 0


def test_limpieza_temporal_fallo_escritura(tmp_path, monkeypatch):
    """18. Limpieza del temporal cuando falla la escritura."""
    resultado_npy = _crear_resultado_npy_valido()

    # Hacer que mkstemp falle
    def mkstemp_falla(*args, **kwargs):
        raise OSError("Simulado: fallo al crear temporal")

    monkeypatch.setattr(tempfile, "mkstemp", mkstemp_falla)

    resultado = almacenar_npy(resultado_npy, raiz=tmp_path)

    assert resultado.codigo_rechazo == RECHAZO_ERROR_ESCRITURA
    # No debe quedar ningún archivo .tmp abandonado
    tmp_files = list(tmp_path.glob("*.tmp"))
    assert len(tmp_files) == 0


def test_limpieza_temporal_fallo_publicacion(tmp_path, monkeypatch):
    """19. Limpieza del temporal cuando falla la publicación."""
    resultado_npy = _crear_resultado_npy_valido()

    # Monkeypatch os.link para que falle
    def link_falla(src, dst):
        raise OSError("Simulado: fallo de publicación")

    monkeypatch.setattr(os, "link", link_falla)

    resultado = almacenar_npy(resultado_npy, raiz=tmp_path)

    assert resultado.codigo_rechazo == RECHAZO_ERROR_ESCRITURA
    assert resultado.ruta_archivo is None
    # No debe quedar ningún archivo .tmp abandonado
    tmp_files = list(tmp_path.glob("*.tmp"))
    assert len(tmp_files) == 0
    # No debe existir ningún archivo .npy final
    npy_files = list(tmp_path.glob("*.npy"))
    assert len(npy_files) == 0


def test_directorio_raiz_inexistente_creacion_correcta(tmp_path):
    """20. Directorio raíz inexistente: creación correcta."""
    subdir = tmp_path / "nuevo_directorio" / "subnivel"
    assert not subdir.exists()

    resultado_npy = _crear_resultado_npy_valido()
    resultado = almacenar_npy(resultado_npy, raiz=subdir)

    assert resultado.codigo_rechazo is None
    assert subdir.exists()
    assert resultado.ruta_archivo is not None
    assert resultado.ruta_archivo.parent == subdir


def test_rechazo_ruta_fuera_directorio_autorizado(tmp_path):
    """21. Rechazo de rutas que escapen del directorio autorizado."""
    # _ruta_segura debe rechazar nombres de archivo con traversal
    directorio = tmp_path.resolve()
    with pytest.raises(ValueError):
        _ruta_segura(directorio, "../../etc/passwd.npy")

    # Verificar que el servicio no escribe fuera del directorio autorizado
    # pasando un raiz dentro de tmp_path (los archivos se quedan dentro)
    resultado_npy = _crear_resultado_npy_valido()
    resultado = almacenar_npy(resultado_npy, raiz=tmp_path)
    assert resultado.codigo_rechazo is None
    assert resultado.ruta_archivo is not None
    # La ruta resuelta debe estar dentro de tmp_path
    assert tmp_path.resolve() in resultado.ruta_archivo.resolve().parents

