"""Pruebas unitarias del seleccionador de ventana (Bloque 2.3).

Todas las pruebas funcionan sin acceso a Internet, construyendo objetos
de resultado de validación sintéticos directamente.

No modifica ``apps/adquisicion/tests.py``.
"""

from __future__ import annotations

import numpy as np
import pytest
from obspy import UTCDateTime

from apps.adquisicion.services.miniseed import (
    ComponenteValidado,
    ResultadoValidacion,
    TrazaLeida,
    _obtener_ns,
)
from apps.adquisicion.services.seleccion_ventana import seleccionar_ventana


# ---------------------------------------------------------------------------
# Helpers para construir estructuras de prueba
# ---------------------------------------------------------------------------


def _crear_traza_leida(
    datos: np.ndarray,
    starttime: UTCDateTime,
    fs: float = 100.0,
    canal: str = "HHZ",
    componente: str = "Z",
    familia: str = "HH",
    red: str = "CW",
    estacion: str = "GTBY",
    localizacion: str = "00",
) -> TrazaLeida:
    """Crea una TrazaLeida sintética para pruebas."""
    return TrazaLeida(
        canal=canal,
        familia=familia,
        componente=componente,
        datos=np.asarray(datos, dtype=np.float32),
        npts=int(len(datos)),
        fs=float(fs),
        starttime=starttime,
        metadatos=None,
    )


def _crear_resultado_valido(
    datos_z: np.ndarray,
    datos_n: np.ndarray,
    datos_e: np.ndarray,
    start_z: UTCDateTime,
    start_n: UTCDateTime,
    start_e: UTCDateTime,
    fs: float = 100.0,
    npts_z: int | None = None,
    npts_n: int | None = None,
    npts_e: int | None = None,
) -> ResultadoValidacion:
    """Crea un ResultadoValidacion válido con tres trazas."""
    npts_z = npts_z or len(datos_z)
    npts_n = npts_n or len(datos_n)
    npts_e = npts_e or len(datos_e)

    trazas = {
        "Z": ComponenteValidado(
            canal="HHZ",
            componente="Z",
            traza=TrazaLeida(
                canal="HHZ",
                familia="HH",
                componente="Z",
                datos=np.asarray(datos_z, dtype=np.float32),
                npts=npts_z,
                fs=fs,
                starttime=start_z,
                metadatos=None,
            ),
            canal_constante=False,
        ),
        "N": ComponenteValidado(
            canal="HHN",
            componente="N",
            traza=TrazaLeida(
                canal="HHN",
                familia="HH",
                componente="N",
                datos=np.asarray(datos_n, dtype=np.float32),
                npts=npts_n,
                fs=fs,
                starttime=start_n,
                metadatos=None,
            ),
            canal_constante=False,
        ),
        "E": ComponenteValidado(
            canal="HHE",
            componente="E",
            traza=TrazaLeida(
                canal="HHE",
                familia="HH",
                componente="E",
                datos=np.asarray(datos_e, dtype=np.float32),
                npts=npts_e,
                fs=fs,
                starttime=start_e,
                metadatos=None,
            ),
            canal_constante=False,
        ),
    }

    # Calcular inicio común (máximo de los starttimes)
    start_z_ns = _obtener_ns(start_z)
    start_n_ns = _obtener_ns(start_n)
    start_e_ns = _obtener_ns(start_e)
    t_comun_ns = max(start_z_ns, start_n_ns, start_e_ns)

    # Calcular fin común
    ultimo_z = start_z_ns + (npts_z - 1) * 10_000_000
    ultimo_n = start_n_ns + (npts_n - 1) * 10_000_000
    ultimo_e = start_e_ns + (npts_e - 1) * 10_000_000
    fin_comun_ns = min(ultimo_z, ultimo_n, ultimo_e)

    longitud_comun = (fin_comun_ns - t_comun_ns) // 10_000_000 + 1

    t_comun = UTCDateTime(ns=t_comun_ns)
    fin_comun = UTCDateTime(ns=fin_comun_ns)

    metadatos_origen = type(
        "MetadatosOrigen",
        (),
        {
            "familia": "HH",
            "inicio_comun": t_comun,
            "fin_comun": fin_comun,
            "longitud_comun": longitud_comun,
        },
    )()

    return ResultadoValidacion(
        valido=True,
        codigo_rechazo=None,
        componentes=trazas,
        metadatos=metadatos_origen,
        motivo_detalle=None,
    )


# ---------------------------------------------------------------------------
# Pruebas de selección de ventana
# ---------------------------------------------------------------------------


def test_ventana_pico_centro():
    """Ventana válida con pico en el centro del tramo común."""
    npts = 3000
    datos_z = np.zeros(npts, dtype=np.float32)
    datos_n = np.zeros(npts, dtype=np.float32)
    datos_e = np.zeros(npts, dtype=np.float32)
    datos_e[1500] = 100.0  # Pico en el centro

    start = UTCDateTime("2026-01-01T00:00:00.000000")
    resultado = _crear_resultado_valido(
        datos_z, datos_n, datos_e, start, start, start
    )
    resultado_ventana = seleccionar_ventana(resultado)

    assert resultado_ventana.ventana is not None
    ventana = resultado_ventana.ventana
    assert ventana.npts == 3000
    assert ventana.fs == 100.0
    assert ventana.canales == ("HHZ", "HHN", "HHE")
    assert ventana.pico == 1500
    assert ventana.inicio == 0
    assert ventana.fin == 2999


def test_ventana_exactamente_1500():
    """Pico exactamente en índice 1500."""
    npts = 3000
    datos_z = np.zeros(npts, dtype=np.float32)
    datos_n = np.zeros(npts, dtype=np.float32)
    datos_e = np.zeros(npts, dtype=np.float32)
    datos_e[1500] = 100.0  # Pico en 1500

    start = UTCDateTime("2026-01-01T00:00:00.000000")
    resultado = _crear_resultado_valido(
        datos_z, datos_n, datos_e, start, start, start
    )
    resultado_ventana = seleccionar_ventana(resultado)

    assert resultado_ventana.ventana is not None
    ventana = resultado_ventana.ventana
    assert ventana.inicio == 0
    assert ventana.fin == 2999
    assert ventana.npts == 3000
    assert ventana.pico == 1500


def test_ventana_exactamente_L_menos_1500():
    """Pico exactamente en L-1500."""
    npts = 5000
    datos_z = np.zeros(npts, dtype=np.float32)
    datos_n = np.zeros(npts, dtype=np.float32)
    datos_e = np.zeros(npts, dtype=np.float32)
    datos_e[npts - 1500] = 100.0  # Pico en 3500

    start = UTCDateTime("2026-01-01T00:00:00.000000")
    resultado = _crear_resultado_valido(
        datos_z, datos_n, datos_e, start, start, start
    )
    resultado_ventana = seleccionar_ventana(resultado)

    assert resultado_ventana.ventana is not None
    ventana = resultado_ventana.ventana
    assert ventana.inicio == npts - 1500 - 1500  # 3500 - 1500 = 2000
    assert ventana.fin == npts - 1  # 4999
    assert ventana.npts == 3000
    assert ventana.pico == npts - 1500


def test_pico_1499_rechazado():
    """Pico en índice 1499 → rechazo."""
    npts = 3000
    datos_z = np.zeros(npts, dtype=np.float32)
    datos_n = np.zeros(npts, dtype=np.float32)
    datos_e = np.zeros(npts, dtype=np.float32)
    datos_e[1499] = 100.0  # Pico en 1499

    start = UTCDateTime("2026-01-01T00:00:00.000000")
    resultado = _crear_resultado_valido(
        datos_z, datos_n, datos_e, start, start, start
    )
    resultado_ventana = seleccionar_ventana(resultado)

    assert resultado_ventana.ventana is None
    assert resultado_ventana.codigo_rechazo == "SIN_VENTANA_VALIDA"


def test_pico_L_menos_1499_rechazado():
    """Pico en L-1499 → rechazo."""
    npts = 3000
    datos_z = np.zeros(npts, dtype=np.float32)
    datos_n = np.zeros(npts, dtype=np.float32)
    datos_e = np.zeros(npts, dtype=np.float32)
    datos_e[npts - 1499] = 100.0  # Pico en 1501 en npts=3000

    start = UTCDateTime("2026-01-01T00:00:00.000000")
    resultado = _crear_resultado_valido(
        datos_z, datos_n, datos_e, start, start, start
    )
    resultado_ventana = seleccionar_ventana(resultado)

    assert resultado_ventana.ventana is None
    assert resultado_ventana.codigo_rechazo == "SIN_VENTANA_VALIDA"


def test_pico_1501_valido():
    """Pico en índice 1501 → válido."""
    npts = 4000
    datos_z = np.zeros(npts, dtype=np.float32)
    datos_n = np.zeros(npts, dtype=np.float32)
    datos_e = np.zeros(npts, dtype=np.float32)
    datos_e[1501] = 100.0

    start = UTCDateTime("2026-01-01T00:00:00.000000")
    resultado = _crear_resultado_valido(
        datos_z, datos_n, datos_e, start, start, start
    )
    resultado_ventana = seleccionar_ventana(resultado)

    assert resultado_ventana.ventana is not None
    ventana = resultado_ventana.ventana
    assert ventana.pico == 1501
    assert ventana.inicio == 1  # 1501 - 1500
    assert ventana.fin == 3000  # 1501 + 1499


def test_pico_L_menos_1501_valido():
    """Pico en L-1501 → válido si L >= 3001."""
    npts = 4500
    datos_z = np.zeros(npts, dtype=np.float32)
    datos_n = np.zeros(npts, dtype=np.float32)
    datos_e = np.zeros(npts, dtype=np.float32)
    datos_e[npts - 1501] = 100.0  # Pico en 2999

    start = UTCDateTime("2026-01-01T00:00:00.000000")
    resultado = _crear_resultado_valido(
        datos_z, datos_n, datos_e, start, start, start
    )
    resultado_ventana = seleccionar_ventana(resultado)

    assert resultado_ventana.ventana is not None
    ventana = resultado_ventana.ventana
    assert ventana.pico == npts - 1501
    assert ventana.inicio == (npts - 1501) - 1500


def test_maximos_repetidos_primer_maximo():
    """Dos máximos iguales: seleccionar el primero.

    Ambos picos deben estar en posiciones válidas (índice >= 1500 y
    <= L - 1500) para que la comparación de desempate sea relevante.
    """
    npts = 5000
    datos_z = np.zeros(npts, dtype=np.float32)
    datos_n = np.zeros(npts, dtype=np.float32)
    datos_e = np.zeros(npts, dtype=np.float32)
    datos_e[2000] = 100.0
    datos_e[3000] = 100.0  # Mismo valor, pero segundo

    start = UTCDateTime("2026-01-01T00:00:00.000000")
    resultado = _crear_resultado_valido(
        datos_z, datos_n, datos_e, start, start, start
    )
    resultado_ventana = seleccionar_ventana(resultado)

    assert resultado_ventana.ventana is not None
    assert resultado_ventana.ventana.pico == 2000


def test_valores_negativos():
    """Valores negativos: usar valores absolutos."""
    npts = 5000
    datos_z = np.zeros(npts, dtype=np.float32)
    datos_n = np.zeros(npts, dtype=np.float32)
    datos_e = np.zeros(npts, dtype=np.float32)
    datos_e[2000] = -500.0  # Valor negativo grande

    start = UTCDateTime("2026-01-01T00:00:00.000000")
    resultado = _crear_resultado_valido(
        datos_z, datos_n, datos_e, start, start, start
    )
    resultado_ventana = seleccionar_ventana(resultado)

    assert resultado_ventana.ventana is not None
    assert resultado_ventana.ventana.pico == 2000


def test_diferentes_amplitudes_por_componente():
    """Diferentes amplitudes: pico en componente con mayor contribución."""
    npts = 5000
    datos_z = np.zeros(npts, dtype=np.float32)
    datos_n = np.zeros(npts, dtype=np.float32)
    datos_e = np.zeros(npts, dtype=np.float32)
    datos_z[2000] = 10.0   # Z contribuye 10
    datos_n[2000] = 5.0    # N contribuye 5
    datos_e[2500] = 100.0  # E contribuye 100

    start = UTCDateTime("2026-01-01T00:00:00.000000")
    resultado = _crear_resultado_valido(
        datos_z, datos_n, datos_e, start, start, start
    )
    resultado_ventana = seleccionar_ventana(resultado)

    assert resultado_ventana.ventana is not None
    assert resultado_ventana.ventana.pico == 2500


def test_no_modificacion_originales():
    """Los arrays originales no se modifican."""
    datos_z = np.zeros(4000, dtype=np.float32)
    datos_n = np.zeros(3800, dtype=np.float32)
    datos_e = np.zeros(3900, dtype=np.float32)
    datos_e[2000] = 100.0  # Pico en E

    start_z = UTCDateTime("2026-01-01T00:00:00.000000")
    start_n = UTCDateTime("2026-01-01T00:00:02.000000")
    start_e = UTCDateTime("2026-01-01T00:00:01.000000")

    resultado = _crear_resultado_valido(
        datos_z, datos_n, datos_e, start_z, start_n, start_e
    )
    datos_z_original = datos_z.copy()
    datos_n_original = datos_n.copy()
    datos_e_original = datos_e.copy()

    resultado_ventana = seleccionar_ventana(resultado)

    assert resultado_ventana.ventana is not None
    np.testing.assert_array_equal(datos_z, datos_z_original)
    np.testing.assert_array_equal(datos_n, datos_n_original)
    np.testing.assert_array_equal(datos_e, datos_e_original)


def test_arrays_entrada_no_escritibles():
    """Arrays de salida no escribibles."""
    npts = 4000
    datos_z = np.zeros(npts, dtype=np.float32)
    datos_n = np.zeros(npts, dtype=np.float32)
    datos_e = np.zeros(npts, dtype=np.float32)
    datos_e[2000] = 100.0  # Pico en E

    start_z = UTCDateTime("2026-01-01T00:00:00.000000")
    start_n = UTCDateTime("2026-01-01T00:00:02.000000")
    start_e = UTCDateTime("2026-01-01T00:00:01.000000")

    resultado = _crear_resultado_valido(
        datos_z, datos_n, datos_e, start_z, start_n, start_e
    )
    resultado_ventana = seleccionar_ventana(resultado)

    assert resultado_ventana.ventana is not None
    for comp in ("Z", "N", "E"):
        arr = resultado_ventana.ventana.datos_ventana[comp]
        assert arr.flags.writeable is False
        with pytest.raises(ValueError):
            arr.setflags(write=True)


def test_diferentes_inicios_y_longitudes():
    """Diferentes inicios y longitudes con tramo común suficiente."""
    # Z: inicio 0 s, npts 4000
    # N: inicio 2 s, npts 3800
    # E: inicio 1 s, npts 3900
    # Longitud común: (39.99 - 2.0) / 0.01 + 1 = 3800
    datos_z = np.zeros(4000, dtype=np.float32)
    datos_n = np.zeros(3800, dtype=np.float32)
    datos_e = np.zeros(3900, dtype=np.float32)
    datos_e[2000] = 100.0  # Pico en E

    start_z = UTCDateTime("2026-01-01T00:00:00.000000")
    start_n = UTCDateTime("2026-01-01T00:00:02.000000")
    start_e = UTCDateTime("2026-01-01T00:00:01.000000")

    resultado = _crear_resultado_valido(
        datos_z, datos_n, datos_e, start_z, start_n, start_e
    )
    resultado_ventana = seleccionar_ventana(resultado)

    assert resultado_ventana.ventana is not None
    ventana = resultado_ventana.ventana
    assert ventana.npts == 3000
    # La ventana debe estar centrada en el pico de E (índice 2000 en datos_e)
    # Que corresponde al índice 1900 en el tramo común (desplazamiento de 100)
    assert ventana.pico == 1900
    assert ventana.inicio == 400  # 1900 - 1500
    assert ventana.fin == 3399   # 1900 + 1499


def test_tiempos_correctos():
    """Tiempos UTC correctos basados en t_comun_ns."""
    datos_z = np.zeros(4000, dtype=np.float32)
    datos_n = np.zeros(3800, dtype=np.float32)
    datos_e = np.zeros(3900, dtype=np.float32)
    datos_e[2000] = 100.0

    start_z = UTCDateTime("2026-01-01T00:00:00.000000")
    start_n = UTCDateTime("2026-01-01T00:00:02.000000")
    start_e = UTCDateTime("2026-01-01T00:00:01.000000")

    resultado = _crear_resultado_valido(
        datos_z, datos_n, datos_e, start_z, start_n, start_e
    )
    resultado_ventana = seleccionar_ventana(resultado)

    assert resultado_ventana.ventana is not None
    ventana = resultado_ventana.ventana
    assert isinstance(ventana.inicio_tiempo, UTCDateTime)
    assert isinstance(ventana.pico_ns, int)
    # t_comun = 00:00:02; la ventana inicia en el índice 400 → 00:00:06
    assert ventana.inicio_tiempo == UTCDateTime("2026-01-01T00:00:06.000000")
    # Pico en índice 1900 → 00:00:02 + 19 s = 00:00:21
    assert ventana.pico_ns == _obtener_ns(
        UTCDateTime("2026-01-01T00:00:21.000000")
    )


def test_rechazo_sin_ventana_valida():
    """Rechazo SIN_VENTANA_VALIDA."""
    npts = 3000
    datos_z = np.arange(npts, dtype=np.float32)
    datos_n = np.arange(npts, dtype=np.float32)
    datos_e = np.arange(npts, dtype=np.float32)
    # Pico en índice 100 (muy cerca del inicio)
    datos_e[100] = 100.0

    start = UTCDateTime("2026-01-01T00:00:00.000000")
    resultado = _crear_resultado_valido(
        datos_z, datos_n, datos_e, start, start, start
    )
    resultado_ventana = seleccionar_ventana(resultado)

    assert resultado_ventana.ventana is None
    assert resultado_ventana.codigo_rechazo == "SIN_VENTANA_VALIDA"


def test_propagacion_rechazo_bloque_2_2():
    """Propagación del rechazo del Bloque 2.2."""
    from apps.adquisicion.services.miniseed import ResultadoValidacion

    resultado_entrada = ResultadoValidacion(
        valido=False,
        codigo_rechazo="FRECUENCIA_NO_100HZ",
        componentes={},
        metadatos=None,
        motivo_detalle="Frecuencia distinta de 100 Hz",
    )

    resultado_ventana = seleccionar_ventana(resultado_entrada)

    assert resultado_ventana.ventana is None
    assert resultado_ventana.codigo_rechazo == "FRECUENCIA_NO_100HZ"
    assert resultado_ventana.motivo_detalle == "Frecuencia distinta de 100 Hz"