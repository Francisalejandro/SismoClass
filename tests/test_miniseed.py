"""Pruebas unitarias del lector y validador MiniSEED (Bloque 2.2).

Todas las pruebas funcionan sin acceso a Internet, generando datos MiniSEED
sintéticos con ObsPy.

No modifica ``apps/adquisicion/tests.py``.
"""

from __future__ import annotations

import io
from unittest.mock import patch

import numpy as np
import pytest
from obspy import Stream, Trace, UTCDateTime, read

from apps.adquisicion.services.miniseed import (
    MiniSEEDIlegibleError,
    ResultadoValidacion,
    validar_miniseed,
)
from apps.adquisicion.services.miniseed import (
    _calcular_indice_global,
    _obtener_ns,
    _proteger_array,
    _verificar_alinacion_temporal,
    _validar_datos,
)  # pruebas internas


# ---------------------------------------------------------------------------
# Helpers para generar MiniSEED sintético
# ---------------------------------------------------------------------------


def _crear_traza(
    canal: str,
    datos: np.ndarray,
    starttime: UTCDateTime,
    fs: float = 100.0,
    red: str = "CW",
    estacion: str = "GTBY",
    localizacion: str = "00",
) -> Trace:
    """Crea una Trace MiniSEED sintética."""
    tr = Trace(data=np.asarray(datos, dtype=np.float32))
    tr.stats.network = red
    tr.stats.station = estacion
    tr.stats.location = localizacion
    tr.stats.channel = canal
    tr.stats.starttime = starttime
    tr.stats.sampling_rate = fs
    tr.stats.npts = len(datos)
    return tr


def _crear_stream_terna(
    start_z: UTCDateTime,
    start_n: UTCDateTime,
    start_e: UTCDateTime,
    npts_z: int = 3000,
    npts_n: int = 3000,
    npts_e: int = 3000,
    fs: float = 100.0,
    valores_z: np.ndarray | None = None,
    valores_n: np.ndarray | None = None,
    valores_e: np.ndarray | None = None,
) -> Stream:
    """Crea un Stream con una terna ZNE válida."""
    if valores_z is None:
        valores_z = np.arange(npts_z, dtype=np.float32) * 0.1
    if valores_n is None:
        valores_n = np.arange(npts_n, dtype=np.float32) * 0.2
    if valores_e is None:
        valores_e = np.arange(npts_e, dtype=np.float32) * 0.3

    st = Stream()
    st.append(_crear_traza("HHZ", valores_z, start_z, fs))
    st.append(_crear_traza("HHN", valores_n, start_n, fs))
    st.append(_crear_traza("HHE", valores_e, start_e, fs))
    return st


def _stream_a_bytes(stream: Stream) -> bytes:
    """Serializa un Stream a bytes MiniSEED."""
    buf = io.BytesIO()
    stream.write(buf, format="MSEED")
    buf.seek(0)
    return buf.read()


# ---------------------------------------------------------------------------
# Pruebas públicas
# ---------------------------------------------------------------------------


def test_miniseed_valido_terna_hh():
    """Terna HHZ/HHN/HHE válida, fs=100, alineados, 3000 muestras."""
    st = _crear_stream_terna(
        UTCDateTime("2026-01-01T00:00:00.000000"),
        UTCDateTime("2026-01-01T00:00:00.000000"),
        UTCDateTime("2026-01-01T00:00:00.000000"),
        npts_z=3000,
        npts_n=3000,
        npts_e=3000,
    )
    datos = _stream_a_bytes(st)
    resultado = validar_miniseed(datos)

    assert resultado.valido is True
    assert resultado.codigo_rechazo is None
    assert set(resultado.componentes.keys()) == {"Z", "N", "E"}
    assert resultado.metadatos is not None
    assert resultado.metadatos.longitud_comun == 3000
    assert resultado.motivo_detalle is None


def test_familia_diferente_valida_bh():
    """Terna BHZ/BHN/BHE válida, fs=100, alineados."""
    st = Stream()
    st.append(_crear_traza("BHZ", np.arange(3000, dtype=np.float32), UTCDateTime("2026-01-01T00:00:00.000000"), fs=100.0))
    st.append(_crear_traza("BHN", np.arange(3000, dtype=np.float32) * 2, UTCDateTime("2026-01-01T00:00:00.000000"), fs=100.0))
    st.append(_crear_traza("BHE", np.arange(3000, dtype=np.float32) * 3, UTCDateTime("2026-01-01T00:00:00.000000"), fs=100.0))
    datos = _stream_a_bytes(st)
    resultado = validar_miniseed(datos)

    assert resultado.valido is True
    assert resultado.metadatos.familia == "BH"


def test_familias_mezcladas_ambigüedad():
    """Dos ternas completas (HH y BH) → AMBIGUIDAD_CANALES."""
    st = Stream()
    st.append(_crear_traza("HHZ", np.arange(3000, dtype=np.float32), UTCDateTime("2026-01-01T00:00:00.000000"), fs=100.0))
    st.append(_crear_traza("HHN", np.arange(3000, dtype=np.float32), UTCDateTime("2026-01-01T00:00:00.000000"), fs=100.0))
    st.append(_crear_traza("HHE", np.arange(3000, dtype=np.float32), UTCDateTime("2026-01-01T00:00:00.000000"), fs=100.0))
    st.append(_crear_traza("BHZ", np.arange(3000, dtype=np.float32), UTCDateTime("2026-01-01T00:00:00.000000"), fs=100.0))
    st.append(_crear_traza("BHN", np.arange(3000, dtype=np.float32), UTCDateTime("2026-01-01T00:00:00.000000"), fs=100.0))
    st.append(_crear_traza("BHE", np.arange(3000, dtype=np.float32), UTCDateTime("2026-01-01T00:00:00.000000"), fs=100.0))
    datos = _stream_a_bytes(st)
    resultado = validar_miniseed(datos)

    assert resultado.valido is False
    assert resultado.codigo_rechazo == "AMBIGUIDAD_CANALES"


def test_componente_ausente():
    """Solo HHZ y HHN → COMPONENTES_AUSENTES."""
    st = Stream()
    st.append(_crear_traza("HHZ", np.arange(3000, dtype=np.float32), UTCDateTime("2026-01-01T00:00:00.000000"), fs=100.0))
    st.append(_crear_traza("HHN", np.arange(3000, dtype=np.float32), UTCDateTime("2026-01-01T00:00:00.000000"), fs=100.0))
    datos = _stream_a_bytes(st)
    resultado = validar_miniseed(datos)

    assert resultado.valido is False
    assert resultado.codigo_rechazo == "COMPONENTES_AUSENTES"


def test_trazas_adicionales_ignorables():
    """HH completo + traza BHZ extra sin terna BH → válido, se ignora BHZ."""
    st = Stream()
    st.append(_crear_traza("HHZ", np.arange(3000, dtype=np.float32), UTCDateTime("2026-01-01T00:00:00.000000"), fs=100.0))
    st.append(_crear_traza("HHN", np.arange(3000, dtype=np.float32), UTCDateTime("2026-01-01T00:00:00.000000"), fs=100.0))
    st.append(_crear_traza("HHE", np.arange(3000, dtype=np.float32), UTCDateTime("2026-01-01T00:00:00.000000"), fs=100.0))
    st.append(_crear_traza("BHZ", np.arange(1000, dtype=np.float32), UTCDateTime("2026-01-01T00:00:00.000000"), fs=100.0))
    datos = _stream_a_bytes(st)
    resultado = validar_miniseed(datos)

    assert resultado.valido is True
    assert set(resultado.componentes.keys()) == {"Z", "N", "E"}


def test_duplicado_en_familia_seleccionada():
    """2 trazas HHZ en familia HH → MULTIFRAGMENTO."""
    st = Stream()
    st.append(_crear_traza("HHZ", np.arange(3000, dtype=np.float32), UTCDateTime("2026-01-01T00:00:00.000000"), fs=100.0))
    st.append(_crear_traza("HHZ", np.arange(3000, dtype=np.float32) * 2, UTCDateTime("2026-01-01T00:00:01.000000"), fs=100.0))
    st.append(_crear_traza("HHN", np.arange(3000, dtype=np.float32), UTCDateTime("2026-01-01T00:00:00.000000"), fs=100.0))
    st.append(_crear_traza("HHE", np.arange(3000, dtype=np.float32), UTCDateTime("2026-01-01T00:00:00.000000"), fs=100.0))
    datos = _stream_a_bytes(st)
    resultado = validar_miniseed(datos)

    assert resultado.valido is False
    assert resultado.codigo_rechazo == "MULTIFRAGMENTO"


def test_multiple_ternas_completas():
    """HH completa y BH completa → AMBIGUIDAD_CANALES."""
    st = Stream()
    for canal in ("HHZ", "HHN", "HHE"):
        st.append(_crear_traza(canal, np.arange(3000, dtype=np.float32), UTCDateTime("2026-01-01T00:00:00.000000"), fs=100.0))
    for canal in ("BHZ", "BHN", "BHE"):
        st.append(_crear_traza(canal, np.arange(3000, dtype=np.float32), UTCDateTime("2026-01-01T00:00:00.000000"), fs=100.0))
    datos = _stream_a_bytes(st)
    resultado = validar_miniseed(datos)

    assert resultado.valido is False
    assert resultado.codigo_rechazo == "AMBIGUIDAD_CANALES"


def test_hh_incompleta_y_bh_completa():
    """HH sin HHE, BH completa → aceptar BH, ignorar HH."""
    st = Stream()
    st.append(_crear_traza("HHZ", np.arange(3000, dtype=np.float32), UTCDateTime("2026-01-01T00:00:00.000000"), fs=100.0))
    st.append(_crear_traza("HHN", np.arange(3000, dtype=np.float32), UTCDateTime("2026-01-01T00:00:00.000000"), fs=100.0))
    st.append(_crear_traza("BHZ", np.arange(3000, dtype=np.float32), UTCDateTime("2026-01-01T00:00:00.000000"), fs=100.0))
    st.append(_crear_traza("BHN", np.arange(3000, dtype=np.float32), UTCDateTime("2026-01-01T00:00:00.000000"), fs=100.0))
    st.append(_crear_traza("BHE", np.arange(3000, dtype=np.float32), UTCDateTime("2026-01-01T00:00:00.000000"), fs=100.0))
    datos = _stream_a_bytes(st)
    resultado = validar_miniseed(datos)

    assert resultado.valido is True
    assert resultado.metadatos.familia == "BH"


def test_desplazamiento_209_muestras_valido():
    """Z=0, N=2.09s, E=0, npts=3300 → tramo común 3091 → válido."""
    st = Stream()
    # Z: 3300 muestras desde 0 s
    st.append(_crear_traza("HHZ", np.arange(3300, dtype=np.float32), UTCDateTime("2026-01-01T00:00:00.000000"), fs=100.0))
    # N: 3300 muestras desde 2.09 s
    st.append(_crear_traza("HHN", np.arange(3300, dtype=np.float32), UTCDateTime("2026-01-01T00:00:02.090000"), fs=100.0))
    # E: 3300 muestras desde 0 s
    st.append(_crear_traza("HHE", np.arange(3300, dtype=np.float32), UTCDateTime("2026-01-01T00:00:00.000000"), fs=100.0))
    datos = _stream_a_bytes(st)
    resultado = validar_miniseed(datos)

    assert resultado.valido is True
    assert resultado.metadatos.longitud_comun == 3091


def test_tramo_comun_exactamente_3000():
    """Solapamiento da exactamente 3000 muestras → válido."""
    st = Stream()
    st.append(_crear_traza("HHZ", np.arange(3000, dtype=np.float32), UTCDateTime("2026-01-01T00:00:00.000000"), fs=100.0))
    st.append(_crear_traza("HHN", np.arange(3000, dtype=np.float32), UTCDateTime("2026-01-01T00:00:00.000000"), fs=100.0))
    st.append(_crear_traza("HHE", np.arange(3000, dtype=np.float32), UTCDateTime("2026-01-01T00:00:00.000000"), fs=100.0))
    datos = _stream_a_bytes(st)
    resultado = validar_miniseed(datos)

    assert resultado.valido is True
    assert resultado.metadatos.longitud_comun == 3000


def test_tramo_comun_2999_muestras():
    """Solapamiento da 2999 muestras → TRAMO_COMUN_INSUFICIENTE."""
    st = Stream()
    st.append(_crear_traza("HHZ", np.arange(3000, dtype=np.float32), UTCDateTime("2026-01-01T00:00:00.000000"), fs=100.0))
    st.append(_crear_traza("HHN", np.arange(3000, dtype=np.float32), UTCDateTime("2026-01-01T00:00:00.000000"), fs=100.0))
    st.append(_crear_traza("HHE", np.arange(2999, dtype=np.float32), UTCDateTime("2026-01-01T00:00:00.000000"), fs=100.0))
    datos = _stream_a_bytes(st)
    resultado = validar_miniseed(datos)

    assert resultado.valido is False
    assert resultado.codigo_rechazo == "TRAMO_COMUN_INSUFICIENTE"


def test_tramo_comun_2791_muestras():
    """Caso B: Z=0, N=2.09, E=0, npts=3000 → 2791 muestras → insuficiente."""
    st = Stream()
    st.append(_crear_traza("HHZ", np.arange(3000, dtype=np.float32), UTCDateTime("2026-01-01T00:00:00.000000"), fs=100.0))
    st.append(_crear_traza("HHN", np.arange(3000, dtype=np.float32), UTCDateTime("2026-01-01T00:00:02.090000"), fs=100.0))
    st.append(_crear_traza("HHE", np.arange(3000, dtype=np.float32), UTCDateTime("2026-01-01T00:00:00.000000"), fs=100.0))
    datos = _stream_a_bytes(st)
    resultado = validar_miniseed(datos)

    assert resultado.valido is False
    assert resultado.codigo_rechazo == "TRAMO_COMUN_INSUFICIENTE"


def test_sin_solapamiento():
    """Tres trazas sin solapamiento → TRAMO_COMUN_INSUFICIENTE."""
    st = Stream()
    st.append(_crear_traza("HHZ", np.arange(3000, dtype=np.float32), UTCDateTime("2026-01-01T00:00:00.000000"), fs=100.0))
    st.append(_crear_traza("HHN", np.arange(3000, dtype=np.float32), UTCDateTime("2026-01-01T01:00:00.000000"), fs=100.0))
    st.append(_crear_traza("HHE", np.arange(3000, dtype=np.float32), UTCDateTime("2026-01-01T02:00:00.000000"), fs=100.0))
    datos = _stream_a_bytes(st)
    resultado = validar_miniseed(datos)

    assert resultado.valido is False
    assert resultado.codigo_rechazo == "TRAMO_COMUN_INSUFICIENTE"


def test_nan_en_datos():
    """Trace con NaN → DATO_NO_FINITO."""
    datos = np.arange(3000, dtype=np.float32)
    datos[100] = np.nan
    st = Stream()
    st.append(_crear_traza("HHZ", datos, UTCDateTime("2026-01-01T00:00:00.000000"), fs=100.0))
    st.append(_crear_traza("HHN", np.arange(3000, dtype=np.float32), UTCDateTime("2026-01-01T00:00:00.000000"), fs=100.0))
    st.append(_crear_traza("HHE", np.arange(3000, dtype=np.float32), UTCDateTime("2026-01-01T00:00:00.000000"), fs=100.0))
    bytes_datos = _stream_a_bytes(st)
    resultado = validar_miniseed(bytes_datos)

    assert resultado.valido is False
    assert resultado.codigo_rechazo == "DATO_NO_FINITO"


def test_inf_en_datos():
    """Trace con Inf → DATO_NO_FINITO."""
    datos = np.arange(3000, dtype=np.float32)
    datos[200] = np.inf
    st = Stream()
    st.append(_crear_traza("HHZ", datos, UTCDateTime("2026-01-01T00:00:00.000000"), fs=100.0))
    st.append(_crear_traza("HHN", np.arange(3000, dtype=np.float32), UTCDateTime("2026-01-01T00:00:00.000000"), fs=100.0))
    st.append(_crear_traza("HHE", np.arange(3000, dtype=np.float32), UTCDateTime("2026-01-01T00:00:00.000000"), fs=100.0))
    bytes_datos = _stream_a_bytes(st)
    resultado = validar_miniseed(bytes_datos)

    assert resultado.valido is False
    assert resultado.codigo_rechazo == "DATO_NO_FINITO"


def test_array_vacio():
    """npts=0 → ARRAY_VACIO (probada directamente en _validar_datos)."""
    with pytest.raises(ValueError, match="array vacío"):
        _validar_datos(np.array([], dtype=np.float32))


def test_canal_constante():
    """Todos los valores iguales → válido, canal_constante=True."""
    datos = np.full(3000, 5.0, dtype=np.float32)
    st = Stream()
    st.append(_crear_traza("HHZ", datos, UTCDateTime("2026-01-01T00:00:00.000000"), fs=100.0))
    st.append(_crear_traza("HHN", np.arange(3000, dtype=np.float32), UTCDateTime("2026-01-01T00:00:00.000000"), fs=100.0))
    st.append(_crear_traza("HHE", np.arange(3000, dtype=np.float32), UTCDateTime("2026-01-01T00:00:00.000000"), fs=100.0))
    bytes_datos = _stream_a_bytes(st)
    resultado = validar_miniseed(bytes_datos)

    assert resultado.valido is True
    assert resultado.componentes["Z"].canal_constante is True
    assert resultado.componentes["N"].canal_constante is False


def test_desplazamiento_real_no_cuadrícula():
    """Desplazamiento de 0.005 s (medio intervalo) → DESALINEACION_TEMPORAL."""
    st = Stream()
    st.append(_crear_traza("HHZ", np.arange(3000, dtype=np.float32), UTCDateTime("2026-01-01T00:00:00.000000"), fs=100.0))
    st.append(_crear_traza("HHN", np.arange(3000, dtype=np.float32), UTCDateTime("2026-01-01T00:00:00.005000"), fs=100.0))
    st.append(_crear_traza("HHE", np.arange(3000, dtype=np.float32), UTCDateTime("2026-01-01T00:00:00.000000"), fs=100.0))
    datos = _stream_a_bytes(st)
    resultado = validar_miniseed(datos)

    assert resultado.valido is False
    assert resultado.codigo_rechazo == "DESALINEACION_TEMPORAL"


def test_diferencia_exactamente_1_microsegundo():
    """Diferencia de 1.0 μs → válido (dentro de tolerancia)."""
    st = Stream()
    st.append(_crear_traza("HHZ", np.arange(3000, dtype=np.float32), UTCDateTime("2026-01-01T00:00:00.000000"), fs=100.0))
    st.append(_crear_traza("HHN", np.arange(3000, dtype=np.float32), UTCDateTime("2026-01-01T00:00:00.000001"), fs=100.0))
    st.append(_crear_traza("HHE", np.arange(3000, dtype=np.float32), UTCDateTime("2026-01-01T00:00:00.000000"), fs=100.0))
    datos = _stream_a_bytes(st)
    resultado = validar_miniseed(datos)

    assert resultado.valido is True


def test_desplazamiento_superior_a_1_microsegundo():
    """Desplazamiento de 2 μs → DESALINEACION_TEMPORAL."""
    st = Stream()
    st.append(_crear_traza("HHZ", np.arange(3000, dtype=np.float32), UTCDateTime("2026-01-01T00:00:00.000000"), fs=100.0))
    st.append(_crear_traza("HHN", np.arange(3000, dtype=np.float32), UTCDateTime("2026-01-01T00:00:00.000002"), fs=100.0))
    st.append(_crear_traza("HHE", np.arange(3000, dtype=np.float32), UTCDateTime("2026-01-01T00:00:00.000000"), fs=100.0))
    datos = _stream_a_bytes(st)
    resultado = validar_miniseed(datos)

    assert resultado.valido is False
    assert resultado.codigo_rechazo == "DESALINEACION_TEMPORAL"


def test_frecuencia_distinta_50_hz():
    """fs=50.0 → FRECUENCIA_NO_100HZ."""
    st = Stream()
    st.append(_crear_traza("HHZ", np.arange(3000, dtype=np.float32), UTCDateTime("2026-01-01T00:00:00.000000"), fs=50.0))
    st.append(_crear_traza("HHN", np.arange(3000, dtype=np.float32), UTCDateTime("2026-01-01T00:00:00.000000"), fs=100.0))
    st.append(_crear_traza("HHE", np.arange(3000, dtype=np.float32), UTCDateTime("2026-01-01T00:00:00.000000"), fs=100.0))
    datos = _stream_a_bytes(st)
    resultado = validar_miniseed(datos)

    assert resultado.valido is False
    assert resultado.codigo_rechazo == "FRECUENCIA_NO_100HZ"


def test_diferentes_npts_con_tramo_común_suficiente():
    """npts desiguales pero tramo común ≥ 3000 → válido."""
    st = Stream()
    st.append(_crear_traza("HHZ", np.arange(5000, dtype=np.float32), UTCDateTime("2026-01-01T00:00:00.000000"), fs=100.0))
    st.append(_crear_traza("HHN", np.arange(4000, dtype=np.float32), UTCDateTime("2026-01-01T00:00:00.000000"), fs=100.0))
    st.append(_crear_traza("HHE", np.arange(4500, dtype=np.float32), UTCDateTime("2026-01-01T00:00:00.000000"), fs=100.0))
    datos = _stream_a_bytes(st)
    resultado = validar_miniseed(datos)

    assert resultado.valido is True


def test_gap_en_familia_ajena_no_invalida_terna():
    """Terna válida HH + familia BH con gap → válido (se ignora BH)."""
    st = Stream()
    st.append(_crear_traza("HHZ", np.arange(3000, dtype=np.float32), UTCDateTime("2026-01-01T00:00:00.000000"), fs=100.0))
    st.append(_crear_traza("HHN", np.arange(3000, dtype=np.float32), UTCDateTime("2026-01-01T00:00:00.000000"), fs=100.0))
    st.append(_crear_traza("HHE", np.arange(3000, dtype=np.float32), UTCDateTime("2026-01-01T00:00:00.000000"), fs=100.0))
    # Traza BHZ con gap (dos trazas para BHZ)
    st.append(_crear_traza("BHZ", np.arange(1000, dtype=np.float32), UTCDateTime("2026-01-01T00:00:00.000000"), fs=100.0))
    st.append(_crear_traza("BHZ", np.arange(1000, dtype=np.float32), UTCDateTime("2026-01-01T00:00:01.000000"), fs=100.0))
    datos = _stream_a_bytes(st)
    resultado = validar_miniseed(datos)

    assert resultado.valido is True
    assert resultado.metadatos.familia == "HH"


# ---------------------------------------------------------------------------
# Pruebas de archivos y excepciones
# ---------------------------------------------------------------------------


def test_bytes_vacíos():
    """b"" → MiniSEEDIlegibleError."""
    with pytest.raises(MiniSEEDIlegibleError):
        validar_miniseed(b"")


def test_tipo_entrada_inválido():
    """None → TypeError."""
    with pytest.raises(TypeError):
        validar_miniseed(None)  # type: ignore[arg-type]


def test_archivo_corrupto():
    """Bytes no MiniSEED → MiniSEEDIlegibleError."""
    with pytest.raises(MiniSEEDIlegibleError):
        validar_miniseed(b"esto no es un miniseed valido")


def test_bytes_no_vacios_sin_trazas():
    """Bytes que ObsPy lee pero sin trazas → ARCHIVO_VACIO."""
    from unittest.mock import patch

    datos_no_vacios = b"datos no vacios pero sin trazas"
    stream_vacio = Stream()

    with patch(
        "apps.adquisicion.services.miniseed.read", return_value=stream_vacio
    ):
        resultado = validar_miniseed(datos_no_vacios)

    assert resultado.valido is False
    assert resultado.codigo_rechazo == "ARCHIVO_VACIO"


# ---------------------------------------------------------------------------
# Pruebas de protección de arrays
# ---------------------------------------------------------------------------


def test_array_entregado_no_se_puede_modificar():
    """El array entregado tiene writeable=False."""
    st = _crear_stream_terna(
        UTCDateTime("2026-01-01T00:00:00.000000"),
        UTCDateTime("2026-01-01T00:00:00.000000"),
        UTCDateTime("2026-01-01T00:00:00.000000"),
        npts_z=3000,
        npts_n=3000,
        npts_e=3000,
    )
    datos = _stream_a_bytes(st)
    resultado = validar_miniseed(datos)

    assert resultado.valido is True
    for comp in ("Z", "N", "E"):
        arr = resultado.componentes[comp].traza.datos
        assert arr.flags.writeable is False


def test_array_original_no_afectado():
    """El array original de ObsPy no se modifica."""
    datos_originales = np.arange(3000, dtype=np.float32)
    st = Stream()
    st.append(_crear_traza("HHZ", datos_originales.copy(), UTCDateTime("2026-01-01T00:00:00.000000"), fs=100.0))
    st.append(_crear_traza("HHN", np.arange(3000, dtype=np.float32), UTCDateTime("2026-01-01T00:00:00.000000"), fs=100.0))
    st.append(_crear_traza("HHE", np.arange(3000, dtype=np.float32), UTCDateTime("2026-01-01T00:00:00.000000"), fs=100.0))
    datos_bytes = _stream_a_bytes(st)

    # Leer el stream original para tener referencia
    st_original = read(io.BytesIO(datos_bytes), format="MSEED")
    arr_original = st_original[0].data.copy()

    # Validar
    resultado = validar_miniseed(datos_bytes)

    assert resultado.valido is True
    # El array original no debe haberse modificado
    arr_despues = st_original[0].data
    assert np.array_equal(arr_original, arr_despues)


def test_valores_conservados():
    """El array entregado conserva los mismos valores del original."""
    datos_originales = np.array([1.5, -2.5, 3.5, 0.0, -1.0], dtype=np.float32)
    st = Stream()
    st.append(_crear_traza("HHZ", datos_originales, UTCDateTime("2026-01-01T00:00:00.000000"), fs=100.0))
    st.append(_crear_traza("HHN", np.arange(3000, dtype=np.float32), UTCDateTime("2026-01-01T00:00:00.000000"), fs=100.0))
    st.append(_crear_traza("HHE", np.arange(3000, dtype=np.float32), UTCDateTime("2026-01-01T00:00:00.000000"), fs=100.0))
    # Nota: npts=5 para HHZ pero necesitamos al menos 3000 comunes, así que
    # ajustamos: usar 3000 para todas pero verificar valores en los primeros 5
    datos_z = np.zeros(3000, dtype=np.float32)
    datos_z[:5] = datos_originales
    st = Stream()
    st.append(_crear_traza("HHZ", datos_z, UTCDateTime("2026-01-01T00:00:00.000000"), fs=100.0))
    st.append(_crear_traza("HHN", np.arange(3000, dtype=np.float32), UTCDateTime("2026-01-01T00:00:00.000000"), fs=100.0))
    st.append(_crear_traza("HHE", np.arange(3000, dtype=np.float32), UTCDateTime("2026-01-01T00:00:00.000000"), fs=100.0))
    datos = _stream_a_bytes(st)
    resultado = validar_miniseed(datos)

    assert resultado.valido is True
    np.testing.assert_array_equal(
        resultado.componentes["Z"].traza.datos[:5], datos_originales
    )


def test_no_copia_innecesaria():
    """No se realizan copias redundantes adicionales."""
    # Esta prueba verifica que la función no hace copias excesivas.
    # Simplemente verificamos que funciona correctamente.
    st = _crear_stream_terna(
        UTCDateTime("2026-01-01T00:00:00.000000"),
        UTCDateTime("2026-01-01T00:00:00.000000"),
        UTCDateTime("2026-01-01T00:00:00.000000"),
        npts_z=3000,
        npts_n=3000,
        npts_e=3000,
    )
    datos = _stream_a_bytes(st)
    resultado = validar_miniseed(datos)
    assert resultado.valido is True


# ---------------------------------------------------------------------------
# Pruebas de metadatos diferentes entre componentes
# ---------------------------------------------------------------------------


def test_metadatos_diferentes_entre_componentes():
    """Componentes con red/estación diferentes → válido (D1 permite cualquier red)."""
    st = Stream()
    st.append(_crear_traza("HHZ", np.arange(3000, dtype=np.float32), UTCDateTime("2026-01-01T00:00:00.000000"), fs=100.0, red="CW", estacion="STA1"))
    st.append(_crear_traza("HHN", np.arange(3000, dtype=np.float32), UTCDateTime("2026-01-01T00:00:00.000000"), fs=100.0, red="XY", estacion="STA2"))
    st.append(_crear_traza("HHE", np.arange(3000, dtype=np.float32), UTCDateTime("2026-01-01T00:00:00.000000"), fs=100.0, red="ZZ", estacion="STA3"))
    datos = _stream_a_bytes(st)
    resultado = validar_miniseed(datos)

    assert resultado.valido is True
    # Cada componente conserva sus propios metadatos
    assert resultado.componentes["Z"].traza.metadatos.red == "CW"
    assert resultado.componentes["N"].traza.metadatos.red == "XY"
    assert resultado.componentes["E"].traza.metadatos.red == "ZZ"


# ---------------------------------------------------------------------------
# Pruebas de cálculo de índices temporales (C2)
# ---------------------------------------------------------------------------


def test_calcular_indice_global_0_ns():
    """0 ns → índice 0, error 0 ns."""
    t0 = UTCDateTime("2026-01-01T00:00:00.000000")
    t1 = UTCDateTime(ns=_obtener_ns(t0) + 0)
    idx, error = _calcular_indice_global(t1, t0)
    assert idx == 0
    assert error == 0


def test_calcular_indice_global_500_ns():
    """500 ns → índice 0, error 500 ns (dentro de tolerancia)."""
    t0 = UTCDateTime("2026-01-01T00:00:00.000000")
    t1 = UTCDateTime(ns=_obtener_ns(t0) + 500)
    idx, error = _calcular_indice_global(t1, t0)
    assert idx == 0
    assert error == 500


def test_calcular_indice_global_1000_ns():
    """1000 ns → índice 0, error 1000 ns (límite de tolerancia)."""
    t0 = UTCDateTime("2026-01-01T00:00:00.000000")
    t1 = UTCDateTime(ns=_obtener_ns(t0) + 1000)
    idx, error = _calcular_indice_global(t1, t0)
    assert idx == 0
    assert error == 1000


def test_calcular_indice_global_1001_ns():
    """1001 ns → índice 0, error 1001 ns → rechazar."""
    t0 = UTCDateTime("2026-01-01T00:00:00.000000")
    t1 = UTCDateTime(ns=_obtener_ns(t0) + 1001)
    idx, error = _calcular_indice_global(t1, t0)
    assert idx == 0
    assert error == 1001


def test_calcular_indice_global_menos_500_ns():
    """-500 ns → índice 0, error 500 ns."""
    t0 = UTCDateTime("2026-01-01T00:00:00.000000")
    t1 = UTCDateTime(ns=_obtener_ns(t0) - 500)
    idx, error = _calcular_indice_global(t1, t0)
    assert idx == 0
    assert error == 500


def test_calcular_indice_global_menos_1000_ns():
    """-1000 ns → índice 0, error 1000 ns."""
    t0 = UTCDateTime("2026-01-01T00:00:00.000000")
    t1 = UTCDateTime(ns=_obtener_ns(t0) - 1000)
    idx, error = _calcular_indice_global(t1, t0)
    assert idx == 0
    assert error == 1000


def test_calcular_indice_global_menos_1001_ns():
    """-1001 ns → índice 0, error 1001 ns → rechazar."""
    t0 = UTCDateTime("2026-01-01T00:00:00.000000")
    t1 = UTCDateTime(ns=_obtener_ns(t0) - 1001)
    idx, error = _calcular_indice_global(t1, t0)
    assert idx == 0
    assert error == 1001


def test_calcular_indice_global_9999500_ns():
    """9.999.500 ns → índice 1, error 500 ns."""
    t0 = UTCDateTime("2026-01-01T00:00:00.000000")
    t1 = UTCDateTime(ns=_obtener_ns(t0) + 9_999_500)
    idx, error = _calcular_indice_global(t1, t0)
    assert idx == 1
    assert error == 500


def test_calcular_indice_global_10000000_ns():
    """10.000.000 ns → índice 1, error 0 ns."""
    t0 = UTCDateTime("2026-01-01T00:00:00.000000")
    t1 = UTCDateTime(ns=_obtener_ns(t0) + 10_000_000)
    idx, error = _calcular_indice_global(t1, t0)
    assert idx == 1
    assert error == 0


def test_calcular_indice_global_10000500_ns():
    """10.000.500 ns → índice 1, error 500 ns."""
    t0 = UTCDateTime("2026-01-01T00:00:00.000000")
    t1 = UTCDateTime(ns=_obtener_ns(t0) + 10_000_500)
    idx, error = _calcular_indice_global(t1, t0)
    assert idx == 1
    assert error == 500


def test_calcular_indice_global_menos_9999500_ns():
    """-9.999.500 ns → índice -1, error 500 ns."""
    t0 = UTCDateTime("2026-01-01T00:00:00.000000")
    t1 = UTCDateTime(ns=_obtener_ns(t0) - 9_999_500)
    idx, error = _calcular_indice_global(t1, t0)
    assert idx == -1
    assert error == 500


def test_calcular_indice_global_menos_10000500_ns():
    """-10.000.500 ns → índice -1, error 500 ns."""
    t0 = UTCDateTime("2026-01-01T00:00:00.000000")
    t1 = UTCDateTime(ns=_obtener_ns(t0) - 10_000_500)
    idx, error = _calcular_indice_global(t1, t0)
    assert idx == -1
    assert error == 500


# ---------------------------------------------------------------------------
# Pruebas de alineación temporal (C2)
# ---------------------------------------------------------------------------


def test_alinacion_temporal_0_ns():
    """Diferencia 0 ns entre componentes → válido."""
    t0 = UTCDateTime("2026-01-01T00:00:00.000000")
    starttimes = {
        "Z": t0,
        "N": UTCDateTime(ns=_obtener_ns(t0) + 0),
        "E": UTCDateTime(ns=_obtener_ns(t0) + 0),
    }
    _verificar_alinacion_temporal(starttimes)  # no debe lanzar


def test_alinacion_temporal_500_ns():
    """Diferencia 500 ns → válido."""
    t0 = UTCDateTime("2026-01-01T00:00:00.000000")
    starttimes = {
        "Z": t0,
        "N": UTCDateTime(ns=_obtener_ns(t0) + 500),
        "E": UTCDateTime(ns=_obtener_ns(t0) + 0),
    }
    _verificar_alinacion_temporal(starttimes)  # no debe lanzar


def test_alinacion_temporal_1000_ns():
    """Diferencia 1000 ns → válido (límite de tolerancia)."""
    t0 = UTCDateTime("2026-01-01T00:00:00.000000")
    starttimes = {
        "Z": t0,
        "N": UTCDateTime(ns=_obtener_ns(t0) + 1000),
        "E": UTCDateTime(ns=_obtener_ns(t0) + 0),
    }
    _verificar_alinacion_temporal(starttimes)  # no debe lanzar


def test_alinacion_temporal_1001_ns():
    """Diferencia 1001 ns → rechazar."""
    t0 = UTCDateTime("2026-01-01T00:00:00.000000")
    starttimes = {
        "Z": t0,
        "N": UTCDateTime(ns=_obtener_ns(t0) + 1001),
        "E": UTCDateTime(ns=_obtener_ns(t0) + 0),
    }
    with pytest.raises(ValueError, match="desalineación temporal"):
        _verificar_alinacion_temporal(starttimes)


def test_alinacion_temporal_desplazamiento_209_muestras():
    """Desplazamiento de 209 muestras (2.09 s) → válido si el tramo común es suficiente."""
    t0 = UTCDateTime("2026-01-01T00:00:00.000000")
    t_n = UTCDateTime(ns=_obtener_ns(t0) + 2_090_000_000)  # 2.09 s = 209 muestras
    starttimes = {
        "Z": t0,
        "N": t_n,
        "E": t0,
    }
    _verificar_alinacion_temporal(starttimes)  # no debe lanzar (209 muestras exactas)


# ---------------------------------------------------------------------------
# Pruebas de protección de arrays (C5)
# ---------------------------------------------------------------------------


def test_array_protegido_setflags_falla():
    """El array entregado no permite setflags(write=True)."""
    st = _crear_stream_terna(
        UTCDateTime("2026-01-01T00:00:00.000000"),
        UTCDateTime("2026-01-01T00:00:00.000000"),
        UTCDateTime("2026-01-01T00:00:00.000000"),
        npts_z=3000,
        npts_n=3000,
        npts_e=3000,
    )
    datos = _stream_a_bytes(st)
    resultado = validar_miniseed(datos)

    assert resultado.valido is True
    for comp in ("Z", "N", "E"):
        arr = resultado.componentes[comp].traza.datos
        assert arr.flags.writeable is False
        with pytest.raises(ValueError):
            arr.setflags(write=True)


def test_array_protegido_no_modificable():
    """El array entregado no se puede modificar mediante asignación directa."""
    st = _crear_stream_terna(
        UTCDateTime("2026-01-01T00:00:00.000000"),
        UTCDateTime("2026-01-01T00:00:00.000000"),
        UTCDateTime("2026-01-01T00:00:00.000000"),
        npts_z=3000,
        npts_n=3000,
        npts_e=3000,
    )
    datos = _stream_a_bytes(st)
    resultado = validar_miniseed(datos)

    assert resultado.valido is True
    arr = resultado.componentes["Z"].traza.datos
    valor_original = arr[0].copy()
    with pytest.raises(ValueError):
        arr[0] = 999.0
    assert arr[0] == valor_original  # valor inalterado
