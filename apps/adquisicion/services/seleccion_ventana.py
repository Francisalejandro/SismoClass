"""Selección de ventana sísmica para el Bloque 2.3 de SismoDetect.

Recibe una validación de MiniSEED ya procesada y selecciona una ventana
de 3000 muestras utilizando la estrategia B1-ACTUAL.

No llama al cliente FDSN del Bloque 2.1. No genera NPY. No calcula hashes.
No usa ORM de Django.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Optional

import numpy as np
from obspy import UTCDateTime

from apps.adquisicion.services.miniseed import (
    INTERVALO_MUESTREO_NS,
    ResultadoValidacion,
    _obtener_ns,
)

# --- Constantes ---

VENTANA_MUESTRAS: int = 3000
VENTANA_MITAD: int = VENTANA_MUESTRAS // 2  # 1500


# --- Estructuras de datos ---


@dataclass(frozen=True)
class Ventana:
    inicio: int                 # Índice relativo al tramo común (0-based)
    fin: int                    # Índice relativo al tramo común, inclusive
    npts: int                   # Siempre 3000
    fs: float                   # 100.0
    inicio_tiempo: UTCDateTime  # Instante UTC de la primera muestra
    pico: int                   # Índice relativo al tramo común
    pico_ns: int                # Instante absoluto del pico en ns
    canales: tuple[str, str, str]  # Canales originales en orden ZNE
    datos_ventana: Mapping[str, np.ndarray]  # {"Z": ..., "N": ..., "E": ...}


@dataclass(frozen=True)
class ResultadoVentana:
    ventana: Optional[Ventana]
    codigo_rechazo: Optional[str]
    motivo_detalle: Optional[str]


# --- Funciones internas ---


def _proteger_array(datos: np.ndarray) -> np.ndarray:
    """Crea una copia inmutable del array usando bytes como respaldo.

    Usa un objeto bytes inmutable para garantizar que el array entregado
    no pueda modificarse, ni siquiera mediante setflags(write=True).
    """
    arr = np.asarray(datos, dtype=np.float32)
    bytes_inmutables = arr.tobytes()
    copia = np.frombuffer(bytes_inmutables, dtype=np.float32)
    return copia


def _calcular_indice_local(
    starttime: UTCDateTime, t_comun_ns: int
) -> int:
    """Calcula el índice local de una traza respecto al inicio común.

    Utiliza aritmética entera pura. El índice es el número de muestras
    desde el inicio de la traza hasta el inicio común.
    """
    diff_ns = _obtener_ns(starttime) - t_comun_ns
    return abs(diff_ns) // INTERVALO_MUESTREO_NS


# --- Selección de ventana ---


def seleccionar_ventana(
    resultado_validacion: ResultadoValidacion,
) -> ResultadoVentana:
    """Selecciona una ventana de 3000 muestras según B1-ACTUAL.

    Parámetros
    ----------
    resultado_validacion : ResultadoValidacion
        Resultado válido del Bloque 2.2.

    Retorna
    -------
    ResultadoVentana
        Ventana seleccionada o rechazo con motivo.
    """
    if not resultado_validacion.valido:
        return ResultadoVentana(
            ventana=None,
            codigo_rechazo=resultado_validacion.codigo_rechazo,
            motivo_detalle=resultado_validacion.motivo_detalle,
        )

    componentes = resultado_validacion.componentes
    trazas = {
        canal: componentes[canal].traza for canal in ("Z", "N", "E")
    }

    # Obtener instantes de inicio de cada componente en nanosegundos
    inicio_z_ns = _obtener_ns(trazas["Z"].starttime)
    inicio_n_ns = _obtener_ns(trazas["N"].starttime)
    inicio_e_ns = _obtener_ns(trazas["E"].starttime)

    # Inicio del tramo común: el inicio más tardío
    t_comun_ns = max(inicio_z_ns, inicio_n_ns, inicio_e_ns)

    # Longitud común ya validada por el Bloque 2.2
    longitud_comun = resultado_validacion.metadatos.longitud_comun

    # Calcular índice local de cada componente respecto al inicio común
    indices_inicio: dict[str, int] = {}
    for comp, traza in trazas.items():
        indices_inicio[comp] = _calcular_indice_local(
            traza.starttime, t_comun_ns
        )

    # Extraer el tramo común de cada componente
    datos_comunes: dict[str, np.ndarray] = {}
    for comp in ("Z", "N", "E"):
        tr = trazas[comp]
        idx_inicio = indices_inicio[comp]
        datos_comunes[comp] = np.asarray(
            tr.datos[idx_inicio : idx_inicio + longitud_comun],
            dtype=np.float64,
        )
        # Verificar longitud exacta
        if datos_comunes[comp].shape[0] != longitud_comun:
            raise ValueError(
                f"Componente {comp}: longitud inesperada "
                f"{datos_comunes[comp].shape[0]}, esperada {longitud_comun}"
            )

    # Calcular amplitud combinada en float64
    amplitud_combinada = (
        np.abs(datos_comunes["Z"])
        + np.abs(datos_comunes["N"])
        + np.abs(datos_comunes["E"])
    )

    # Seleccionar el pico: primer máximo
    pico_relativo = int(np.argmax(amplitud_combinada))

    # Validar que la ventana cabe
    if pico_relativo < VENTANA_MITAD:
        return ResultadoVentana(
            ventana=None,
            codigo_rechazo="SIN_VENTANA_VALIDA",
            motivo_detalle=(
                f"Pico en índice {pico_relativo} menor que "
                f"{VENTANA_MITAD}: no cabe ventana de {VENTANA_MUESTRAS} "
                f"muestras"
            ),
        )
    if pico_relativo > longitud_comun - VENTANA_MITAD:
        return ResultadoVentana(
            ventana=None,
            codigo_rechazo="SIN_VENTANA_VALIDA",
            motivo_detalle=(
                f"Pico en índice {pico_relativo} mayor que "
                f"{longitud_comun - VENTANA_MITAD}: no cabe ventana de "
                f"{VENTANA_MUESTRAS} muestras"
            ),
        )

    # Calcular índices de ventana relativa al tramo común
    inicio_ventana_relativo = pico_relativo - VENTANA_MITAD
    fin_exclusivo_relativo = inicio_ventana_relativo + VENTANA_MUESTRAS

    # Extraer ventana de cada componente
    datos_ventana: dict[str, np.ndarray] = {}
    for comp in ("Z", "N", "E"):
        datos_ventana[comp] = _proteger_array(
            datos_comunes[comp][inicio_ventana_relativo:fin_exclusivo_relativo]
        )
        if datos_ventana[comp].shape[0] != VENTANA_MUESTRAS:
            raise ValueError(
                f"Componente {comp}: ventana con "
                f"{datos_ventana[comp].shape[0]} muestras, se esperaban "
                f"{VENTANA_MUESTRAS}"
            )

    # Calcular tiempos absolutos usando t_comun_ns como origen
    inicio_tiempo_ns = t_comun_ns + (
        inicio_ventana_relativo * INTERVALO_MUESTREO_NS
    )
    pico_ns = t_comun_ns + (pico_relativo * INTERVALO_MUESTREO_NS)

    # Construir canales en orden ZNE
    canales = tuple(tr.canal for comp, tr in trazas.items())

    # Mapear claves del diccionario a claves de componentes
    datos_ventana_mapeados: Mapping[str, np.ndarray] = {}
    for comp_key in ("Z", "N", "E"):
        # Buscar la traza correspondiente por componente
        for tr in trazas.values():
            if tr.componente == comp_key:
                datos_ventana_mapeados[comp_key] = datos_ventana[
                    tr.componente
                ]
                break

    ventana = Ventana(
        inicio=inicio_ventana_relativo,
        fin=inicio_ventana_relativo + VENTANA_MUESTRAS - 1,
        npts=VENTANA_MUESTRAS,
        fs=trazas["Z"].fs,
        inicio_tiempo=UTCDateTime(ns=inicio_tiempo_ns),
        pico=pico_relativo,
        pico_ns=pico_ns,
        canales=canales,
        datos_ventana=datos_ventana_mapeados,
    )

    return ResultadoVentana(
        ventana=ventana,
        codigo_rechazo=None,
        motivo_detalle=None,
    )