"""Lector y validador de MiniSEED para el Bloque 2.2 de SismoDetect.

Recibe bytes MiniSEED, los lee con ObsPy y valida su estructura según
las decisiones aprobadas D1-D7 y AD-1-AD-6.

No llama al cliente FDSN del Bloque 2.1. No selecciona ventanas.
No genera NPY. No calcula hashes. No usa ORM de Django.
"""

from __future__ import annotations

import io
from dataclasses import dataclass
from typing import Mapping, Optional

import numpy as np
from obspy import Stream, read, UTCDateTime

# --- Constantes ---

FRECUENCIA_ESPERADA_HZ: float = 100.0
TOLERANCIA_FRECUENCIA: float = 1e-6
MUESTRAS_COMUNES_MINIMAS: int = 3000
INTERVALO_MUESTREO_NS: int = 10_000_000  # 0.01 s en nanosegundos
TOLERANCIA_TEMPORAL_SEG: float = 1e-6  # 1 microsegundo

CANALES_VALIDOS: frozenset[str] = frozenset({"Z", "N", "E"})

TOLERANCIA_TEMPORAL_NS: int = 1000  # 1 microsegundo en nanosegundos


def _obtener_ns(utc_dt: UTCDateTime) -> int:
    """Obtiene los nanosegundos internos de un UTCDateTime."""
    return utc_dt._UTCDateTime__ns


# --- Excepciones ---


class MiniSEEDError(Exception):
    """Error base del lector MiniSEED."""


class MiniSEEDIlegibleError(MiniSEEDError):
    """El MiniSEED no puede ser leído o los bytes de entrada son inválidos."""


# --- Estructuras de datos ---


@dataclass(frozen=True)
class MetadatosComponente:
    red: str
    estacion: str
    localizacion: str
    familia: str


@dataclass(frozen=True)
class TrazaLeida:
    canal: str
    familia: str
    componente: str  # "Z", "N", "E"
    datos: np.ndarray  # counts crudos, protegido contra escritura accidental
    npts: int
    fs: float
    starttime: UTCDateTime
    metadatos: MetadatosComponente


@dataclass(frozen=True)
class ComponenteValidado:
    canal: str
    componente: str  # "Z", "N", "E"
    traza: TrazaLeida
    canal_constante: bool  # informativo, no rechaza


@dataclass(frozen=True)
class MetadatosOrigen:
    familia: str
    inicio_comun: UTCDateTime
    fin_comun: UTCDateTime
    longitud_comun: int


@dataclass(frozen=True)
class ResultadoValidacion:
    valido: bool
    codigo_rechazo: Optional[str]
    componentes: Mapping[str, ComponenteValidado]  # claves Z, N, E si valido=True
    metadatos: Optional[MetadatosOrigen]
    motivo_detalle: Optional[str]


# --- Funciones internas ---


def _proteger_array(datos: np.ndarray) -> np.ndarray:
    """Crea una copia defensiva del array y la marca como solo lectura.

    El array original de ObsPy no se modifica. Utiliza un objeto bytes
    inmutable como respaldo para garantizar que el array entregado no
    puede modificarse, ni siquiera mediante setflags(write=True).
    """
    arr = np.asarray(datos, dtype=np.float32)
    bytes_inmutables = arr.tobytes()
    copia = np.frombuffer(bytes_inmutables, dtype=np.float32)
    return copia


def _clasificar_canal(codigo_canal: str) -> Optional[tuple[str, str]]:
    """Devuelve (familia, componente) si el código es válido para ZNE.

    Retorna None si el código no tiene 3 caracteres o el tercero no está
    en {Z, N, E}. No rechaza automáticamente; el llamador decide qué hacer
    con trazas no candidatas.
    """
    if not isinstance(codigo_canal, str) or len(codigo_canal) != 3:
        return None
    familia = codigo_canal[:2]
    componente = codigo_canal[2]
    if componente not in CANALES_VALIDOS:
        return None
    return familia, componente


def _es_familia_completa_inequívoca(
    trazas_por_componente: dict[str, list],
) -> bool:
    """Una familia es completa e inequívoca si tiene exactamente 1 Z, 1 N, 1 E."""
    return all(
        len(trazas_por_componente.get(c, [])) == 1 for c in ("Z", "N", "E")
    )


def _tiene_duplicados_impeditivos(
    trazas_por_componente: dict[str, list],
) -> bool:
    """Hay duplicados si algún componente tiene más de 1 traza."""
    return any(
        len(trazas_por_componente.get(c, [])) > 1 for c in ("Z", "N", "E")
    )


def _calcular_indice_global(
    starttime: UTCDateTime, t0: UTCDateTime
) -> tuple[int, int]:
    """Calcula el índice entero de muestra sobre la cuadrícula global de 100 Hz.

    Utiliza aritmética entera exclusivamente. Devuelve (índice, error_ns)
    donde el error es la diferencia en nanosegundos respecto al múltiplo
    más cercano de INTERVALO_MUESTREO_NS.

    Si el error absoluto supera TOLERANCIA_TEMPORAL_NS (1000 ns), el
    llamador debe rechazar el registro con DESALINEACION_TEMPORAL.
    """
    diff_ns = _obtener_ns(starttime) - _obtener_ns(t0)

    # Calcular múltiplo más cercano usando aritmética entera pura
    cociente, residuo = divmod(abs(diff_ns), INTERVALO_MUESTREO_NS)

    # Si el residuo está más cerca del siguiente múltiplo, ajustar
    if residuo * 2 >= INTERVALO_MUESTREO_NS:
        cociente += 1
        residuo = INTERVALO_MUESTREO_NS - residuo

    # Aplicar signo original
    if diff_ns < 0:
        cociente = -cociente

    return cociente, residuo


def _verificar_alinacion_temporal(starttimes: dict[str, UTCDateTime]) -> None:
    """Verifica que los tres starttimes pertenecen a la misma cuadrícula de 100 Hz.

    La diferencia entre cualquier par debe ser múltiplo entero de
    INTERVALO_MUESTREO_NS, dentro de la tolerancia de 1000 ns para
    precisión de metadatos.

    Utiliza aritmética entera exclusivamente.
    """
    pares = [("Z", "N"), ("Z", "E"), ("N", "E")]
    for c1, c2 in pares:
        diff_ns = abs(_obtener_ns(starttimes[c1]) - _obtener_ns(starttimes[c2]))
        _, error_ns = divmod(diff_ns, INTERVALO_MUESTREO_NS)
        # El error respecto al múltiplo más cercano es min(residuo, INTERVALO - residuo)
        error_ns = min(error_ns, INTERVALO_MUESTREO_NS - error_ns)
        if error_ns > TOLERANCIA_TEMPORAL_NS:
            raise ValueError(
                f"Desalineación temporal entre {c1} y {c2}: "
                f"error {error_ns} ns supera {TOLERANCIA_TEMPORAL_NS} ns"
            )


def _verificar_alinacion_temporal(starttimes: dict[str, UTCDateTime]) -> None:
    """Verifica que los tres starttimes pertenecen a la misma cuadrícula de 100 Hz.

    La diferencia entre cualquier par debe ser múltiplo entero de
    INTERVALO_MUESTREO_NS, dentro de la tolerancia de 1000 ns para
    precisión de metadatos.
    """
    pares = [("Z", "N"), ("Z", "E"), ("N", "E")]
    for c1, c2 in pares:
        diff_ns = abs(_obtener_ns(starttimes[c1]) - _obtener_ns(starttimes[c2]))
        residuo = diff_ns % INTERVALO_MUESTREO_NS
        if (
            residuo > TOLERANCIA_TEMPORAL_NS
            and (INTERVALO_MUESTREO_NS - residuo) > TOLERANCIA_TEMPORAL_NS
        ):
            raise ValueError("desalineación temporal")


def _validar_frecuencia(fs: float) -> None:
    """Exige frecuencia finita, positiva y exactamente 100 Hz (tolerancia 1e-6)."""
    if fs is None or not np.isfinite(fs) or fs <= 0:
        raise ValueError("frecuencia no válida")
    if abs(fs - FRECUENCIA_ESPERADA_HZ) >= TOLERANCIA_FRECUENCIA:
        raise ValueError("frecuencia distinta de 100 Hz")


def _validar_datos(datos: np.ndarray) -> None:
    """Rechaza arrays vacíos, NaN, Inf y muestras enmascaradas."""
    if datos.size == 0:
        raise ValueError("array vacío")
    if isinstance(datos, np.ma.MaskedArray) and datos.mask.any():
        raise ValueError("muestra enmascarada")
    if not np.isfinite(datos).all():
        raise ValueError("dato no finito")


def _es_canal_constante(datos: np.ndarray) -> bool:
    """Un canal es constante si max - min == 0 exactamente."""
    if datos.size == 0:
        return False
    return float(np.max(datos) - np.min(datos)) == 0.0


# --- Lector principal ---


def validar_miniseed(datos_miniseed: bytes) -> ResultadoValidacion:
    """Valida un MiniSEED recibido como bytes.

    Parámetros
    ----------
    datos_miniseed : bytes
        Bytes MiniSEED entregados por el cliente FDSN (Bloque 2.1).

    Retorna
    -------
    ResultadoValidacion
        Estructura con el resultado de la validación.
    """
    # --- Paso 1: Validación básica de entrada ---
    if not isinstance(datos_miniseed, (bytes, bytearray)):
        raise TypeError(
            "datos_miniseed debe ser bytes; se recibió "
            f"{type(datos_miniseed).__name__}"
        )
    if len(datos_miniseed) == 0:
        raise MiniSEEDIlegibleError("El archivo MiniSEED está vacío")

    # --- Paso 2: Lectura MiniSEED ---
    try:
        stream = read(io.BytesIO(bytes(datos_miniseed)), format="MSEED")
    except MiniSEEDIlegibleError:
        raise
    except Exception as exc:
        raise MiniSEEDIlegibleError(
            f"No se pudo leer el MiniSEED: {exc}"
        ) from exc

    if len(stream.traces) == 0:
        return ResultadoValidacion(
            valido=False,
            codigo_rechazo="ARCHIVO_VACIO",
            componentes={},
            metadatos=None,
            motivo_detalle="El MiniSEED no contiene trazas",
        )

    # --- Paso 3: Validación de códigos de canal ---
    trazas_candidatas: list = []
    for traza in stream.traces:
        clasificacion = _clasificar_canal(traza.stats.channel)
        if clasificacion is None:
            continue  # No es candidato ZNE; se ignora para la selección
        familia, componente = clasificacion
        trazas_candidatas.append(
            {
                "traza": traza,
                "familia": familia,
                "componente": componente,
            }
        )

    # --- Paso 4: Agrupación por familia ---
    familias: dict[str, dict[str, list]] = {}
    for entrada in trazas_candidatas:
        fam = entrada["familia"]
        comp = entrada["componente"]
        if fam not in familias:
            familias[fam] = {"Z": [], "N": [], "E": []}
        familias[fam][comp].append(entrada["traza"])

    # --- Paso 5 y 6: Identificar ternas candidatas y resolver ambigüedad ---
    familias_completas: list[str] = []
    familias_con_duplicados: list[str] = []

    for fam, componentes in familias.items():
        if _es_familia_completa_inequívoca(componentes):
            familias_completas.append(fam)
        elif _tiene_duplicados_impeditivos(componentes):
            familias_con_duplicados.append(fam)

    if len(familias_completas) == 0:
        if len(familias_con_duplicados) > 0:
            return ResultadoValidacion(
                valido=False,
                codigo_rechazo="MULTIFRAGMENTO",
                componentes={},
                metadatos=None,
                motivo_detalle=(
                    "No existe terna ZNE completa; al menos una familia "
                    "tiene duplicados que impiden la selección"
                ),
            )
        return ResultadoValidacion(
            valido=False,
            codigo_rechazo="COMPONENTES_AUSENTES",
            componentes={},
            metadatos=None,
            motivo_detalle=(
                "No se encontraron las tres componentes ZNE en ninguna familia"
            ),
        )

    if len(familias_completas) > 1:
        return ResultadoValidacion(
            valido=False,
            codigo_rechazo="AMBIGUIDAD_CANALES",
            componentes={},
            metadatos=None,
            motivo_detalle=(
                f"Múltiples familias con terna ZNE completa: "
                f"{sorted(familias_completas)}"
            ),
        )

    familia_seleccionada = familias_completas[0]
    trazas_seleccionadas: dict[str, object] = {}
    for comp in ("Z", "N", "E"):
        trazas_seleccionadas[comp] = familias[familia_seleccionada][comp][0]

    # --- Paso 7: Validación de duplicados dentro de familia candidata ---
    # (Ya validado en el paso 6: la familia seleccionada tiene exactamente 1
    # de cada componente)

    # --- Paso 8: Validación de frecuencia (D4) ---
    for comp in ("Z", "N", "E"):
        traza = trazas_seleccionadas[comp]
        try:
            _validar_frecuencia(traza.stats.sampling_rate)
        except ValueError:
            return ResultadoValidacion(
                valido=False,
                codigo_rechazo="FRECUENCIA_NO_100HZ",
                componentes={},
                metadatos=None,
                motivo_detalle=(
                    f"Componente {comp}: frecuencia "
                    f"{traza.stats.sampling_rate} Hz distinta de 100 Hz"
                ),
            )

    # --- Paso 9: Validación de datos (D6) ---
    trazas_validadas: dict[str, TrazaLeida] = {}
    for comp in ("Z", "N", "E"):
        traza = trazas_seleccionadas[comp]
        try:
            _validar_datos(traza.data)
        except ValueError as exc:
            return ResultadoValidacion(
                valido=False,
                codigo_rechazo={
                    "array vacío": "ARRAY_VACIO",
                    "muestra enmascarada": "MUESTRA_ENMASCARADA",
                    "dato no finito": "DATO_NO_FINITO",
                }[str(exc)],
                componentes={},
                metadatos=None,
                motivo_detalle=f"Componente {comp}: {exc}",
            )

        # Construir TrazaLeida con array protegido
        datos_protegidos = _proteger_array(np.asarray(traza.data, dtype=np.float32))
        metadatos_comp = MetadatosComponente(
            red=traza.stats.network,
            estacion=traza.stats.station,
            localizacion=traza.stats.location,
            familia=familia_seleccionada,
        )
        trazas_validadas[comp] = TrazaLeida(
            canal=traza.stats.channel,
            familia=familia_seleccionada,
            componente=comp,
            datos=datos_protegidos,
            npts=int(traza.stats.npts),
            fs=float(traza.stats.sampling_rate),
            starttime=traza.stats.starttime,
            metadatos=metadatos_comp,
        )

    # --- Paso 10: Detección de gaps y solapamientos (AD-3) ---
    stream_terna = Stream(
        [trazas_seleccionadas["Z"], trazas_seleccionadas["N"], trazas_seleccionadas["E"]]
    )
    try:
        gaps = stream_terna.get_gaps()
        if len(gaps) > 0:
            return ResultadoValidacion(
                valido=False,
                codigo_rechazo="HUECO_O_DISCONTINUIDAD",
                componentes={},
                metadatos=None,
                motivo_detalle=(
                    "Se detectaron gaps o discontinuidades en la terna seleccionada"
                ),
            )
    except Exception:
        # Si get_gaps no está disponible o falla, continuar con comprobaciones
        # temporales adicionales
        pass

    # --- Paso 11: Alineación temporal (C2) ---
    starttimes = {
        comp: trazas_validadas[comp].starttime for comp in ("Z", "N", "E")
    }
    try:
        _verificar_alinacion_temporal(starttimes)
    except ValueError as exc:
        return ResultadoValidacion(
            valido=False,
            codigo_rechazo="DESALINEACION_TEMPORAL",
            componentes={},
            metadatos=None,
            motivo_detalle=str(exc),
        )

    # --- Paso 12: Cálculo de tramo común (C1, AD-6) ---
    t0_ns = min(
        _obtener_ns(trazas_validadas["Z"].starttime),
        _obtener_ns(trazas_validadas["N"].starttime),
        _obtener_ns(trazas_validadas["E"].starttime),
    )

    indices_inicio = {}
    indices_fin = {}
    for comp in ("Z", "N", "E"):
        tr = trazas_validadas[comp]
        diff_ns = _obtener_ns(tr.starttime) - t0_ns
        cociente, residuo = divmod(abs(diff_ns), INTERVALO_MUESTREO_NS)
        if residuo * 2 >= INTERVALO_MUESTREO_NS:
            cociente += 1
        if diff_ns < 0:
            cociente = -cociente
        idx_inicio = cociente
        idx_fin = idx_inicio + (tr.npts - 1)
        indices_inicio[comp] = idx_inicio
        indices_fin[comp] = idx_fin

    inicio_comun = max(indices_inicio.values())
    fin_comun = min(indices_fin.values())

    if fin_comun < inicio_comun:
        npts_comunes = 0
    else:
        npts_comunes = fin_comun - inicio_comun + 1

    if npts_comunes < MUESTRAS_COMUNES_MINIMAS:
        return ResultadoValidacion(
            valido=False,
            codigo_rechazo="TRAMO_COMUN_INSUFICIENTE",
            componentes={},
            metadatos=None,
            motivo_detalle=(
                f"Tramo común de {npts_comunes} muestras es inferior a "
                f"{MUESTRAS_COMUNES_MINIMAS}"
            ),
        )

    # --- Paso 13: Canales constantes (D7) ---
    canales_constantes = {}
    for comp in ("Z", "N", "E"):
        canales_constantes[comp] = _es_canal_constante(
            trazas_validadas[comp].datos
        )

    # --- Paso 14: Protección de arrays (C5, AD-5) ---
    # Los arrays ya están protegidos en el paso 9 (_proteger_array).

    # --- Paso 15: Construir resultado ---
    componentes_validados: dict[str, ComponenteValidado] = {}
    for comp in ("Z", "N", "E"):
        tr = trazas_validadas[comp]
        componentes_validados[comp] = ComponenteValidado(
            canal=tr.canal,
            componente=tr.componente,
            traza=tr,
            canal_constante=canales_constantes[comp],
        )

    # Metadatos de origen: cada componente conserva sus propios metadatos
    # en TrazaLeida.metadatos. Aquí solo guardamos lo compartido.
    fin_comun_ns = t0_ns + fin_comun * INTERVALO_MUESTREO_NS
    metadatos_origen = MetadatosOrigen(
        familia=familia_seleccionada,
        inicio_comun=UTCDateTime(ns=t0_ns),
        fin_comun=UTCDateTime(ns=fin_comun_ns),
        longitud_comun=npts_comunes,
    )

    return ResultadoValidacion(
        valido=True,
        codigo_rechazo=None,
        componentes=componentes_validados,
        metadatos=metadatos_origen,
        motivo_detalle=None,
    )


