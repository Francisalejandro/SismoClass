"""Orquestador de adquisición sísmica para el Bloque 2.6 de SismoDetect.

Coordina las cinco etapas del proceso de adquisición en orden estricto:

1. Descarga FDSN (Bloque 2.1)
2. Validación MiniSEED (Bloque 2.2)
3. Selección de ventana (Bloque 2.3)
4. Generación NPY + hashes (Bloque 2.4)
5. Almacenamiento y publicación atómica (Bloque 2.5)

No implementa las responsabilidades de los bloques anteriores.
No usa ORM, modelos Django, migraciones ni inferencia CNN.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from apps.adquisicion.services.almacenamiento import (
    ResultadoAlmacenamiento,
    almacenar_npy,
)
from apps.adquisicion.services.cliente_fdsn import (
    FDSNClient,
    FDSNClientError,
)
from apps.adquisicion.services.generador_npy import (
    ResultadoNpy,
    generar_npy,
)
from apps.adquisicion.services.miniseed import (
    MetadatosOrigen,
    ResultadoValidacion,
    validar_miniseed,
)
from apps.adquisicion.services.seleccion_ventana import (
    ResultadoVentana,
    Ventana,
    seleccionar_ventana,
)

# --- Códigos de error propios del Bloque 2.6 ---

RECHAZO_ETAPA_DESCARGA: str = "ETAPA_DESCARGA_FALLIDA"
RECHAZO_ETAPA_VALIDACION: str = "ETAPA_VALIDACION_RECHAZADA"
RECHAZO_ETAPA_VENTANA: str = "ETAPA_VENTANA_RECHAZADA"
RECHAZO_ETAPA_NPY: str = "ETAPA_NPY_RECHAZADA"
RECHAZO_ETAPA_ALMACENAMIENTO: str = "ETAPA_ALMACENAMIENTO_RECHAZADO"


# --- Estructuras de datos ---


@dataclass(frozen=True)
class ResultadoAdquisicion:
    """Resultado completo del proceso de adquisición del Bloque 2.6.

    Cuando la adquisición tiene éxito, exitoso=True y los campos de
    datos están poblados. Cuando hay rechazo, exitoso=False y los
    campos de código/motivo contienen la información del fallo.
    """

    exitoso: bool
    etapa: str
    codigo_rechazo: str | None
    motivo_detalle: str | None
    ruta_archivo: Path | None
    sha256_tensor: str | None
    sha256_npy: str | None
    tamano_bytes: int | None
    creado: bool | None
    metadatos_origen: MetadatosOrigen | None
    ventana: Ventana | None


# --- Función pública ---


def adquirir_datos_sismicos(
    network: str,
    station: str,
    channel: str,
    starttime: str,
    endtime: str,
    location: str = "00",
    raiz: str | Path | None = None,
    cliente_fdsn: FDSNClient | None = None,
) -> ResultadoAdquisicion:
    """Ejecuta el proceso completo de adquisición sísmica.

    Coordina las cinco etapas en orden estricto. Si alguna etapa falla,
    se detiene la cadena y se propaga el rechazo correspondiente.

    Parámetros
    ----------
    network, station, channel, starttime, endtime, location :
        Parámetros de consulta FDSN pasados directamente al cliente.
    raiz :
        Directorio raíz de almacenamiento (pasado al Bloque 2.5).
    cliente_fdsn :
        Instancia de FDSNClient a usar. Si es None, se crea una por defecto.

    Retorna
    -------
    ResultadoAdquisicion
        Resultado con información de éxito/rechazo, metadatos y hashes.
    """
    # --- Etapa 1: Descarga FDSN (Bloque 2.1) ---
    if cliente_fdsn is None:
        cliente_fdsn = FDSNClient()

    try:
        bytes_miniseed = cliente_fdsn.download_miniseed(
            network=network,
            station=station,
            channel=channel,
            starttime=starttime,
            endtime=endtime,
            location=location,
        )
    except FDSNClientError as exc:
        return _resultado_rechazo(
            etapa="descarga",
            codigo_rechazo=RECHAZO_ETAPA_DESCARGA,
            motivo_detalle=f"Fallo en descarga FDSN: {exc}",
        )

    # --- Etapa 2: Validación MiniSEED (Bloque 2.2) ---
    resultado_validacion: ResultadoValidacion = validar_miniseed(
        bytes_miniseed
    )

    if not resultado_validacion.valido:
        return _resultado_rechazo(
            etapa="validacion",
            codigo_rechazo=resultado_validacion.codigo_rechazo,
            motivo_detalle=resultado_validacion.motivo_detalle,
            metadatos_origen=resultado_validacion.metadatos,
        )

    # --- Etapa 3: Selección de ventana (Bloque 2.3) ---
    resultado_ventana: ResultadoVentana = seleccionar_ventana(
        resultado_validacion
    )

    if resultado_ventana.ventana is None:
        return _resultado_rechazo(
            etapa="seleccion_ventana",
            codigo_rechazo=resultado_ventana.codigo_rechazo,
            motivo_detalle=resultado_ventana.motivo_detalle,
            metadatos_origen=resultado_validacion.metadatos,
        )

    # --- Etapa 4: Generación NPY + hashes (Bloque 2.4) ---
    resultado_npy: ResultadoNpy = generar_npy(resultado_ventana)

    if resultado_npy.codigo_rechazo is not None:
        return _resultado_rechazo(
            etapa="generacion_npy",
            codigo_rechazo=resultado_npy.codigo_rechazo,
            motivo_detalle=resultado_npy.motivo_detalle,
            metadatos_origen=resultado_validacion.metadatos,
            ventana=resultado_ventana.ventana,
            sha256_tensor=resultado_npy.sha256_tensor,
            sha256_npy=resultado_npy.sha256_npy,
        )

    # --- Etapa 5: Almacenamiento y publicación atómica (Bloque 2.5) ---
    resultado_almacenamiento: ResultadoAlmacenamiento = almacenar_npy(
        resultado_npy, raiz=raiz
    )

    if resultado_almacenamiento.codigo_rechazo is not None:
        return _resultado_rechazo(
            etapa="almacenamiento",
            codigo_rechazo=resultado_almacenamiento.codigo_rechazo,
            motivo_detalle=resultado_almacenamiento.motivo_detalle,
            metadatos_origen=resultado_validacion.metadatos,
            ventana=resultado_ventana.ventana,
            sha256_tensor=resultado_npy.sha256_tensor,
            sha256_npy=resultado_npy.sha256_npy,
        )

    # --- Etapa 6: Éxito ---
    return ResultadoAdquisicion(
        exitoso=True,
        etapa="completado",
        codigo_rechazo=None,
        motivo_detalle=None,
        ruta_archivo=resultado_almacenamiento.ruta_archivo,
        sha256_tensor=resultado_npy.sha256_tensor,
        sha256_npy=resultado_almacenamiento.sha256_npy,
        tamano_bytes=resultado_almacenamiento.tamano_bytes,
        creado=resultado_almacenamiento.creado,
        metadatos_origen=resultado_validacion.metadatos,
        ventana=resultado_ventana.ventana,
    )


# --- Helper interno ---


def _resultado_rechazo(
    etapa: str,
    codigo_rechazo: str,
    motivo_detalle: str | None,
    metadatos_origen: MetadatosOrigen | None = None,
    ventana: Ventana | None = None,
    sha256_tensor: str | None = None,
    sha256_npy: str | None = None,
) -> ResultadoAdquisicion:
    """Construye un ResultadoAdquisicion de rechazo."""
    return ResultadoAdquisicion(
        exitoso=False,
        etapa=etapa,
        codigo_rechazo=codigo_rechazo,
        motivo_detalle=motivo_detalle,
        ruta_archivo=None,
        sha256_tensor=sha256_tensor,
        sha256_npy=sha256_npy,
        tamano_bytes=None,
        creado=None,
        metadatos_origen=metadatos_origen,
        ventana=ventana,
    )
