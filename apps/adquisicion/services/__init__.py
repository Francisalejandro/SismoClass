"""Paquete de servicios de adquisición de SismoDetect.

Contiene el cliente FDSN (Bloque 2.1) y, en bloques posteriores,
el lector/validador MiniSEED, selección de ventana, generador NPY,
almacenamiento y orquestador de adquisición.
"""

from apps.adquisicion.services.almacenamiento import (
    ResultadoAlmacenamiento,
    almacenar_npy,
)
from apps.adquisicion.services.generador_npy import (
    ResultadoNpy,
    generar_npy,
)
from apps.adquisicion.services.orquestador import (
    ResultadoAdquisicion,
    adquirir_datos_sismicos,
)

__all__ = [
    "ResultadoAdquisicion",
    "ResultadoAlmacenamiento",
    "ResultadoNpy",
    "adquirir_datos_sismicos",
    "almacenar_npy",
    "generar_npy",
]
