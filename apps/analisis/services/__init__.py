"""Paquete de servicios de aplicación de SismoDetect (Bloque 4.2).

Contiene el orquestador de integración que conecta los componentes
publicados de las Fases 2 y 3:

* Adquisición, validación y almacenamiento (apps.adquisicion.services).
* Inferencia CNN V1 (ia.inferencia.pipeline).
* Persistencia de resultados (apps.analisis.models).
* Auditoría de operaciones (apps.cuentas.services.auditoria).

Restricciones arquitectónicas:
* apps.adquisicion.services no importa apps.analisis ni ia.
* ia no importa Django.
* No se duplican servicios ni lógica ya existente.
* No se introducen dependencias circulares.
"""

from apps.analisis.services.orquestador import (
    OrquestadorAdquisicion,
    ResultadoFlujo,
)

__all__ = [
    "OrquestadorAdquisicion",
    "ResultadoFlujo",
]
