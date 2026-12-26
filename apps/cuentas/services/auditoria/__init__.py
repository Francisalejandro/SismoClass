"""Servicio compartido de auditoria de SismoDetect (Bloque 3.6).

Expóne la API pública para registrar operaciones en el historial de
operaciones de forma explicita (sin signals).

Funciones públicas:
    registrar
    registrar_denegacion
    registrar_rechazo
    registrar_autenticacion
"""

from .core import (  # noqa: F401
    registrar,
    registrar_denegacion,
    registrar_rechazo,
    registrar_autenticacion,
)

__all__ = [
    "registrar",
    "registrar_denegacion",
    "registrar_rechazo",
    "registrar_autenticacion",
]
