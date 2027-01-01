"""Carga reproducible e idempotente del catálogo verificado de estaciones."""

from __future__ import annotations

from django.db import transaction

from .metadatos_oficiales import ESTACIONES_VERIFICADAS
from .models import Estacion


def cargar_estaciones_verificadas():
    """Crea o actualiza las estaciones verificadas sin duplicar registros.

    La clave natural es ``(red, codigo)``. Si el registro ya existe con los
    mismos valores verificados no se guarda de nuevo (no se altera
    ``fecha_actualizacion``). Devuelve una lista de tuplas
    ``(red, codigo, accion)`` donde ``accion`` es ``creada``,
    ``actualizada`` o ``sin_cambios``.

    No crea registros en otros modelos (por ejemplo, intentos de adquisición).
    """
    resultados = []
    with transaction.atomic():
        for (red, codigo), datos in ESTACIONES_VERIFICADAS.items():
            valores = {
                "nombre": datos["nombre"],
                "latitud": datos["latitud"],
                "longitud": datos["longitud"],
                "elevacion": datos["elevacion"],
                "activa": True,
            }
            estacion = Estacion.objects.filter(red=red, codigo=codigo).first()
            if estacion is None:
                estacion = Estacion(red=red, codigo=codigo, **valores)
                estacion.full_clean()
                estacion.save()
                resultados.append((red, codigo, "creada"))
                continue

            cambios = any(
                getattr(estacion, campo) != valor
                for campo, valor in valores.items()
            )
            if not cambios:
                resultados.append((red, codigo, "sin_cambios"))
                continue

            for campo, valor in valores.items():
                setattr(estacion, campo, valor)
            estacion.full_clean()
            estacion.save()
            resultados.append((red, codigo, "actualizada"))
    return resultados
