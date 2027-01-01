"""Middleware de zona horaria para SismoClass.

Activa la zona horaria IANA ``America/Havana`` para cada petición para que:

* Los campos ``datetime-local`` introducidos por el usuario se interpreten
  como hora local de Cuba al parsearlos en los formularios de Django.
* Los filtros de plantilla ``|date`` y ``timezone.localtime()`` muestren las
  fechas y horas en hora local de Cuba, respetando automáticamente el horario
  estándar y el horario de verano según la fecha.
* Los timestamps técnicos se sigan persistiendo en UTC (Django convierte el
  valor aware a UTC al escribir en la base de datos; este middleware solo
  afecta la interpretación de entrada y la presentación de salida).

No modifica .env, ni crea modelos ni migraciones.
"""

from zoneinfo import ZoneInfo

from django.utils import timezone

CUBA_TZ = ZoneInfo("America/Havana")


class TimezoneMiddleware:
    """Activa America/Havana como zona horaria activa durante la petición."""

    def __init__(self, get_response):
        self.get_response = get_response

    def __call__(self, request):
        timezone.activate(CUBA_TZ)
        try:
            response = self.get_response(request)
        finally:
            timezone.deactivate()
        return response
