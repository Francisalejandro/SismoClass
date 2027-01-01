"""Metadatos oficiales verificados de estaciones sísmicas de la red CW.

Fuente oficial consultada (EarthScope/IRIS FDSN Station Service, que publica
la red CW del Servicio Sismológico Nacional de Cuba / CENAIS):

- Estaciones:
  https://service.iris.edu/fdsnws/station/1/query?network=CW&station=CHIV,HLG,MARV,MASC&level=station&format=text&nodata=404
- Canales:
  https://service.iris.edu/fdsnws/station/1/query?network=CW&station=CHIV,HLG,MARV,MASC&level=channel&format=text&nodata=404
- Red:
  https://service.iris.edu/fdsnws/station/1/query?network=CW&level=network&format=text&nodata=404

Consulta realizada el 2026-12-30 (UTC: 2026-12-31T03:03Z).
Red CW: "Servicio Sismologico Nacional de Cuba (SSNC)", DOI 10.7914/SN/CW.

Los valores se conservan exactamente como los devuelve el servicio FDSN.
No se aproximan coordenadas ni elevaciones y solo se listan canales
presentes en los metadatos oficiales. Todas las épocas de estación y de
canales listados tienen fecha de fin abierta (sin EndTime) en la consulta.
"""

from __future__ import annotations

from decimal import Decimal

FECHA_CONSULTA = "2026-12-30"
RED_CW_DESCRIPCION = "Servicio Sismologico Nacional de Cuba (SSNC)"
RED_CW_DOI = "10.7914/SN/CW"

URL_FDSN_ESTACIONES = (
    "https://service.iris.edu/fdsnws/station/1/query"
    "?network=CW&station=CHIV,HLG,MARV,MASC&level=station"
    "&format=text&nodata=404"
)
URL_FDSN_CANALES = (
    "https://service.iris.edu/fdsnws/station/1/query"
    "?network=CW&station=CHIV,HLG,MARV,MASC&level=channel"
    "&format=text&nodata=404"
)
URL_FDSN_RED = (
    "https://service.iris.edu/fdsnws/station/1/query"
    "?network=CW&level=network&format=text&nodata=404"
)

# Clave: (red, codigo). Los valores de latitud/longitud/elevacion usan la
# precisión exacta publicada por FDSN y el nombre es el SiteName oficial.
ESTACIONES_VERIFICADAS = {
    ("CW", "CHIV"): {
        "red": "CW",
        "codigo": "CHIV",
        "nombre": "Chivirico, Guama, Santiago de Cuba",
        "latitud": Decimal("19.976480"),
        "longitud": Decimal("-76.415131"),
        "elevacion": Decimal("20.00"),
        "canales": ("HHE", "HHN", "HHZ"),
        "ubicaciones": ("00",),
    },
    ("CW", "HLG"): {
        "red": "CW",
        "codigo": "HLG",
        "nombre": "El Paraiso,Holguin,Cuba",
        "latitud": Decimal("20.920046"),
        "longitud": Decimal("-76.236176"),
        "elevacion": Decimal("100.00"),
        "canales": ("HHE", "HHN", "HHZ"),
        "ubicaciones": ("00",),
    },
    ("CW", "MARV"): {
        "red": "CW",
        "codigo": "MARV",
        "nombre": "Mar Verde, Santiago de Cuba",
        "latitud": Decimal("20.005285"),
        "longitud": Decimal("-75.906555"),
        "elevacion": Decimal("100.00"),
        "canales": ("HHE", "HHN", "HHZ"),
        "ubicaciones": ("00",),
    },
    ("CW", "MASC"): {
        "red": "CW",
        "codigo": "MASC",
        "nombre": "Maisi,Guantanamo,Cuba",
        "latitud": Decimal("20.175501"),
        "longitud": Decimal("-74.231201"),
        "elevacion": Decimal("413.60"),
        "canales": ("HHE", "HHN", "HHZ", "HNE", "HNN", "HNZ"),
        "ubicaciones": ("00",),
    },
}


def obtener_metadatos_estacion(red: str, codigo: str):
    """Devuelve los metadatos verificados exactos de una estación, o ``None``."""
    return ESTACIONES_VERIFICADAS.get((red, codigo))


def canales_oficiales_estacion(red: str, codigo: str):
    """Devuelve los canales oficiales verificados de una estación.

    Retorna una tupla ordenada de códigos de canal o una tupla vacía si la
    estación no forma parte de los metadatos oficiales cargados.
    """
    datos = obtener_metadatos_estacion(red, codigo)
    if not datos:
        return ()
    return tuple(datos["canales"])


def ubicaciones_oficiales_estacion(red: str, codigo: str):
    """Devuelve los códigos de ubicación FDSN oficiales de una estación.

    En FDSN el código de ubicación es un identificador de dos caracteres que
    acompaña a cada canal (no es la ubicación geográfica). Retorna una tupla
    ordenada de códigos o una tupla vacía si la estación no tiene metadatos
    oficiales cargados.
    """
    datos = obtener_metadatos_estacion(red, codigo)
    if not datos:
        return ()
    return tuple(datos.get("ubicaciones", ()))
