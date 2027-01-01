"""Consultas compartidas de metadatos de adquisición y catálogo.

Centraliza el aislamiento por usuario de ``IntentoAdquisicion`` para que
las APIs y los selectores de formularios apliquen exactamente las mismas
reglas:

- Un usuario autenticado ordinario solo consulta sus propios intentos.
- Un administrador puede consultar todos los intentos.
- Un usuario anónimo o no autenticado no obtiene intentos.
- El catálogo ``Estacion`` es compartido y no se filtra por usuario.
"""

from __future__ import annotations

import re

from apps.adquisicion.models import IntentoAdquisicion

# Límite defensivo para parámetros GET de las APIs. Los códigos FDSN reales
# son mucho más cortos, pero se deja margen para valores del catálogo.
MAX_LONGITUD_PARAMETRO = 64
_PATRON_CODIGO = re.compile(r"^[A-Za-z0-9_.-]+\??$")


def intentos_visibles_para(usuario):
    """Devuelve el QuerySet de ``IntentoAdquisicion`` visible para ``usuario``.

    Si no hay usuario autenticado se devuelve un QuerySet vacío para evitar
    exponer datos privados por omisión.
    """
    if usuario is None or not getattr(usuario, "is_authenticated", False):
        return IntentoAdquisicion.objects.none()
    if getattr(usuario, "es_administrador", False):
        return IntentoAdquisicion.objects.all()
    return IntentoAdquisicion.objects.filter(usuario=usuario)


def parametro_codigo_valido(valor: str) -> bool:
    """Valida un código recibido por GET de forma conservadora."""
    if not isinstance(valor, str):
        return False
    if not valor or len(valor) > MAX_LONGITUD_PARAMETRO:
        return False
    return bool(_PATRON_CODIGO.fullmatch(valor))


def opciones_red(usuario=None):
    """Opciones de red: catálogo global + intentos visibles para ``usuario``."""
    from apps.catalogo.models import Estacion

    redes = set()

    for red in (
        Estacion.objects.order_by("red")
        .values_list("red", flat=True)
        .distinct()
    ):
        if red:
            redes.add(red)

    for red in (
        intentos_visibles_para(usuario)
        .order_by("red")
        .values_list("red", flat=True)
        .distinct()
    ):
        if red:
            redes.add(red)

    return [(red, red) for red in sorted(redes)]


def opciones_estaciones_por_red(red, usuario=None):
    """Opciones de estación: catálogo global + intentos visibles para ``usuario``."""
    from apps.catalogo.models import Estacion

    estaciones = set()

    for codigo in (
        Estacion.objects.filter(red=red)
        .order_by("codigo")
        .values_list("codigo", flat=True)
        .distinct()
    ):
        if codigo:
            estaciones.add((codigo, codigo))

    for codigo in (
        intentos_visibles_para(usuario)
        .filter(red=red)
        .order_by("codigo")
        .values_list("codigo", flat=True)
        .distinct()
    ):
        if codigo:
            estaciones.add((codigo, codigo))

    return sorted(estaciones)


def canales_oficiales_en_catalogo(red, codigo):
    """Canales oficiales verificados para una estación presente en el catálogo.

    Los metadatos oficiales se asocian únicamente a estaciones que existan en
    el catálogo compartido ``Estacion`` (clave red + código). Una estación que
    solo aparece en intentos de adquisición no recibe canales por esta vía.
    """
    from apps.catalogo.metadatos_oficiales import canales_oficiales_estacion
    from apps.catalogo.models import Estacion

    canales = canales_oficiales_estacion(red, codigo)
    if not canales:
        return ()
    if not Estacion.objects.filter(red=red, codigo=codigo).exists():
        return ()
    return canales


def opciones_canales_por_estacion(red, codigo, usuario=None):
    """Opciones de canal para una estación y usuario.

    Combina:
    - Los canales oficiales verificados de la estación cuando esta existe en
      el catálogo compartido ``Estacion`` (no dependen del usuario).
    - Los canales de los intentos de adquisición visibles para ``usuario``
      (aislamiento por usuario conservado).

    No se inventan canales: solo se ofrecen valores procedentes de metadatos
    oficiales verificados o de intentos existentes.
    """
    canales = set()

    for canal in canales_oficiales_en_catalogo(red, codigo):
        if canal:
            canales.add((canal, canal))

    for canal in (
        intentos_visibles_para(usuario)
        .filter(red=red, codigo=codigo)
        .order_by("canal")
        .values_list("canal", flat=True)
        .distinct()
    ):
        if canal:
            canales.add((canal, canal))

    # Agregar opción comodín para trío ZNE cuando los tres componentes
    # de una familia están disponibles (ej. HHZ, HHN, HHE → HH?).
    # Esto permite al usuario solicitar las tres componentes en una
    # sola adquisición sin tener que seleccionarlas individualmente.
    canal_codes = {c for c, _ in canales}
    for familia in ("HH", "BH", "SH", "EH"):
        if all(familia + c in canal_codes for c in ("Z", "N", "E")):
            canales.add((familia + "?", familia + "? (trío ZNE)"))

    # Los comodines (ej. HH?) van al final para no alterar el orden
    # alfabético de los canales individuales.
    return sorted(canales, key=lambda x: (x[0].endswith("?"), x[0]))


def estaciones_por_red(usuario, red: str):
    """Lista de estaciones ``{codigo, nombre}`` para una red.

    Combina el catálogo compartido ``Estacion`` con los intentos visibles
    para ``usuario``. Mantiene exactamente la forma de respuesta histórica.
    """
    from apps.catalogo.models import Estacion

    estaciones = []
    vistos = set()

    for codigo, nombre in (
        Estacion.objects.filter(red=red)
        .order_by("codigo")
        .values_list("codigo", "nombre")
        .distinct()
    ):
        if codigo and codigo not in vistos:
            vistos.add(codigo)
            estaciones.append({"codigo": codigo, "nombre": nombre or codigo})

    for codigo in (
        intentos_visibles_para(usuario)
        .filter(red=red)
        .order_by("codigo")
        .values_list("codigo", flat=True)
        .distinct()
    ):
        if codigo and codigo not in vistos:
            vistos.add(codigo)
            estaciones.append({"codigo": codigo, "nombre": codigo})

    return estaciones


def canales_por_estacion(usuario, red: str, codigo: str):
    """Lista de canales ``{canal}`` para una estación.

    Usa exactamente las mismas reglas que ``opciones_canales_por_estacion``:
    canales oficiales del catálogo compartido más canales de intentos
    visibles para ``usuario``.
    """
    return [
        {"canal": canal}
        for canal, _ in opciones_canales_por_estacion(
            red, codigo, usuario=usuario
        )
    ]


def ubicaciones_por_estacion(red: str, codigo: str, usuario=None, canal: str = None):
    """Códigos de ubicación FDSN disponibles para una estación (y canal).

    Combina:
    - Los códigos de ubicación oficiales verificados de la estación cuando esta
      existe en el catálogo compartido ``Estacion`` (metadatos oficiales).
    - Los códigos de ubicación de los intentos de adquisición visibles para
      ``usuario`` (valores reales previos, nunca inventados).

    El parámetro ``canal`` se acepta para mantener la semántica de que los
    códigos de ubicación acompañan al canal, aunque en los metadatos oficiales
    cargados todos los canales de una estación comparten el mismo código.

    Retorna una lista ordenada y sin duplicados de cadenas (ej. ["00"]).
    """
    from apps.catalogo.metadatos_oficiales import ubicaciones_oficiales_estacion

    ubicaciones = set()

    for loc in ubicaciones_oficiales_estacion(red, codigo):
        if loc:
            ubicaciones.add(loc)

    for loc in (
        intentos_visibles_para(usuario)
        .filter(red=red, codigo=codigo)
        .exclude(ubicacion__isnull=True)
        .exclude(ubicacion="")
        .order_by("ubicacion")
        .values_list("ubicacion", flat=True)
        .distinct()
    ):
        if loc:
            ubicaciones.add(loc)

    return sorted(ubicaciones)


def valor_actual_campo(form, nombre: str) -> str:
    """Obtiene el valor enviado/inicial de un campo para poblar selectores."""
    if form.is_bound:
        valor = form.data.get(form.add_prefix(nombre))
    else:
        valor = form.initial.get(nombre)
    return valor if isinstance(valor, str) else ""


def establecer_opciones_campo(campo, opciones):
    """Asigna opciones al campo y a su widget Select de forma consistente."""
    opciones = list(opciones)
    campo.choices = opciones
    if hasattr(campo.widget, "choices"):
        campo.widget.choices = opciones
