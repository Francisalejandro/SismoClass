from django.contrib.auth.decorators import login_required
from django.core.paginator import EmptyPage, Paginator, PageNotAnInteger
from django.shortcuts import render

from .forms import ConsultaEstacionesForm
from .models import Estacion

# Parámetros de transformación geográfica -> SVG (viewBox 0 0 1000 440)
# Derivados del GeoJSON adm0_cub_simplificado.geojson (SHA-256: 229926a7...)
# Bbox global: lon[-84.951450, -74.131815], lat[19.826429, 23.276188]
_LON_MIN = -84.951450
_LON_MAX = -74.131815
_LAT_MIN = 19.826429
_LAT_MAX = 23.276188

_SVG_W = 1000
_SVG_H = 440
_MARGEN = 30

_GEO_W = _LON_MAX - _LON_MIN
_GEO_H = _LAT_MAX - _LAT_MIN

# Escala uniforme (no deformar)
_SCALE_X = (_SVG_W - 2 * _MARGEN) / _GEO_W
_SCALE_Y = (_SVG_H - 2 * _MARGEN) / _GEO_H
_SCALE = min(_SCALE_X, _SCALE_Y)

_SCALED_W = _GEO_W * _SCALE
_SCALED_H = _GEO_H * _SCALE

_OFFSET_X = _MARGEN + ((_SVG_W - 2 * _MARGEN) - _SCALED_W) / 2
_OFFSET_Y = _MARGEN + ((_SVG_H - 2 * _MARGEN) - _SCALED_H) / 2


def _lonlat_to_svg_pct(lon, lat):
    """Convierte coordenadas geográficas a porcentajes SVG (0-100, 0-100).

    Usa la misma transformación que el archivo estático
    static/assets/contorno-cuba.svg para que los marcadores coincidan
    exactamente con el contorno.
    """
    svg_x = _OFFSET_X + (lon - _LON_MIN) * _SCALE
    svg_y = _OFFSET_Y + (_LAT_MAX - lat) * _SCALE
    return svg_x / _SVG_W * 100, svg_y / _SVG_H * 100


@login_required
def mapa_view(request):
    """Vista del mapa de Cuba con estaciones sísmicas reales.

    Consulta estaciones activas con coordenadas válidas y las pasa
    a la plantilla para renderizar los marcadores en el mapa SVG.
    """
    estaciones_qs = Estacion.objects.filter(
        latitud__isnull=False,
        longitud__isnull=False,
        activa=True,
    ).order_by("red", "codigo")

    estaciones = []
    for est in estaciones_qs:
        pct_x, pct_y = _lonlat_to_svg_pct(float(est.longitud), float(est.latitud))
        # Formatear con separador decimal punto (independiente del locale ES)
        # para que los valores CSS left/top sean válidos (ej. 77.1628, no 77,1628).
        estaciones.append({
            "obj": est,
            "svg_x": f"{round(pct_x, 4):.4f}",
            "svg_y": f"{round(pct_y, 4):.4f}",
        })

    context = {
        "estaciones": estaciones,
    }
    return render(request, "catalogo/mapa.html", context)


@login_required
def consulta_estaciones_view(request):
    """Vista de consulta de estaciones del catálogo.

    Permite filtrar estaciones por red, código, nombre, estado activo/inactivo
    y disponibilidad de coordenadas. Los resultados se muestran paginados
    a 25 estaciones por página.
    """
    estaciones_qs = Estacion.objects.all().order_by("red", "codigo")

    form = ConsultaEstacionesForm(request.GET or None, usuario=request.user)
    if form.is_valid():
        estaciones_qs = form.filtrar_queryset(estaciones_qs)

    paginator = Paginator(estaciones_qs, 25)
    page_number = request.GET.get("page")
    try:
        page_obj = paginator.page(page_number)
    except PageNotAnInteger:
        page_obj = paginator.page(1)
    except EmptyPage:
        page_obj = paginator.page(paginator.num_pages)

    context = {
        "form": form,
        "page_obj": page_obj,
        "estaciones": page_obj,
        "total_estaciones": paginator.count,
    }
    return render(request, "catalogo/consulta_estaciones.html", context)
