from django.urls import path

from . import views

app_name = "adquisicion"

urlpatterns = [
    path("", views.consulta_intentos_view, name="consulta_intentos"),
    path("historial/", views.historial_funcional_view, name="historial_funcional"),
    path("adquirir/", views.adquirir_iris_view, name="adquirir_iris"),
    path("<int:pk>/", views.detalle_intento_view, name="detalle_intento"),
    path(
        "api/estaciones/",
        views.api_estaciones_por_red,
        name="api_estaciones_por_red",
    ),
    path(
        "api/canales/",
        views.api_canales_por_estacion,
        name="api_canales_por_estacion",
    ),
    path(
        "api/ubicaciones/",
        views.api_ubicaciones_por_estacion,
        name="api_ubicaciones_por_estacion",
    ),
    path(
        "api/consulta-previa/",
        views.consulta_previa_view,
        name="api_consulta_previa",
    ),
]
