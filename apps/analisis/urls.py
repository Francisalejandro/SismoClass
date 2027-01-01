from django.urls import path

from . import views

app_name = "analisis"

urlpatterns = [
    path("", views.consulta_analisis_view, name="consulta_analisis"),
    path("crear/", views.crear_analisis_view, name="crear_analisis"),
    path("ejecutar/", views.ejecutar_analisis_view, name="ejecutar_analisis"),
    path("<int:pk>/", views.detalle_analisis_view, name="detalle_analisis"),
    path("resultados/", views.resultados_analisis_view, name="resultados_analisis"),
    path("historial/", views.historial_analisis_view, name="historial_analisis"),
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
]
