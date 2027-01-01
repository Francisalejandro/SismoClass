from django.urls import path

from . import views

app_name = "catalogo"

urlpatterns = [
    path("", views.mapa_view, name="mapa"),
    path("consultas/", views.consulta_estaciones_view, name="consulta_estaciones"),
]
