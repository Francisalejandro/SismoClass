"""URL configuration for config project.

The `urlpatterns` list routes URLs to views. For more information please see:
    https://docs.django-project.com/en/6.1/topics/http/urls/
Examples:
Function views
    1. Add an import:  from my_app import views
    2. Add a URL to urlpatterns: path('', views.home, name='home')
Class-based views
    1. Add an import:  from other_app.views import Home
    2. Add a URL to urlpatterns: path('', Home.as_view(), name='home')
Including another URLconf
    1. Import the include() function: from django.urls import include, path
    2. Add a URL to urlpatterns: path('blog/', include('blog.urls'))
"""
from django.contrib import admin
from django.urls import path, include

from apps.cuentas.views import root_view

urlpatterns = [
    path("", root_view, name="root"),
    path('admin/', admin.site.urls),
    path('accounts/', include('apps.cuentas.urls', namespace='cuentas')),
    path('mapa/', include('apps.catalogo.urls')),
    path('mapa/consultas/intentos/', include('apps.adquisicion.urls', namespace='adquisicion')),
    path('mapa/consultas/analisis/', include('apps.analisis.urls', namespace='analisis')),
]
