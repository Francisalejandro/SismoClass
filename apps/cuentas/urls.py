from django.urls import path
from . import views

app_name = "cuentas"

urlpatterns = [
    path('login/', views.login_view, name='login'),
    path('logout/', views.logout_view, name='logout'),
    path('panel/', views.panel_view, name='panel'),
    path('gestion/', views.gestion_view, name='gestion'),
    path('gestion/adquisiciones/', views.gestion_adquisiciones_view, name='gestion_adquisiciones'),
    path('gestion/analisis/', views.gestion_analisis_view, name='gestion_analisis'),
    path('gestion/usuarios/', views.gestion_usuarios_list_view, name='gestion_usuarios'),
    path('gestion/usuarios/crear/', views.gestion_usuario_crear_view, name='gestion_usuario_crear'),
    path('gestion/usuarios/<int:pk>/', views.gestion_usuario_detalle_view, name='gestion_usuario_detalle'),
    path('gestion/usuarios/<int:pk>/editar/', views.gestion_usuario_editar_view, name='gestion_usuario_editar'),
    path('gestion/usuarios/<int:pk>/activar-desactivar/', views.gestion_usuario_activar_desactivar_view, name='gestion_usuario_activar_desactivar'),
    path('gestion/modelos/', views.gestion_modelos_list_view, name='gestion_modelos'),
    path('gestion/modelos/crear/', views.gestion_modelo_crear_view, name='gestion_modelo_crear'),
    path('gestion/modelos/<int:pk>/', views.gestion_modelo_detalle_view, name='gestion_modelo_detalle'),
    path('gestion/modelos/<int:pk>/activar-desactivar/', views.gestion_modelo_activar_desactivar_view, name='gestion_modelo_activar_desactivar'),
    path('gestion/estaciones/', views.gestion_estaciones_list_view, name='gestion_estaciones'),
    path('gestion/estaciones/<int:pk>/', views.gestion_estacion_detalle_view, name='gestion_estacion_detalle'),
    path('gestion/estaciones/crear/', views.gestion_estacion_crear_view, name='gestion_estacion_crear'),
    path('gestion/estaciones/<int:pk>/editar/', views.gestion_estacion_editar_view, name='gestion_estacion_editar'),
    path('gestion/estaciones/<int:pk>/activar-desactivar/', views.gestion_estacion_activar_desactivar_view, name='gestion_estacion_activar_desactivar'),
    path('perfil/', views.perfil_view, name='perfil'),
    path('registro/', views.registro_view, name='registro'),
    path('auditoria/', views.historial_tecnico_view, name='historial_tecnico'),
]
