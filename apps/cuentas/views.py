import logging
import json
import re
from decimal import Decimal, InvalidOperation

from django.contrib.auth import authenticate, login, logout, update_session_auth_hash
from django.contrib.auth.decorators import login_required
from django.contrib.auth.forms import AuthenticationForm, PasswordChangeForm
from django.core.exceptions import PermissionDenied, ValidationError
from django.core.paginator import EmptyPage, Paginator, PageNotAnInteger
from django.contrib.auth.password_validation import validate_password
from django.db.models import Count, Q
from django.shortcuts import get_object_or_404, render, redirect
from django.urls import reverse_lazy
from django.contrib import messages
from django.views.decorators.http import require_POST

from .forms import RegistroForm
from .models import HistorialOperacion, Usuario
from .services.auditoria import registrar, registrar_autenticacion
from apps.adquisicion.models import IntentoAdquisicion
from apps.analisis.models import Analisis, ModeloIA
from apps.catalogo.models import Estacion

logger = logging.getLogger(__name__)


def _registrar_evento_autenticacion(request, *, accion, usuario=None, resultado):
    """Registra un evento de autenticacion (E4) sin interrumpir el flujo.

    Un fallo de auditoria es secundario: se registra en el log (solo tipo de
    excepcion, sin credenciales ni mensajes que puedan contener datos
    sensibles) y nunca altera el resultado de la autenticacion.
    """
    try:
        registrar_autenticacion(
            accion=accion,
            usuario=usuario,
            detalle={
                "origen": request.path[:100],
                "resultado": resultado[:20],
            },
        )
    except Exception as exc:
        logger.error(
            "Fallo al registrar evento de autenticacion accion=%s resultado=%s: %s",
            accion,
            resultado,
            type(exc).__name__,
        )


def root_view(request):
    """Vista de la ruta raíz.

    Usuario anónimo: redirige al login.
    Usuario autenticado: redirige al panel.
    """
    if request.user.is_authenticated:
        return redirect("cuentas:panel")
    return redirect("cuentas:login")


def login_view(request):
    """Vista de login que usa la autenticación real de Django."""
    if request.method == 'POST':
        form = AuthenticationForm(request, data=request.POST)
        if form.is_valid():
            usuario = form.get_user()
            login(request, usuario)
            # Auditoria E4: inicio de sesion exitoso, ya autenticado.
            _registrar_evento_autenticacion(
                request,
                accion="INICIO_SESION",
                usuario=usuario,
                resultado="exitoso",
            )
            # Redirigir al panel tras autenticación exitosa
            return redirect(reverse_lazy('cuentas:panel'))
        else:
            # Auditoria E4: intento fallido sin atribuirlo a un usuario
            # autenticado (usuario=None; no se guardan credenciales).
            _registrar_evento_autenticacion(
                request,
                accion="INICIO_SESION",
                usuario=None,
                resultado="fallido",
            )
            # Mostrar errores de formulario
            for field, errors in form.errors.items():
                for error in errors:
                    messages.error(request, f"{field.capitalize()}: {error}")
    else:
        form = AuthenticationForm()
    
    return render(request, 'registration/login.html', {
        'form': form,
        'title': 'Iniciar sesión - SismoClass',
    })


@require_POST
def logout_view(request):
    """Cierre de sesión mediante POST con protección CSRF."""
    usuario = request.user if request.user.is_authenticated else None
    if usuario is not None:
        # Auditoria E4: registrar el cierre antes de invalidar la sesion para
        # conservar la identidad del usuario.
        _registrar_evento_autenticacion(
            request,
            accion="CIERRE_SESION",
            usuario=usuario,
            resultado="exitoso",
        )
    logout(request)
    return redirect(reverse_lazy('cuentas:login'))


@login_required
def panel_view(request):
    """Panel de usuario funcional de SismoClass.

    Muestra un resumen de actividad real del usuario autenticado:
    total de adquisiciones, adquisiciones exitosas, total de análisis,
    clasificaciones SISMO y RUIDO, accesos rápidos a las funcionalidades
    del sistema y actividad reciente (últimas adquisiciones y análisis).

    Reglas de visibilidad:
    - Usuario ordinario: solo ve sus propios intentos, registros y análisis.
    - Administrador: ve todos los registros del sistema.
    """
    if request.user.es_administrador:
        intentos_qs = IntentoAdquisicion.objects.all()
        analisis_qs = Analisis.objects.all()
    else:
        intentos_qs = IntentoAdquisicion.objects.filter(usuario=request.user)
        analisis_qs = Analisis.objects.filter(usuario=request.user)

    total_adquisiciones = intentos_qs.count()
    adquisiciones_exitosas = intentos_qs.filter(estado="adquirido").count()
    total_analisis = analisis_qs.count()
    analisis_sismo = analisis_qs.filter(clase="SISMO").count()
    analisis_ruido = analisis_qs.filter(clase="RUIDO").count()

    # Actividad reciente: últimos 5 intentos y últimos 5 análisis, ordenados
    # por fecha de creación descendente.
    intentos_recientes = (
        intentos_qs.select_related("usuario", "estacion")
        .order_by("-creado_en", "-pk")[:5]
    )
    analisis_recientes = (
        analisis_qs.select_related(
            "registro_seismico__intento_adquisicion", "modelo_ia", "usuario"
        )
        .order_by("-fecha", "-pk")[:5]
    )

    context = {
        "total_adquisiciones": total_adquisiciones,
        "adquisiciones_exitosas": adquisiciones_exitosas,
        "total_analisis": total_analisis,
        "analisis_sismo": analisis_sismo,
        "analisis_ruido": analisis_ruido,
        "intentos_recientes": intentos_recientes,
        "analisis_recientes": analisis_recientes,
        "hay_actividad": total_adquisiciones > 0 or total_analisis > 0,
    }
    return render(request, 'registration/panel.html', context)


@login_required
def gestion_view(request):
    """Vista principal del panel de administración de SismoClass.

    Solo accesible para usuarios autenticados con rol de administrador.
    Muestra estadísticas reales del sistema y accesos a las secciones
    administrativas (algunas pendientes de implementación).
    """
    if not request.user.es_administrador:
        raise PermissionDenied

    total_usuarios = Usuario.objects.count()
    total_adquisiciones = IntentoAdquisicion.objects.count()
    adquisiciones_exitosas = IntentoAdquisicion.objects.filter(
        estado="adquirido"
    ).count()
    total_analisis = Analisis.objects.count()
    analisis_sismo = Analisis.objects.filter(clase="SISMO").count()
    analisis_ruido = Analisis.objects.filter(clase="RUIDO").count()
    total_estaciones = Estacion.objects.count()

    context = {
        "total_usuarios": total_usuarios,
        "total_adquisiciones": total_adquisiciones,
        "adquisiciones_exitosas": adquisiciones_exitosas,
        "total_analisis": total_analisis,
        "analisis_sismo": analisis_sismo,
        "analisis_ruido": analisis_ruido,
        "total_estaciones": total_estaciones,
    }
    return render(request, 'cuentas/gestion.html', context)


@login_required
def gestion_adquisiciones_view(request):
    """Vista administrativa de supervisión de adquisiciones.

    Consulta todos los intentos de adquisición del sistema, independientemente
    del usuario propietario. Solo accesible para administradores.
    """
    if not request.user.es_administrador:
        raise PermissionDenied

    intentos_qs = IntentoAdquisicion.objects.select_related(
        "usuario", "estacion"
    ).order_by("-creado_en", "-pk")

    # --- Filtros GET ---
    usuario_filtro = request.GET.get("usuario", "").strip()
    if usuario_filtro:
        intentos_qs = intentos_qs.filter(usuario__username__icontains=usuario_filtro)

    estado_filtro = request.GET.get("estado", "").strip()
    if estado_filtro:
        intentos_qs = intentos_qs.filter(estado=estado_filtro)

    estacion_filtro = request.GET.get("estacion", "").strip()
    if estacion_filtro:
        intentos_qs = intentos_qs.filter(
            Q(estacion__codigo__icontains=estacion_filtro)
            | Q(estacion__nombre__icontains=estacion_filtro)
        )

    fecha_filtro = request.GET.get("fecha", "").strip()
    if fecha_filtro:
        try:
            fecha_dt = datetime.strptime(fecha_filtro, "%Y-%m-%d").date()
            intentos_qs = intentos_qs.filter(creado_en__date=fecha_dt)
        except ValueError:
            pass

    paginator = Paginator(intentos_qs, 25)
    page_number = request.GET.get("page")
    try:
        page_obj = paginator.page(page_number)
    except PageNotAnInteger:
        page_obj = paginator.page(1)
    except EmptyPage:
        page_obj = paginator.page(paginator.num_pages)

    # Estados disponibles para el filtro
    estados_disponibles = IntentoAdquisicion.Estado.choices

    context = {
        "page_obj": page_obj,
        "intentos": page_obj,
        "total_intentos": paginator.count,
        "filtros": {
            "usuario": usuario_filtro,
            "estado": estado_filtro,
            "estacion": estacion_filtro,
            "fecha": fecha_filtro,
        },
        "estados_disponibles": estados_disponibles,
        "vista": "adquisiciones",
    }
    return render(request, 'cuentas/gestion_adquisiciones.html', context)


@login_required
def gestion_analisis_view(request):
    """Vista administrativa de supervisión de análisis.

    Consulta todos los análisis del sistema, independientemente del
    usuario propietario. Solo accesible para administradores.
    """
    if not request.user.es_administrador:
        raise PermissionDenied

    analisis_qs = Analisis.objects.select_related(
        "usuario",
        "registro_seismico__intento_adquisicion__estacion",
        "modelo_ia",
    ).order_by("-fecha", "-pk")

    # --- Filtros GET ---
    usuario_filtro = request.GET.get("usuario", "").strip()
    if usuario_filtro:
        analisis_qs = analisis_qs.filter(usuario__username__icontains=usuario_filtro)

    clase_filtro = request.GET.get("clase", "").strip()
    if clase_filtro:
        analisis_qs = analisis_qs.filter(clase=clase_filtro)

    fecha_filtro = request.GET.get("fecha", "").strip()
    if fecha_filtro:
        try:
            fecha_dt = datetime.strptime(fecha_filtro, "%Y-%m-%d").date()
            analisis_qs = analisis_qs.filter(fecha__date=fecha_dt)
        except ValueError:
            pass

    paginator = Paginator(analisis_qs, 25)
    page_number = request.GET.get("page")
    try:
        page_obj = paginator.page(page_number)
    except PageNotAnInteger:
        page_obj = paginator.page(1)
    except EmptyPage:
        page_obj = paginator.page(paginator.num_pages)

    clases_disponibles = Analisis.CLASES

    context = {
        "page_obj": page_obj,
        "analisis": page_obj,
        "total_analisis": paginator.count,
        "filtros": {
            "usuario": usuario_filtro,
            "clase": clase_filtro,
            "fecha": fecha_filtro,
        },
        "clases_disponibles": clases_disponibles,
        "vista": "analisis",
    }
    return render(request, 'cuentas/gestion_analisis.html', context)


@login_required
def gestion_usuarios_list_view(request):
    """Listado administrativo de usuarios.

    Superusuario: ve todos los usuarios.
    Administrador normal: ve su propia cuenta y los usuarios normales
    (no superusuarios y sin rol de administrador).
    """
    if not request.user.es_administrador:
        raise PermissionDenied

    if request.user.is_superuser:
        usuarios_qs = Usuario.objects.all()
    else:
        usuarios_qs = Usuario.objects.filter(
            Q(pk=request.user.pk)
            | (Q(is_superuser=False) & ~Q(rol=Usuario.Rol.ADMINISTRADOR))
        )

    # --- Búsqueda ---
    q = request.GET.get("q", "").strip()
    if q:
        usuarios_qs = usuarios_qs.filter(
            Q(username__icontains=q)
            | Q(first_name__icontains=q)
            | Q(last_name__icontains=q)
            | Q(email__icontains=q)
        )

    # --- Filtros ---
    rol_filtro = request.GET.get("rol", "").strip()
    if rol_filtro:
        usuarios_qs = usuarios_qs.filter(rol=rol_filtro)

    estado_filtro = request.GET.get("estado", "").strip()
    if estado_filtro == "activo":
        usuarios_qs = usuarios_qs.filter(is_active=True)
    elif estado_filtro == "inactivo":
        usuarios_qs = usuarios_qs.filter(is_active=False)

    usuarios_qs = usuarios_qs.order_by("username")

    paginator = Paginator(usuarios_qs, 25)
    page_number = request.GET.get("page")
    try:
        page_obj = paginator.page(page_number)
    except PageNotAnInteger:
        page_obj = paginator.page(1)
    except EmptyPage:
        page_obj = paginator.page(paginator.num_pages)

    context = {
        "page_obj": page_obj,
        "usuarios": page_obj,
        "total_usuarios": paginator.count,
        "filtros": {
            "q": q,
            "rol": rol_filtro,
            "estado": estado_filtro,
        },
        "roles_disponibles": Usuario.Rol.choices,
        "vista": "usuarios",
    }
    return render(request, 'cuentas/gestion_usuarios_list.html', context)


@login_required
def gestion_usuario_detalle_view(request, pk):
    """Detalle individual de un usuario."""
    if not request.user.es_administrador:
        raise PermissionDenied

    objetivo = get_object_or_404(Usuario, pk=pk)

    # Administrador normal no puede ver otros administradores
    if not request.user.is_superuser:
        es_otro_admin = (
            objetivo.is_superuser or objetivo.rol == Usuario.Rol.ADMINISTRADOR
        )
        if es_otro_admin and objetivo.pk != request.user.pk:
            raise PermissionDenied

    context = {
        "objetivo": objetivo,
        "vista": "usuario_detalle",
    }
    return render(request, 'cuentas/gestion_usuario_detalle.html', context)


@login_required
def gestion_usuario_crear_view(request):
    """Creación de usuario desde el panel administrativo."""
    if not request.user.es_administrador:
        raise PermissionDenied

    if request.method == "POST":
        username = request.POST.get("username", "").strip()
        email = request.POST.get("email", "").strip()
        first_name = request.POST.get("first_name", "").strip()
        last_name = request.POST.get("last_name", "").strip()
        password1 = request.POST.get("password1", "")
        password2 = request.POST.get("password2", "")

        errores = {}

        if not username:
            errores["username"] = "El nombre de usuario es obligatorio."
        elif Usuario.objects.filter(username=username).exists():
            errores["username"] = "Este nombre de usuario ya está en uso."

        if not email:
            errores["email"] = "El correo electrónico es obligatorio."
        elif Usuario.objects.filter(email=email).exists():
            errores["email"] = "Este correo electrónico ya está registrado."

        if not password1:
            errores["password1"] = "La contraseña es obligatoria."
        if password1 != password2:
            errores["password2"] = "Las contraseñas no coinciden."

        if password1:
            try:
                validate_password(password1)
            except ValidationError as exc:
                errores["password1"] = "; ".join(exc.messages)

        if errores:
            context = {
                "errores": errores,
                "datos": request.POST,
                "vista": "usuario_crear",
                "roles_disponibles": Usuario.Rol.choices,
            }
            return render(request, 'cuentas/gestion_usuario_crear.html', context)

        usuario = Usuario.objects.create_user(
            username=username, email=email, password=password1
        )
        usuario.first_name = first_name
        usuario.last_name = last_name

        if not request.user.is_superuser:
            # Administrador normal: solo usuarios normales
            usuario.rol = Usuario.Rol.USUARIO
            usuario.is_staff = False
            usuario.is_superuser = False
        else:
            rol_post = request.POST.get("rol", Usuario.Rol.USUARIO)
            usuario.rol = rol_post

        usuario.save()

        try:
            registrar(
                objeto=usuario,
                accion="CREAR",
                usuario=request.user,
                detalle={
                    "modelo": "Usuario",
                    "resumen": "Usuario creado desde panel de administración",
                },
            )
        except Exception:
            pass

        messages.success(
            request, f"Usuario '{username}' creado correctamente."
        )
        return redirect("cuentas:gestion_usuario_detalle", pk=usuario.pk)

    context = {
        "vista": "usuario_crear",
        "roles_disponibles": Usuario.Rol.choices,
    }
    return render(request, 'cuentas/gestion_usuario_crear.html', context)


@login_required
def gestion_usuario_editar_view(request, pk):
    """Edición de información permitida de un usuario."""
    if not request.user.es_administrador:
        raise PermissionDenied

    objetivo = get_object_or_404(Usuario, pk=pk)

    # Administrador normal no puede editar otros administradores
    if not request.user.is_superuser:
        es_otro_admin = (
            objetivo.is_superuser or objetivo.rol == Usuario.Rol.ADMINISTRADOR
        )
        if es_otro_admin and objetivo.pk != request.user.pk:
            raise PermissionDenied

    if request.method == "POST":
        errores = {}

        username = request.POST.get("username", "").strip()
        email = request.POST.get("email", "").strip()
        first_name = request.POST.get("first_name", "").strip()
        last_name = request.POST.get("last_name", "").strip()

        if not username:
            errores["username"] = "El nombre de usuario es obligatorio."
        elif (
            Usuario.objects.filter(username=username)
            .exclude(pk=objetivo.pk)
            .exists()
        ):
            errores["username"] = "Este nombre de usuario ya está en uso."

        if not email:
            errores["email"] = "El correo electrónico es obligatorio."
        elif (
            Usuario.objects.filter(email=email).exclude(pk=objetivo.pk).exists()
        ):
            errores["email"] = "Este correo electrónico ya está registrado."

        if errores:
            context = {
                "objetivo": objetivo,
                "errores": errores,
                "datos": request.POST,
                "vista": "usuario_editar",
                "roles_disponibles": Usuario.Rol.choices,
            }
            return render(request, 'cuentas/gestion_usuario_editar.html', context)

        objetivo.username = username
        objetivo.email = email
        objetivo.first_name = first_name
        objetivo.last_name = last_name

        if request.user.is_superuser:
            objetivo.rol = request.POST.get("rol", objetivo.rol)
            objetivo.is_staff = request.POST.get("is_staff") == "on"
            objetivo.is_superuser = request.POST.get("is_superuser") == "on"

        # is_active: superusuario o propia cuenta
        if request.user.is_superuser or objetivo.pk == request.user.pk:
            objetivo.is_active = request.POST.get("is_active") == "on"

        objetivo.save()

        try:
            registrar(
                objeto=objetivo,
                accion="MODIFICAR",
                usuario=request.user,
                detalle={
                    "modelo": "Usuario",
                    "resumen": "Usuario editado desde panel de administración",
                },
            )
        except Exception:
            pass

        messages.success(
            request, f"Usuario '{username}' actualizado correctamente."
        )
        return redirect("cuentas:gestion_usuario_detalle", pk=objetivo.pk)

    context = {
        "objetivo": objetivo,
        "vista": "usuario_editar",
        "roles_disponibles": Usuario.Rol.choices,
    }
    return render(request, 'cuentas/gestion_usuario_editar.html', context)


@login_required
@require_POST
def gestion_usuario_activar_desactivar_view(request, pk):
    """Activar o desactivar una cuenta de usuario (POST protegido)."""
    if not request.user.es_administrador:
        raise PermissionDenied

    objetivo = get_object_or_404(Usuario, pk=pk)

    # No puede desactivarse a sí mismo
    if objetivo.pk == request.user.pk:
        raise PermissionDenied

    # Administrador normal no puede desactivar otros administradores
    if not request.user.is_superuser:
        es_otro_admin = (
            objetivo.is_superuser or objetivo.rol == Usuario.Rol.ADMINISTRADOR
        )
        if es_otro_admin:
            raise PermissionDenied

    nuevo_estado = request.POST.get("is_active") == "on"
    objetivo.is_active = nuevo_estado
    objetivo.save()

    try:
        registrar(
            objeto=objetivo,
            accion="TRANSICION_ESTADO",
            usuario=request.user,
            detalle={
                "modelo": "Usuario",
                "campo": "is_active",
                "valor": nuevo_estado,
            },
        )
    except Exception:
        pass

    estado_texto = "activada" if nuevo_estado else "desactivada"
    messages.success(
        request, f"Cuenta de '{objetivo.username}' {estado_texto} correctamente."
    )
    return redirect("cuentas:gestion_usuarios")


@login_required
def gestion_modelos_list_view(request):
    """Listado administrativo de modelos de IA (ModeloIA).

    Solo lectura. Superusuario y administrador normal pueden consultar
    todos los registros existentes de modelo de IA.
    """
    if not request.user.es_administrador:
        raise PermissionDenied

    modelos_qs = ModeloIA.objects.all().order_by("nombre", "version", "creado_en")

    # --- Filtros GET ---
    nombre_filtro = request.GET.get("nombre", "").strip()
    if nombre_filtro:
        modelos_qs = modelos_qs.filter(nombre__icontains=nombre_filtro)

    version_filtro = request.GET.get("version", "").strip()
    if version_filtro:
        modelos_qs = modelos_qs.filter(version__icontains=version_filtro)

    estado_filtro = request.GET.get("estado", "").strip()
    if estado_filtro == "activo":
        modelos_qs = modelos_qs.filter(activo=True)
    elif estado_filtro == "inactivo":
        modelos_qs = modelos_qs.filter(activo=False)

    paginator = Paginator(modelos_qs, 25)
    page_number = request.GET.get("page")
    try:
        page_obj = paginator.page(page_number)
    except PageNotAnInteger:
        page_obj = paginator.page(1)
    except EmptyPage:
        page_obj = paginator.page(paginator.num_pages)

    context = {
        "page_obj": page_obj,
        "modelos": page_obj,
        "total_modelos": paginator.count,
        "filtros": {
            "nombre": nombre_filtro,
            "version": version_filtro,
            "estado": estado_filtro,
        },
        "vista": "modelos",
    }
    return render(request, 'cuentas/gestion_modelos_list.html', context)


@login_required
def gestion_modelo_detalle_view(request, pk):
    """Detalle individual de un modelo de IA (ModeloIA).

    Solo lectura. Muestra todos los metadatos técnicos disponibles.
    """
    if not request.user.es_administrador:
        raise PermissionDenied

    modelo = get_object_or_404(ModeloIA, pk=pk)

    context = {
        "modelo": modelo,
        "vista": "modelo_detalle",
    }
    return render(request, 'cuentas/gestion_modelo_detalle.html', context)


@login_required
@require_POST
def gestion_modelo_activar_desactivar_view(request, pk):
    """Activar o desactivar un registro de ModeloIA (solo administrador).

    Operación protegida en servidor. Solo modifica el campo activo.
    No permite desactivar CNN V1 si es el único registro activo compatible
    con el motor de inferencia actual.
    """
    if not request.user.es_administrador:
        raise PermissionDenied

    modelo = get_object_or_404(ModeloIA, pk=pk)

    nuevo_estado = request.POST.get("is_active") == "on"

    # Protección de CNN V1: si es el único registro activo con
    # nombre="CNN_V1" y version="CNN_V1", impedir su desactivación.
    if not nuevo_estado and modelo.nombre == "CNN_V1" and modelo.version == "CNN_V1":
        activos_cnn_v1 = ModeloIA.objects.filter(
            nombre="CNN_V1",
            version="CNN_V1",
            activo=True,
        ).exclude(pk=modelo.pk)
        if not activos_cnn_v1.exists():
            messages.error(
                request,
                "No se puede desactivar CNN V1: es el único registro activo "
                "compatible con el motor de inferencia actual."
            )
            return redirect("cuentas:gestion_modelo_detalle", pk=modelo.pk)

    modelo.activo = nuevo_estado
    modelo.save()

    try:
        registrar(
            objeto=modelo,
            accion="TRANSICION_ESTADO",
            usuario=request.user,
            detalle={
                "modelo": "ModeloIA",
                "campo": "activo",
                "valor": nuevo_estado,
            },
        )
    except Exception:
        pass

    estado_texto = "activado" if nuevo_estado else "desactivado"
    messages.success(
        request, f"Modelo '{modelo.nombre} v{modelo.version}' {estado_texto} correctamente."
    )
    return redirect("cuentas:gestion_modelo_detalle", pk=modelo.pk)


@login_required
def gestion_modelo_crear_view(request):
    """Registro de nuevo modelo de IA (ModeloIA) (solo administrador).

    Crea un registro inicialmente inactivo. No modifica el motor de
    inferencia ni los artefactos de CNN V1. No asume que el modelo
    registrado es ejecutable.
    """
    if not request.user.es_administrador:
        raise PermissionDenied

    if request.method == "POST":
        errores = {}
        nombre = request.POST.get("nombre", "").strip()
        version = request.POST.get("version", "").strip()
        umbral_str = request.POST.get("umbral", "").strip()
        configuracion = request.POST.get("configuracion", "").strip()
        pesos_hash = request.POST.get("pesos_hash", "").strip()
        pesos_ruta = request.POST.get("pesos_ruta", "").strip()
        input_shape = request.POST.get("input_shape", "").strip()

        # --- Validaciones de campos obligatorios ---
        if not nombre:
            errores["nombre"] = "El nombre del modelo es obligatorio."
        elif len(nombre) > 100:
            errores["nombre"] = "El nombre no puede exceder 100 caracteres."

        if not version:
            errores["version"] = "La versión es obligatoria."
        elif len(version) > 50:
            errores["version"] = "La versión no puede exceder 50 caracteres."

        if not umbral_str:
            errores["umbral"] = "El umbral es obligatorio."
        else:
            try:
                umbral = Decimal(umbral_str)
                if umbral < 0 or umbral > 1:
                    errores["umbral"] = "El umbral debe estar entre 0 y 1."
            except (InvalidOperation, ValueError):
                errores["umbral"] = "El umbral debe ser un número decimal válido."

        # --- Validaciones de campos opcionales ---
        if configuracion:
            try:
                json.loads(configuracion)
            except json.JSONDecodeError:
                errores["configuracion"] = "La configuración debe ser un JSON válido."

        if pesos_hash:
            if not re.match(r"^[0-9a-f]{64}$", pesos_hash):
                errores["pesos_hash"] = "El SHA-256 debe tener 64 caracteres hexadecimales en minúscula."

        if pesos_ruta and len(pesos_ruta) > 500:
            errores["pesos_ruta"] = "La ruta de los pesos no puede exceder 500 caracteres."

        if input_shape and len(input_shape) > 50:
            errores["input_shape"] = "La forma de entrada no puede exceder 50 caracteres."

        # --- Validación de unicidad (nombre, version) ---
        if (
            nombre
            and version
            and not errores.get("nombre")
            and not errores.get("version")
        ):
            if ModeloIA.objects.filter(nombre=nombre, version=version).exists():
                errores["nombre"] = (
                    "Ya existe un registro con este nombre y versión."
                )
                errores["version"] = (
                    "Ya existe un registro con este nombre y versión."
                )

        if errores:
            context = {
                "errores": errores,
                "datos": request.POST,
                "nombres_existentes": ModeloIA.objects.values_list(
                    "nombre", flat=True
                ).distinct(),
                "versiones_existentes": ModeloIA.objects.values_list(
                    "version", flat=True
                ).distinct(),
                "vista": "modelo_crear",
            }
            return render(request, 'cuentas/gestion_modelo_crear.html', context)

        # --- Crear registro inicialmente inactivo ---
        umbral = Decimal(umbral_str)
        modelo = ModeloIA.objects.create(
            nombre=nombre,
            version=version,
            umbral=umbral,
            activo=False,
        )
        if configuracion:
            modelo.configuracion = json.loads(configuracion)
        if pesos_hash:
            modelo.pesos_hash = pesos_hash
        if pesos_ruta:
            modelo.pesos_ruta = pesos_ruta
        if input_shape:
            modelo.input_shape = input_shape
        modelo.save()

        try:
            registrar(
                objeto=modelo,
                accion="CREAR",
                usuario=request.user,
                detalle={
                    "modelo": "ModeloIA",
                    "resumen": "Modelo de IA registrado desde panel de administración",
                },
            )
        except Exception:
            pass

        messages.success(
            request,
            f"Modelo '{nombre} v{version}' registrado correctamente (inactivo).",
        )
        return redirect("cuentas:gestion_modelo_detalle", pk=modelo.pk)

    context = {
        "vista": "modelo_crear",
        "nombres_existentes": ModeloIA.objects.values_list(
            "nombre", flat=True
        ).distinct(),
        "versiones_existentes": ModeloIA.objects.values_list(
            "version", flat=True
        ).distinct(),
    }
    return render(request, 'cuentas/gestion_modelo_crear.html', context)


@login_required
def gestion_estaciones_list_view(request):
    """Listado administrativo de estaciones del catálogo (Estacion).

    Solo lectura. Muestra todas las estaciones, activas e inactivas,
    con filtros por red, código, nombre, estado y disponibilidad de
    coordenadas.
    """
    if not request.user.es_administrador:
        raise PermissionDenied

    estaciones_qs = Estacion.objects.all().order_by("red", "codigo")

    # --- Filtros GET ---
    red_filtro = request.GET.get("red", "").strip()
    if red_filtro:
        estaciones_qs = estaciones_qs.filter(red__icontains=red_filtro)

    codigo_filtro = request.GET.get("codigo", "").strip()
    if codigo_filtro:
        estaciones_qs = estaciones_qs.filter(codigo__icontains=codigo_filtro)

    nombre_filtro = request.GET.get("nombre", "").strip()
    if nombre_filtro:
        estaciones_qs = estaciones_qs.filter(nombre__icontains=nombre_filtro)

    activa_filtro = request.GET.get("activa", "").strip()
    if activa_filtro == "true":
        estaciones_qs = estaciones_qs.filter(activa=True)
    elif activa_filtro == "false":
        estaciones_qs = estaciones_qs.filter(activa=False)

    coordenadas_filtro = request.GET.get("con_coordenadas", "").strip()
    if coordenadas_filtro == "true":
        estaciones_qs = estaciones_qs.filter(
            latitud__isnull=False, longitud__isnull=False
        )
    elif coordenadas_filtro == "false":
        estaciones_qs = estaciones_qs.filter(
            latitud__isnull=True, longitud__isnull=True
        )

    paginator = Paginator(estaciones_qs, 25)
    page_number = request.GET.get("page")
    try:
        page_obj = paginator.page(page_number)
    except PageNotAnInteger:
        page_obj = paginator.page(1)
    except EmptyPage:
        page_obj = paginator.page(paginator.num_pages)

    context = {
        "page_obj": page_obj,
        "estaciones": page_obj,
        "total_estaciones": paginator.count,
        "filtros": {
            "red": red_filtro,
            "codigo": codigo_filtro,
            "nombre": nombre_filtro,
            "activa": activa_filtro,
            "con_coordenadas": coordenadas_filtro,
        },
        "redes_disponibles": Estacion.objects.values_list(
            "red", flat=True
        ).distinct().order_by("red"),
        "vista": "estaciones",
    }
    return render(request, 'cuentas/gestion_estaciones_list.html', context)


@login_required
def gestion_estacion_detalle_view(request, pk):
    """Detalle individual de una estación (Estacion).

    Solo lectura. Muestra todos los campos del registro.
    """
    if not request.user.es_administrador:
        raise PermissionDenied

    estacion = get_object_or_404(Estacion, pk=pk)

    context = {
        "estacion": estacion,
        "vista": "estacion_detalle",
    }
    return render(request, 'cuentas/gestion_estacion_detalle.html', context)


@login_required
def gestion_estacion_crear_view(request):
    """Registro de nueva estación (Estacion) (solo administrador).

    Crea una estación inicialmente activa. Valida campos obligatorios,
    unicidad de (red, codigo), rangos de coordenadas y consistencia
    entre latitud y longitud.
    """
    if not request.user.es_administrador:
        raise PermissionDenied

    if request.method == "POST":
        errores = {}
        red = request.POST.get("red", "").strip()
        codigo = request.POST.get("codigo", "").strip()
        nombre = request.POST.get("nombre", "").strip()
        latitud_str = request.POST.get("latitud", "").strip()
        longitud_str = request.POST.get("longitud", "").strip()
        elevacion_str = request.POST.get("elevacion", "").strip()

        # --- Validaciones de campos obligatorios ---
        if not red:
            errores["red"] = "El código de red es obligatorio."
        if not codigo:
            errores["codigo"] = "El código de estación es obligatorio."

        # --- Validación de unicidad (red, codigo) ---
        if red and codigo:
            if Estacion.objects.filter(red=red, codigo=codigo).exists():
                errores["red"] = (
                    "Ya existe una estación con esta combinación de red y código."
                )
                errores["codigo"] = (
                    "Ya existe una estación con esta combinación de red y código."
                )

        # --- Validación de latitud y longitud ---
        latitud = None
        longitud = None

        if latitud_str:
            try:
                latitud = Decimal(latitud_str)
                if latitud < -90 or latitud > 90:
                    errores["latitud"] = "La latitud debe estar entre -90 y 90."
            except (InvalidOperation, ValueError):
                errores["latitud"] = "La latitud debe ser un número decimal válido."

        if longitud_str:
            try:
                longitud = Decimal(longitud_str)
                if longitud < -180 or longitud > 180:
                    errores["longitud"] = "La longitud debe estar entre -180 y 180."
            except (InvalidOperation, ValueError):
                errores["longitud"] = "La longitud debe ser un número decimal válido."

        # Latitud y longitud deben informarse juntas o ambas vacías
        if (latitud_str and not longitud_str) or (longitud_str and not latitud_str):
            errores["latitud"] = "La latitud y longitud deben informarse juntas."
            errores["longitud"] = "La latitud y longitud deben informarse juntas."

        # --- Validación de elevación ---
        elevacion = None
        if elevacion_str:
            try:
                elevacion = Decimal(elevacion_str)
                if elevacion < -99999.99 or elevacion > 99999.99:
                    errores["elevacion"] = "La elevación excede el rango permitido."
            except (InvalidOperation, ValueError):
                errores["elevacion"] = "La elevación debe ser un número decimal válido."

        if errores:
            context = {
                "errores": errores,
                "datos": request.POST,
                "vista": "estacion_crear",
            }
            return render(request, 'cuentas/gestion_estacion_crear.html', context)

        # --- Crear estación inicialmente activa ---
        estacion = Estacion.objects.create(
            red=red,
            codigo=codigo,
            nombre=nombre if nombre else None,
            latitud=latitud,
            longitud=longitud,
            elevacion=elevacion,
            activa=True,
        )

        try:
            registrar(
                objeto=estacion,
                accion="CREAR",
                usuario=request.user,
                detalle={
                    "modelo": "Estacion",
                    "resumen": "Estación registrada desde panel de administración",
                },
            )
        except Exception:
            pass

        messages.success(
            request,
            f"Estación '{red} - {codigo}' registrada correctamente.",
        )
        return redirect("cuentas:gestion_estacion_detalle", pk=estacion.pk)

    context = {
        "vista": "estacion_crear",
    }
    return render(request, 'cuentas/gestion_estacion_crear.html', context)


@login_required
def gestion_estacion_editar_view(request, pk):
    """Edición de una estación existente (Estacion).

    Permite editar nombre, latitud, longitud y elevación.
    Red y código son inmutables tras el registro.
    """
    if not request.user.es_administrador:
        raise PermissionDenied

    estacion = get_object_or_404(Estacion, pk=pk)

    if request.method == "POST":
        errores = {}
        nombre = request.POST.get("nombre", "").strip()
        latitud_str = request.POST.get("latitud", "").strip()
        longitud_str = request.POST.get("longitud", "").strip()
        elevacion_str = request.POST.get("elevacion", "").strip()

        # --- Validación de latitud y longitud ---
        latitud = None
        longitud = None

        if latitud_str:
            try:
                latitud = Decimal(latitud_str)
                if latitud < -90 or latitud > 90:
                    errores["latitud"] = "La latitud debe estar entre -90 y 90."
            except (InvalidOperation, ValueError):
                errores["latitud"] = "La latitud debe ser un número decimal válido."

        if longitud_str:
            try:
                longitud = Decimal(longitud_str)
                if longitud < -180 or longitud > 180:
                    errores["longitud"] = "La longitud debe estar entre -180 y 180."
            except (InvalidOperation, ValueError):
                errores["longitud"] = "La longitud debe ser un número decimal válido."

        if (latitud_str and not longitud_str) or (longitud_str and not latitud_str):
            errores["latitud"] = "La latitud y longitud deben informarse juntas."
            errores["longitud"] = "La latitud y longitud deben informarse juntas."

        # --- Validación de elevación ---
        elevacion = None
        if elevacion_str:
            try:
                elevacion = Decimal(elevacion_str)
                if elevacion < -99999.99 or elevacion > 99999.99:
                    errores["elevacion"] = "La elevación excede el rango permitido."
            except (InvalidOperation, ValueError):
                errores["elevacion"] = "La elevación debe ser un número decimal válido."

        if errores:
            context = {
                "estacion": estacion,
                "errores": errores,
                "datos": request.POST,
                "vista": "estacion_editar",
            }
            return render(request, 'cuentas/gestion_estacion_editar.html', context)

        # --- Actualizar solo campos permitidos ---
        estacion.nombre = nombre if nombre else None
        estacion.latitud = latitud
        estacion.longitud = longitud
        estacion.elevacion = elevacion
        estacion.save()

        try:
            registrar(
                objeto=estacion,
                accion="MODIFICAR",
                usuario=request.user,
                detalle={
                    "modelo": "Estacion",
                    "campo": "nombre,latitud,longitud,elevacion",
                },
            )
        except Exception:
            pass

        messages.success(
            request,
            f"Estación '{estacion.red} - {estacion.codigo}' actualizada correctamente.",
        )
        return redirect("cuentas:gestion_estacion_detalle", pk=estacion.pk)

    context = {
        "estacion": estacion,
        "vista": "estacion_editar",
    }
    return render(request, 'cuentas/gestion_estacion_editar.html', context)


@login_required
@require_POST
def gestion_estacion_activar_desactivar_view(request, pk):
    """Activar o desactivar una estación (solo administrador).

    Modifica exclusivamente el campo activa. El nuevo estado se calcula
    a partir del estado actual; el cliente no puede indicarlo libremente.
    """
    if not request.user.es_administrador:
        raise PermissionDenied

    from django.db import transaction

    estacion = get_object_or_404(Estacion, pk=pk)

    estado_anterior = estacion.activa
    nuevo_estado = not estado_anterior

    with transaction.atomic():
        estacion = Estacion.objects.select_for_update().get(pk=pk)
        estacion.activa = nuevo_estado
        estacion.save()

    try:
        registrar(
            objeto=estacion,
            accion="TRANSICION_ESTADO",
            usuario=request.user,
            detalle={
                "modelo": "Estacion",
                "campo": "activa",
                "valor_antes": estado_anterior,
                "valor_despues": nuevo_estado,
            },
        )
    except Exception:
        pass

    estado_texto = "activada" if nuevo_estado else "desactivada"
    messages.success(
        request,
        f"Estación '{estacion.red} - {estacion.codigo}' {estado_texto} correctamente."
    )
    return redirect("cuentas:gestion_estacion_detalle", pk=estacion.pk)


@login_required
def perfil_view(request):
    """Vista de perfil de usuario con cambio de contraseña integrado.

    Muestra los datos del usuario autenticado y gestiona el cambio de
    contraseña mediante formulario embargado en la misma página.

    No acepta identificadores de otros usuarios.
    """
    usuario = request.user

    if usuario.es_administrador:
        rol_display = "Administrador"
    else:
        rol_display = "Usuario"

    if request.method == 'POST':
        form = PasswordChangeForm(request.user, request.POST)
        if form.is_valid():
            user = form.save()
            update_session_auth_hash(request, user)
            messages.success(
                request,
                "Contraseña actualizada correctamente. La sesión se ha mantenido activa."
            )
            return redirect(reverse_lazy('cuentas:perfil'))
        else:
            for field, errors in form.errors.items():
                for error in errors:
                    messages.error(request, f"{field.capitalize()}: {error}")
    else:
        form = PasswordChangeForm(request.user)

    context = {
        "usuario_perfil": usuario,
        "rol_display": rol_display,
        "form": form,
    }
    return render(request, 'registration/perfil.html', context)


def registro_view(request):
    """Vista de registro público de usuarios.

    Crea una cuenta con rol="usuario" obligatorio. Nunca permite asignar
    roles ni privilegios desde el formulario público.
    """
    if request.method == 'POST':
        form = RegistroForm(request.POST)
        if form.is_valid():
            username = form.cleaned_data['username']
            email = form.cleaned_data['email']
            password = form.cleaned_data['password1']

            usuario = Usuario.objects.create_user(
                username=username,
                email=email,
                password=password,
            )
            # Forzar rol="usuario" (el valor por defecto del modelo, pero
            # se establece de forma explícita por seguridad).
            usuario.rol = Usuario.Rol.USUARIO
            usuario.save()

            # Auditoria: registro de creación de usuario (accion CREAR permitida
            # por E4, detalle sin datos sensibles).
            registrar(
                objeto=usuario,
                accion="CREAR",
                usuario=None,  # Registro público, no hay usuario autenticado
                detalle={
                    "modelo": "Usuario",
                    "resumen": "Usuario registrado vía formulario público",
                },
            )

            messages.success(
                request,
                "Cuenta creada correctamente. Puede iniciar sesión.",
            )
            return redirect(reverse_lazy('cuentas:login'))
    else:
        form = RegistroForm()

    return render(request, 'registration/registro.html', {
        'form': form,
        'title': 'Registro - SismoClass',
    })


# ---------------------------------------------------------------------------
# Auditoria tecnica — Subbloque 5.8B
# ---------------------------------------------------------------------------

from datetime import datetime, time


@login_required
def historial_tecnico_view(request):
    """Vista de auditoria tecnica de HistorialOperacion (subbloque 5.8B).

    Muestra registros de HistorialOperacion de manera exclusiva para
    administradores. Solo lectura: no permite crear, editar ni eliminar.
    """
    if not request.user.es_administrador:
        raise PermissionDenied

    registros = HistorialOperacion.objects.select_related(
        "usuario",
        "content_type",
    ).order_by("-fecha")

    # --- Filtros GET ---
    accion = request.GET.get("accion", "").strip()
    if accion:
        registros = registros.filter(accion=accion)

    usuario_filtro = request.GET.get("usuario", "").strip()
    if usuario_filtro:
        registros = registros.filter(usuario__username__icontains=usuario_filtro)

    objeto_filtro = request.GET.get("object_id", "").strip()
    if objeto_filtro:
        registros = registros.filter(object_id__icontains=objeto_filtro)

    fecha_desde = request.GET.get("fecha_desde", "").strip()
    if fecha_desde:
        try:
            registros = registros.filter(
                fecha__gte=datetime.strptime(fecha_desde, "%Y-%m-%d").date()
            )
        except ValueError:
            pass

    fecha_hasta = request.GET.get("fecha_hasta", "").strip()
    if fecha_hasta:
        try:
            fecha_hasta_dt = datetime.combine(
                datetime.strptime(fecha_hasta, "%Y-%m-%d").date(),
                time.max,
            )
            registros = registros.filter(fecha__lte=fecha_hasta_dt)
        except ValueError:
            pass

    paginator = Paginator(registros, 25)
    page_number = request.GET.get("page")
    try:
        page_obj = paginator.page(page_number)
    except PageNotAnInteger:
        page_obj = paginator.page(1)
    except EmptyPage:
        page_obj = paginator.page(paginator.num_pages)

    # Conservar parametros de filtro para la paginacion
    filtros_get = request.GET.copy()
    filtros_get.pop("page", None)

    return render(
        request,
        "cuentas/historial_tecnico.html",
        {
            "page_obj": page_obj,
            "registros": page_obj,
            "total_registros": paginator.count,
            "filtros": {
                "accion": accion,
                "usuario": usuario_filtro,
                "objeto": objeto_filtro,
                "fecha_desde": fecha_desde,
                "fecha_hasta": fecha_hasta,
            },
            "acciones_disponibles": HistorialOperacion.ACCIONES,
            "query_params": filtros_get.urlencode(),
            "vista": "historial_tecnico",
        },
    )

