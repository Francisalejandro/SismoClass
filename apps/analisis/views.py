import logging

from django.contrib.auth.decorators import login_required
from django.core.paginator import EmptyPage, Paginator, PageNotAnInteger
from django.http import HttpResponseBadRequest, JsonResponse
from django.shortcuts import get_object_or_404, redirect, render
from django.views.decorators.http import require_GET, require_POST

from apps.adquisicion.consultas import (
    canales_por_estacion,
    estaciones_por_red,
    parametro_codigo_valido,
)

from .forms import ConsultaAnalisisForm, ConsultaCrearAnalisisForm
from .models import Analisis, ModeloIA, RegistroSeismico
from .services.ejecucion_analisis import EjecucionAnalisis

logger = logging.getLogger(__name__)

# Mensajes seguros para el cliente asociados a los códigos de rechazo de
# ejecución de análisis. El detalle técnico (rutas, excepciones) solo se
# conserva en los logs internos.
_MENSAJES_ERROR_EJECUCION = {
    "REGISTRO_NO_ENCONTRADO": "No se encontró el registro sísmico solicitado.",
    "PERMISOS_INSUFICIENTES": "No tiene permisos para ejecutar este análisis.",
    "MODELO_IA_NO_DISPONIBLE": "No hay ningún modelo de IA disponible.",
    "NPY_ENTRADA_NO_ENCONTRADO": (
        "No se encontró el archivo de entrada del registro sísmico."
    ),
    "NPY_ENTRADA_INVALIDO": (
        "El archivo de entrada del registro sísmico no es válido."
    ),
    "ERRO_INFERENCIA": "No se pudo completar la inferencia del análisis.",
    "ERRO_PERSISTENCIA": "No se pudo guardar el resultado del análisis.",
    "ERRO_PUBLICACION_ARCHIVO": (
        "No se pudo guardar el archivo de salida del análisis."
    ),
}
_MENSAJE_ERROR_EJECUCION_GENERICO = "No se pudo completar el análisis."


# ---------------------------------------------------------------------------
# Compatibilidad de modelos de IA con el motor de inferencia
# ---------------------------------------------------------------------------

def _obtener_modelos_ia_compatibles():
    """Devuelve modelos IA activos y compatibles con el motor de inferencia.

    Actualmente el motor de inferencia (``InferenciaPipeline``) solo ejecuta
    CNN V1. Esta función filtra los modelos activos que coinciden con CNN V1,
    para que el usuario nunca vea una opción que el sistema no pueda ejecutar.

    La arquitectura es extensible: si en el futuro se admiten otros motores,
    basta con ampliar la condición de compatibilidad aquí.
    """
    return ModeloIA.objects.filter(
        activo=True,
        nombre="CNN_V1",
        version="CNN_V1",
    ).order_by("nombre", "version")


@login_required
def consulta_analisis_view(request):
    """Vista de consulta de análisis sísmicos.

    Permite filtrar análisis por red, código de estación, canal, modelo
    de IA, versión del modelo, estado del análisis, clase del resultado
    y fecha de creación. Los resultados se muestran paginados a 25
    registros por página.

    Los usuarios ordinarios solo ven sus propios análisis. Los
    administradores ven todos los análisis, incluidos aquellos con
    usuario=NULL.
    """
    if request.user.es_administrador:
        analisis_qs = Analisis.objects.all()
    else:
        analisis_qs = Analisis.objects.filter(usuario=request.user)

    # select_related para evitar consultas N+1 al acceder a relaciones
    # en el listado y el detalle de cada fila.
    analisis_qs = analisis_qs.select_related(
        "registro_seismico__intento_adquisicion",
        "modelo_ia",
        "usuario",
    )

    # Orden determinista: análisis más recientes primero, desempate por pk.
    analisis_qs = analisis_qs.order_by("-fecha", "-pk")

    form = ConsultaAnalisisForm(request.GET or None, usuario=request.user)
    if form.is_valid():
        analisis_qs = form.filtrar_queryset(analisis_qs)

    paginator = Paginator(analisis_qs, 25)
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
        "analisis": page_obj,
        "total_analisis": paginator.count,
    }
    return render(request, "analisis/consulta_analisis.html", context)


@login_required
def detalle_analisis_view(request, pk):
    """Vista de detalle de un análisis sísmico.

    Muestra toda la información disponible del análisis seleccionado:
    identificador, fecha, estado, clase, score, umbral, modelo de IA,
    registro sísmico asociado y metadatos técnicos.

    Los usuarios ordinarios solo pueden ver sus propios análisis. Los
    administradores pueden ver cualquier análisis, incluidos aquellos con
    usuario=NULL.
    """
    if request.user.es_administrador:
        analisis = get_object_or_404(
            Analisis.objects.select_related(
                "registro_seismico__intento_adquisicion__estacion",
                "modelo_ia",
                "usuario",
                "tensorentradacnn",
            ),
            pk=pk,
        )
    else:
        analisis = get_object_or_404(
            Analisis.objects.select_related(
                "registro_seismico__intento_adquisicion__estacion",
                "modelo_ia",
                "usuario",
                "tensorentradacnn",
            ),
            pk=pk,
            usuario=request.user,
        )

    # Extraer solo claves autorizadas de resultado_json.
    # resultado_json es un JSONField sin esquema formal; solo se exponen
    # claves explícitamente permitidas para evitar exposición indiscriminada
    # de datos internos, rutas, credenciales o metadatos innecesarios.
    resultado_json = analisis.resultado_json or {}
    resultado_permitido = {}
    if isinstance(resultado_json, dict):
        for clave_permitida in ("score_calibrado", "advertencia_score"):
            if clave_permitida not in resultado_json:
                continue
            valor = resultado_json[clave_permitida]
            if clave_permitida == "score_calibrado":
                # score_calibrado: int o float, excluyendo bool
                if isinstance(valor, (int, float)) and not isinstance(valor, bool):
                    resultado_permitido[clave_permitida] = valor
            elif clave_permitida == "advertencia_score":
                # advertencia_score: solo bool
                if isinstance(valor, bool):
                    resultado_permitido[clave_permitida] = valor

    # Extraer solo claves seguras de la configuración del modelo de IA.
    # La configuración es un campo técnico inmutable que puede contener rutas,
    # parámetros internos u otra información no destinada a la interfaz.
    # Se exponen únicamente claves no sensibles.
    configuracion_permitida = {}
    if analisis.modelo_ia and analisis.modelo_ia.configuracion:
        if isinstance(analisis.modelo_ia.configuracion, dict):
            for clave_segura in (
                "experimento",
                "arquitectura",
                "preprocesamiento",
                "seleccion_modelo",
                "seleccion_umbral",
            ):
                if clave_segura in analisis.modelo_ia.configuracion:
                    configuracion_permitida[clave_segura] = (
                        analisis.modelo_ia.configuracion[clave_segura]
                    )

    # Extraer metadatos del tensor de entrada de forma segura.
    # No se exponen rutas físicas locales sensibles al usuario.
    # Usar hasattr para evitar RelatedObjectDoesNotExist cuando no existe
    # el tensor relacionado (relación OneToOne opcional en la práctica).
    tensor_permitido = {}
    if hasattr(analisis, "tensorentradacnn"):
        tensor = analisis.tensorentradacnn
        tensor_permitido = {
            "forma": tensor.forma,
            "dtype": tensor.dtype,
            "canales_orden": tensor.canales_orden,
            "sha256_tensor": tensor.sha256_tensor,
            "sha256_npy": tensor.sha256_npy,
            # Solo el nombre de archivo, nunca la ruta completa local.
            "nombre_archivo": (
                tensor.ruta_archivo.split("/")[-1]
                if tensor.ruta_archivo
                else None
            ),
        }

    context = {
        "analisis": analisis,
        "resultado_json": resultado_permitido,
        "configuracion_modelo": configuracion_permitida,
        "tensor_permitido": tensor_permitido,
    }
    return render(request, "analisis/detalle_analisis.html", context)


@login_required
def crear_analisis_view(request):
    """Vista de creación de análisis sísmicos (Subbloque 5.7.1).

    Permite a un usuario autenticado seleccionar un registro sísmico
    existente para iniciar el proceso de análisis.

    Esta vista SOLO muestra los registros disponibles y el modelo de IA
    disponible. No ejecuta inferencia, no crea registros de análisis ni
    genera archivos NPY. Ese comportamiento corresponde al Subbloque 5.7.2.

    Los usuarios ordinarios solo ven sus propios registros sísmicos.
    Los administradores ven todos los registros, incluidos aquellos con
    usuario=NULL.
    """
    if request.user.es_administrador:
        registros_qs = RegistroSeismico.objects.all()
    else:
        registros_qs = RegistroSeismico.objects.filter(
            intento_adquisicion__usuario=request.user
        )

    # Excluir registros que ya tienen un análisis asociado.
    registros_qs = registros_qs.exclude(analisis__isnull=False)

    # select_related para evitar consultas N+1 al acceder a relaciones
    # en el listado.
    registros_qs = registros_qs.select_related(
        "intento_adquisicion",
        "intento_adquisicion__estacion",
        "intento_adquisicion__usuario",
    )

    # Orden determinista: registros más recientes primero.
    registros_qs = registros_qs.order_by("-creado_en", "-pk")

    # Modelos de IA activos y compatibles con el motor de inferencia.
    modelos_ia_disponibles = _obtener_modelos_ia_compatibles()

    # Formulario de filtros y selección de modelo para la creación de análisis.
    form = ConsultaCrearAnalisisForm(request.GET or None, usuario=request.user)

    context = {
        "registros": registros_qs,
        "modelos_ia_disponibles": modelos_ia_disponibles,
        "form": form,
        "total_registros": registros_qs.count(),
    }
    return render(request, "analisis/crear_analisis.html", context)


@login_required
@require_POST
def ejecutar_analisis_view(request):
    """Vista de ejecución de análisis sísmicos (Subbloque 5.7.2).

    Ejecuta el análisis de un RegistroSeismico existente utilizando
    InferenciaPipeline y persiste Analisis y TensorEntradaCNN.

    Los usuarios ordinarios solo pueden analizar sus propios registros.
    Los administradores pueden analizar cualquier registro, incluidos
    aquellos con usuario=NULL.

    Esta vista SOLO ejecuta análisis. No crea modelos ni modifica
    configuraciones existentes.
    """
    if request.method != "POST":
        return HttpResponseBadRequest("Método no permitido.")

    registro_id = request.POST.get("registro_seismico_id")
    if not registro_id:
        return HttpResponseBadRequest("Falta el parámetro 'registro_seismico_id'.")

    try:
        registro_seismico_id = int(registro_id)
    except (ValueError, TypeError):
        return HttpResponseBadRequest(
            "El parámetro 'registro_seismico_id' debe ser un número entero."
        )

    modelo_ia_id = request.POST.get("modelo_ia_id")
    if not modelo_ia_id:
        return HttpResponseBadRequest("Falta el parámetro 'modelo_ia_id'.")

    try:
        modelo_ia_id = int(modelo_ia_id)
    except (ValueError, TypeError):
        return HttpResponseBadRequest(
            "El parámetro 'modelo_ia_id' debe ser un número entero."
        )

    # Verificar que el registro existe y pertenece al usuario (o es admin)
    if request.user.es_administrador:
        registro_seismico = get_object_or_404(
            RegistroSeismico.objects.select_related("intento_adquisicion"),
            pk=registro_seismico_id,
        )
    else:
        registro_seismico = get_object_or_404(
            RegistroSeismico.objects.select_related("intento_adquisicion"),
            pk=registro_seismico_id,
            intento_adquisicion__usuario=request.user,
        )

    # Verificar que no tenga ya un análisis asociado.
    # Cuando ya existe, se devuelve el identificador del análisis previo para
    # que el cliente pueda enlazar directamente a su ficha en lugar de tratarlo
    # como un fallo genérico de ejecución.
    analisis_existente = Analisis.objects.filter(
        registro_seismico=registro_seismico
    ).first()
    if analisis_existente is not None:
        return JsonResponse(
            {
                "exitoso": False,
                "error": "Ya existe un análisis para este registro.",
                "codigo_rechazo": "ANALISIS_YA_EXISTENTE",
                "analisis_id": analisis_existente.pk,
                "estado": analisis_existente.estado,
                "clase": analisis_existente.clase,
                "mensaje": "Este registro ya fue analizado previamente.",
            },
            status=409,
        )

    # Verificar que el modelo de IA seleccionado existe, está activo y es
    # compatible con el motor de inferencia. No se confía en el valor
    # enviado por el navegador: se valida en servidor.
    try:
        modelo_ia = ModeloIA.objects.get(
            pk=modelo_ia_id,
            activo=True,
            nombre="CNN_V1",
            version="CNN_V1",
        )
    except ModeloIA.DoesNotExist:
        return JsonResponse(
            {
                "exitoso": False,
                "error": "No hay ningún modelo de IA disponible.",
                "codigo_rechazo": "MODELO_IA_NO_DISPONIBLE",
            },
            status=400,
        )

    # Ejecutar el análisis mediante el servicio
    ejecucion = EjecucionAnalisis()
    resultado = ejecucion.ejecutar(
        registro_seismico=registro_seismico,
        usuario=request.user,
        modelo_ia=modelo_ia,
    )

    if resultado.exitoso:
        return JsonResponse(
            {
                "exitoso": True,
                "analisis_id": resultado.analisis_id,
                "tensor_entrada_id": resultado.tensor_entrada_id,
                "estado": resultado.estado,
                "score": resultado.score,
                "clase": resultado.clase,
                "umbral_usado": resultado.umbral_usado,
                "mensaje": "Análisis completado correctamente.",
            },
            status=200,
        )
    else:
        logger.warning(
            "Ejecución de análisis rechazada codigo=%s estado=%s "
            "registro_id=%s usuario_id=%s detalle=%s",
            resultado.codigo_rechazo,
            resultado.estado,
            registro_seismico.pk,
            getattr(request.user, "pk", None),
            resultado.motivo_detalle,
        )
        mensaje_error = _MENSAJES_ERROR_EJECUCION.get(
            resultado.codigo_rechazo,
            _MENSAJE_ERROR_EJECUCION_GENERICO,
        )
        return JsonResponse(
            {
                "exitoso": False,
                "error": mensaje_error,
                "codigo_rechazo": resultado.codigo_rechazo,
                "estado": resultado.estado,
            },
            status=400,
        )


@login_required
def resultados_analisis_view(request):
    """Vista de resultados de análisis sísmicos (Etapa 2).

    Pantalla dedicada a la consulta de resultados de inferencia.
    Enfocada en métricas de confianza: score, clase, estado, modelo utilizado.

    Reutiliza el formulario de filtros y la lógica de permisos de la consulta
    existente, pero presenta los resultados con énfasis en los valores de
    inferencia y estados de ejecución.
    """
    if request.user.es_administrador:
        analisis_qs = Analisis.objects.all()
    else:
        analisis_qs = Analisis.objects.filter(usuario=request.user)

    analisis_qs = analisis_qs.select_related(
        "registro_seismico__intento_adquisicion",
        "modelo_ia",
        "usuario",
    )

    analisis_qs = analisis_qs.order_by("-fecha", "-pk")

    form = ConsultaAnalisisForm(request.GET or None, usuario=request.user)
    if form.is_valid():
        analisis_qs = form.filtrar_queryset(analisis_qs)

    paginator = Paginator(analisis_qs, 25)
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
        "analisis": page_obj,
        "total_analisis": paginator.count,
        "vista": "resultados",
    }
    return render(request, "analisis/resultados_analisis.html", context)


@login_required
def historial_analisis_view(request):
    """Vista de historial de análisis sísmicos (Etapa 3).

    Pantalla dedicada a la consulta cronológica de la actividad analítica
    anterior. Enfocada en el orden temporal, filtros por fechas y trazabilidad.

    Reutiliza el formulario de filtros y la lógica de permisos de la consulta
    existente, pero presenta el historial con énfasis en el orden cronológico
    y la trazabilidad de cada análisis.
    """
    if request.user.es_administrador:
        analisis_qs = Analisis.objects.all()
    else:
        analisis_qs = Analisis.objects.filter(usuario=request.user)

    analisis_qs = analisis_qs.select_related(
        "registro_seismico__intento_adquisicion",
        "modelo_ia",
        "usuario",
    )

    analisis_qs = analisis_qs.order_by("-fecha", "-pk")

    form = ConsultaAnalisisForm(request.GET or None, usuario=request.user)
    if form.is_valid():
        analisis_qs = form.filtrar_queryset(analisis_qs)

    # Búsqueda de texto libre en campos de trazabilidad.
    q = request.GET.get("q", "").strip()
    if q:
        from django.db.models import Q
        analisis_qs = analisis_qs.filter(
            Q(registro_seismico__intento_adquisicion__red__icontains=q)
            | Q(registro_seismico__intento_adquisicion__codigo__icontains=q)
            | Q(registro_seismico__intento_adquisicion__canal__icontains=q)
            | Q(modelo_ia__nombre__icontains=q)
            | Q(modelo_ia__version__icontains=q)
            | Q(usuario__username__icontains=q)
        )

    paginator = Paginator(analisis_qs, 25)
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
        "analisis": page_obj,
        "total_analisis": paginator.count,
        "vista": "historial",
        "q": q,
    }
    return render(request, "analisis/historial_analisis.html", context)


@login_required
@require_GET
def api_estaciones_por_red(request):
    """Devuelve las estaciones disponibles para una red dada.

    Parámetros GET:
        red: código de red FDSN.

    Respuesta JSON: lista de objetos {codigo, nombre}.
    """
    red = request.GET.get("red", "").strip()
    if not red:
        return JsonResponse({"estaciones": []})
    if not parametro_codigo_valido(red):
        return JsonResponse(
            {
                "error": "El parámetro 'red' no es válido.",
                "codigo": "PARAMETRO_INVALIDO",
            },
            status=400,
        )

    return JsonResponse(
        {"estaciones": estaciones_por_red(request.user, red)}
    )


@login_required
@require_GET
def api_canales_por_estacion(request):
    """Devuelve los canales disponibles para una estación dada.

    Parámetros GET:
        red: código de red FDSN.
        codigo: código de estación FDSN.

    Respuesta JSON: lista de objetos {canal}.
    """
    red = request.GET.get("red", "").strip()
    codigo = request.GET.get("codigo", "").strip()
    if not red or not codigo:
        return JsonResponse({"canales": []})
    if not parametro_codigo_valido(red) or not parametro_codigo_valido(codigo):
        return JsonResponse(
            {
                "error": "Los parámetros 'red' y 'codigo' no son válidos.",
                "codigo": "PARAMETRO_INVALIDO",
            },
            status=400,
        )

    return JsonResponse(
        {"canales": canales_por_estacion(request.user, red, codigo)}
    )
