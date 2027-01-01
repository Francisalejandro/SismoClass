from datetime import datetime, timezone as datetime_utc
from decimal import Decimal
import base64
import io
import logging

import numpy as np
from obspy import read as obspy_read

from django.contrib.auth.decorators import login_required
from django.core.paginator import EmptyPage, Paginator, PageNotAnInteger
from django.db.models import Exists, OuterRef, Prefetch
from django.http import JsonResponse
from django.shortcuts import get_object_or_404, render
from django.utils import timezone as django_timezone
from django.views.decorators.http import require_GET
from zoneinfo import ZoneInfo

from .consultas import (
    canales_por_estacion,
    estaciones_por_red,
    ubicaciones_por_estacion,
    parametro_codigo_valido,
)
from .forms import AdquisicionIRISForm, ConsultaIntentosForm
from .models import IntentoAdquisicion
from apps.adquisicion.services.cliente_fdsn import (
    FDSNClient,
    FDSNClientError,
)
from apps.adquisicion.services.miniseed import MiniSEEDIlegibleError
from apps.adquisicion.services.orquestador import (
    RECHAZO_ETAPA_DESCARGA,
    RECHAZO_ETAPA_VALIDACION,
    RECHAZO_ETAPA_VENTANA,
    RECHAZO_ETAPA_NPY,
    RECHAZO_ETAPA_ALMACENAMIENTO,
    adquirir_datos_sismicos,
)
from apps.adquisicion.services.seleccion_ventana import (
    INTERVALO_MUESTREO_NS,
)
from apps.analisis.models import Analisis, ModeloIA, RegistroSeismico
from apps.catalogo.models import Estacion
from apps.cuentas.models import Usuario

logger = logging.getLogger(__name__)

# Zona horaria local de Cuba (estaciones de la red CW). Las fechas que el
# usuario introduce en el formulario se interpretan como hora local cubana y
# se convierten a UTC antes de enviarlas al servicio FDSN.
CUBA_TZ = ZoneInfo("America/Havana")

@login_required
def consulta_intentos_view(request):
    """Vista de consulta de intentos de adquisición.

    Permite filtrar intentos por red, código, canal, ubicación, estado,
    etapa, fechas de solicitud, código de rechazo y disponibilidad de
    registro sísmico. Los resultados se muestran paginados a 25
    registros por página.

    Los usuarios ordinarios solo ven sus propios intentos. Los
    administradores ven todos los intentos, incluidos aquellos sin
    usuario asociado.
    """
    if request.user.es_administrador:
        intentos_qs = IntentoAdquisicion.objects.all()
    else:
        intentos_qs = IntentoAdquisicion.objects.filter(usuario=request.user)

    # Anotación para disponibilidad de registro sísmico. Como
    # RegistroSeismico.intento_adquisicion no define related_name, se
    # consulta con Exists/OuterRef en lugar de acceder a
    # intento.registro_seismico (que no existe).
    registro_subquery = RegistroSeismico.objects.filter(
        intento_adquisicion=OuterRef("pk")
    )
    intentos_qs = intentos_qs.annotate(tiene_registro=Exists(registro_subquery))

    form = ConsultaIntentosForm(request.GET or None, usuario=request.user)
    if form.is_valid():
        intentos_qs = form.filtrar_queryset(intentos_qs)

    # Orden explícito y determinista para la paginación: intentos más
    # recientes primero, desempate por clave primaria.
    intentos_qs = intentos_qs.order_by("-creado_en", "-pk")

    paginator = Paginator(intentos_qs, 25)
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
        "intentos": page_obj,
        "total_intentos": paginator.count,
    }
    return render(request, "adquisicion/consulta_intentos.html", context)


@login_required
def detalle_intento_view(request, pk):
    """Vista de detalle de un intento de adquisición.

    Muestra toda la información disponible del intento seleccionado:
    identificador, red, código, canal, ubicación, fechas de solicitud,
    estado, etapa, códigos de rechazo, datos del registro sísmico
    asociado (si existe) y otros metadatos.

    Los usuarios ordinarios solo pueden ver sus propios intentos. Los
    administradores pueden ver cualquier intento.
    """
    if request.user.es_administrador:
        intento = get_object_or_404(IntentoAdquisicion, pk=pk)
    else:
        intento = get_object_or_404(IntentoAdquisicion, pk=pk, usuario=request.user)

    # El registro sísmico tiene una relación OneToOne con IntentoAdquisicion.
    # Consulta directa para obtener el registro asociado, si existe.
    registro = None
    try:
        registro = RegistroSeismico.objects.get(intento_adquisicion=intento)
    except RegistroSeismico.DoesNotExist:
        registro = None

    context = {
        "intento": intento,
        "registro": registro,
    }
    return render(request, "adquisicion/detalle_intento.html", context)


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


@login_required
@require_GET
def api_ubicaciones_por_estacion(request):
    """Devuelve los códigos de ubicación FDSN disponibles para una estación.

    Parámetros GET:
        red: código de red FDSN.
        codigo: código de estación FDSN.
        canal: código de canal FDSN (opcional, contexto de consulta).

    Respuesta JSON: {"ubicaciones": ["00", ...]}.
    """
    red = request.GET.get("red", "").strip()
    codigo = request.GET.get("codigo", "").strip()
    canal = request.GET.get("canal", "").strip()
    if not red or not codigo:
        return JsonResponse({"ubicaciones": []})
    if not parametro_codigo_valido(red) or not parametro_codigo_valido(codigo):
        return JsonResponse(
            {
                "error": "Los parámetros 'red' y 'codigo' no son válidos.",
                "codigo": "PARAMETRO_INVALIDO",
            },
            status=400,
        )

    return JsonResponse(
        {
            "ubicaciones": ubicaciones_por_estacion(
                red, codigo, usuario=request.user, canal=canal
            )
        }
    )


def _calcular_inicio_tramo_comun_ns(ventana) -> int:
    """Calcula el tiempo absoluto (ns) del inicio del tramo común.

    Utiliza ``ventana.pico_ns`` (tiempo absoluto del pico en ns) y
    ``ventana.pico`` (índice del pico respecto al tramo común) para
    derivar el tiempo absoluto del inicio del tramo común, sin depender
    de atributos privados de ObsPy.

    Fórmula: inicio_tramo_comun_ns = pico_ns - pico * INTERVALO_MUESTREO_NS
    """
    return ventana.pico_ns - ventana.pico * INTERVALO_MUESTREO_NS


def _crear_registro_seismico(intento, resultado) -> None:
    """Crea un RegistroSeismico a partir de un ResultadoAdquisicion exitoso.

    Valida que el archivo NPY exista, convierte los metadatos temporales,
    de frecuencia y de canales, y crea el registro vinculado al intento
    mediante la relación OneToOne.

    No borra archivos existentes ni elimina datos preexistentes.
    """
    from pathlib import Path

    ventana = resultado.ventana
    if ventana is None:
        raise ValueError("La ventana de adquisición no está disponible.")

    # --- Validar que el archivo NPY publicado exista ---
    ruta_archivo = resultado.ruta_archivo
    if ruta_archivo is None:
        raise ValueError("La ruta del archivo NPY no está definida.")
    if not Path(ruta_archivo).exists():
        raise ValueError(
            f"El archivo NPY no existe en la ruta publicada: {ruta_archivo}"
        )

    # --- Conversión temporal (sin atributos privados de ObsPy) ---
    # inicio_tramo_comun_ns es el tiempo absoluto del inicio del tramo común
    inicio_tramo_comun_ns = _calcular_inicio_tramo_comun_ns(ventana)

    # Tiempo absoluto de la primera muestra de la ventana
    inicio_ventana_ns = (
        inicio_tramo_comun_ns + ventana.inicio * INTERVALO_MUESTREO_NS
    )

    # Tiempo absoluto de la última muestra de la ventana (fin es inclusivo)
    fin_ventana_ns = inicio_ventana_ns + (ventana.npts - 1) * INTERVALO_MUESTREO_NS

    # pico_ventana_ns ya es un tiempo absoluto en nanosegundos
    pico_ventana_ns = ventana.pico_ns

    # --- Conversión de frecuencia a Decimal (6,2) ---
    fs_decimal = Decimal(str(ventana.fs)).quantize(Decimal("0.01"))

    # --- Canales: convertir tupla a lista para JSONField ---
    canales_orden = list(ventana.canales)

    RegistroSeismico.objects.create(
        intento_adquisicion=intento,
        inicio_ventana_ns=inicio_ventana_ns,
        fin_ventana_ns=fin_ventana_ns,
        pico_ventana_ns=pico_ventana_ns,
        npts=ventana.npts,
        fs=fs_decimal,
        canales_orden=canales_orden,
        ruta_archivo=str(ruta_archivo).replace("\\", "/"),
        sha256_tensor=resultado.sha256_tensor,
        sha256_npy=resultado.sha256_npy,
        tamano_bytes=resultado.tamano_bytes,
    )


@login_required
def adquirir_iris_view(request):
    """Vista de adquisición de señal sísmica desde IRIS/EarthScope.

    Permite a un usuario autenticado configurar los parámetros de consulta
    FDSN (red, estación, canal, ubicación, fechas) y ejecutar la adquisición
    mediante el servicio existente ``adquirir_datos_sismicos``.

    Persiste un IntentoAdquisicion para cada solicitud y, cuando la
    adquisición es exitosa, crea un RegistroSeismico vinculado al intento.

    La invocación al servicio se realiza exclusivamente desde el servidor
    (nunca desde JavaScript del cliente). Los errores se manejan de forma
    segura sin exponer rutas locales, trazas ni excepciones internas.
    """
    if request.method == "POST":
        form = AdquisicionIRISForm(request.POST, usuario=request.user)
        if form.is_valid():
            red = form.cleaned_data["red"]
            codigo = form.cleaned_data["codigo"]
            canal = form.cleaned_data["canal"]
            ubicacion = form.cleaned_data.get("ubicacion") or "00"
            inicio = form.cleaned_data["inicio_solicitado"]
            fin = form.cleaned_data["fin_solicitado"]

            # 2A: Buscar la estación del catálogo para asociarla al intento.
            estacion = Estacion.objects.filter(red=red, codigo=codigo).first()

            # 2B: Crear IntentoAdquisicion con estado en_adquisicion.
            # Esto se hace ANTES de llamar al servicio para que, incluso si
            # falla la descarga, quede constancia del intento.
            #
            # ``inicio``/``fin`` ya son datetime aware en America/Havana: el
            # formulario interpreta el ``datetime-local`` del navegador como
            # hora local de Cuba gracias al middleware de zona horaria.
            # Django los persiste en UTC al guardar en la base de datos, por lo
            # que ``inicio_solicitado``/``fin_solicitado`` quedan con el
            # instante real y no se produce el desfase de interpretar la hora
            # local como UTC.
            intento = IntentoAdquisicion.objects.create(
                red=red,
                codigo=codigo,
                canal=canal,
                ubicacion=ubicacion,
                inicio_solicitado=inicio,
                fin_solicitado=fin,
                estado="en_adquisicion",
                usuario=request.user,
                estacion=estacion,
            )

            # 2C: Convertir a UTC para la consulta FDSN. Se convierte el valor
            # ya guardado (hora local Cuba) a UTC una sola vez, sin
            # reinterpretaciones ni conversiones duplicadas.
            inicio_utc = inicio.astimezone(datetime_utc.utc)
            fin_utc = fin.astimezone(datetime_utc.utc)

            # Formatear fechas como cadenas ISO para el servicio FDSN
            starttime = inicio_utc.strftime("%Y-%m-%dT%H:%M:%S")
            endtime = fin_utc.strftime("%Y-%m-%dT%H:%M:%S")

            resultado = None
            registro_creado = False
            registro_error = False
            adquisicion_exitosa = False
            error_adquisicion = None

            try:
                resultado = adquirir_datos_sismicos(
                    network=red,
                    station=codigo,
                    channel=canal,
                    starttime=starttime,
                    endtime=endtime,
                    location=ubicacion,
                )

                if resultado.exitoso:
                    # 2B: Intentar crear RegistroSeismico
                    try:
                        _crear_registro_seismico(intento, resultado)
                        registro_creado = True
                    except Exception:
                        # Si falla la creación del registro, mantener el
                        # intento en estado "adquirido" (el archivo se publicó
                        # en disco) pero marcar que no hay registro sísmico.
                        # No se borra el archivo ni se eliminan datos.
                        registro_error = True

                    # Actualizar el intento a estado adquirido
                    intento.estado = "adquirido"
                    intento.etapa = "completado"
                    intento.ruta_archivo = str(resultado.ruta_archivo).replace(
                        "\\", "/"
                    )
                    intento.sha256_tensor = resultado.sha256_tensor
                    intento.sha256_npy = resultado.sha256_npy
                    intento.tamano_bytes = resultado.tamano_bytes
                    intento.save()

                    adquisicion_exitosa = True
                else:
                    # Adquisición falló con rechazo controlado
                    intento.estado = "rechazado"
                    intento.etapa = resultado.etapa
                    intento.codigo_rechazo = resultado.codigo_rechazo
                    intento.motivo_rechazo = resultado.motivo_detalle
                    intento.save()

                    adquisicion_exitosa = False
                    error_adquisicion = (
                        "No se pudo completar la adquisición desde IRIS. "
                        "Verifique los parámetros e intente nuevamente."
                    )

            except FDSNClientError as exc:
                # Error de conexión/descarga: marcar como fallido.
                # Nota: el modelo solo permite codigo_rechazo/motivo_rechazo
                # cuando estado="rechazado". Para "fallido" deben ser None.
                logger.warning(
                    "FDSNClientError en adquisición IRIS: red=%s station=%s "
                    "channel=%s location=%s starttime=%s endtime=%s error=%s",
                    red, codigo, canal, ubicacion,
                    starttime, endtime, exc,
                )
                intento.estado = "fallido"
                intento.etapa = "descarga"
                intento.save()

                adquisicion_exitosa = False
                error_adquisicion = (
                    "No se pudo completar la adquisición desde IRIS. "
                    "Verifique los parámetros e intente nuevamente."
                )
                resultado = None

            except MiniSEEDIlegibleError:
                # MiniSEED vacío o ilegible: ausencia de datos para la
                # consulta solicitada, no un error inesperado. Se registra
                # como rechazo controlado en la etapa de validación,
                # identificando la causa sin exponer rutas ni trazas.
                logger.warning(
                    "MiniSEEDIlegibleError en adquisición IRIS: red=%s "
                    "station=%s channel=%s location=%s starttime=%s "
                    "endtime=%s error=MiniSEED vacío o ilegible",
                    red, codigo, canal, ubicacion,
                    starttime, endtime,
                )
                intento.estado = "rechazado"
                intento.etapa = "validacion"
                intento.codigo_rechazo = RECHAZO_ETAPA_VALIDACION
                intento.motivo_rechazo = (
                    "El archivo MiniSEED recibido está vacío o no se pudo "
                    "leer (no hay datos para la estación, canal, ubicación "
                    "y rango de fechas solicitados)."
                )
                intento.save()

                adquisicion_exitosa = False
                error_adquisicion = (
                    "No se recibieron datos sísmicos para la consulta "
                    "solicitada. Verifique la estación, canal, ubicación y "
                    "el rango de fechas."
                )
                resultado = None

            except Exception as exc:
                # Error inesperado: no dejar el intento en estado intermedio.
                # Para estado "fallido", codigo_rechazo y motivo_rechazo
                # deben ser None según la restricción de BD.
                logger.exception(
                    "Error inesperado en adquisición IRIS: red=%s station=%s "
                    "channel=%s location=%s starttime=%s endtime=%s",
                    red, codigo, canal, ubicacion,
                    starttime, endtime,
                )
                intento.estado = "fallido"
                intento.etapa = "error_interno"
                intento.save()

                adquisicion_exitosa = False
                error_adquisicion = (
                    "Ocurrió un error inesperado al procesar la "
                    "adquisición. Intente nuevamente o contacte al "
                    "administrador."
                )
                resultado = None

            # Obtener el primer modelo CNN_V1 disponible para ofrecer
            # ejecución de análisis sobre el registro recién creado.
            modelo_ia_disponible = None
            if registro_creado:
                try:
                    modelo_ia_disponible = ModeloIA.objects.filter(
                        activo=True,
                        nombre="CNN_V1",
                        version="CNN_V1",
                    ).order_by("nombre", "version").first()
                except Exception:
                    modelo_ia_disponible = None

            context = {
                "form": form,
                "resultado": resultado,
                "intento": intento,
                "registro_creado": registro_creado,
                "registro_error": registro_error,
                "registro_seismico_id": (
                    RegistroSeismico.objects.get(
                        intento_adquisicion=intento
                    ).pk if registro_creado else None
                ),
                "modelo_ia_id": (
                    str(modelo_ia_disponible.pk)
                    if modelo_ia_disponible
                    else None
                ),
                "modelo_ia_nombre": (
                    f"{modelo_ia_disponible.nombre} v{modelo_ia_disponible.version}"
                    if modelo_ia_disponible
                    else None
                ),
                "red": red,
                "codigo": codigo,
                "canal": canal,
                "ubicacion": ubicacion,
                "inicio_solicitado": inicio,
                "fin_solicitado": fin,
                "adquisicion_exitosa": adquisicion_exitosa,
                "error_adquisicion": error_adquisicion,
            }
            return render(
                request, "adquisicion/adquirir_iris.html", context
            )

    else:
        form = AdquisicionIRISForm(usuario=request.user)

    context = {
        "form": form,
        "adquisicion_exitosa": None,
    }
    return render(request, "adquisicion/adquirir_iris.html", context)


# ---------------------------------------------------------------------------
# Consulta previa de disponibilidad (IRIS/EarthScope)
# ---------------------------------------------------------------------------

def _generar_svg_forma_onda(stream):
    """Genera un SVG simple de la forma de onda del primer canal.

    Se utiliza exclusivamente para visualización previa de consulta.
    No modifica ni guarda los datos originales.
    """
    traza = stream.traces[0]
    datos = traza.data
    npts = len(datos)

    if npts == 0:
        return "<svg></svg>"

    # Muestrear para visualización (máximo 800 puntos)
    if npts > 800:
        indices = np.linspace(0, npts - 1, 800, dtype=int)
        datos_muestra = datos[indices]
    else:
        datos_muestra = datos
        indices = np.arange(npts)

    dmin = float(np.min(datos_muestra))
    dmax = float(np.max(datos_muestra))
    if dmax == dmin:
        dmax = dmin + 1.0

    ancho = 400
    alto = 150
    margen_x = 40
    margen_y = 30
    area_ancho = ancho - 2 * margen_x
    area_alto = alto - 2 * margen_y

    puntos = []
    total = len(datos_muestra)
    for i, val in enumerate(datos_muestra):
        if total > 1:
            x = margen_x + (i / (total - 1)) * area_ancho
        else:
            x = margen_x + area_ancho / 2
        y = margen_y + area_alto - ((val - dmin) / (dmax - dmin)) * area_alto
        puntos.append(f"{x:.1f},{y:.1f}")

    puntos_str = " ".join(puntos)

    return (
        f'<svg width="{ancho}" height="{alto}" '
        f'xmlns="http://www.w3.org/2000/svg">'
        f'<rect width="{ancho}" height="{alto}" fill="#faf6ec"/>'
        f'<polyline points="{puntos_str}" fill="none" '
        f'stroke="#9c4a1e" stroke-width="1.5"/>'
        f'<rect x="{margen_x}" y="{margen_y}" width="{area_ancho}" '
        f'height="{area_alto}" fill="none" stroke="#d8cfb9"/>'
        f'</svg>'
    )


@login_required
@require_GET
def consulta_previa_view(request):
    """Vista de consulta previa de disponibilidad de datos IRIS/EarthScope.

    Consulta directamente el servicio FDSN DataSelect de IRIS/EarthScope para
    verificar si existen datos sísmicos para los parámetros solicitados, sin
    crear IntentoAdquisicion ni RegistroSeismico, y sin guardar archivos
    permanentes.

    Parámetros GET:
        red: código de red FDSN.
        codigo: código de estación FDSN.
        canal: código de canal FDSN.
        ubicacion: código de ubicación FDSN (opcional, por defecto "00").
        inicio_solicitado: fecha y hora inicial (ISO, hora local Cuba).
        fin_solicitado: fecha y hora final (ISO, hora local Cuba).

    Respuesta JSON con disponibilidad y metadatos de la muestra.
    """
    red = request.GET.get("red", "").strip()
    codigo = request.GET.get("codigo", "").strip()
    canal = request.GET.get("canal", "").strip()
    ubicacion = request.GET.get("ubicacion", "00").strip()
    inicio_str = request.GET.get("inicio_solicitado", "").strip()
    fin_str = request.GET.get("fin_solicitado", "").strip()

    # Validar parámetros obligatorios
    if not red or not codigo or not canal:
        return JsonResponse(
            {
                "disponible": False,
                "tipo": "parametro_invalido",
                "motivo": "Los parámetros 'red', 'codigo' y 'canal' son obligatorios.",
            },
            status=200,
        )

    if not parametro_codigo_valido(red) or not parametro_codigo_valido(codigo) or not parametro_codigo_valido(canal):
        return JsonResponse(
            {
                "disponible": False,
                "tipo": "parametro_invalido",
                "motivo": "Los parámetros 'red', 'codigo' y 'canal' no son válidos.",
            },
            status=200,
        )

    if not parametro_codigo_valido(ubicacion):
        return JsonResponse(
            {
                "disponible": False,
                "tipo": "parametro_invalido",
                "motivo": "El parámetro 'ubicacion' no es válido.",
            },
            status=200,
        )

    if not inicio_str or not fin_str:
        return JsonResponse(
            {
                "disponible": False,
                "tipo": "parametro_invalido",
                "motivo": "Los parámetros 'inicio_solicitado' y 'fin_solicitado' son obligatorios.",
            },
            status=200,
        )

    # Convertir fechas de hora local Cuba a UTC
    try:
        inicio_naive = datetime.fromisoformat(inicio_str)
        fin_naive = datetime.fromisoformat(fin_str)
    except ValueError:
        return JsonResponse(
            {
                "disponible": False,
                "tipo": "parametro_invalido",
                "motivo": "Las fechas 'inicio_solicitado' y 'fin_solicitado' no son válidas.",
            },
            status=200,
        )

    # Reinterpretar como hora local de Cuba y convertir a UTC (una sola vez)
    inicio_cuba = inicio_naive.replace(tzinfo=CUBA_TZ)
    fin_cuba = fin_naive.replace(tzinfo=CUBA_TZ)
    inicio_utc = inicio_cuba.astimezone(datetime_utc.utc)
    fin_utc = fin_cuba.astimezone(datetime_utc.utc)

    if inicio_utc >= fin_utc:
        return JsonResponse(
            {
                "disponible": False,
                "tipo": "rango_invalido",
                "motivo": "La fecha y hora inicial debe ser anterior a la final.",
            },
            status=200,
        )

    # Límite de duración de consulta previa (máximo 24 horas)
    duracion_max = django_timezone.timedelta(hours=24)
    if fin_utc - inicio_utc > duracion_max:
        return JsonResponse(
            {
                "disponible": False,
                "tipo": "rango_invalido",
                "motivo": "El rango de consulta previa no puede exceder 24 horas.",
            },
            status=200,
        )

    starttime = inicio_utc.strftime("%Y-%m-%dT%H:%M:%S")
    endtime = fin_utc.strftime("%Y-%m-%dT%H:%M:%S")

    # Consultar FDSN (sin crear IntentoAdquisicion ni guardar archivos)
    cliente = FDSNClient()
    try:
        bytes_miniseed = cliente.download_miniseed(
            network=red,
            station=codigo,
            channel=canal,
            starttime=starttime,
            endtime=endtime,
            location=ubicacion,
        )
    except FDSNClientError as exc:
        logger.warning(
            "Consulta previa FDSN falló: red=%s station=%s channel=%s "
            "location=%s starttime=%s endtime=%s error=%s",
            red, codigo, canal, ubicacion, starttime, endtime, exc,
        )
        return JsonResponse(
            {
                "disponible": False,
                "tipo": "error_cliente_fdsn",
                "motivo": "No se pudo consultar el servicio FDSN. Verifique los parámetros e intente nuevamente.",
            },
            status=200,
        )

    if len(bytes_miniseed) == 0:
        return JsonResponse(
            {
                "disponible": False,
                "tipo": "sin_datos",
                "motivo": (
                    "Respuesta HTTP 200 con cuerpo vacío: no hay datos para "
                    "la estación, canal, ubicación y rango de fechas solicitados."
                ),
            },
            status=200,
        )

    # Leer MiniSEED con ObsPy para extraer metadatos
    try:
        stream = obspy_read(io.BytesIO(bytes_miniseed), format="MSEED")
    except Exception as exc:
        logger.warning(
            "Consulta previa: error leyendo MiniSEED: red=%s station=%s "
            "channel=%s error=%s",
            red, codigo, canal, exc,
        )
        return JsonResponse(
            {
                "disponible": False,
                "tipo": "error_lectura_miniseed",
                "motivo": (
                    "Los datos recibidos no son MiniSEED válido o no se "
                    "pudieron leer."
                ),
            },
            status=200,
        )

    if len(stream.traces) == 0:
        return JsonResponse(
            {
                "disponible": False,
                "tipo": "sin_datos",
                "motivo": "El MiniSEED recibido no contiene trazas.",
            },
            status=200,
        )

    # Extraer metadatos de la primera traza
    traza = stream.traces[0]
    stats = traza.stats
    fs = float(stats.sampling_rate)
    npts = int(stats.npts)
    duracion = npts / fs if fs > 0 else 0.0

    # Intervalo temporal de los datos
    inicio_datos = stats.starttime
    fin_datos = stats.endtime

    # Familia de canales (dos primeros caracteres)
    canal_codigo = stats.channel
    familia = canal_codigo[:2] if len(canal_codigo) >= 2 else canal_codigo

    # Generar SVG de la forma de onda y codificar en base64
    svg_forma_onda = _generar_svg_forma_onda(stream)
    svg_b64 = base64.b64encode(svg_forma_onda.encode("utf-8")).decode("utf-8")

    return JsonResponse(
        {
            "disponible": True,
            "red": stats.network,
            "estacion": stats.station,
            "canal": stats.channel,
            "ubicacion": stats.location or ubicacion,
            "inicio_utc": inicio_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "fin_utc": fin_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "inicio_datos_utc": str(inicio_datos),
            "fin_datos_utc": str(fin_datos),
            "frecuencia_muestreo": fs,
            "duracion_segundos": round(duracion, 3),
            "cantidad_muestras": npts,
            "intervalo_temporal": {
                "inicio": str(inicio_datos),
                "fin": str(fin_datos),
            },
            "familia": familia,
            "forma_onda_svg": f"data:image/svg+xml;base64,{svg_b64}",
        }
    )


# ---------------------------------------------------------------------------
# Historial funcional combinado (subbloque 5.8A)
# ---------------------------------------------------------------------------

@login_required
def historial_funcional_view(request):
    """Vista de historial funcional combinado (subbloque 5.8A).

    Muestra los intentos de adquisición y sus análisis asociados en una
    sola pantalla cronológica. Cada intento aparece una única vez, con
    sus análisis listados debajo (si existen). Los intentos sin análisis
    se identifican como "Sin análisis".

    Reglas de permisos (D5.3, D5.6):
    - Usuario ordinario: solo ve sus propios intentos y sus análisis.
    - Administrador: ve todos los intentos y análisis.
    - Un análisis con usuario NULL solo es visible para administradores.
    """
    if request.user.es_administrador:
        intentos_qs = IntentoAdquisicion.objects.all()
    else:
        intentos_qs = IntentoAdquisicion.objects.filter(usuario=request.user)

    # Carga eficiente: select_related para FK simples y Prefetch para
    # cargar únicamente los análisis que el usuario tiene permitido ver.
    # Usuarios ordinarios: solo análisis propios (excluye usuario NULL).
    # Administradores: todos los análisis.
    if request.user.es_administrador:
        analisis_prefetch = Prefetch(
            "registroseismico__analisis_set",
            queryset=Analisis.objects.select_related(
                "modelo_ia", "usuario",
            ),
            to_attr="analisis_filtrados",
        )
    else:
        analisis_prefetch = Prefetch(
            "registroseismico__analisis_set",
            queryset=Analisis.objects.filter(
                usuario=request.user,
            ).select_related("modelo_ia", "usuario"),
            to_attr="analisis_filtrados",
        )

    intentos_qs = intentos_qs.select_related(
        "usuario",
        "estacion",
    ).prefetch_related(
        "registroseismico",
        analisis_prefetch,
    ).order_by("-creado_en", "-pk")

    paginator = Paginator(intentos_qs, 25)
    page_number = request.GET.get("page")
    try:
        page_obj = paginator.page(page_number)
    except PageNotAnInteger:
        page_obj = paginator.page(1)
    except EmptyPage:
        page_obj = paginator.page(paginator.num_pages)

    return render(
        request,
        "adquisicion/historial_funcional.html",
        {
            "page_obj": page_obj,
            "intentos": page_obj,
            "total_intentos": paginator.count,
            "vista": "historial_funcional",
        },
    )
