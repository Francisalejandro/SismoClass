from django import forms
from django.core.exceptions import ValidationError
from django.utils import timezone

from apps.adquisicion.consultas import (
    establecer_opciones_campo,
    opciones_canales_por_estacion,
    opciones_estaciones_por_red,
    opciones_red,
    valor_actual_campo,
)

from .models import Analisis, ModeloIA


def _opciones_red_analisis(usuario=None):
    """Devuelve las opciones de red reales para consultas de análisis.

    Combina los códigos de red de las estaciones del catálogo (compartido)
    con los códigos de red de los intentos de adquisición visibles para el
    usuario autenticado. No se inventan redes: solo se ofrecen valores
    procedentes de fuentes existentes.
    """
    return opciones_red(usuario=usuario)


def _opciones_estaciones_por_red(red, usuario=None):
    """Devuelve las estaciones disponibles para una red dada.

    Obtiene los códigos de estación distintos del catálogo compartido y de
    los intentos de adquisición visibles para el usuario autenticado para
    la red solicitada. No se inventan estaciones: solo se ofrecen valores
    procedentes de fuentes existentes.
    """
    return opciones_estaciones_por_red(red, usuario=usuario)


def _opciones_canales_por_estacion(red, codigo, usuario=None):
    """Devuelve los canales disponibles para una estación dada.

    Combina los canales oficiales verificados de la estación (cuando existe
    en el catálogo compartido) con los códigos de canal distintos de los
    intentos de adquisición visibles para el usuario autenticado. No se
    inventan canales: solo se ofrecen valores procedentes de fuentes
    existentes.
    """
    return opciones_canales_por_estacion(red, codigo, usuario=usuario)


def _poblar_selectores_dependientes(form, usuario):
    """Carga opciones iniciales de estación y canal según red/código elegidos.

    Mantiene la selección existente al repintar formularios GET/POST y deja
    únicamente la opción vacía cuando no hay valores disponibles.
    """
    red_actual = valor_actual_campo(form, "red")
    redes_validas = {valor for valor, _ in form.fields["red"].choices}
    if red_actual and red_actual in redes_validas:
        estaciones = _opciones_estaciones_por_red(red_actual, usuario=usuario)
    else:
        estaciones = []
    establecer_opciones_campo(
        form.fields["codigo"], [("", "Todas")] + estaciones
    )

    codigo_actual = valor_actual_campo(form, "codigo")
    codigos_validos = {valor for valor, _ in estaciones}
    if red_actual and codigo_actual and codigo_actual in codigos_validos:
        canales = _opciones_canales_por_estacion(
            red_actual, codigo_actual, usuario=usuario
        )
    else:
        canales = []
    establecer_opciones_campo(
        form.fields["canal"], [("", "Todas")] + canales
    )


def _opciones_modelo_ia():
    """Devuelve las opciones de modelos de IA activos y compatibles.

    Filtra modelos activos que coinciden con CNN V1, el único modelo
    compatible con el motor de inferencia actual. No se inventan modelos:
    solo se ofrecen registros existentes en ModeloIA.
    """
    modelos = ModeloIA.objects.filter(
        activo=True,
        nombre="CNN_V1",
        version="CNN_V1",
    ).order_by("nombre", "version")
    return [(str(m.pk), f"{m.nombre} v{m.version}") for m in modelos]


def _opciones_version_modelo():
    """Devuelve las opciones de versión para modelos de IA activos compatibles."""
    modelos = ModeloIA.objects.filter(
        activo=True,
        nombre="CNN_V1",
        version="CNN_V1",
    ).order_by("nombre", "version")
    return [(m.version, m.version) for m in modelos]


class ConsultaCrearAnalisisForm(forms.Form):
    """Formulario de filtros para la creación de análisis sísmicos.

    Permite filtrar registros sísmicos disponibles por red, código de
    estación y canal, y seleccionar el modelo de IA para ejecutar el
    análisis. Todos los campos son opcionales.

    Los campos ``codigo`` y ``canal`` son desplegables cuyas opciones
    dependen de la selección previa (red → estación → canal).
    """

    red = forms.ChoiceField(
        required=False,
        label="Red",
        widget=forms.Select(attrs={"class": "c-input"}),
        help_text="Código de red FDSN (ej. CW).",
        choices=[],
    )
    codigo = forms.CharField(
        required=False,
        label="Código de estación",
        widget=forms.Select(attrs={"class": "c-input"}),
        help_text="Código de estación FDSN (ej. GTBY).",
    )
    canal = forms.CharField(
        required=False,
        label="Canal",
        widget=forms.Select(attrs={"class": "c-input"}),
        help_text="Código de canal FDSN (ej. HHZ).",
    )
    modelo_ia = forms.ChoiceField(
        required=False,
        label="Modelo de IA",
        widget=forms.Select(attrs={"class": "c-input"}),
        help_text="Modelo de IA para ejecutar el análisis.",
        choices=[],
    )

    def __init__(self, *args, usuario=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.usuario = usuario
        establecer_opciones_campo(
            self.fields["red"],
            [("", "Todas")] + _opciones_red_analisis(usuario=self.usuario),
        )
        self.fields["modelo_ia"].choices = _opciones_modelo_ia()
        _poblar_selectores_dependientes(self, self.usuario)

    def clean(self):
        """Valida que la estación seleccionada pertenezca a la red
        y que el canal pertenezca a la estación seleccionada."""
        cleaned_data = super().clean()
        red = cleaned_data.get("red")
        codigo = cleaned_data.get("codigo")
        canal = cleaned_data.get("canal")

        # Validar que la estación exista para la red seleccionada
        if red and codigo:
            estaciones_validas = _opciones_estaciones_por_red(
                red, usuario=self.usuario
            )
            codigos_validos = {c[0] for c in estaciones_validas}
            if codigo not in codigos_validos:
                raise ValidationError(
                    {
                        "codigo": (
                            "El código de estación no es válido para la red "
                            f"seleccionada ({red})."
                        )
                    }
                )

        # Validar que el canal exista para la estación seleccionada
        if red and codigo and canal:
            canales_validos = _opciones_canales_por_estacion(
                red, codigo, usuario=self.usuario
            )
            canales_validos_set = {c[0] for c in canales_validos}
            if canal not in canales_validos_set:
                raise ValidationError(
                    {
                        "canal": (
                            "El canal no es válido para la estación "
                            f"{codigo} de la red {red}."
                        )
                    }
                )

        return cleaned_data


class ConsultaAnalisisForm(forms.Form):
    """Formulario de filtros para la consulta de análisis sísmicos.

    Todos los campos son opcionales. Cuando no se proporciona ninguno,
    se muestra el listado completo de análisis paginado.

    Los campos ``red``, ``codigo``, ``canal``, ``modelo_ia`` y
    ``version_modelo`` son desplegables (ChoiceField/Select) cargados
    con opciones reales procedentes de la base de datos, para que el
    usuario pueda seleccionar valores válidos sin escribir texto libre.
    """

    red = forms.ChoiceField(
        required=False,
        label="Red sísmica",
        widget=forms.Select(attrs={"class": "c-input"}),
        help_text="Código de red FDSN (ej. CW).",
        choices=[],
    )
    codigo = forms.CharField(
        required=False,
        label="Código de estación",
        widget=forms.Select(attrs={"class": "c-input"}),
        help_text="Código de estación FDSN (ej. GTBY).",
    )
    canal = forms.CharField(
        required=False,
        label="Canal",
        widget=forms.Select(attrs={"class": "c-input"}),
        help_text="Código de canal FDSN (ej. HHZ).",
    )
    modelo_ia = forms.ChoiceField(
        required=False,
        label="Modelo de IA",
        widget=forms.Select(attrs={"class": "c-input"}),
        help_text="Nombre del modelo de IA utilizado (ej. CNN_V1).",
        choices=[],
    )
    version_modelo = forms.ChoiceField(
        required=False,
        label="Versión del modelo",
        widget=forms.Select(attrs={"class": "c-input"}),
        help_text="Versión del modelo de IA (ej. 1.0.0).",
        choices=[],
    )
    estado = forms.ChoiceField(
        required=False,
        label="Estado del análisis",
        widget=forms.Select(attrs={"class": "c-input"}),
        choices=[("", "Todos")] + list(Analisis.ESTADOS),
    )
    clase = forms.ChoiceField(
        required=False,
        label="Clase del resultado",
        widget=forms.Select(attrs={"class": "c-input"}),
        choices=[("", "Todos")] + list(Analisis.CLASES),
    )
    fecha_desde = forms.DateField(
        required=False,
        label="Fecha de creación desde",
        widget=forms.DateInput(attrs={"class": "c-input", "type": "date"}),
    )
    fecha_hasta = forms.DateField(
        required=False,
        label="Fecha de creación hasta",
        widget=forms.DateInput(attrs={"class": "c-input", "type": "date"}),
    )

    def __init__(self, *args, usuario=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.usuario = usuario
        establecer_opciones_campo(
            self.fields["red"],
            [("", "Todas")] + _opciones_red_analisis(usuario=self.usuario),
        )
        self.fields["modelo_ia"].choices = [("", "Todos")] + _opciones_modelo_ia()
        self.fields["version_modelo"].choices = [("", "Todas")] + _opciones_version_modelo()
        _poblar_selectores_dependientes(self, self.usuario)

    def clean(self):
        """Valida que la estación seleccionada pertenezca a la red,
        que el canal pertenezca a la estación, y que el rango de fechas
        sea válido (inicio antes de fin, sin fechas futuras)."""
        cleaned_data = super().clean()
        red = cleaned_data.get("red")
        codigo = cleaned_data.get("codigo")
        canal = cleaned_data.get("canal")
        fecha_desde = cleaned_data.get("fecha_desde")
        fecha_hasta = cleaned_data.get("fecha_hasta")

        # Validar que la estación exista para la red seleccionada
        if red and codigo:
            estaciones_validas = _opciones_estaciones_por_red(
                red, usuario=self.usuario
            )
            codigos_validos = {c[0] for c in estaciones_validas}
            if codigo not in codigos_validos:
                raise ValidationError(
                    {
                        "codigo": (
                            "El código de estación no es válido para la red "
                            f"seleccionada ({red})."
                        )
                    }
                )

        # Validar que el canal exista para la estación seleccionada
        if red and codigo and canal:
            canales_validos = _opciones_canales_por_estacion(
                red, codigo, usuario=self.usuario
            )
            canales_validos_set = {c[0] for c in canales_validos}
            if canal not in canales_validos_set:
                raise ValidationError(
                    {
                        "canal": (
                            "El canal no es válido para la estación "
                            f"{codigo} de la red {red}."
                        )
                    }
                )

        # Validar rango de fechas: inicio antes de fin
        if fecha_desde and fecha_hasta and fecha_desde > fecha_hasta:
            raise ValidationError(
                {
                    "fecha_desde": (
                        "La fecha inicial no puede ser posterior a la "
                        "fecha final."
                    )
                }
            )

        # Validar que no sean fechas futuras (la fuente FDSN no permite
        # consultar fechas posteriores a hoy)
        hoy = timezone.localdate()
        if fecha_desde and fecha_desde > hoy:
            raise ValidationError(
                {
                    "fecha_desde": (
                        "La fecha inicial no puede ser futura."
                    )
                }
            )
        if fecha_hasta and fecha_hasta > hoy:
            raise ValidationError(
                {
                    "fecha_hasta": (
                        "La fecha final no puede ser futura."
                    )
                }
            )

        return cleaned_data

    def filtrar_queryset(self, queryset):
        """Aplica los filtros del formulario a un QuerySet de Analisis.

        Solo se aplican los filtros que hayan sido rellenados y superen
        la validación del formulario.
        """
        if not self.is_valid():
            return queryset

        red = self.cleaned_data.get("red")
        codigo = self.cleaned_data.get("codigo")
        canal = self.cleaned_data.get("canal")
        modelo_ia = self.cleaned_data.get("modelo_ia")
        version_modelo = self.cleaned_data.get("version_modelo")
        estado = self.cleaned_data.get("estado")
        clase = self.cleaned_data.get("clase")
        fecha_desde = self.cleaned_data.get("fecha_desde")
        fecha_hasta = self.cleaned_data.get("fecha_hasta")

        if red:
            queryset = queryset.filter(
                registro_seismico__intento_adquisicion__red__icontains=red
            )
        if codigo:
            queryset = queryset.filter(
                registro_seismico__intento_adquisicion__codigo__icontains=codigo
            )
        if canal:
            queryset = queryset.filter(
                registro_seismico__intento_adquisicion__canal__icontains=canal
            )
        if modelo_ia:
            try:
                queryset = queryset.filter(modelo_ia__pk=int(modelo_ia))
            except (ValueError, TypeError):
                queryset = queryset.filter(modelo_ia__nombre__icontains=modelo_ia)
        if version_modelo:
            queryset = queryset.filter(
                modelo_ia__version__icontains=version_modelo
            )
        if estado:
            queryset = queryset.filter(estado__iexact=estado)
        if clase:
            queryset = queryset.filter(clase__iexact=clase)
        if fecha_desde:
            queryset = queryset.filter(fecha__gte=fecha_desde)
        if fecha_hasta:
            queryset = queryset.filter(fecha__lte=fecha_hasta)

        return queryset
