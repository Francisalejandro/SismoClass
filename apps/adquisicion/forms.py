from django import forms
from django.core.exceptions import ValidationError
from django.utils import timezone

from .consultas import (
    establecer_opciones_campo,
    opciones_canales_por_estacion,
    opciones_estaciones_por_red,
    opciones_red,
    ubicaciones_por_estacion,
    valor_actual_campo,
)
from .models import IntentoAdquisicion


def _opciones_red_adquisicion(usuario=None):
    """Devuelve las opciones de red reales para consultas de intentos.

    Combina los códigos de red de las estaciones del catálogo (compartido)
    con los códigos de red de los intentos de adquisición visibles para el
    usuario autenticado. No se inventan redes: solo se ofrecen valores
    procedentes de fuentes existentes.
    """
    return opciones_red(usuario=usuario)


def _opciones_estaciones_por_red_adquisicion(red, usuario=None):
    """Devuelve las estaciones disponibles para una red dada.

    Obtiene los códigos de estación distintos del catálogo compartido y de
    los intentos de adquisición visibles para el usuario autenticado. No se
    inventan estaciones: solo se ofrecen valores procedentes de fuentes
    existentes.
    """
    return opciones_estaciones_por_red(red, usuario=usuario)


def _opciones_canales_por_estacion_adquisicion(red, codigo, usuario=None):
    """Devuelve los canales disponibles para una estación dada.

    Obtiene los códigos de canal distintos de los intentos de adquisición
    visibles para el usuario autenticado para la red y estación
    solicitadas. No se inventan canales: solo se ofrecen valores
    procedentes de fuentes existentes.
    """
    return opciones_canales_por_estacion(red, codigo, usuario=usuario)


class ConsultaIntentosForm(forms.Form):
    """Formulario de filtros para la consulta de intentos de adquisición.

    Todos los campos son opcionales. Cuando no se proporciona ninguno,
    se muestra el listado completo de intentos paginado.

    Los campos ``red``, ``codigo`` y ``canal`` son desplegables
    (ChoiceField/Select) cargados con opciones reales procedentes de la
    base de datos. Los campos de código de estación y canal son
    dependientes: las opciones de estación se filtran por la red
    seleccionada, y las opciones de canal se filtran por la estación
    seleccionada.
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
    ubicacion = forms.CharField(
        required=False,
        label="Ubicación",
        widget=forms.TextInput(attrs={"class": "c-input"}),
        help_text="Código de ubicación FDSN (ej. 00).",
    )
    estado = forms.ChoiceField(
        required=False,
        label="Estado",
        widget=forms.Select(attrs={"class": "c-input"}),
        choices=[("", "Todos")] + IntentoAdquisicion.Estado.choices,
    )
    etapa = forms.CharField(
        required=False,
        label="Etapa",
        widget=forms.TextInput(attrs={"class": "c-input"}),
        help_text="Etapa donde se completó o falló el intento (ej. descarga, validacion, ventana).",
    )
    inicio_solicitado_desde = forms.DateField(
        required=False,
        label="Inicio solicitado desde",
        widget=forms.DateInput(attrs={"class": "c-input", "type": "date"}),
    )
    inicio_solicitado_hasta = forms.DateField(
        required=False,
        label="Inicio solicitado hasta",
        widget=forms.DateInput(attrs={"class": "c-input", "type": "date"}),
    )
    fin_solicitado_desde = forms.DateField(
        required=False,
        label="Fin solicitado desde",
        widget=forms.DateInput(attrs={"class": "c-input", "type": "date"}),
    )
    fin_solicitado_hasta = forms.DateField(
        required=False,
        label="Fin solicitado hasta",
        widget=forms.DateInput(attrs={"class": "c-input", "type": "date"}),
    )
    codigo_rechazo = forms.CharField(
        required=False,
        label="Código de rechazo",
        widget=forms.TextInput(attrs={"class": "c-input"}),
        help_text="Código de rechazo del intento (ej. ETAPA_DESCARGA_FALLIDA).",
    )
    con_registro = forms.ChoiceField(
        required=False,
        label="Registro sísmico",
        widget=forms.Select(attrs={"class": "c-input"}),
        choices=[
            ("", "Todos"),
            ("true", "Con registro"),
            ("false", "Sin registro"),
        ],
    )

    def __init__(self, *args, usuario=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.usuario = usuario
        redes = _opciones_red_adquisicion(usuario=self.usuario)
        establecer_opciones_campo(
            self.fields["red"], [("", "Todas")] + redes
        )

        red_actual = valor_actual_campo(self, "red")
        redes_validas = {valor for valor, _ in redes}
        if red_actual and red_actual in redes_validas:
            estaciones = _opciones_estaciones_por_red_adquisicion(
                red_actual, usuario=self.usuario
            )
            establecer_opciones_campo(
                self.fields["codigo"], [("", "Todas")] + estaciones
            )
        else:
            estaciones = []
            establecer_opciones_campo(
                self.fields["codigo"], [("", "Todas")]
            )

        codigo_actual = valor_actual_campo(self, "codigo")
        codigos_validos = {valor for valor, _ in estaciones}
        if (
            red_actual
            and codigo_actual
            and codigo_actual in codigos_validos
        ):
            canales = _opciones_canales_por_estacion_adquisicion(
                red_actual, codigo_actual, usuario=self.usuario
            )
            establecer_opciones_campo(
                self.fields["canal"], [("", "Todas")] + canales
            )
        else:
            establecer_opciones_campo(
                self.fields["canal"], [("", "Todas")]
            )

    @property
    def hay_redes_disponibles(self):
        """Indica si existe al menos una red visible para filtrar."""
        return len(self.fields["red"].choices) > 1

    @property
    def hay_estaciones_disponibles(self):
        """Indica si hay estaciones para la red seleccionada."""
        return len(self.fields["codigo"].choices) > 1

    @property
    def hay_canales_disponibles(self):
        """Indica si hay canales para la estación seleccionada."""
        return len(self.fields["canal"].choices) > 1

    def clean(self):
        """Valida que la estación seleccionada pertenezca a la red,
        que el canal pertenezca a la estación, y que los rangos de
        fechas sean válidos (inicio antes de fin, sin fechas futuras)."""
        cleaned_data = super().clean()
        red = cleaned_data.get("red")
        codigo = cleaned_data.get("codigo")
        canal = cleaned_data.get("canal")

        inicio_desde = cleaned_data.get("inicio_solicitado_desde")
        inicio_hasta = cleaned_data.get("inicio_solicitado_hasta")
        fin_desde = cleaned_data.get("fin_solicitado_desde")
        fin_hasta = cleaned_data.get("fin_solicitado_hasta")

        # Validar que la estación exista para la red seleccionada
        if red and codigo:
            estaciones_validas = _opciones_estaciones_por_red_adquisicion(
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
            canales_validos = _opciones_canales_por_estacion_adquisicion(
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

        # Validar rangos de fechas: inicio antes de fin
        if inicio_desde and inicio_hasta and inicio_desde > inicio_hasta:
            raise ValidationError(
                {
                    "inicio_solicitado_desde": (
                        "La fecha de inicio 'desde' no puede ser posterior a la "
                        "fecha 'hasta'."
                    )
                }
            )
        if fin_desde and fin_hasta and fin_desde > fin_hasta:
            raise ValidationError(
                {
                    "fin_solicitado_desde": (
                        "La fecha de fin 'desde' no puede ser posterior a la "
                        "fecha 'hasta'."
                    )
                }
            )

        # Validar que no sean fechas futuras (la fuente FDSN no permite
        # consultar fechas posteriores a hoy)
        hoy = timezone.localdate()
        for campo, valor in (
            ("inicio_solicitado_desde", inicio_desde),
            ("inicio_solicitado_hasta", inicio_hasta),
            ("fin_solicitado_desde", fin_desde),
            ("fin_solicitado_hasta", fin_hasta),
        ):
            if valor and valor > hoy:
                raise ValidationError(
                    {campo: ("La fecha no puede ser futura.")}
                )

        return cleaned_data

    def filtrar_queryset(self, queryset):
        """Aplica los filtros del formulario a un QuerySet de IntentoAdquisicion.

        Solo se aplican los filtros que hayan sido rellenados y superen
        la validación del formulario.
        """
        if not self.is_valid():
            return queryset

        red = self.cleaned_data.get("red")
        codigo = self.cleaned_data.get("codigo")
        canal = self.cleaned_data.get("canal")
        ubicacion = self.cleaned_data.get("ubicacion")
        estado = self.cleaned_data.get("estado")
        etapa = self.cleaned_data.get("etapa")
        inicio_solicitado_desde = self.cleaned_data.get("inicio_solicitado_desde")
        inicio_solicitado_hasta = self.cleaned_data.get("inicio_solicitado_hasta")
        fin_solicitado_desde = self.cleaned_data.get("fin_solicitado_desde")
        fin_solicitado_hasta = self.cleaned_data.get("fin_solicitado_hasta")
        codigo_rechazo = self.cleaned_data.get("codigo_rechazo")
        con_registro = self.cleaned_data.get("con_registro")

        if red:
            queryset = queryset.filter(red__icontains=red)
        if codigo:
            queryset = queryset.filter(codigo__icontains=codigo)
        if canal:
            queryset = queryset.filter(canal__icontains=canal)
        if ubicacion:
            queryset = queryset.filter(ubicacion__iexact=ubicacion)
        if estado:
            queryset = queryset.filter(estado__iexact=estado)
        if etapa:
            queryset = queryset.filter(etapa__icontains=etapa)
        if inicio_solicitado_desde:
            queryset = queryset.filter(inicio_solicitado__gte=inicio_solicitado_desde)
        if inicio_solicitado_hasta:
            queryset = queryset.filter(inicio_solicitado__lte=inicio_solicitado_hasta)
        if fin_solicitado_desde:
            queryset = queryset.filter(fin_solicitado__gte=fin_solicitado_desde)
        if fin_solicitado_hasta:
            queryset = queryset.filter(fin_solicitado__lte=fin_solicitado_hasta)
        if codigo_rechazo:
            queryset = queryset.filter(codigo_rechazo__icontains=codigo_rechazo)
        if con_registro == "true":
            queryset = queryset.filter(tiene_registro=True)
        elif con_registro == "false":
            queryset = queryset.filter(tiene_registro=False)

        return queryset


class AdquisicionIRISForm(forms.Form):
    """Formulario para adquirir una señal sísmica desde IRIS/EarthScope.

    Permite al usuario especificar los parámetros de consulta FDSN necesarios
    para descargar datos MiniSEED mediante el servicio existente
    ``adquirir_datos_sismicos``. Todos los campos son obligatorios salvo la
    ubicación, que tiene valor predeterminado ``00``.

    Los campos de estación y canal son dependientes: las opciones de estación
    se filtran por la red seleccionada, y las opciones de canal se filtran por
    la estación seleccionada. Las opciones provienen exclusivamente de fuentes
    existentes (catálogo e intentos de adquisición visibles para el usuario).
    """

    red = forms.ChoiceField(
        required=True,
        label="Red sísmica",
        widget=forms.Select(
            attrs={"class": "c-input", "data-placeholder": "Seleccionar red"}
        ),
        help_text="Código de red FDSN (ej. CW).",
        choices=[],
    )
    codigo = forms.CharField(
        required=True,
        label="Código de estación",
        widget=forms.Select(
            attrs={
                "class": "c-input",
                "data-placeholder": "Seleccionar estación",
            }
        ),
        help_text="Código de estación FDSN (ej. GTBY).",
    )
    canal = forms.CharField(
        required=True,
        label="Canal",
        widget=forms.Select(
            attrs={
                "class": "c-input",
                "data-placeholder": "Seleccionar canal",
            }
        ),
        help_text="Código de canal FDSN (ej. HHZ).",
    )
    ubicacion = forms.ChoiceField(
        required=False,
        label="Código de ubicación (FDSN)",
        widget=forms.Select(
            attrs={
                "class": "c-input",
                "data-placeholder": "Seleccionar ubicación",
            }
        ),
        help_text="Código de ubicación FDSN de dos caracteres (ej. 00). "
        "No es la ubicación geográfica de la estación.",
        choices=[],
    )
    inicio_solicitado = forms.DateTimeField(
        required=True,
        label="Fecha y hora inicial",
        widget=forms.DateTimeInput(attrs={"class": "c-input", "type": "datetime-local"}),
        help_text="Instante de inicio de la consulta FDSN.",
    )
    fin_solicitado = forms.DateTimeField(
        required=True,
        label="Fecha y hora final",
        widget=forms.DateTimeInput(attrs={"class": "c-input", "type": "datetime-local"}),
        help_text="Instante de fin de la consulta FDSN.",
    )

    def __init__(self, *args, usuario=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.usuario = usuario
        redes = opciones_red(usuario=self.usuario)
        establecer_opciones_campo(
            self.fields["red"], [("", "Seleccionar red")] + redes
        )

        red_actual = valor_actual_campo(self, "red")
        redes_validas = {valor for valor, _ in redes}
        if red_actual and red_actual in redes_validas:
            estaciones = opciones_estaciones_por_red(
                red_actual, usuario=self.usuario
            )
            if estaciones:
                establecer_opciones_campo(
                    self.fields["codigo"],
                    [("", "Seleccionar estación")] + estaciones,
                )
            else:
                establecer_opciones_campo(
                    self.fields["codigo"],
                    [("", "Sin estaciones disponibles para esta red")],
                )
        else:
            estaciones = []
            establecer_opciones_campo(
                self.fields["codigo"],
                [("", "Seleccione una red primero")],
            )

        codigo_actual = valor_actual_campo(self, "codigo")
        codigos_validos = {valor for valor, _ in estaciones}
        if red_actual and codigo_actual and codigo_actual in codigos_validos:
            canales = opciones_canales_por_estacion(
                red_actual, codigo_actual, usuario=self.usuario
            )
            if canales:
                establecer_opciones_campo(
                    self.fields["canal"],
                    [("", "Seleccionar canal")] + canales,
                )
            else:
                establecer_opciones_campo(
                    self.fields["canal"],
                    [("", "Sin canales disponibles para esta estación")],
                )
        else:
            establecer_opciones_campo(
                self.fields["canal"],
                [("", "Seleccione una estación primero")],
            )

        # --- Opciones de código de ubicación (FDSN) ---
        # Se obtienen de los metadatos oficiales y del historial de intentos
        # del usuario. Se actualizan al cambiar estación o canal.
        canal_actual = valor_actual_campo(self, "canal")
        if red_actual and codigo_actual:
            ubicaciones = ubicaciones_por_estacion(
                red_actual,
                codigo_actual,
                usuario=self.usuario,
                canal=canal_actual,
            )
            if ubicaciones:
                establecer_opciones_campo(
                    self.fields["ubicacion"],
                    [(loc, loc) for loc in ubicaciones],
                )
                self.fields["ubicacion"].required = True
                # Si existe un único código, seleccionarlo automáticamente.
                if len(ubicaciones) == 1:
                    self.fields["ubicacion"].initial = ubicaciones[0]
            else:
                # No hay metadatos disponibles: no se inventan valores.
                establecer_opciones_campo(self.fields["ubicacion"], [])
                self.fields["ubicacion"].required = False
                self.fields["ubicacion"].initial = ""
        else:
            establecer_opciones_campo(self.fields["ubicacion"], [])
            self.fields["ubicacion"].required = False
            self.fields["ubicacion"].initial = ""

    @property
    def hay_redes_disponibles(self):
        """Indica si existe al menos una red seleccionable (además del vacío)."""
        return len(self.fields["red"].choices) > 1

    @property
    def hay_estaciones_disponibles(self):
        """Indica si hay estaciones para la red actualmente seleccionada."""
        return len(self.fields["codigo"].choices) > 1

    @property
    def hay_canales_disponibles(self):
        """Indica si hay canales para la estación actualmente seleccionada."""
        return len(self.fields["canal"].choices) > 1

    def clean(self):
        cleaned_data = super().clean()
        red = cleaned_data.get("red")
        codigo = cleaned_data.get("codigo")
        canal = cleaned_data.get("canal")
        inicio = cleaned_data.get("inicio_solicitado")
        fin = cleaned_data.get("fin_solicitado")

        # Validar que la estación exista para la red seleccionada
        if red and codigo:
            estaciones_validas = opciones_estaciones_por_red(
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
            canales_validos = opciones_canales_por_estacion(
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

        # Validar el código de ubicación (FDSN) contra las opciones
        # disponibles para la estación y canal seleccionados.
        ubicacion = cleaned_data.get("ubicacion")
        opciones_ubicacion = {
            valor for valor, _ in self.fields["ubicacion"].choices
        }
        if ubicacion and opciones_ubicacion and ubicacion not in opciones_ubicacion:
            raise ValidationError(
                {
                    "ubicacion": (
                        "El código de ubicación no es válido para la estación "
                        f"{codigo} y el canal {canal} de la red {red}."
                    )
                }
            )

        # Validar que el inicio sea anterior al fin
        if inicio and fin and inicio >= fin:
            raise ValidationError(
                {
                    "inicio_solicitado": (
                        "La fecha y hora inicial debe ser anterior a la final."
                    )
                }
            )

        # Validar que no sean fechas futuras (la fuente FDSN no permite
        # consultar fechas posteriores a hoy)
        hoy = timezone.localtime()
        if inicio and inicio > hoy:
            raise ValidationError(
                {"inicio_solicitado": ("La fecha y hora inicial no puede ser futura.")}
            )
        if fin and fin > hoy:
            raise ValidationError(
                {"fin_solicitado": ("La fecha y hora final no puede ser futura.")}
            )

        return cleaned_data
