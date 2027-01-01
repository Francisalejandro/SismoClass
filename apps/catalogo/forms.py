from django import forms

from apps.adquisicion.consultas import opciones_red

from .models import Estacion


def _opciones_red(usuario=None):
    """Devuelve las opciones de red disponibles para consultas.

    Combina los códigos de red de las estaciones del catálogo (compartido)
    con los códigos de red de los intentos de adquisición visibles para el
    usuario autenticado. No se inventan redes: solo se ofrecen valores
    procedentes de fuentes existentes.
    """
    return opciones_red(usuario=usuario)


class ConsultaEstacionesForm(forms.Form):
    """Formulario de filtros para la consulta de estaciones del catálogo.

    Todos los campos son opcionales. Cuando no se proporciona ninguno,
    se muestra el catálogo completo paginado.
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
        label="Código",
        widget=forms.TextInput(attrs={"class": "c-input"}),
        help_text="Código de estación FDSN (ej. GTBY).",
    )
    nombre = forms.CharField(
        required=False,
        label="Nombre",
        widget=forms.TextInput(attrs={"class": "c-input"}),
        help_text="Nombre descriptivo de la estación.",
    )
    activa = forms.ChoiceField(
        required=False,
        label="Estado",
        widget=forms.Select(attrs={"class": "c-input"}),
        choices=[
            ("", "Todos"),
            ("true", "Activa"),
            ("false", "Inactiva"),
        ],
    )
    con_coordenadas = forms.ChoiceField(
        required=False,
        label="Coordenadas",
        widget=forms.Select(attrs={"class": "c-input"}),
        choices=[
            ("", "Todas"),
            ("true", "Con coordenadas"),
            ("false", "Sin coordenadas"),
        ],
    )

    def __init__(self, *args, usuario=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.usuario = usuario
        # Las opciones de red se cargan dinámicamente desde el catálogo
        # compartido y los intentos visibles para el usuario.
        self.fields["red"].choices = [("", "Todas")] + _opciones_red(
            usuario=self.usuario
        )

    def filtrar_queryset(self, queryset):
        """Aplica los filtros del formulario a un QuerySet de Estacion.

        Solo se aplican los filtros que hayan sido rellenados y superen
        la validación del formulario.
        """
        if not self.is_valid():
            return queryset

        red = self.cleaned_data.get("red")
        codigo = self.cleaned_data.get("codigo")
        nombre = self.cleaned_data.get("nombre")
        activa = self.cleaned_data.get("activa")
        con_coordenadas = self.cleaned_data.get("con_coordenadas")

        if red:
            queryset = queryset.filter(red=red)
        if codigo:
            queryset = queryset.filter(codigo__icontains=codigo)
        if nombre:
            queryset = queryset.filter(nombre__icontains=nombre)
        if activa == "true":
            queryset = queryset.filter(activa=True)
        elif activa == "false":
            queryset = queryset.filter(activa=False)
        if con_coordenadas == "true":
            queryset = queryset.filter(
                latitud__isnull=False, longitud__isnull=False
            )
        elif con_coordenadas == "false":
            queryset = queryset.filter(
                latitud__isnull=True, longitud__isnull=True
            )

        return queryset
