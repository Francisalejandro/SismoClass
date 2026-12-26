from django.db import models
from django.db.models import Q
from django.db.models.functions import Trim


class Estacion(models.Model):
    """Estación sísmica del catálogo.

    Identifica una estación por su red y código, conservando exactamente
    los valores originales sin normalización automática (sin ``upper()``,
    ``lower()`` ni ``strip()`` silencioso en ``save()``).
    """

    red = models.CharField(
        "red",
        max_length=10,
        help_text="Código de red FDSN (ej. CW).",
    )
    codigo = models.CharField(
        "código",
        max_length=50,
        help_text="Código de estación FDSN (ej. GTBY).",
    )
    nombre = models.CharField(
        "nombre",
        max_length=200,
        null=True,
        blank=True,
        help_text="Nombre descriptivo de la estación, cuando esté disponible.",
    )
    latitud = models.DecimalField(
        "latitud",
        max_digits=9,
        decimal_places=6,
        null=True,
        blank=True,
        help_text="Latitud en grados decimales.",
    )
    longitud = models.DecimalField(
        "longitud",
        max_digits=9,
        decimal_places=6,
        null=True,
        blank=True,
        help_text="Longitud en grados decimales.",
    )
    elevacion = models.DecimalField(
        "elevación",
        max_digits=7,
        decimal_places=2,
        null=True,
        blank=True,
        help_text="Elevación en metros sobre el nivel del mar.",
    )
    activa = models.BooleanField(
        "activa",
        default=True,
        help_text="Estado operativo de la estación.",
    )
    fecha_alta = models.DateTimeField(
        "fecha de alta",
        auto_now_add=True,
        help_text="Momento de creación del registro.",
    )
    fecha_actualizacion = models.DateTimeField(
        "fecha de actualización",
        auto_now=True,
        help_text="Momento de última actualización del registro.",
    )

    class Meta:
        constraints = [
            models.UniqueConstraint(
                fields=["red", "codigo"],
                name="catalogo_estacion_red_codigo_unique",
            ),
            models.CheckConstraint(
                condition=~Q(red=""),
                name="catalogo_estacion_red_no_vacio",
            ),
            models.CheckConstraint(
                condition=~Q(codigo=""),
                name="catalogo_estacion_codigo_no_vacio",
            ),
            models.CheckConstraint(
                condition=Q(red=Trim("red")),
                name="catalogo_estacion_red_sin_espacios_exteriores",
            ),
            models.CheckConstraint(
                condition=Q(codigo=Trim("codigo")),
                name="catalogo_estacion_codigo_sin_espacios_exteriores",
            ),
            models.CheckConstraint(
                condition=(
                    (Q(latitud__isnull=True) & Q(longitud__isnull=True))
                    | (
                        Q(latitud__isnull=False)
                        & Q(longitud__isnull=False)
                        & Q(latitud__gte=-90)
                        & Q(latitud__lte=90)
                        & Q(longitud__gte=-180)
                        & Q(longitud__lte=180)
                    )
                ),
                name="catalogo_estacion_coordenadas_consistentes",
            ),
        ]

    def __str__(self):
        return f"{self.red} - {self.codigo}"
