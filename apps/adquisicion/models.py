from django.db import models
from django.db.models import Q
from django.db.models.functions import Trim


class IntentoAdquisicion(models.Model):
    """Intento de adquisición sísmica.

    Registra la persistencia de un intento de adquisición ejecutado a través
    de los servicios de adquisición de Fase 2. Conserva los identificadores
    originales de la solicitud sin normalización automática y una FK opcional
    a catalogo.Estacion.

    Los estados y transiciones son exclusivamente los aprobados para la Fase 3:
    creado -> en_adquisicion -> adquirido | rechazado | fallido.
    """

    class Estado(models.TextChoices):
        CREADO = "creado", "Creado"
        EN_ADQUISICION = "en_adquisicion", "En adquisición"
        ADQUIRIDO = "adquirido", "Adquirido"
        RECHAZADO = "rechazado", "Rechazado"
        FALLIDO = "fallido", "Fallido"

    red = models.CharField(
        "red",
        max_length=10,
        help_text="Código de red FDSN original de la solicitud.",
    )
    codigo = models.CharField(
        "código",
        max_length=50,
        help_text="Código de estación FDSN original de la solicitud.",
    )
    canal = models.CharField(
        "canal",
        max_length=10,
        help_text="Código de canal solicitado (ej. HHZ).",
    )
    ubicacion = models.CharField(
        "ubicación",
        max_length=10,
        default="00",
        help_text="Código de ubicación FDSN (por defecto '00').",
    )
    inicio_solicitado = models.DateTimeField(
        "inicio solicitado",
        help_text="Instante de inicio de la consulta FDSN.",
    )
    fin_solicitado = models.DateTimeField(
        "fin solicitado",
        help_text="Instante de fin de la consulta FDSN.",
    )
    estado = models.CharField(
        "estado",
        max_length=20,
        choices=Estado.choices,
        default=Estado.CREADO,
        help_text="Estado del intento en su ciclo de vida.",
    )
    etapa = models.CharField(
        "etapa",
        max_length=30,
        null=True,
        blank=True,
        help_text="Etapa donde se completó o falló el intento.",
    )
    codigo_rechazo = models.CharField(
        "código de rechazo",
        max_length=50,
        null=True,
        blank=True,
        help_text="Código de rechazo cuando el estado es 'rechazado'.",
    )
    motivo_rechazo = models.TextField(
        "motivo de rechazo",
        null=True,
        blank=True,
        help_text="Motivo detallado de rechazo cuando el estado es 'rechazado'.",
    )
    ruta_archivo = models.CharField(
        "ruta de archivo",
        max_length=500,
        null=True,
        blank=True,
        help_text="Ruta relativa segura del archivo publicado, cuando aplica.",
    )
    sha256_tensor = models.CharField(
        "SHA-256 tensor",
        max_length=64,
        null=True,
        blank=True,
        help_text="Hash SHA-256 del tensor, cuando está disponible.",
    )
    sha256_npy = models.CharField(
        "SHA-256 NPY",
        max_length=64,
        null=True,
        blank=True,
        help_text="Hash SHA-256 del archivo NPY, cuando está disponible.",
    )
    tamano_bytes = models.BigIntegerField(
        "tamaño en bytes",
        null=True,
        blank=True,
        help_text="Tamaño del archivo publicado en bytes, cuando aplica.",
    )
    creado_en = models.DateTimeField(
        "creado en",
        auto_now_add=True,
        help_text="Momento de creación del intento (Fase A).",
    )
    actualizado_en = models.DateTimeField(
        "actualizado en",
        auto_now=True,
        help_text="Momento de última actualización del intento.",
    )

    estacion = models.ForeignKey(
        "catalogo.Estacion",
        verbose_name="estación",
        null=True,
        blank=True,
        on_delete=models.SET_NULL,
        help_text="Estación del catálogo asociada, cuando pudo identificarse.",
    )
    usuario = models.ForeignKey(
        "cuentas.Usuario",
        verbose_name="usuario",
        null=True,
        blank=True,
        on_delete=models.SET_NULL,
        help_text="Usuario que solicitó la adquisición, cuando está identificado.",
    )

    class Meta:
        constraints = [
            models.CheckConstraint(
                condition=~Q(red=""),
                name="adquisicion_intento_red_no_vacio",
            ),
            models.CheckConstraint(
                condition=~Q(codigo=""),
                name="adquisicion_intento_codigo_no_vacio",
            ),
            models.CheckConstraint(
                condition=Q(red=Trim("red")),
                name="adquisicion_intento_red_sin_espacios_exteriores",
            ),
            models.CheckConstraint(
                condition=Q(codigo=Trim("codigo")),
                name="adquisicion_intento_codigo_sin_espacios_exteriores",
            ),
            models.CheckConstraint(
                condition=Q(estado__in=[
                    "creado",
                    "en_adquisicion",
                    "adquirido",
                    "rechazado",
                    "fallido",
                ]),
                name="adquisicion_intento_estado_valido",
            ),
            models.CheckConstraint(
                condition=Q(inicio_solicitado__lt=models.F("fin_solicitado")),
                name="adquisicion_intento_inicio_antes_fin",
            ),
            models.CheckConstraint(
                condition=(
                    (Q(estado="rechazado")
                     & Q(codigo_rechazo__isnull=False)
                     & ~Q(codigo_rechazo="")
                     & Q(motivo_rechazo__isnull=False)
                     & ~Q(motivo_rechazo=""))
                    | (
                        ~Q(estado="rechazado")
                        & Q(codigo_rechazo__isnull=True)
                        & Q(motivo_rechazo__isnull=True)
                    )
                ),
                name="adquisicion_intento_rechazo_coherente_estado",
            ),
            models.CheckConstraint(
                condition=Q(tamano_bytes__gte=0),
                name="adquisicion_intento_tamano_no_negativo",
            ),
        ]

    def __str__(self):
        return f"{self.red} - {self.codigo} ({self.estado})"
