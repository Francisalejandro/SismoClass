from django.conf import settings
from django.contrib.auth.models import AbstractUser, UserManager
from django.contrib.contenttypes.fields import GenericForeignKey
from django.contrib.contenttypes.models import ContentType
from django.core.exceptions import ValidationError
from django.db import models
from django.db.models import Manager, Q, QuerySet


class UsuarioManager(UserManager):
    """Manager que mantiene coherente el rol de los superusuarios."""

    def create_superuser(self, username, email=None, password=None, **extra_fields):
        extra_fields.setdefault("rol", self.model.Rol.ADMINISTRADOR)
        return super().create_superuser(username, email, password, **extra_fields)


class Usuario(AbstractUser):
    """Usuario local de SismoDetect.

    Se extiende ``AbstractUser`` para conservar la autenticación estándar de
    Django y añadir el rol funcional que utilizará la interfaz.
    """

    class Rol(models.TextChoices):
        ADMINISTRADOR = "administrador", "Administrador"
        USUARIO = "usuario", "Usuario"

    rol = models.CharField(
        "rol",
        max_length=20,
        choices=Rol.choices,
        default=Rol.USUARIO,
        help_text="Rol funcional dentro de SismoDetect.",
    )

    objects = UsuarioManager()

    class Meta:
        verbose_name = "usuario"
        verbose_name_plural = "usuarios"
        constraints = (
            # Los valores válidos deben coincidir con Usuario.Rol.choices.
            models.CheckConstraint(
                condition=Q(rol__in=["administrador", "usuario"]),
                name="cuentas_usuario_rol_valido",
            ),
            # Ningún superusuario puede quedar con un rol funcional distinto.
            models.CheckConstraint(
                condition=Q(is_superuser=False) | Q(rol="administrador"),
                name="cuentas_usuario_superusuario_administrador",
            ),
        )

    def __str__(self) -> str:
        return self.get_full_name() or self.username

    def save(self, *args, **kwargs):
        if self.is_superuser:
            self.rol = self.Rol.ADMINISTRADOR
            update_fields = kwargs.get("update_fields")
            if update_fields is not None:
                kwargs["update_fields"] = set(update_fields) | {"rol"}
        super().save(*args, **kwargs)

    @property
    def es_administrador(self) -> bool:
        return self.is_superuser or self.rol == self.Rol.ADMINISTRADOR


# ---------------------------------------------------------------------------
# Historial de operaciones — Bloque 3.6
# ---------------------------------------------------------------------------

# Campos inmutables tras la creación (incluye usuario: solo SET_NULL referencial
# puede modificarlo; cualquier modificación ordinaria se rechaza).
CAMPOS_HISTORIALOPERACION_INMUTABLES = frozenset(
    {
        "content_type",
        "object_id",
        "usuario",
        "accion",
        "detalle",
        "fecha",
    }
)


def _valores_diferentes_historial(valor_original, valor_actual):
    """Compara dos valores para detectar cambios reales en el historial.

    Maneja dict/list (JSONField) y tipos comunes de forma segura.
    """
    if valor_original is None and valor_actual is None:
        return False
    if valor_original is None or valor_actual is None:
        return True
    try:
        return valor_original != valor_actual
    except Exception:
        return str(valor_original) != str(valor_actual)


class HistorialOperacionQuerySet(QuerySet):
    """QuerySet que impide modificaciones y eliminaciones de registros históricos."""

    def update(self, **kwargs):
        """Rechaza update() sobre cualquier campo inmutable (incluye usuario).

        La cascada referencial SET_NULL del Collector de Django usa el
        _base_manager (QuerySet base, no esta subclase), por lo que no
        atraviesa esta proteccion y puede establecer usuario=None al borrar
        un usuario. Las modificaciones ordinarias por ORM quedan bloqueadas.
        """
        campos_inmutables = set(kwargs.keys()) & CAMPOS_HISTORIALOPERACION_INMUTABLES
        if campos_inmutables:
            raise ValidationError(
                "No se pueden modificar campos inmutables del historial de "
                f"operaciones mediante QuerySet.update(): "
                f"{', '.join(sorted(campos_inmutables))}"
            )
        return super().update(**kwargs)

    def bulk_update(self, objs, fields, batch_size=None):
        """Rechaza bulk_update sobre cualquier campo inmutable."""
        campos_inmutables = set(fields) & CAMPOS_HISTORIALOPERACION_INMUTABLES
        if campos_inmutables:
            raise ValidationError(
                "No se pueden modificar campos inmutables del historial de "
                f"operaciones mediante bulk_update: "
                f"{', '.join(sorted(campos_inmutables))}"
            )
        return super().bulk_update(objs, fields, batch_size=batch_size)

    def delete(self, using=None, keep_parents=False):
        """Rechaza cualquier eliminacion de registros de historial."""
        raise ValidationError(
            "No se pueden eliminar registros de historial de operaciones. "
            "El historial es append-only y su borrado fisico esta prohibido "
            "desde la aplicacion, incluso para superusuarios."
        )


class HistorialOperacionManager(Manager):
    """Manager que expone HistorialOperacionQuerySet."""

    def get_queryset(self):
        return HistorialOperacionQuerySet(self.model, using=self._db)


class HistorialOperacion(models.Model):
    """Registro de auditoria append-only de operaciones de negocio y admin.

    Relacion generica mediante ContentType, object_id y GenericForeignKey.
    No se añade GenericRelation a modelos de otros bloques (D10).
    La tabla es cuentas_historialoperacion y los registros se conservan
    permanentemente; el borrado fisico desde la aplicacion esta prohibido
    para cualquier rol (D4), incluido superusuario.
    """

    CREAR = "CREAR"
    MODIFICAR = "MODIFICAR"
    TRANSICION_ESTADO = "TRANSICION_ESTADO"
    RECHAZO = "RECHAZO"
    DENEGADO = "DENEGADO"
    INICIO_SESION = "INICIO_SESION"
    CIERRE_SESION = "CIERRE_SESION"

    ACCIONES = (
        (CREAR, "Crear"),
        (MODIFICAR, "Modificar"),
        (TRANSICION_ESTADO, "Transicion de estado"),
        (RECHAZO, "Rechazo"),
        (DENEGADO, "Denegado"),
        (INICIO_SESION, "Inicio de sesion"),
        (CIERRE_SESION, "Cierre de sesion"),
    )

    content_type = models.ForeignKey(
        ContentType,
        verbose_name="tipo de contenido",
        on_delete=models.PROTECT,
        help_text="Tipo de contenido del objeto auditado.",
    )
    object_id = models.CharField(
        "identificador del objeto",
        max_length=64,
        help_text="Identificador del objeto auditado (maximo 64 caracteres).",
    )
    objeto = GenericForeignKey("content_type", "object_id")
    usuario = models.ForeignKey(
        settings.AUTH_USER_MODEL,
        verbose_name="usuario",
        null=True,
        blank=True,
        on_delete=models.SET_NULL,
        help_text="Usuario que ejecuto la operacion (opcional).",
    )
    accion = models.CharField(
        "accion",
        max_length=50,
        choices=ACCIONES,
        help_text="Accion realizada (lista cerrada).",
    )
    detalle = models.JSONField(
        "detalle",
        null=True,
        blank=True,
        help_text="Metadatos de la operacion (sin secretos ni credenciales).",
    )
    fecha = models.DateTimeField(
        "fecha",
        auto_now_add=True,
        help_text="Momento del registro.",
    )

    objects = HistorialOperacionManager()

    class Meta:
        db_table = "cuentas_historialoperacion"
        verbose_name = "historial de operacion"
        verbose_name_plural = "historial de operaciones"
        constraints = [
            models.CheckConstraint(
                condition=Q(accion__in=[
                    "CREAR",
                    "MODIFICAR",
                    "TRANSICION_ESTADO",
                    "RECHAZO",
                    "DENEGADO",
                    "INICIO_SESION",
                    "CIERRE_SESION",
                ]),
                name="cuentas_historialoperacion_accion_valida",
            ),
        ]
        indexes = [
            models.Index(
                fields=["content_type", "object_id"],
                name="cuentas_histop_obj_idx",
            ),
            models.Index(
                fields=["fecha"],
                name="cuentas_histop_fecha_idx",
            ),
        ]

    def __str__(self):
        return f"HistorialOperacion {self.pk} - {self.accion} ({self.fecha})"

    def save(self, *args, **kwargs):
        """Guarda rechazando cualquier cambio en campos inmutables.

        usuario NO es modificable ordinariamente. La cascada SET_NULL
        referencial al borrar un usuario no atraviesa este metodo (el
        Collector usa _base_manager y QuerySet.base.update), por lo que no
        queda bloqueada.
        """
        if not self._state.adding:
            try:
                original = HistorialOperacion.objects.get(pk=self.pk)
            except HistorialOperacion.DoesNotExist:
                raise ValidationError(
                    "No se puede guardar un registro de historial previamente "
                    f"persistido que ya no existe en la base de datos "
                    f"(pk={self.pk})."
                )
            else:
                for campo in CAMPOS_HISTORIALOPERACION_INMUTABLES:
                    valor_original = getattr(original, campo)
                    valor_actual = getattr(self, campo)
                    if _valores_diferentes_historial(valor_original, valor_actual):
                        raise ValidationError(
                            "No se pueden modificar campos inmutables del "
                            f"historial de operaciones despues de la "
                            f"creacion: {campo}"
                        )
        super().save(*args, **kwargs)

    def delete(self, using=None, keep_parents=False):
        """Rechaza la eliminacion de cualquier registro de historial."""
        raise ValidationError(
            "No se pueden eliminar registros de historial de operaciones. "
            "El historial es append-only y su borrado fisico esta prohibido "
            "desde la aplicacion, incluso para superusuarios."
        )
