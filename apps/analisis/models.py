from decimal import Decimal

from django.conf import settings
from django.core.exceptions import ValidationError
from django.db import models
from django.db.models import Q
from django.db.models.functions import Trim


# Campos técnicos que son inmutables tras la creación del registro.
CAMPOS_TECNICOS_INMUTABLES = frozenset(
    {
        "nombre",
        "version",
        "umbral",
        "configuracion",
        "pesos_hash",
        "pesos_ruta",
        "input_shape",
    }
)


def _normalizar_para_comparacion(valor):
    """Normaliza un valor para comparación segura.

    Convierte Decimal y float a su forma normalizada para evitar
    falsos positivos al comparar valores leídos de PostgreSQL con
    valores en memoria, que pueden ser de tipos diferentes
    (Decimal vs float) o tener representaciones con precisión distinta.
    """
    if isinstance(valor, Decimal):
        return str(valor.normalize())
    if isinstance(valor, float):
        return repr(valor)
    return valor


def _valores_diferentes(valor_original, valor_actual):
    """Compara dos valores de forma segura para detectar cambios reales.

    Maneja correctamente tipos como Decimal (posibles diferencias de
    representación al leer de PostgreSQL) y dict/list (JSONField).
    Devuelve True si los valores son diferentes, False en caso contrario.
    """
    if valor_original is None and valor_actual is None:
        return False
    if valor_original is None or valor_actual is None:
        return True
    original_normalizado = _normalizar_para_comparacion(valor_original)
    actual_normalizado = _normalizar_para_comparacion(valor_actual)
    try:
        return original_normalizado != actual_normalizado
    except Exception:
        return str(original_normalizado) != str(actual_normalizado)


class ModeloIAQuerySet(models.QuerySet):
    """QuerySet que impide modificaciones de campos técnicos vía update y bulk_update."""

    def update(self, **kwargs):
        """Rechaza update() si intenta modificar campos técnicos inmutables."""
        campos_modificados = set(kwargs.keys()) & CAMPOS_TECNICOS_INMUTABLES
        if campos_modificados:
            raise ValidationError(
                "No se pueden modificar campos técnicos inmutables mediante "
                f"QuerySet.update(): {', '.join(sorted(campos_modificados))}"
            )
        return super().update(**kwargs)

    def bulk_update(self, objs, fields, batch_size=None):
        """Rechaza bulk_update si intenta modificar campos técnicos inmutables."""
        campos_modificados = set(fields) & CAMPOS_TECNICOS_INMUTABLES
        if campos_modificados:
            raise ValidationError(
                "No se pueden modificar campos técnicos inmutables mediante "
                f"bulk_update: {', '.join(sorted(campos_modificados))}"
            )
        return super().bulk_update(objs, fields, batch_size=batch_size)


class ModeloIAManager(models.Manager):
    """Manager que expone ModeloIAQuerySet."""

    def get_queryset(self):
        return ModeloIAQuerySet(self.model, using=self._db)


class ModeloIA(models.Model):
    """Modelo de inteligencia artificial disponible para inferencia.

    Registra los metadatos técnicos de un modelo de IA (nombre, versión,
    umbral, configuración, pesos y forma de entrada). Los datos técnicos
    se consideran inmutables a nivel de aplicación: una vez creado el
    registro, no deben modificarse sus campos técnicos.

    La inmutabilidad se protege a nivel de aplicación:

    * ``editable=False`` en los campos técnicos (protección de formularios/admin).
    * ``ModeloIA.save()`` rechaza cambios en campos técnicos de registros existentes.
    * ``ModeloIA.objects.update()`` rechaza cambios en campos técnicos.
    * ``ModeloIA.objects.bulk_update()`` rechaza cambios en campos técnicos.

    Esta protección no cubre escrituras directas en la base de datos (SQL)
    ni triggers de PostgreSQL, que quedan fuera del alcance del ORM de Django.

    Las longitudes de ``nombre`` (max_length=100) y ``version``
    (max_length=50) son aprobadas por el propietario para este bloque.
    """

    nombre = models.CharField(
        "nombre",
        max_length=100,
        editable=False,
        help_text="Nombre del modelo de IA (ej. CNN_V1).",
    )
    version = models.CharField(
        "versión",
        max_length=50,
        editable=False,
        help_text="Versión del modelo de IA.",
    )
    umbral = models.DecimalField(
        "umbral",
        max_digits=20,
        decimal_places=16,
        editable=False,
        help_text="Umbral de clasificación del modelo.",
    )
    configuracion = models.JSONField(
        "configuración",
        null=True,
        blank=True,
        editable=False,
        help_text="Configuración adicional del modelo en formato JSON.",
    )
    pesos_hash = models.CharField(
        "hash de pesos",
        max_length=64,
        null=True,
        blank=True,
        editable=False,
        help_text="Hash SHA-256 del archivo de pesos.",
    )
    pesos_ruta = models.CharField(
        "ruta de pesos",
        max_length=500,
        null=True,
        blank=True,
        editable=False,
        help_text="Ruta al archivo de pesos del modelo.",
    )
    input_shape = models.CharField(
        "forma de entrada",
        max_length=50,
        null=True,
        blank=True,
        editable=False,
        help_text="Forma esperada de la entrada del modelo (ej. (3000, 3)).",
    )
    activo = models.BooleanField(
        "activo",
        help_text="Indica si el modelo está disponible para uso en inferencia. "
        "Requiere valor explícito; no tiene valor predeterminado aprobado.",
    )
    creado_en = models.DateTimeField(
        "creado en",
        auto_now_add=True,
        help_text="Momento de creación del registro.",
    )
    actualizado_en = models.DateTimeField(
        "actualizado en",
        auto_now=True,
        help_text="Momento de última actualización del registro.",
    )

    objects = ModeloIAManager()

    class Meta:
        constraints = [
            models.UniqueConstraint(
                fields=["nombre", "version"],
                name="analisis_modeloia_nombre_version_unique",
            ),
        ]

    def __str__(self):
        return f"{self.nombre} v{self.version}"

    def save(self, *args, **kwargs):
        """Guarda el registro rechazando cambios en campos técnicos inmutables.

        Si el registro ya existe en la base de datos (no es una instancia
        nueva según ``_state.adding``), se compara contra la versión
        almacenada y se rechaza cualquier cambio en los campos técnicos
        inmutables.

        Los campos diferidos mediante ``only()`` o ``defer()`` que no hayan
        sido asignados explícitamente se omiten de la comprobación, para
        evitar falsos positivos. Si un campo diferido se asignó explícitamente,
        Django lo elimina de los campos diferidos y queda sujeto a comprobación.

        El campo ``activo`` puede modificarse libremente.
        """
        # Usar _state.adding para distinguir instancias nuevas de persistidas.
        # Una instancia con pk asignada pero _state.adding=True es una creación
        # nueva (no existe aún en BD), por lo que no hay inmutabilidad que
        # verificar.
        if not self._state.adding:
            # Una instancia previamente persistida cuyo registro fue eliminado
            # no puede recrearse con save(): Django intentaría un INSERT con
            # la PK antigua, lo cual fallaría por unicidad de PK. Rechazamos
            # explícitamente antes de llegar a ese punto.
            try:
                original = ModeloIA.objects.get(pk=self.pk)
            except ModeloIA.DoesNotExist:
                raise ValidationError(
                    "No se puede guardar un registro previamente persistido "
                    f"que ya no existe en la base de datos (pk={self.pk}). "
                    "El registro fue eliminado y no puede recrearse mediante "
                    "save()."
                )
            else:
                campos_diferidos = self.get_deferred_fields()
                campos_cambiados = []
                for campo in CAMPOS_TECNICOS_INMUTABLES:
                    # Saltar campos diferidos que no se hayan asignado
                    # explícitamente: su valor en memoria es None (valor
                    # por defecto del campo) y no refleja el valor real de
                    # la base de datos.
                    if campo in campos_diferidos:
                        continue
                    valor_original = getattr(original, campo)
                    valor_actual = getattr(self, campo)
                    if _valores_diferentes(valor_original, valor_actual):
                        campos_cambiados.append(campo)
                if campos_cambiados:
                    raise ValidationError(
                        "No se pueden modificar campos técnicos inmutables "
                        f"después de la creación: {', '.join(sorted(campos_cambiados))}"
                    )
        super().save(*args, **kwargs)


# Validador de hash SHA-256: exactamente 64 caracteres hexadecimales en minúsculas.
import re

_PATRON_SHA256 = re.compile(r"^[0-9a-f]{64}$")


def _validar_sha256(valor: str) -> None:
    """Valida que el valor sea un SHA-256 en minúsculas (64 caracteres hex)."""
    if not isinstance(valor, str) or _PATRON_SHA256.fullmatch(valor) is None:
        raise ValidationError(
            f"Valor no es un hash SHA-256 válido: {valor!r}"
        )


class RegistroSeismico(models.Model):
    """Registro de una adquisición sísmica exitosa y validada.

    Representa exclusivamente un intento de adquisición que ha sido
    completado con éxito: validación de MiniSEED, selección de ventana,
    generación de NPY y publicación atómica del archivo.

    No sustituye ni absorbe IntentoAdquisicion. Los rechazos y fallos
    permanecen exclusivamente en IntentoAdquisicion.

    Los datos de la solicitud original (red, código, canal, ubicación,
    inicio y fin solicitados, estación, usuario) se consultan mediante
    la relación uno a uno con IntentoAdquisicion y no se duplican aquí.
    """

    intento_adquisicion = models.OneToOneField(
        "adquisicion.IntentoAdquisicion",
        verbose_name="intento de adquisición",
        on_delete=models.PROTECT,
        help_text="Intento de adquisición exitoso del cual se deriva este registro.",
    )

    inicio_ventana_ns = models.BigIntegerField(
        "inicio de ventana (ns)",
        help_text="Instante absoluto UTC de la primera muestra de la ventana, en nanosegundos desde el epoch Unix.",
    )
    fin_ventana_ns = models.BigIntegerField(
        "fin de ventana (ns)",
        help_text="Instante absoluto UTC de la última muestra de la ventana, en nanosegundos desde el epoch Unix.",
    )
    pico_ventana_ns = models.BigIntegerField(
        "pico de ventana (ns)",
        help_text="Instante absoluto UTC del pico de amplitud combinada, en nanosegundos desde el epoch Unix.",
    )
    npts = models.PositiveIntegerField(
        "número de muestras",
        help_text="Número de muestras en la ventana (ej. 3000).",
    )
    fs = models.DecimalField(
        "frecuencia de muestreo (Hz)",
        max_digits=6,
        decimal_places=2,
        help_text="Frecuencia de muestreo en Hz (ej. 100.00).",
    )
    canales_orden = models.JSONField(
        "orden de canales",
        help_text="Lista ordenada de códigos de canal originales (ej. [\"HHZ\", \"HHN\", \"HHE\"]).",
    )
    ruta_archivo = models.CharField(
        "ruta de archivo",
        max_length=500,
        help_text="Ruta relativa segura al archivo NPY publicado.",
    )
    sha256_tensor = models.CharField(
        "SHA-256 tensor",
        max_length=64,
        help_text="Hash SHA-256 del contenido del tensor (sin cabecera NPY).",
    )
    sha256_npy = models.CharField(
        "SHA-256 NPY",
        max_length=64,
        help_text="Hash SHA-256 del archivo NPY completo (incluyendo cabecera).",
    )
    tamano_bytes = models.PositiveBigIntegerField(
        "tamaño en bytes",
        help_text="Tamaño del archivo publicado en bytes.",
    )
    creado_en = models.DateTimeField(
        "creado en",
        auto_now_add=True,
        help_text="Momento de creación del registro.",
    )
    actualizado_en = models.DateTimeField(
        "actualizado en",
        auto_now=True,
        help_text="Momento de última actualización del registro.",
    )

    class Meta:
        constraints = [
            models.CheckConstraint(
                condition=Q(inicio_ventana_ns__lte=models.F("pico_ventana_ns")),
                name="registroseismico_inicio_antes_pico",
            ),
            models.CheckConstraint(
                condition=Q(pico_ventana_ns__lte=models.F("fin_ventana_ns")),
                name="registroseismico_pico_antes_fin",
            ),
            models.CheckConstraint(
                condition=Q(npts__gt=0),
                name="registroseismico_npts_positivo",
            ),
            models.CheckConstraint(
                condition=Q(fs__gt=0),
                name="registroseismico_fs_positivo",
            ),
            models.CheckConstraint(
                condition=Q(sha256_tensor__regex=r"^[0-9a-f]{64}$"),
                name="registroseison_sha256_tensor_valido",
            ),
            models.CheckConstraint(
                condition=Q(sha256_npy__regex=r"^[0-9a-f]{64}$"),
                name="registroseismico_sha256_npy_valido",
            ),
            models.CheckConstraint(
                condition=~Q(ruta_archivo=""),
                name="registroseismico_ruta_no_vacia",
            ),
            models.CheckConstraint(
                condition=Q(ruta_archivo__isnull=False),
                name="registroseismico_ruta_no_nula",
            ),
            models.CheckConstraint(
                condition=Q(tamano_bytes__gte=0),
                name="registroseismico_tamano_no_negativo",
            ),
        ]

    def __str__(self):
        return f"{self.intento_adquisicion.red} - {self.intento_adquisicion.codigo} ({self.intento_adquisicion.estado})"

    def clean(self):
        """Validación de modelo: verifica orden temporal y formato de hashes.

        Nota: Django no ejecuta full_clean() automáticamente en save(),
        por lo que esta validación solo aplica cuando se llama explícitamente.
        La garantía real de integridad corresponde a las restricciones de
        base de datos definidas en Meta.constraints.
        """
        super().clean()

        # Validar orden temporal: inicio <= pico <= fin
        if self.inicio_ventana_ns is not None and self.pico_ventana_ns is not None:
            if self.inicio_ventana_ns > self.pico_ventana_ns:
                raise ValidationError(
                    {
                        "pico_ventana_ns": (
                            "El pico no puede ser anterior al inicio de la ventana."
                        )
                    }
                )
        if self.pico_ventana_ns is not None and self.fin_ventana_ns is not None:
            if self.pico_ventana_ns > self.fin_ventana_ns:
                raise ValidationError(
                    {
                        "fin_ventana_ns": (
                            "El fin de ventana no puede ser anterior al pico."
                        )
                    }
                )

        # Validar formato de hashes
        _validar_sha256(self.sha256_tensor)
        _validar_sha256(self.sha256_npy)


# ---------------------------------------------------------------------------
# Nuevos conjuntos de campos inmutables para Bloque 3.5
# ---------------------------------------------------------------------------

CAMPOS_ANALISIS_INMUTABLES = frozenset(
    {
        "registro_seismico",
        "modelo_ia",
        "score",
        "umbral_usado",
        "clase",
        "resultado_json",
        "fecha",
        "estado",
    }
)

CAMPOS_TENSOR_INMUTABLES = frozenset(
    {
        "analisis",
        "ruta_archivo",
        "sha256_tensor",
        "sha256_npy",
        "forma",
        "dtype",
        "canales_orden",
        "creado_en",
    }
)


class AnalisisQuerySet(models.QuerySet):
    """QuerySet que impide modificaciones de campos inmutables vía update y bulk_update."""

    def update(self, **kwargs):
        """Rechaza update() si intenta modificar campos inmutables.

        ``usuario`` no forma parte de ``CAMPOS_ANALISIS_INMUTABLES``, por lo que
        una actualización que solo modifique ``usuario`` (incluida la cascada
        ``SET_NULL`` al eliminar el usuario) no es rechazada.
        """
        campos_modificados = set(kwargs.keys()) & CAMPOS_ANALISIS_INMUTABLES
        if campos_modificados:
            raise ValidationError(
                "No se pueden modificar campos inmutables mediante "
                f"QuerySet.update(): {', '.join(sorted(campos_modificados))}"
            )
        return super().update(**kwargs)

    def bulk_update(self, objs, fields, batch_size=None):
        """Rechaza bulk_update si intenta modificar campos inmutables."""
        campos_modificados = set(fields) & CAMPOS_ANALISIS_INMUTABLES
        if campos_modificados:
            raise ValidationError(
                "No se pueden modificar campos inmutables mediante "
                f"bulk_update: {', '.join(sorted(campos_modificados))}"
            )
        return super().bulk_update(objs, fields, batch_size=batch_size)


class AnalisisManager(models.Manager):
    """Manager que expone AnalisisQuerySet."""

    def get_queryset(self):
        return AnalisisQuerySet(self.model, using=self._db)


class TensorEntradaCNNQuerySet(models.QuerySet):
    """QuerySet que impide modificaciones de campos inmutables vía update y bulk_update."""

    def update(self, **kwargs):
        """Rechaza update() si intenta modificar campos inmutables."""
        campos_modificados = set(kwargs.keys()) & CAMPOS_TENSOR_INMUTABLES
        if campos_modificados:
            raise ValidationError(
                "No se pueden modificar campos inmutables mediante "
                f"QuerySet.update(): {', '.join(sorted(campos_modificados))}"
            )
        return super().update(**kwargs)

    def bulk_update(self, objs, fields, batch_size=None):
        """Rechaza bulk_update si intenta modificar campos inmutables."""
        campos_modificados = set(fields) & CAMPOS_TENSOR_INMUTABLES
        if campos_modificados:
            raise ValidationError(
                "No se pueden modificar campos inmutables mediante "
                f"bulk_update: {', '.join(sorted(campos_modificados))}"
            )
        return super().bulk_update(objs, fields, batch_size=batch_size)


class TensorEntradaCNNManager(models.Manager):
    """Manager que expone TensorEntradaCNNQuerySet."""

    def get_queryset(self):
        return TensorEntradaCNNQuerySet(self.model, using=self._db)


class Analisis(models.Model):
    """Resultado de una inferencia CNN V1 sobre un registro sísmico.

    Cada análisis está asociado a un ``RegistroSeismico`` (FK obligatoria con
    ``PROTECT``) y a un ``ModeloIA`` (FK obligatoria con ``PROTECT``).
    El usuario es opcional (FK con ``SET_NULL``) y no es un campo inmutable.
    Todos los demás campos son inmutables tras la creación.
    """

    ESTADO_COMPLETADO = "completado"
    ESTADO_FALLIDO = "fallido"
    ESTADO_CANCELADO = "cancelado"
    ESTADOS = (
        (ESTADO_COMPLETADO, "Completado"),
        (ESTADO_FALLIDO, "Fallido"),
        (ESTADO_CANCELADO, "Cancelado"),
    )

    CLASE_SISMO = "SISMO"
    CLASE_RUIDO = "RUIDO"
    CLASES = (
        (CLASE_SISMO, "Sismo"),
        (CLASE_RUIDO, "Ruido"),
    )

    registro_seismico = models.ForeignKey(
        "RegistroSeismico",
        verbose_name="registro sísmico",
        on_delete=models.PROTECT,
        help_text="Registro sísmico exitoso del cual se deriva este análisis.",
    )
    modelo_ia = models.ForeignKey(
        "ModeloIA",
        verbose_name="modelo de IA",
        on_delete=models.PROTECT,
        help_text="Modelo de IA utilizado en la inferencia.",
    )
    usuario = models.ForeignKey(
        settings.AUTH_USER_MODEL,
        verbose_name="usuario",
        null=True,
        blank=True,
        on_delete=models.SET_NULL,
        help_text="Usuario que solicitó el análisis (opcional). No es inmutable.",
    )
    score = models.DecimalField(
        "score",
        max_digits=20,
        decimal_places=16,
        null=True,
        blank=True,
        help_text="Score de inferencia (sigmoide, rango [0,1] cuando está presente).",
    )
    umbral_usado = models.DecimalField(
        "umbral usado",
        max_digits=20,
        decimal_places=16,
        null=True,
        blank=True,
        help_text="Umbral aplicado en la inferencia.",
    )
    clase = models.CharField(
        "clase",
        max_length=20,
        null=True,
        blank=True,
        choices=CLASES,
        help_text="SISMO o RUIDO.",
    )
    estado = models.CharField(
        "estado",
        max_length=20,
        choices=ESTADOS,
        help_text="completado, fallido o cancelado.",
    )
    resultado_json = models.JSONField(
        "resultado JSON",
        null=True,
        blank=True,
        help_text="Metadatos adicionales de la inferencia (score_calibrado, advertencia_score, etc.).",
    )
    fecha = models.DateTimeField(
        "fecha",
        auto_now_add=True,
        help_text="Momento de creación del análisis.",
    )

    objects = AnalisisManager()

    class Meta:
        constraints = [
            models.CheckConstraint(
                condition=Q(estado__in=["completado", "fallido", "cancelado"]),
                name="analisis_estado_valido",
            ),
            models.CheckConstraint(
                condition=Q(score__isnull=True) | (Q(score__gte=0) & Q(score__lte=1)),
                name="analisis_score_rango",
            ),
            models.CheckConstraint(
                condition=Q(umbral_usado__isnull=True)
                | (Q(umbral_usado__gte=0) & Q(umbral_usado__lte=1)),
                name="analisis_umbral_usado_rango",
            ),
            models.CheckConstraint(
                condition=Q(clase__isnull=True) | Q(clase__in=["SISMO", "RUIDO"]),
                name="analisis_clase_valida",
            ),
            models.CheckConstraint(
                condition=~Q(estado="completado")
                | (
                    Q(score__isnull=False)
                    & Q(umbral_usado__isnull=False)
                    & Q(clase__isnull=False)
                ),
                name="analisis_estado_coherente_resultado",
            ),
        ]

    def __str__(self):
        return f"Analisis {self.pk} - {self.estado}"

    def save(self, *args, **kwargs):
        """Guarda el registro rechazando cambios en campos inmutables.

        Si el registro ya existe (``_state.adding = False``), se compara
        contra la versión almacenada y se rechaza cualquier cambio en los
        campos inmutables de ``CAMPOS_ANALISIS_INMUTABLES``.

        ``usuario`` no forma parte del conjunto inmutable, por lo que su
        modificación (incluida la cascada ``SET_NULL`` al eliminar el
        usuario) no es rechazada.
        """
        if not self._state.adding:
            try:
                original = Analisis.objects.get(pk=self.pk)
            except Analisis.DoesNotExist:
                raise ValidationError(
                    "No se puede guardar un registro previamente persistido "
                    f"que ya no existe en la base de datos (pk={self.pk}). "
                    "El registro fue eliminado y no puede recrearse mediante "
                    "save()."
                )
            else:
                campos_diferidos = self.get_deferred_fields()
                campos_cambiados = []
                for campo in CAMPOS_ANALISIS_INMUTABLES:
                    if campo in campos_diferidos:
                        continue
                    valor_original = getattr(original, campo)
                    valor_actual = getattr(self, campo)
                    if _valores_diferentes(valor_original, valor_actual):
                        campos_cambiados.append(campo)
                if campos_cambiados:
                    raise ValidationError(
                        "No se pueden modificar campos inmutables después de "
                        f"la creación: {', '.join(sorted(campos_cambiados))}"
                    )
        super().save(*args, **kwargs)


class TensorEntradaCNN(models.Model):
    """Metadatos del tensor de entrada NPY utilizado en una inferencia.

    Almacena referencias y metadatos del tensor NPY. No duplica los bytes
    del archivo. Tiene una relación OneToOne con ``Analisis`` (PROTECT).
    Todos sus campos son inmutables tras la creación.
    """

    analisis = models.OneToOneField(
        "Analisis",
        verbose_name="análisis",
        on_delete=models.PROTECT,
        help_text="Análisis al que pertenece este tensor de entrada.",
    )
    ruta_archivo = models.CharField(
        "ruta de archivo",
        max_length=500,
        help_text="Ruta relativa segura al archivo NPY del tensor.",
    )
    sha256_tensor = models.CharField(
        "SHA-256 tensor",
        max_length=64,
        help_text="Hash SHA-256 del contenido del tensor (sin cabecera NPY).",
    )
    sha256_npy = models.CharField(
        "SHA-256 NPY",
        max_length=64,
        help_text="Hash SHA-256 del archivo NPY completo (incluyendo cabecera).",
    )
    forma = models.JSONField(
        "forma",
        help_text="Forma del tensor (ej. [3000, 3]).",
    )
    dtype = models.CharField(
        "tipo de dato",
        max_length=20,
        help_text="Tipo de dato del tensor. Valor contractual exacto: \"<f4\".",
    )
    canales_orden = models.JSONField(
        "orden de canales",
        help_text="Orden de canales (ej. [\"HHZ\", \"HHN\", \"HHE\"]).",
    )
    creado_en = models.DateTimeField(
        "creado en",
        auto_now_add=True,
        help_text="Momento de creación del registro.",
    )

    objects = TensorEntradaCNNManager()

    class Meta:
        constraints = [
            models.CheckConstraint(
                condition=Q(sha256_tensor__regex=r"^[0-9a-f]{64}$"),
                name="tensorentradacnn_sha256_tensor_valido",
            ),
            models.CheckConstraint(
                condition=Q(sha256_npy__regex=r"^[0-9a-f]{64}$"),
                name="tensorentradacnn_sha256_npy_valido",
            ),
            models.CheckConstraint(
                condition=~Q(ruta_archivo=""),
                name="tensorentradacnn_ruta_no_vacia",
            ),
        ]

    def __str__(self):
        return f"TensorEntradaCNN {self.pk} - {self.dtype}"

    def save(self, *args, **kwargs):
        """Guarda el registro rechazando cambios en campos inmutables.

        Si el registro ya existe (``_state.adding = False``), se compara
        contra la versión almacenada y se rechaza cualquier cambio en los
        campos inmutables de ``CAMPOS_TENSOR_INMUTABLES``.
        """
        if not self._state.adding:
            try:
                original = TensorEntradaCNN.objects.get(pk=self.pk)
            except TensorEntradaCNN.DoesNotExist:
                raise ValidationError(
                    "No se puede guardar un registro previamente persistido "
                    f"que ya no existe en la base de datos (pk={self.pk}). "
                    "El registro fue eliminado y no puede recrearse mediante "
                    "save()."
                )
            else:
                campos_diferidos = self.get_deferred_fields()
                campos_cambiados = []
                for campo in CAMPOS_TENSOR_INMUTABLES:
                    if campo in campos_diferidos:
                        continue
                    valor_original = getattr(original, campo)
                    valor_actual = getattr(self, campo)
                    if _valores_diferentes(valor_original, valor_actual):
                        campos_cambiados.append(campo)
                if campos_cambiados:
                    raise ValidationError(
                        "No se pueden modificar campos inmutables después de "
                        f"la creación: {', '.join(sorted(campos_cambiados))}"
                    )
        super().save(*args, **kwargs)
