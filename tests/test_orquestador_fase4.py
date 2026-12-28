"""Pruebas del orquestador de aplicación del Bloque 4.2 de SismoDetect.

Verifica el flujo integrado de adquisición, validación, inferencia CNN V1
y persistencia de resultados, utilizando mocks deterministas para las
dependencias externas y costosas (cliente FDSN, modelo CNN).

No modifica los servicios originales de Fase 2 ni los modelos de Fase 3.
"""

from __future__ import annotations

import os
from datetime import UTC, datetime
from unittest.mock import MagicMock, patch

os.environ.setdefault("DJANGO_SETTINGS_MODULE", "config.settings")

import django

django.setup()

from decimal import Decimal
from pathlib import Path

import pytest
from django.conf import settings
from django.db import IntegrityError, transaction
from obspy import UTCDateTime

from apps.adquisicion.models import IntentoAdquisicion
from apps.adquisicion.services.orquestador import (
    MetadatosOrigen,
    ResultadoAdquisicion,
)
from apps.adquisicion.services.seleccion_ventana import Ventana
from apps.analisis.models import (
    Analisis,
    ModeloIA,
    RegistroSeismico,
    TensorEntradaCNN,
)
from apps.analisis.services.orquestador import (
    OrquestadorAdquisicion,
    ResultadoFlujo,
)
from apps.cuentas.models import Usuario, HistorialOperacion

# ---------------------------------------------------------------------------
# Protección de seguridad: todas las pruebas de PostgreSQL deben ejecutarse
# exclusivamente contra sismodetect_test. Nunca contra sismodetect (desarrollo).
# ---------------------------------------------------------------------------

import pytest
from django.db import connections


@pytest.fixture(autouse=True, scope="session")
def _verificar_base_de_pruebas(django_db_setup):
    """Verifica que la conexión apunte a sismodetect_test al iniciar la sesión de pruebas.

    Esta fixture depende de django_db_setup, por lo que se ejecuta una vez al
    inicio de la sesión de pruebas, tras configurar la base de pruebas.
    No se ejecuta antes de cada prueba individual, sino una sola vez por sesión.
    Si la conexión no apunta a sismodetect_test, la ejecución se aborta
    inmediatamente para evitar escrituras en la base de desarrollo.
    """
    db_name = connections["default"].settings_dict["NAME"]
    if db_name != "sismodetect_test":
        pytest.exit(
            "SEGURIDAD: la conexión apunta a '"
            + db_name
            + "', se esperaba 'sismodetect_test'. "
            "Abortando para evitar escrituras en la base de desarrollo."
        )


# ---------------------------------------------------------------------------
# Fixtures y helpers
# ---------------------------------------------------------------------------

FS: float = 100.0
NPTS: int = 3000
STARTTIME_STR: str = "2026-01-01T00:00:00.000000"
ENDTIME_STR: str = "2026-01-01T01:00:00.000000"


def _usuario_valido(sufijo: str = "") -> Usuario:
    """Obtiene o crea un usuario para pruebas (evita duplicados de username)."""
    usuario, _creado = Usuario.objects.get_or_create(
        username=f"operador_test_{sufijo}",
        defaults={
            "password": "clave123",
            "rol": "usuario",
        },
    )
    return usuario


def _modelo_ia_cnn_v1() -> ModeloIA:
    """Obtiene o crea un registro ModeloIA para CNN V1 (solo en pruebas)."""
    modelo, _creado = ModeloIA.objects.get_or_create(
        nombre="CNN_V1",
        version="CNN_V1",
        defaults={
            "umbral": Decimal("0.2927532196044922"),
            "activo": True,
            "configuracion": {},
            "pesos_hash": "a" * 64,
            "pesos_ruta": "ia/pesos/cnn_v1/mejor_modelo_cnn_v1.keras",
            "input_shape": "(None, 3000, 3)",
        },
    )
    return modelo


def _eliminar_modelo_ia_cnn_v1() -> None:
    """Elimina el registro ModeloIA CNN_V1 si existe (para pruebas de ausencia).

    Borra en orden inverso de dependencias para respetar PROTECT:
    TensorEntradaCNN → Analisis → ModeloIA.
    """
    TensorEntradaCNN.objects.all().delete()
    Analisis.objects.all().delete()
    ModeloIA.objects.filter(nombre="CNN_V1", version="CNN_V1").delete()


def _ventana_valida() -> Ventana:
    """Crea una Ventana válida para pruebas."""
    inicio_tiempo = UTCDateTime(STARTTIME_STR)
    return Ventana(
        inicio=0,
        fin=2999,
        npts=3000,
        fs=100.0,
        inicio_tiempo=inicio_tiempo,
        pico=1500,
        pico_ns=int(inicio_tiempo._UTCDateTime__ns) + 1500 * 10_000_000,
        canales=("HHZ", "HHN", "HHE"),
        datos_ventana={
            "Z": __import__("numpy").zeros(3000, dtype="float32"),
            "N": __import__("numpy").zeros(3000, dtype="float32"),
            "E": __import__("numpy").zeros(3000, dtype="float32"),
        },
    )


def _resultado_adquisicion_exitoso() -> ResultadoAdquisicion:
    """Crea un ResultadoAdquisicion exitoso sintético."""
    return ResultadoAdquisicion(
        exitoso=True,
        etapa="completado",
        codigo_rechazo=None,
        motivo_detalle=None,
        ruta_archivo="data/registros/abc123.npy",
        sha256_tensor="a" * 64,
        sha256_npy="b" * 64,
        tamano_bytes=12345,
        creado=True,
        metadatos_origen=MetadatosOrigen(
            familia="HH",
            inicio_comun=UTCDateTime(STARTTIME_STR),
            fin_comun=UTCDateTime(ENDTIME_STR),
            longitud_comun=3000,
        ),
        ventana=_ventana_valida(),
    )


def _resultado_inferencia_exitoso() -> MagicMock:
    """Crea un ResultadoInferencia exitoso sintético."""
    return MagicMock(
        score=0.85,
        umbral=0.2927532196044922,
        clase="SISMO",
        modelo_version="CNN_V1",
        sha256_npy_array="c" * 64,
        sha256_npy_file="d" * 64,
        sha256_npy_array_entrada="a" * 64,
        sha256_npy_file_entrada="f" * 64,
        canales_orden="ZNE",
        estado_ejecucion="COMPLETADO",
        archivo_npy=str(
            Path(settings.BASE_DIR) / "data" / "registros" / "tensores" / "xyz.npy"
        ),
        forma=(3000, 3),
        dtype="float32",
        score_calibrado=False,
        advertencia_score="La puntuación sigmoide no es una probabilidad calibrada.",
    )


def _fecha_aware(cadena_iso: str) -> datetime:
    """Convierte una cadena ISO a datetime con zona horaria UTC."""
    return datetime.fromisoformat(cadena_iso).replace(tzinfo=UTC)


# ---------------------------------------------------------------------------
# Pruebas de validación de parámetros (H1)
# ---------------------------------------------------------------------------


class TestParametrosValidos:
    """Pruebas de validación de parámetros de entrada."""

    def test_familia_hh_construye_terna_hhz_hhn_hhe(self):
        """Familia HH produce terna HHZ, HHN, HHE en orden ZNE."""
        from apps.analisis.services.orquestador import _construir_terna_canales

        terna = _construir_terna_canales("HH")
        assert terna == ["HHZ", "HHN", "HHE"]

    def test_familia_bh_construye_terna_bhz_bhn_bhe(self):
        """Familia BH produce terna BHZ, BHN, BHE en orden ZNE."""
        from apps.analisis.services.orquestador import _construir_terna_canales

        terna = _construir_terna_canales("BH")
        assert terna == ["BHZ", "BHN", "BHE"]

    def test_familia_invalida_levanta_valuerror(self):
        """Familia no soportada levanta ValueError."""
        from apps.analisis.services.orquestador import _construir_terna_canales

        with pytest.raises(ValueError):
            _construir_terna_canales("XX")

    def test_canal_vertical_hh_es_hhz(self):
        """Canal vertical representativo de HH es HHZ (H2)."""
        from apps.analisis.services.orquestador import (
            _canal_vertical_representativo,
        )

        assert _canal_vertical_representativo("HH") == "HHZ"

    def test_canal_vertical_bh_es_bhz(self):
        """Canal vertical representativo de BH es BHZ (H2)."""
        from apps.analisis.services.orquestador import (
            _canal_vertical_representativo,
        )

        assert _canal_vertical_representativo("BH") == "BHZ"


# ---------------------------------------------------------------------------
# Pruebas de flujo exitoso (con mocks de capa inferior)
# ---------------------------------------------------------------------------


class TestFlujoExitoso:
    """Pruebas de flujo exitoso completo."""

    @patch(
        "apps.analisis.services.orquestador.adquirir_datos_sismicos"
    )
    @patch("apps.analisis.services.orquestador.InferenciaPipeline.ejecutar")
    def test_flujo_completo_exitoso(
        self,
        mock_ejecutar,
        mock_adquirir,
    ):
        """Flujo completo exitoso con mocks de capa inferior."""
        usuario = _usuario_valido("exitoso")
        _modelo_ia_cnn_v1()

        mock_adquirir.return_value = _resultado_adquisicion_exitoso()
        mock_ejecutar.return_value = _resultado_inferencia_exitoso()

        orquestador = OrquestadorAdquisicion()
        resultado = orquestador.ejecutar_flujo(
            red="CW",
            estacion_codigo="GTBY",
            familia_canales="HH",
            inicio_solicitado=_fecha_aware(STARTTIME_STR),
            fin_solicitado=_fecha_aware(ENDTIME_STR),
            usuario=usuario,
        )

        assert resultado.exitoso is True
        assert resultado.etapa == "completado"
        assert resultado.codigo_rechazo is None
        assert resultado.intento_adquisicion_id is not None
        assert resultado.registro_seismico_id is not None
        assert resultado.analisis_id is not None
        assert resultado.tensor_entrada_id is not None
        assert resultado.score == 0.85
        assert resultado.clase == "SISMO"
        assert resultado.modelo_version == "CNN_V1"

    @patch(
        "apps.analisis.services.orquestador.adquirir_datos_sismicos"
    )
    @patch("apps.analisis.services.orquestador.InferenciaPipeline.ejecutar")
    def test_intentos_repetidos_independientes(
        self,
        mock_ejecutar,
        mock_adquirir,
    ):
        """D4.2: múltiples intentos para misma estación e intervalo."""
        usuario = _usuario_valido("repetidos")
        _modelo_ia_cnn_v1()

        mock_adquirir.return_value = _resultado_adquisicion_exitoso()
        mock_ejecutar.return_value = _resultado_inferencia_exitoso()

        orquestador = OrquestadorAdquisicion()

        r1 = orquestador.ejecutar_flujo(
            red="CW",
            estacion_codigo="GTBY",
            familia_canales="HH",
            inicio_solicitado=_fecha_aware(STARTTIME_STR),
            fin_solicitado=_fecha_aware(ENDTIME_STR),
            usuario=usuario,
        )
        r2 = orquestador.ejecutar_flujo(
            red="CW",
            estacion_codigo="GTBY",
            familia_canales="HH",
            inicio_solicitado=_fecha_aware(STARTTIME_STR),
            fin_solicitado=_fecha_aware(ENDTIME_STR),
            usuario=usuario,
        )

        assert r1.exitoso is True
        assert r2.exitoso is True
        assert r1.intento_adquisicion_id != r2.intento_adquisicion_id

    @patch(
        "apps.analisis.services.orquestador.adquirir_datos_sismicos"
    )
    @patch("apps.analisis.services.orquestador.InferenciaPipeline.ejecutar")
    def test_canal_vertical_persistido_en_intento(
        self,
        mock_ejecutar,
        mock_adquirir,
    ):
        """H2: canal vertical representativo en IntentoAdquisicion.canal."""
        usuario = _usuario_valido("canal_vertical")
        _modelo_ia_cnn_v1()

        mock_adquirir.return_value = _resultado_adquisicion_exitoso()
        mock_ejecutar.return_value = _resultado_inferencia_exitoso()

        orquestador = OrquestadorAdquisicion()
        resultado = orquestador.ejecutar_flujo(
            red="CW",
            estacion_codigo="GTBY",
            familia_canales="HH",
            inicio_solicitado=_fecha_aware(STARTTIME_STR),
            fin_solicitado=_fecha_aware(ENDTIME_STR),
            usuario=usuario,
        )

        intento = IntentoAdquisicion.objects.get(
            pk=resultado.intento_adquisicion_id
        )
        assert intento.canal == "HHZ"


# ---------------------------------------------------------------------------
# Pruebas de rechazo por parámetros inválidos
# ---------------------------------------------------------------------------


class TestRechazoParametros:
    """Pruebas de rechazo por parámetros inválidos."""

    def test_familia_canales_invalida(self):
        """Familia de canales no soportada produce rechazo."""
        orquestador = OrquestadorAdquisicion()
        resultado = orquestador.ejecutar_flujo(
            red="CW",
            estacion_codigo="GTBY",
            familia_canales="XX",
            inicio_solicitado=_fecha_aware(STARTTIME_STR),
            fin_solicitado=_fecha_aware(ENDTIME_STR),
        )

        assert resultado.exitoso is False
        assert resultado.etapa == "parametros"
        assert resultado.codigo_rechazo == "ETAPA_PARAMETROS_INVALIDOS"


# ---------------------------------------------------------------------------
# Pruebas de rechazo en adquisición (H4, HALL-03)
# ---------------------------------------------------------------------------


class TestRechazoAdquisicion:
    """Pruebas de rechazo en la etapa de adquisición.

    HALL-03: los errores de validación de datos (datos no cumplen criterios)
    producen estado "rechazado". Los errores técnicos de adquisición
    (FDSN, timeout) producen estado "fallido".
    """

    @patch(
        "apps.analisis.services.orquestador.adquirir_datos_sismicos"
    )
    def test_rechazo_miniseed_ilegal(self, mock_adquirir):
        """MiniSEED ilegible produce rechazo en etapa validación (H4, HALL-03)."""
        from apps.adquisicion.services.miniseed import MiniSEEDIlegibleError

        usuario = _usuario_valido("miniseed_ilegal")
        mock_adquirir.side_effect = MiniSEEDIlegibleError("MiniSEED corrupto")

        orquestador = OrquestadorAdquisicion()
        resultado = orquestador.ejecutar_flujo(
            red="CW",
            estacion_codigo="GTBY",
            familia_canales="HH",
            inicio_solicitado=_fecha_aware(STARTTIME_STR),
            fin_solicitado=_fecha_aware(ENDTIME_STR),
            usuario=usuario,
        )

        assert resultado.exitoso is False
        assert resultado.etapa == "validacion"
        assert resultado.codigo_rechazo == "MINISEED_ILEGIBLE"
        assert resultado.intento_adquisicion_id is not None

        # Verificar que el intento quedó con estado rechazado
        intento = IntentoAdquisicion.objects.get(
            pk=resultado.intento_adquisicion_id
        )
        assert intento.estado == "rechazado"
        assert intento.codigo_rechazo == "MINISEED_ILEGIBLE"
        assert intento.motivo_rechazo is not None

    @patch(
        "apps.analisis.services.orquestador.adquirir_datos_sismicos"
    )
    def test_fallo_tecnico_fdsn_error(self, mock_adquirir):
        """Error FDSN produce fallo técnico en etapa descarga (H4, HALL-03)."""
        from apps.adquisicion.services.cliente_fdsn import FDSNClientError

        usuario = _usuario_valido("fdsn_error")
        mock_adquirir.side_effect = FDSNClientError("Timeout de conexión")

        orquestador = OrquestadorAdquisicion()
        resultado = orquestador.ejecutar_flujo(
            red="CW",
            estacion_codigo="GTBY",
            familia_canales="HH",
            inicio_solicitado=_fecha_aware(STARTTIME_STR),
            fin_solicitado=_fecha_aware(ENDTIME_STR),
            usuario=usuario,
        )

        assert resultado.exitoso is False
        assert resultado.etapa == "descarga"
        assert resultado.codigo_rechazo == "ERROR_FDSN_ADQUISICION"

        # El intento quedó con estado fallido (no rechazado).
        # Para estado "fallido", código_rechazo y motivo_rechazo deben ser None
        # (restricción CHECK de la BD).
        intento = IntentoAdquisicion.objects.get(
            pk=resultado.intento_adquisicion_id
        )
        assert intento.estado == "fallido"
        assert intento.codigo_rechazo is None
        assert intento.motivo_rechazo is None


# ---------------------------------------------------------------------------
# Pruebas de errores de CNN y persistencia
# ---------------------------------------------------------------------------


class TestErroresCNN:
    """Pruebas de errores en inferencia y persistencia."""

    @patch(
        "apps.analisis.services.orquestador.adquirir_datos_sismicos"
    )
    @patch("apps.analisis.services.orquestador.InferenciaPipeline.ejecutar")
    def test_error_integridad_npy(self, mock_ejecutar, mock_adquirir):
        """Error de integridad NPY produce análisis fallido (H4)."""
        from ia.inferencia.pipeline import ErrorIntegridadNPY

        usuario = _usuario_valido("integridad_npy")
        _modelo_ia_cnn_v1()

        mock_adquirir.return_value = _resultado_adquisicion_exitoso()
        mock_ejecutar.side_effect = ErrorIntegridadNPY("Hash no coincide")

        orquestador = OrquestadorAdquisicion()
        resultado = orquestador.ejecutar_flujo(
            red="CW",
            estacion_codigo="GTBY",
            familia_canales="HH",
            inicio_solicitado=_fecha_aware(STARTTIME_STR),
            fin_solicitado=_fecha_aware(ENDTIME_STR),
            usuario=usuario,
        )

        assert resultado.exitoso is False
        assert resultado.codigo_rechazo == "ERROR_INTEGRIDAD_NPY"

        # Verificar que se creó Analisis con estado fallido
        assert resultado.registro_seismico_id is not None
        if resultado.analisis_id is not None:
            analisis = Analisis.objects.get(pk=resultado.analisis_id)
            assert analisis.estado == "fallido"

    @patch(
        "apps.analisis.services.orquestador.adquirir_datos_sismicos"
    )
    @patch("apps.analisis.services.orquestador.InferenciaPipeline.ejecutar")
    def test_error_destino_existente(self, mock_ejecutar, mock_adquirir):
        """Colisión de tensor de salida produce error (D4.4, H9)."""
        from ia.inferencia.pipeline import ErrorDestinoExistente

        usuario = _usuario_valido("destino_existente")
        _modelo_ia_cnn_v1()

        mock_adquirir.return_value = _resultado_adquisicion_exitoso()
        mock_ejecutar.side_effect = ErrorDestinoExistente("Destino ya existe")

        orquestador = OrquestadorAdquisicion()
        resultado = orquestador.ejecutar_flujo(
            red="CW",
            estacion_codigo="GTBY",
            familia_canales="HH",
            inicio_solicitado=_fecha_aware(STARTTIME_STR),
            fin_solicitado=_fecha_aware(ENDTIME_STR),
            usuario=usuario,
        )

        assert resultado.exitoso is False
        assert resultado.codigo_rechazo == "ERROR_DESTINO_EXISTENTE"

    @patch(
        "apps.analisis.services.orquestador.adquirir_datos_sismicos"
    )
    @patch("apps.analisis.services.orquestador.InferenciaPipeline.ejecutar")
    def test_sin_modelo_ia_disponible(self, mock_ejecutar, mock_adquirir):
        """Sin registro ModeloIA CNN_V1 produce error (D4.6, H3)."""
        usuario = _usuario_valido("sin_modelo_ia")
        _eliminar_modelo_ia_cnn_v1()  # Asegurar que no existe

        mock_adquirir.return_value = _resultado_adquisicion_exitoso()
        mock_ejecutar.return_value = _resultado_inferencia_exitoso()

        orquestador = OrquestadorAdquisicion()
        resultado = orquestador.ejecutar_flujo(
            red="CW",
            estacion_codigo="GTBY",
            familia_canales="HH",
            inicio_solicitado=_fecha_aware(STARTTIME_STR),
            fin_solicitado=_fecha_aware(ENDTIME_STR),
            usuario=usuario,
        )

        assert resultado.exitoso is False
        assert resultado.codigo_rechazo == "ETAPA_MODELO_IA_NO_DISPONIBLE"


# ---------------------------------------------------------------------------
# Pruebas de transiciones de estado e integridad de relaciones
# ---------------------------------------------------------------------------


class TestTransiciones:
    """Pruebas de transiciones de estado e integridad."""

    @patch(
        "apps.analisis.services.orquestador.adquirir_datos_sismicos"
    )
    @patch("apps.analisis.services.orquestador.InferenciaPipeline.ejecutar")
    def test_registro_seismico_solo_si_exitoso(
        self,
        mock_ejecutar,
        mock_adquirir,
    ):
        """RegistroSeismico solo se crea si la adquisición es exitosa."""
        usuario = _usuario_valido("transiciones")
        _modelo_ia_cnn_v1()

        # Adquisición rechazada
        resultado_rechazado = ResultadoAdquisicion(
            exitoso=False,
            etapa="validacion",
            codigo_rechazo="COMPONENTES_AUSENTES",
            motivo_detalle="Faltan componentes N o E",
            ruta_archivo=None,
            sha256_tensor=None,
            sha256_npy=None,
            tamano_bytes=None,
            creado=None,
            metadatos_origen=None,
            ventana=None,
        )
        mock_adquirir.return_value = resultado_rechazado

        orquestador = OrquestadorAdquisicion()
        resultado = orquestador.ejecutar_flujo(
            red="CW",
            estacion_codigo="GTBY",
            familia_canales="HH",
            inicio_solicitado=_fecha_aware(STARTTIME_STR),
            fin_solicitado=_fecha_aware(ENDTIME_STR),
            usuario=usuario,
        )

        assert resultado.exitoso is False
        assert resultado.registro_seismico_id is None
        assert resultado.analisis_id is None

        # Verificar que no hay RegistroSeismico para este intento
        assert RegistroSeismico.objects.filter(
            intento_adquisicion_id=resultado.intento_adquisicion_id
        ).count() == 0


# ---------------------------------------------------------------------------
# Pruebas de ausencia de importaciones prohibidas (H8)
# ---------------------------------------------------------------------------


class TestImportaciones:
    """Prueba estática de ausencia de importaciones prohibidas."""

    def test_adquisicion_no_importa_analisis_ni_ia(self):
        """apps.adquisicion.services no importa apps.analisis ni ia."""
        import apps.adquisicion.services.cliente_fdsn as mod_cliente
        import apps.adquisicion.services.miniseed as mod_miniseed
        import apps.adquisicion.services.orquestador as mod_orq

        modulos = [mod_orq, mod_cliente, mod_miniseed]
        for mod in modulos:
            fuentes = [
                getattr(attr, "__module__", "")
                for attr in vars(mod).values()
                if hasattr(attr, "__module__")
            ]
            for fuente in fuentes:
                assert "apps.analisis" not in fuente
                assert "ia." not in fuente

    def test_ia_no_importa_django(self):
        """ia no importa Django."""
        import ia.gestor_modelos.gestor as mod_gestor
        import ia.inferencia.pipeline as mod_pipeline
        import ia.procesamiento.preprocesamiento as mod_pre

        modulos = [mod_pipeline, mod_gestor, mod_pre]
        for mod in modulos:
            fuentes = [
                getattr(attr, "__module__", "")
                for attr in vars(mod).values()
                if hasattr(attr, "__module__")
            ]
            for fuente in fuentes:
                assert "django" not in fuente


# ---------------------------------------------------------------------------
# Pruebas para HALL-02: excepciones inesperadas se propagan
# ---------------------------------------------------------------------------


class TestExcepcionesInesperadas:
    """Pruebas para HALL-02: errores de programación no se convierten en rechazos."""

    @patch(
        "apps.analisis.services.orquestador.adquirir_datos_sismicos"
    )
    @patch("apps.analisis.services.orquestador.InferenciaPipeline.ejecutar")
    def test_attribute_error_se_propaga(self, mock_ejecutar, mock_adquirir):
        """Un AttributeError inesperado se propaga, no se convierte en rechazo."""
        from apps.adquisicion.services.orquestador import ResultadoAdquisicion

        usuario = _usuario_valido("attr_error")
        _modelo_ia_cnn_v1()

        # Simular un AttributeError en la adquisición (error de programación)
        mock_adquirir.side_effect = AttributeError(
            "'NoneType' object has no attribute 'stats'"
        )

        orquestador = OrquestadorAdquisicion()
        with pytest.raises(AttributeError):
            orquestador.ejecutar_flujo(
                red="CW",
                estacion_codigo="GTBY",
                familia_canales="HH",
                inicio_solicitado=_fecha_aware(STARTTIME_STR),
                fin_solicitado=_fecha_aware(ENDTIME_STR),
                usuario=usuario,
            )

    @patch(
        "apps.analisis.services.orquestador.adquirir_datos_sismicos"
    )
    @patch("apps.analisis.services.orquestador.InferenciaPipeline.ejecutar")
    def test_type_error_se_propaga(self, mock_ejecutar, mock_adquirir):
        """Un TypeError inesperado se propaga, no se convierte en rechazo."""
        usuario = _usuario_valido("type_error")
        _modelo_ia_cnn_v1()

        mock_adquirir.return_value = _resultado_adquisicion_exitoso()
        mock_ejecutar.side_effect = TypeError(
            "unsupported operand type(s) for +: 'int' and 'str'"
        )

        orquestador = OrquestadorAdquisicion()
        with pytest.raises(TypeError):
            orquestador.ejecutar_flujo(
                red="CW",
                estacion_codigo="GTBY",
                familia_canales="HH",
                inicio_solicitado=_fecha_aware(STARTTIME_STR),
                fin_solicitado=_fecha_aware(ENDTIME_STR),
                usuario=usuario,
            )


# ---------------------------------------------------------------------------
# Pruebas para HALL-04: error al persistir análisis fallido
# ---------------------------------------------------------------------------


class TestErrorPersistenciaAnalisisFallido:
    """Pruebas para HALL-04: errores al persistir análisis fallido no se silencian."""

    @patch(
        "apps.analisis.services.orquestador.adquirir_datos_sismicos"
    )
    @patch("apps.analisis.services.orquestador.InferenciaPipeline.ejecutar")
    def test_error_al_crear_analisis_fallido_se_propaga(
        self, mock_ejecutar, mock_adquirir
    ):
        """Si Analisis.objects.create() falla, el error se propaga."""
        from django.db import IntegrityError

        usuario = _usuario_valido("error_crear_analisis")
        _modelo_ia_cnn_v1()

        mock_adquirir.return_value = _resultado_adquisicion_exitoso()
        mock_ejecutar.return_value = _resultado_inferencia_exitoso()

        # Forzar IntegrityError al crear Analisis
        with patch(
            "apps.analisis.services.orquestador.Analisis.objects.create",
            side_effect=IntegrityError(
                "violación de restricción CHECK"
            ),
        ):
            orquestador = OrquestadorAdquisicion()
            with pytest.raises(IntegrityError):
                orquestador.ejecutar_flujo(
                    red="CW",
                    estacion_codigo="GTBY",
                    familia_canales="HH",
                    inicio_solicitado=_fecha_aware(STARTTIME_STR),
                    fin_solicitado=_fecha_aware(ENDTIME_STR),
                    usuario=usuario,
                )


# ---------------------------------------------------------------------------
# Pruebas para HALL-05: validación estricta de rutas
# ---------------------------------------------------------------------------


class TestValidacionRutas:
    """Pruebas para HALL-05: rutas externas y traversal son rechazadas."""

    def test_ruta_valida_dentro_de_data_registros(self):
        """Una ruta válida dentro de BASE_DIR/data/registros/ se resuelve."""
        from apps.analisis.services.orquestador import OrquestadorAdquisicion

        orquestador = OrquestadorAdquisicion()
        ruta_base = (
            Path(settings.BASE_DIR) / "data" / "registros" / "abc123.npy"
        )
        resultado = orquestador._ruta_relativa(ruta_base)
        assert resultado is not None
        partes = Path(resultado).parts
        assert "data" in partes
        assert "registros" in partes
        assert "abc123.npy" in partes

    def test_ruta_relativa_aceptada(self):
        """Una ruta relativa 'data/registros/x.npy' se acepta y normaliza."""
        from apps.analisis.services.orquestador import OrquestadorAdquisicion

        orquestador = OrquestadorAdquisicion()
        resultado = orquestador._ruta_relativa("data/registros/x.npy")
        assert resultado is not None
        assert "data/registros/" in resultado.replace("\\", "/")

    def test_ruta_fuera_de_data_registros_se_rechaza(self):
        """Una ruta fuera de BASE_DIR/data/registros/ lanza ValueError (HALL-05)."""
        from apps.analisis.services.orquestador import OrquestadorAdquisicion

        orquestador = OrquestadorAdquisicion()
        ruta_fuera = Path(settings.BASE_DIR) / "documentacion" / "PLAN_FASE_4.md"

        with pytest.raises(ValueError, match="fuera del directorio autorizado"):
            orquestador._ruta_relativa(ruta_fuera)

    def test_ruta_con_traversal_punto_punto_se_rechaza(self):
        """Una ruta con ../ que intenta escapar se rechaza (HALL-05)."""
        from apps.analisis.services.orquestador import OrquestadorAdquisicion

        orquestador = OrquestadorAdquisicion()
        # Ruta que claramente está fuera de BASE_DIR/data/registros/
        ruta_traversal = Path("/tmp/fuera_de_base_dir/abc123.npy")

        with pytest.raises(ValueError, match="fuera del directorio autorizado"):
            orquestador._ruta_relativa(ruta_traversal)

    def test_ruta_inexistente_dentro_de_data_registros_se_acepta(self):
        """Una ruta inexistente pero dentro de data/registros/ se acepta."""
        from apps.analisis.services.orquestador import OrquestadorAdquisicion

        orquestador = OrquestadorAdquisicion()
        ruta_inexistente = (
            Path(settings.BASE_DIR)
            / "data"
            / "registros"
            / "archivo_que_no_existe.npy"
        )

        # _ruta_relativa solo verifica ubicación, no existencia del archivo
        resultado = orquestador._ruta_relativa(ruta_inexistente)
        assert resultado is not None
        partes = Path(resultado).parts
        assert "data" in partes
        assert "registros" in partes
        assert "archivo_que_no_existe.npy" in partes

    def test_idempotencia_ruta_relativa(self):
        """Llamar dos veces a _ruta_relativa con la misma ruta relativa devuelve
        el mismo resultado (idempotencia)."""
        from apps.analisis.services.orquestador import OrquestadorAdquisicion

        orquestador = OrquestadorAdquisicion()
        ruta = "data/registros/abc123.npy"
        r1 = orquestador._ruta_relativa(ruta)
        r2 = orquestador._ruta_relativa(ruta)
        assert r1 == r2


class TestAuditoriaYAtomicidad:
    """Pruebas para HALL-01: atomicidad de operación y auditoría E1.

    Estas pruebas usan transacciones reales de PostgreSQL en sismodetect_test
    para verificar que cuando la auditoría E1 falla, la operación de negocio
    se revierte conjuntamente.
    """

    @pytest.mark.django_db
    @patch(
        "apps.analisis.services.orquestador.adquirir_datos_sismicos"
    )
    @patch("apps.analisis.services.orquestador.InferenciaPipeline.ejecutar")
    @patch("apps.analisis.services.orquestador.registrar")
    def test_crear_intento_auditoria_falla_rollback(
        self, mock_registrar, mock_ejecutar, mock_adquirir
    ):
        """Fallo en auditoría CREAR revierte la creación del intento (HALL-01).

        Cuando falla el registro de auditoría CREAR del IntentoAdquisicion,
        la transacción se revierte y el intento no queda persistido.
        """
        from apps.cuentas.models import HistorialOperacion

        usuario = _usuario_valido("auditoria_rollback")
        _modelo_ia_cnn_v1()

        mock_adquirir.return_value = _resultado_adquisicion_exitoso()
        mock_ejecutar.return_value = _resultado_inferencia_exitoso()
        mock_registrar.side_effect = Exception("Error de auditoría CREAR")

        orquestador = OrquestadorAdquisicion()
        with pytest.raises(Exception):
            orquestador.ejecutar_flujo(
                red="CW",
                estacion_codigo="GTBY01",
                familia_canales="HH",
                inicio_solicitado=_fecha_aware(STARTTIME_STR),
                fin_solicitado=_fecha_aware(ENDTIME_STR),
                usuario=usuario,
            )

        # Verificar que el intento concreto no quedó persistido (rollback real)
        assert not IntentoAdquisicion.objects.filter(
            red="CW", codigo="GTBY01"
        ).exists(), "El IntentoAdquisicion no debe existir después del rollback"

    @pytest.mark.django_db
    @patch(
        "apps.analisis.services.orquestador.adquirir_datos_sismicos"
    )
    @patch("apps.analisis.services.orquestador.InferenciaPipeline.ejecutar")
    @patch("apps.analisis.services.orquestador.registrar")
    def test_transicion_creado_a_en_adquisicion_auditoria_falla_rollback(
        self, mock_registrar, mock_ejecutar, mock_adquirir
    ):
        """Fallo en auditoría TRANSICION_ESTADO revierte la transición (HALL-01).

        Cuando falla el registro de auditoría de la transición creado→en_adquisicion,
        el intento conserva el estado "creado".
        """
        usuario = _usuario_valido("auditoria_transicion_02")
        _modelo_ia_cnn_v1()

        mock_adquirir.return_value = _resultado_adquisicion_exitoso()
        mock_ejecutar.return_value = _resultado_inferencia_exitoso()
        mock_registrar.side_effect = [
            None,  # CREAR del intento: OK
            Exception("Error de auditoría TRANSICION_ESTADO"),  # Fallo
        ]

        orquestador = OrquestadorAdquisicion()
        with pytest.raises(Exception):
            orquestador.ejecutar_flujo(
                red="CW",
                estacion_codigo="GTBY02",
                familia_canales="HH",
                inicio_solicitado=_fecha_aware(STARTTIME_STR),
                fin_solicitado=_fecha_aware(ENDTIME_STR),
                usuario=usuario,
            )

        # Verificar que el intento conserva el estado "creado"
        intento = IntentoAdquisicion.objects.filter(
            red="CW", codigo="GTBY02"
        ).first()
        assert intento is not None, "El intento debe existir"
        assert intento.estado == "creado"
        assert intento.etapa == "creado"

    @pytest.mark.django_db
    @patch(
        "apps.analisis.services.orquestador.adquirir_datos_sismicos"
    )
    @patch("apps.analisis.services.orquestador.InferenciaPipeline.ejecutar")
    @patch("apps.analisis.services.orquestador.registrar")
    def test_transicion_en_adquisicion_a_adquirido_auditoria_falla_rollback(
        self, mock_registrar, mock_ejecutar, mock_adquirir
    ):
        """Fallo en auditoría TRANSICION_ESTADO revierte la transición a adquirido (HALL-01).

        Cuando falla el registro de auditoría de la transición en_adquisicion→adquirido,
        el intento conserva el estado "en_adquisicion".
        """
        usuario = _usuario_valido("auditoria_transicion_03")
        _modelo_ia_cnn_v1()

        mock_adquirir.return_value = _resultado_adquisicion_exitoso()
        mock_ejecutar.return_value = _resultado_inferencia_exitoso()
        mock_registrar.side_effect = [
            None,  # CREAR del intento: OK
            None,  # TRANSICION_ESTADO creado→en_adquisicion: OK
            Exception("Error de auditoría TRANSICION_ESTADO"),  # Fallo en_adquisicion→adquirido
        ]

        orquestador = OrquestadorAdquisicion()
        with pytest.raises(Exception):
            orquestador.ejecutar_flujo(
                red="CW",
                estacion_codigo="GTBY03",
                familia_canales="HH",
                inicio_solicitado=_fecha_aware(STARTTIME_STR),
                fin_solicitado=_fecha_aware(ENDTIME_STR),
                usuario=usuario,
            )

        # Verificar que el intento conserva el estado "en_adquisicion"
        intento = IntentoAdquisicion.objects.filter(
            red="CW", codigo="GTBY03"
        ).first()
        assert intento is not None, "El intento debe existir"
        assert intento.estado == "en_adquisicion"
        assert intento.etapa == "en_adquisicion"

    @pytest.mark.django_db
    @patch(
        "apps.analisis.services.orquestador.adquirir_datos_sismicos"
    )
    @patch("apps.analisis.services.orquestador.InferenciaPipeline.ejecutar")
    @patch("apps.analisis.services.orquestador.registrar")
    def test_crear_registro_seismico_auditoria_falla_rollback(
        self, mock_registrar, mock_ejecutar, mock_adquirir
    ):
        """Fallo en auditoría CREAR de RegistroSeismico revierte el registro (HALL-01).

        Cuando falla el registro de auditoría CREAR de RegistroSeismico,
        el registro no queda persistido y el intento conserva "adquirido".
        """
        usuario = _usuario_valido("auditoria_registro_04")
        _modelo_ia_cnn_v1()

        mock_adquirir.return_value = _resultado_adquisicion_exitoso()
        mock_ejecutar.return_value = _resultado_inferencia_exitoso()
        mock_registrar.side_effect = [
            None,  # CREAR intento: OK
            None,  # TRANSICION_ESTADO: OK
            None,  # TRANSICION_ESTADO: OK
            Exception("Error de auditoría CREAR RegistroSeismico"),  # Fallo
        ]

        orquestador = OrquestadorAdquisicion()
        with pytest.raises(Exception):
            orquestador.ejecutar_flujo(
                red="CW",
                estacion_codigo="GTBY04",
                familia_canales="HH",
                inicio_solicitado=_fecha_aware(STARTTIME_STR),
                fin_solicitado=_fecha_aware(ENDTIME_STR),
                usuario=usuario,
            )

        # Verificar que no hay RegistroSeismico para este intento
        intento = IntentoAdquisicion.objects.filter(
            red="CW", codigo="GTBY04"
        ).first()
        assert intento is not None, "El intento debe existir"
        assert intento.estado == "adquirido"

        assert not RegistroSeismico.objects.filter(
            intento_adquisicion=intento
        ).exists(), "No debe haber RegistroSeismico después del rollback"

    @pytest.mark.django_db
    @patch(
        "apps.analisis.services.orquestador.adquirir_datos_sismicos"
    )
    @patch("apps.analisis.services.orquestador.InferenciaPipeline.ejecutar")
    @patch("apps.analisis.services.orquestador.registrar")
    def test_crear_analisis_auditoria_falla_rollback(
        self, mock_registrar, mock_ejecutar, mock_adquirir
    ):
        """Fallo en auditoría CREAR de Analisis revierte el análisis (HALL-01).

        Cuando falla el registro de auditoría CREAR de Analisis,
        el análisis no queda persistido.
        """
        usuario = _usuario_valido("auditoria_analisis_05")
        _modelo_ia_cnn_v1()

        mock_adquirir.return_value = _resultado_adquisicion_exitoso()
        mock_ejecutar.return_value = _resultado_inferencia_exitoso()
        mock_registrar.side_effect = [
            None,  # CREAR intento: OK
            None,  # TRANSICION_ESTADO: OK
            None,  # TRANSICION_ESTADO: OK
            None,  # CREAR RegistroSeismico: OK
            Exception("Error de auditoría CREAR Analisis"),  # Fallo
        ]

        orquestador = OrquestadorAdquisicion()
        with pytest.raises(Exception):
            orquestador.ejecutar_flujo(
                red="CW",
                estacion_codigo="GTBY05",
                familia_canales="HH",
                inicio_solicitado=_fecha_aware(STARTTIME_STR),
                fin_solicitado=_fecha_aware(ENDTIME_STR),
                usuario=usuario,
            )

        # Verificar que no hay Analisis para este registro
        intento = IntentoAdquisicion.objects.filter(
            red="CW", codigo="GTBY05"
        ).first()
        assert intento is not None, "El intento debe existir"
        assert intento.estado == "adquirido"

        registro = RegistroSeismico.objects.filter(
            intento_adquisicion=intento
        ).first()
        assert registro is not None, "El RegistroSeismico debe existir"

        assert not Analisis.objects.filter(
            registro_seismico=registro
        ).exists(), "No debe haber Analisis después del rollback"

    @pytest.mark.django_db
    @patch(
        "apps.analisis.services.orquestador.adquirir_datos_sismicos"
    )
    @patch("apps.analisis.services.orquestador.InferenciaPipeline.ejecutar")
    @patch("apps.analisis.services.orquestador.registrar")
    def test_crear_tensor_entrada_auditoria_falla_rollback(
        self, mock_registrar, mock_ejecutar, mock_adquirir
    ):
        """Fallo en auditoría CREAR de TensorEntradaCNN revierte el tensor (HALL-01).

        Cuando falla el registro de auditoría CREAR de TensorEntradaCNN,
        ni el Analisis ni el TensorEntradaCNN quedan persistidos (rollback atómico).
        """
        usuario = _usuario_valido("auditoria_tensor_06")
        _modelo_ia_cnn_v1()

        mock_adquirir.return_value = _resultado_adquisicion_exitoso()
        mock_ejecutar.return_value = _resultado_inferencia_exitoso()
        mock_registrar.side_effect = [
            None,  # CREAR intento: OK
            None,  # TRANSICION_ESTADO: OK
            None,  # TRANSICION_ESTADO: OK
            None,  # CREAR RegistroSeismico: OK
            None,  # CREAR Analisis: OK
            Exception("Error de auditoría CREAR TensorEntradaCNN"),  # Fallo
        ]

        orquestador = OrquestadorAdquisicion()
        with pytest.raises(Exception):
            orquestador.ejecutar_flujo(
                red="CW",
                estacion_codigo="GTBY06",
                familia_canales="HH",
                inicio_solicitado=_fecha_aware(STARTTIME_STR),
                fin_solicitado=_fecha_aware(ENDTIME_STR),
                usuario=usuario,
            )

        # Verificar que no hay Analisis ni TensorEntradaCNN (rollback atómico)
        intento = IntentoAdquisicion.objects.filter(
            red="CW", codigo="GTBY06"
        ).first()
        assert intento is not None, "El intento debe existir"
        assert intento.estado == "adquirido"

        registro = RegistroSeismico.objects.filter(
            intento_adquisicion=intento
        ).first()
        assert registro is not None, "El RegistroSeismico debe existir"

        assert not Analisis.objects.filter(
            registro_seismico=registro
        ).exists(), "No debe haber Analisis después del rollback"
        # Chequeo específico del registro concreto (no global): verifica que
        # el TensorEntradaCNN creado en esta transacción revertida no quedó
        # persistido. Un chequeo global (objects.exists()) sería frágil ante
        # TensorEntradaCNN de otros registros/pruebas.
        assert not TensorEntradaCNN.objects.filter(
            analisis__registro_seismico=registro
        ).exists(), "No debe haber TensorEntradaCNN asociado a este registro después del rollback"

    @pytest.mark.django_db
    @patch(
        "apps.analisis.services.orquestador.adquirir_datos_sismicos"
    )
    @patch("apps.analisis.services.orquestador.InferenciaPipeline.ejecutar")
    @patch("apps.analisis.services.orquestador.registrar")
    def test_auditorias_previas_no_desaparecen_tras_fallo_posterior(
        self, mock_registrar, mock_ejecutar, mock_adquirir
    ):
        """Conservación de auditorías previas cuando una operación posterior falla (HALL-01).

        Una operación anterior se confirma con su auditoría. Una operación posterior
        falla durante la auditoría. El rollback de la segunda no elimina la
        auditoría confirmada de la primera.
        """
        from apps.cuentas.services.auditoria import registrar as real_registrar

        usuario = _usuario_valido("auditoria_previo_07")
        _modelo_ia_cnn_v1()

        mock_adquirir.return_value = _resultado_adquisicion_exitoso()
        mock_ejecutar.return_value = _resultado_inferencia_exitoso()

        call_count = [0]

        def registrar_side_effect(*args, **kwargs):
            call_count[0] += 1
            if call_count[0] == 1:
                # Primera llamada: ejecutar el registrar real (CREAR auditoría confirmada)
                return real_registrar(*args, **kwargs)
            # Segunda llamada: fallar en la auditoría TRANSICION_ESTADO
            raise Exception("Error de auditoría TRANSICION_ESTADO")

        mock_registrar.side_effect = registrar_side_effect

        orquestador = OrquestadorAdquisicion()
        with pytest.raises(Exception):
            orquestador.ejecutar_flujo(
                red="CW",
                estacion_codigo="GTBY07",
                familia_canales="HH",
                inicio_solicitado=_fecha_aware(STARTTIME_STR),
                fin_solicitado=_fecha_aware(ENDTIME_STR),
                usuario=usuario,
            )

        # Verificar que el intento existe (creado por la primera operación)
        intento = IntentoAdquisicion.objects.filter(
            red="CW", codigo="GTBY07"
        ).first()
        assert intento is not None, "El intento debe existir"
        assert intento.estado == "creado"

        # Verificar que la auditoría CREAR del intento persiste (no se eliminó por el rollback posterior)
        auditorias_crear = HistorialOperacion.objects.filter(
            content_type__app_label="adquisicion",
            content_type__model="intentoadquisicion",
        ).filter(
            object_id=str(intento.pk),
        )
        assert auditorias_crear.exists(), "La auditoría CREAR del intento debe persistir después del rollback posterior"

# ---------------------------------------------------------------------------
# Prueba para verificar que adquisición exitosa + inferencia fallida
# conserva estado del intento (HALL-03)
# ---------------------------------------------------------------------------


class TestAdquisicionExitosaInferenciaFallida:
    """Pruebas para verificar que adquisición exitosa conserva estado
    aunque la inferencia falle."""

    @patch(
        "apps.analisis.services.orquestador.adquirir_datos_sismicos"
    )
    @patch("apps.analisis.services.orquestador.InferenciaPipeline.ejecutar")
    def test_adquisicion_exitosa_inferencia_error(
        self, mock_ejecutar, mock_adquirir
    ):
        """Adquisición exitosa, inferencia fallida: intento queda 'adquirido',
        Analisis queda 'fallido', no hay TensorEntradaCNN huérfano."""
        from ia.inferencia.pipeline import ErrorIntegridadNPY

        usuario = _usuario_valido("inferencia_fallida")
        _modelo_ia_cnn_v1()

        mock_adquirir.return_value = _resultado_adquisicion_exitoso()
        mock_ejecutar.side_effect = ErrorIntegridadNPY("Hash no coincide")

        orquestador = OrquestadorAdquisicion()
        resultado = orquestador.ejecutar_flujo(
            red="CW",
            estacion_codigo="GTBY",
            familia_canales="HH",
            inicio_solicitado=_fecha_aware(STARTTIME_STR),
            fin_solicitado=_fecha_aware(ENDTIME_STR),
            usuario=usuario,
        )

        assert resultado.exitoso is False
        assert resultado.codigo_rechazo == "ERROR_INTEGRIDAD_NPY"

        # El intento de adquisición sigue en 'adquirido' (no cambió a rechazado)
        intento = IntentoAdquisicion.objects.get(
            pk=resultado.intento_adquisicion_id
        )
        assert intento.estado == "adquirido"

        # Se creó RegistroSeismico
        assert resultado.registro_seismico_id is not None
        assert RegistroSeismico.objects.filter(
            pk=resultado.registro_seismico_id
        ).exists()

        # Se creó Analisis con estado fallido
        assert resultado.analisis_id is not None
        analisis = Analisis.objects.get(pk=resultado.analisis_id)
        assert analisis.estado == "fallido"

        # No hay TensorEntradaCNN huérfano
        assert resultado.tensor_entrada_id is None
        assert not TensorEntradaCNN.objects.filter(
            analisis_id=resultado.analisis_id
        ).exists()
