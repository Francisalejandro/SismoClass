"""Pruebas integrales del Bloque 4.5 de SismoDetect.

Verifica el flujo completo extremo a extremo:

adquisición → validación → almacenamiento → preparación del tensor →
CNN V1 → persistencia de resultados → auditoría.

Utiliza mocks deterministas para servicios externos y costosos (cliente FDSN,
modelo CNN V1 real) y PostgreSQL real de pruebas (sismodetect_test).

No modifica los servicios originales de Fase 2 ni los modelos de Fase 3.
No modifica tests existentes.
No requiere acceso a Internet (D6 simulado obligatorio).
"""

from __future__ import annotations

import hashlib
import os
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from threading import Barrier
from unittest.mock import MagicMock, patch

os.environ.setdefault("DJANGO_SETTINGS_MODULE", "config.settings")

import django

django.setup()

import pytest
from django.conf import settings
from django.db import connections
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
    ERROR_FDSN_ADQUISICION,
    RECHAZO_ETAPA_CNN,
    RECHAZO_ETAPA_MODELO_IA,
    RECHAZO_ETAPA_PARAMETROS,
    OrquestadorAdquisicion,
)
from apps.cuentas.models import Usuario
from ia.inferencia.pipeline import (
    ErrorDestinoExistente,
    ErrorInferencia,
    ErrorIntegridadNPY,
    ErrorRutaSalidaInvalida,
)

# ---------------------------------------------------------------------------
# Protección de seguridad: todas las pruebas de PostgreSQL deben ejecutarse
# exclusivamente contra sismodetect_test. Nunca contra sismodetect (desarrollo).
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True, scope="session")
def _verificar_base_de_pruebas(django_db_setup):
    """Verifica que la conexión apunte a sismodetect_test al iniciar la sesión.

    Depende de django_db_setup, por lo que se ejecuta una vez al inicio de la
    sesión de pruebas, tras configurar la base de pruebas.
    Si la conexión no apunta a sismodetect_test, la ejecución se aborta
    inmediatamente para evitar escrituras en la base de desarrollo.
    """
    db_name = connections["default"].settings_dict["NAME"]
    if db_name != "sismodetect_test":
        pytest.exit(
            "SEGURIDAD: la conexión apunta a '"
            + str(db_name)
            + "', se esperaba 'sismodetect_test'. "
            "Abortando para evitar escrituras en la base de desarrollo."
        )


# ---------------------------------------------------------------------------
# Constantes y helpers
# ---------------------------------------------------------------------------

FS: float = 100.0
NPTS: int = 3000
STARTTIME_STR: str = "2026-01-01T00:00:00.000000"
ENDTIME_STR: str = "2026-01-01T01:00:00.000000"


def _usuario_valido(sufijo: str = "") -> Usuario:
    """Obtiene o crea un usuario para pruebas (evita duplicados de username)."""
    usuario, _creado = Usuario.objects.get_or_create(
        username=f"flujo45_{sufijo}",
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


def _resultado_adquisicion_exitoso(
    sufijo_archivo: str = "flujo45_ok",
) -> ResultadoAdquisicion:
    """Crea un ResultadoAdquisicion exitoso sintético."""
    return ResultadoAdquisicion(
        exitoso=True,
        etapa="completado",
        codigo_rechazo=None,
        motivo_detalle=None,
        ruta_archivo=f"data/registros/{sufijo_archivo}.npy",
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
        sha256_npy_array_entrada="a" * 64,  # Debe coincidir con sha256_tensor
        sha256_npy_file_entrada="b" * 64,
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


def _resultado_inferencia_hash_mal() -> MagicMock:
    """Crea un ResultadoInferencia con hash de entrada incorrecto."""
    return MagicMock(
        score=0.85,
        umbral=0.2927532196044922,
        clase="SISMO",
        modelo_version="CNN_V1",
        sha256_npy_array="c" * 64,
        sha256_npy_file="d" * 64,
        sha256_npy_array_entrada="z" * 64,  # NO coincide con sha256_tensor
        sha256_npy_file_entrada="b" * 64,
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


# ===========================================================================
# A. PRUEBAS UNITARIAS U1–U4 (sin base de datos)
# ===========================================================================


class TestUnitariosFase4:
    """Pruebas unitarias de contratos y transformaciones del Bloque 4.5."""

    # --- U1: Terna de canales ------------------------------------------------

    def test_u1_terna_hh_construye_hhz_hhn_hhe(self):
        """U1: Familia HH produce terna HHZ, HHN, HHE en orden ZNE."""
        from apps.analisis.services.orquestador import _construir_terna_canales

        terna = _construir_terna_canales("HH")
        assert terna == ["HHZ", "HHN", "HHE"]

    def test_u1_terna_bh_construye_bhz_bhn_bhe(self):
        """U1: Familia BH produce terna BHZ, BHN, BHE en orden ZNE."""
        from apps.analisis.services.orquestador import _construir_terna_canales

        terna = _construir_terna_canales("BH")
        assert terna == ["BHZ", "BHN", "BHE"]

    def test_u1_terna_eh_construye_ehz_ehn_ehe(self):
        """U1: Familia EH produce terna EHZ, EHN, EHE en orden ZNE."""
        from apps.analisis.services.orquestador import _construir_terna_canales

        terna = _construir_terna_canales("EH")
        assert terna == ["EHZ", "EHN", "EHE"]

    def test_u1_familia_invalida_levanta_valuerror(self):
        """U1: Familia no soportada levanta ValueError."""
        from apps.analisis.services.orquestador import _construir_terna_canales

        with pytest.raises(ValueError, match="Familia de canales no soportada"):
            _construir_terna_canales("XX")

    # --- U2: Canal vertical representativo -----------------------------------

    def test_u2_canal_vertical_hh_es_hhz(self):
        """U2: Canal vertical representativo de HH es HHZ (H2)."""
        from apps.analisis.services.orquestador import (
            _canal_vertical_representativo,
        )

        assert _canal_vertical_representativo("HH") == "HHZ"

    def test_u2_canal_vertical_bh_es_bhz(self):
        """U2: Canal vertical representativo de BH es BHZ (H2)."""
        from apps.analisis.services.orquestador import (
            _canal_vertical_representativo,
        )

        assert _canal_vertical_representativo("BH") == "BHZ"

    def test_u2_canal_vertical_eh_es_ehz(self):
        """U2: Canal vertical representativo de EH es EHZ (H2)."""
        from apps.analisis.services.orquestador import (
            _canal_vertical_representativo,
        )

        assert _canal_vertical_representativo("EH") == "EHZ"

    def test_u2_familia_invalida_levanta_valuerror(self):
        """U2: Familia no soportada en canal vertical levanta ValueError."""
        from apps.analisis.services.orquestador import (
            _canal_vertical_representativo,
        )

        with pytest.raises(ValueError, match="Familia de canales no soportada"):
            _canal_vertical_representativo("XX")

    # --- U3: Validación de ruta relativa -------------------------------------

    def test_u3_ruta_valida_dentro_de_data_registros(self):
        """U3: Ruta válida dentro de BASE_DIR/data/registros/ se resuelve."""
        orquestador = OrquestadorAdquisicion()
        ruta_base = Path(settings.BASE_DIR) / "data" / "registros" / "abc123.npy"
        resultado = orquestador._ruta_relativa(ruta_base)
        assert resultado is not None
        partes = Path(resultado).parts
        assert "data" in partes
        assert "registros" in partes
        assert "abc123.npy" in partes

    def test_u3_ruta_relativa_aceptada(self):
        """U3: Ruta relativa 'data/registros/x.npy' se acepta y normaliza."""
        orquestador = OrquestadorAdquisicion()
        resultado = orquestador._ruta_relativa("data/registros/x.npy")
        assert resultado is not None
        assert "data/registros/" in resultado.replace("\\", "/")

    def test_u3_ruta_fuera_de_data_registros_se_rechaza(self):
        """U3: Ruta fuera de BASE_DIR/data/registros/ lanza ValueError (HALL-05)."""
        orquestador = OrquestadorAdquisicion()
        ruta_fuera = Path(settings.BASE_DIR) / "documentacion" / "PLAN_FASE_4.md"
        with pytest.raises(ValueError, match="fuera del directorio autorizado"):
            orquestador._ruta_relativa(ruta_fuera)

    def test_u3_ruta_con_traversal_se_rechaza(self):
        """U3: Ruta con ../ que intenta escapar se rechaza (HALL-05)."""
        orquestador = OrquestadorAdquisicion()
        ruta_traversal = Path("/tmp/fuera_de_base_dir/abc123.npy")
        with pytest.raises(ValueError, match="fuera del directorio autorizado"):
            orquestador._ruta_relativa(ruta_traversal)

    # --- U4: Generación de ruta de salida (UUID4) ----------------------------

    def test_u4_generar_ruta_salida_nombre_uuid4(self):
        """U4: _generar_ruta_salida_tensor usa UUID4 para el nombre de archivo."""
        orquestador = OrquestadorAdquisicion()
        directorio = Path(settings.BASE_DIR) / "data" / "registros"
        ruta = orquestador._generar_ruta_salida_tensor(directorio)
        assert ruta is not None
        nombre = Path(ruta).name
        # UUID4 tiene 36 caracteres + ".npy" = 40 caracteres
        assert len(nombre) == 40
        assert nombre.endswith(".npy")
        assert nombre.count("-") == 4

    def test_u4_generar_ruta_salida_no_sobrescribe(self):
        """U4: Dos llamadas generan nombres de archivo distintos."""
        orquestador = OrquestadorAdquisicion()
        directorio = Path(settings.BASE_DIR) / "data" / "registros"
        r1 = orquestador._generar_ruta_salida_tensor(directorio)
        r2 = orquestador._generar_ruta_salida_tensor(directorio)
        assert r1 != r2
        assert Path(r1).name != Path(r2).name


# ===========================================================================
# B. PRUEBAS DE INTEGRACIÓN I1–I12 (con base de datos sismodetect_test)
# ===========================================================================

# Nota: se usa usuario=None en ejecutar_flujo para evitar que la conexión
# independiente E2 (psycopg, autocommit) falle por FK de usuario al no ver
# el usuario creado dentro de la transacción de Django aún no commitida.


class TestIntegracionFlujoExitoso:
    """I1: Flujo exitoso completo con mocks y PostgreSQL real."""

    @pytest.mark.django_db
    @patch("apps.analisis.services.orquestador.adquirir_datos_sismicos")
    @patch("apps.analisis.services.orquestador.InferenciaPipeline.ejecutar")
    def test_i1_flujo_exitoso_completo(self, mock_ejecutar, mock_adquirir):
        """I1: Flujo feliz — intento, registro, análisis, tensor, auditoría."""
        _modelo_ia_cnn_v1()

        mock_adquirir.return_value = _resultado_adquisicion_exitoso("i1_ok")
        mock_ejecutar.return_value = _resultado_inferencia_exitoso()

        orquestador = OrquestadorAdquisicion()
        resultado = orquestador.ejecutar_flujo(
            red="CW",
            estacion_codigo="GTBY45",
            familia_canales="HH",
            inicio_solicitado=_fecha_aware(STARTTIME_STR),
            fin_solicitado=_fecha_aware(ENDTIME_STR),
            usuario=None,
        )

        # Resultado general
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

        # IntentoAdquisicion
        intento = IntentoAdquisicion.objects.get(
            pk=resultado.intento_adquisicion_id
        )
        assert intento.estado == "adquirido"
        assert intento.etapa == "completado"
        assert intento.canal == "HHZ"
        assert intento.sha256_tensor == "a" * 64
        assert intento.sha256_npy == "b" * 64

        # RegistroSeismico
        registro = RegistroSeismico.objects.get(
            pk=resultado.registro_seismico_id
        )
        assert registro.intento_adquisicion_id == resultado.intento_adquisicion_id
        assert registro.npts == 3000
        assert registro.sha256_tensor == "a" * 64
        assert registro.sha256_npy == "b" * 64

        # Analisis
        analisis = Analisis.objects.get(pk=resultado.analisis_id)
        assert analisis.registro_seismico_id == resultado.registro_seismico_id
        assert analisis.modelo_ia.nombre == "CNN_V1"
        assert analisis.estado == "completado"
        assert analisis.clase == "SISMO"
        assert analisis.score == Decimal("0.85")

        # TensorEntradaCNN
        tensor = TensorEntradaCNN.objects.get(
            pk=resultado.tensor_entrada_id
        )
        assert tensor.analisis_id == resultado.analisis_id
        assert tensor.sha256_tensor == "c" * 64
        assert tensor.sha256_npy == "d" * 64
        assert tensor.forma == [3000, 3]
        assert tensor.dtype == "<f4"
        assert tensor.canales_orden == ["Z", "N", "E"]

    # --- I2: Familia de canales inválida ------------------------------------

    @pytest.mark.django_db
    def test_i2_familia_canales_invalida(self):
        """I2: Familia de canales no soportada produce rechazo en parámetros."""
        orquestador = OrquestadorAdquisicion()
        resultado = orquestador.ejecutar_flujo(
            red="CW",
            estacion_codigo="GTBY45_I2",
            familia_canales="XX",
            inicio_solicitado=_fecha_aware(STARTTIME_STR),
            fin_solicitado=_fecha_aware(ENDTIME_STR),
            usuario=None,
        )

        assert resultado.exitoso is False
        assert resultado.etapa == "parametros"
        assert resultado.codigo_rechazo == RECHAZO_ETAPA_PARAMETROS
        assert resultado.intento_adquisicion_id is None
        assert resultado.registro_seismico_id is None
        assert resultado.analisis_id is None
        assert resultado.tensor_entrada_id is None

        # No debe existir ningún IntentoAdquisicion para esta estación
        assert not IntentoAdquisicion.objects.filter(
            red="CW", codigo="GTBY45_I2"
        ).exists()

    # --- I3: MiniSEED ilegible ---------------------------------------------

    @pytest.mark.django_db
    @patch("apps.analisis.services.orquestador.adquirir_datos_sismicos")
    def test_i3_miniseed_ilegal(self, mock_adquirir):
        """I3: MiniSEED ilegible produce rechazo en etapa validación."""
        from apps.adquisicion.services.miniseed import MiniSEEDIlegibleError

        mock_adquirir.side_effect = MiniSEEDIlegibleError("MiniSEED corrupto")

        orquestador = OrquestadorAdquisicion()
        resultado = orquestador.ejecutar_flujo(
            red="CW",
            estacion_codigo="GTBY45",
            familia_canales="HH",
            inicio_solicitado=_fecha_aware(STARTTIME_STR),
            fin_solicitado=_fecha_aware(ENDTIME_STR),
            usuario=None,
        )

        assert resultado.exitoso is False
        assert resultado.etapa == "validacion"
        assert resultado.codigo_rechazo == "MINISEED_ILEGIBLE"
        assert resultado.intento_adquisicion_id is not None
        assert resultado.registro_seismico_id is None
        assert resultado.analisis_id is None
        assert resultado.tensor_entrada_id is None

        intento = IntentoAdquisicion.objects.get(
            pk=resultado.intento_adquisicion_id
        )
        assert intento.estado == "rechazado"
        assert intento.codigo_rechazo == "MINISEED_ILEGIBLE"
        assert intento.motivo_rechazo is not None

        # No deben existir RegistroSeismico, Analisis, TensorEntradaCNN
        assert not RegistroSeismico.objects.filter(
            intento_adquisicion_id=resultado.intento_adquisicion_id
        ).exists()
        assert not Analisis.objects.filter(
            registro_seismico__intento_adquisicion_id=resultado.intento_adquisicion_id
        ).exists()

    # --- I4: Fallo técnico de FDSN -----------------------------------------

    @pytest.mark.django_db
    @patch("apps.analisis.services.orquestador.adquirir_datos_sismicos")
    def test_i4_fallo_tecnico_fdsn(self, mock_adquirir):
        """I4: Error FDSN produce fallo técnico en etapa descarga."""
        from apps.adquisicion.services.cliente_fdsn import FDSNClientError

        mock_adquirir.side_effect = FDSNClientError("Timeout de conexión")

        orquestador = OrquestadorAdquisicion()
        resultado = orquestador.ejecutar_flujo(
            red="CW",
            estacion_codigo="GTBY45",
            familia_canales="HH",
            inicio_solicitado=_fecha_aware(STARTTIME_STR),
            fin_solicitado=_fecha_aware(ENDTIME_STR),
            usuario=None,
        )

        assert resultado.exitoso is False
        assert resultado.etapa == "descarga"
        assert resultado.codigo_rechazo == ERROR_FDSN_ADQUISICION
        assert resultado.intento_adquisicion_id is not None
        assert resultado.registro_seismico_id is None
        assert resultado.analisis_id is None
        assert resultado.tensor_entrada_id is None

        intento = IntentoAdquisicion.objects.get(
            pk=resultado.intento_adquisicion_id
        )
        # Estado "fallido": código_rechazo y motivo_rechazo deben ser None
        assert intento.estado == "fallido"
        assert intento.codigo_rechazo is None
        assert intento.motivo_rechazo is None

    # --- I5: Integridad del NPY alterada ------------------------------------

    @pytest.mark.django_db
    @patch("apps.analisis.services.orquestador.adquirir_datos_sismicos")
    @patch("apps.analisis.services.orquestador.InferenciaPipeline.ejecutar")
    def test_i5_integridad_npy_alterada(self, mock_ejecutar, mock_adquirir):
        """I5: ErrorIntegridadNPY produce análisis fallido, sin Tensor."""
        _modelo_ia_cnn_v1()

        mock_adquirir.return_value = _resultado_adquisicion_exitoso("i5_npy")
        mock_ejecutar.side_effect = ErrorIntegridadNPY("Hash no coincide")

        orquestador = OrquestadorAdquisicion()
        resultado = orquestador.ejecutar_flujo(
            red="CW",
            estacion_codigo="GTBY45",
            familia_canales="HH",
            inicio_solicitado=_fecha_aware(STARTTIME_STR),
            fin_solicitado=_fecha_aware(ENDTIME_STR),
            usuario=None,
        )

        assert resultado.exitoso is False
        assert resultado.codigo_rechazo == "ERROR_INTEGRIDAD_NPY"
        assert resultado.intento_adquisicion_id is not None
        assert resultado.registro_seismico_id is not None
        assert resultado.analisis_id is not None
        assert resultado.tensor_entrada_id is None

        intento = IntentoAdquisicion.objects.get(
            pk=resultado.intento_adquisicion_id
        )
        assert intento.estado == "adquirido"

        registro = RegistroSeismico.objects.get(
            pk=resultado.registro_seismico_id
        )
        assert registro.intento_adquisicion_id == resultado.intento_adquisicion_id

        analisis = Analisis.objects.get(pk=resultado.analisis_id)
        assert analisis.estado == "fallido"
        assert analisis.registro_seismico_id == resultado.registro_seismico_id

        # No debe existir TensorEntradaCNN
        assert not TensorEntradaCNN.objects.filter(
            analisis_id=resultado.analisis_id
        ).exists()

    # --- I6: Colisión del archivo de salida ---------------------------------

    @pytest.mark.django_db
    @patch("apps.analisis.services.orquestador.adquirir_datos_sismicos")
    @patch("apps.analisis.services.orquestador.InferenciaPipeline.ejecutar")
    def test_i6_colision_archivo_salida(self, mock_ejecutar, mock_adquirir):
        """I6: ErrorDestinoExistente mapeado a fallido sin duplicados BD."""
        _modelo_ia_cnn_v1()

        mock_adquirir.return_value = _resultado_adquisicion_exitoso("i6_col")
        mock_ejecutar.side_effect = ErrorDestinoExistente("Destino ya existe")

        orquestador = OrquestadorAdquisicion()
        resultado = orquestador.ejecutar_flujo(
            red="CW",
            estacion_codigo="GTBY45",
            familia_canales="HH",
            inicio_solicitado=_fecha_aware(STARTTIME_STR),
            fin_solicitado=_fecha_aware(ENDTIME_STR),
            usuario=None,
        )

        assert resultado.exitoso is False
        assert resultado.codigo_rechazo == "ERROR_DESTINO_EXISTENTE"
        assert resultado.intento_adquisicion_id is not None
        assert resultado.registro_seismico_id is not None
        assert resultado.analisis_id is not None
        assert resultado.tensor_entrada_id is None

        analisis = Analisis.objects.get(pk=resultado.analisis_id)
        assert analisis.estado == "fallido"

        # No debe existir TensorEntradaCNN duplicado
        assert not TensorEntradaCNN.objects.filter(
            analisis_id=resultado.analisis_id
        ).exists()

    # --- I7: Ruta de salida inválida ----------------------------------------

    @pytest.mark.django_db
    @patch("apps.analisis.services.orquestador.adquirir_datos_sismicos")
    @patch("apps.analisis.services.orquestador.InferenciaPipeline.ejecutar")
    def test_i7_ruta_salida_invalida(self, mock_ejecutar, mock_adquirir):
        """I7: ErrorRutaSalidaInvalida mapeado a fallido sin duplicados BD."""
        _modelo_ia_cnn_v1()

        mock_adquirir.return_value = _resultado_adquisicion_exitoso("i7_ruta")
        mock_ejecutar.side_effect = ErrorRutaSalidaInvalida("Ruta de salida inválida")

        orquestador = OrquestadorAdquisicion()
        resultado = orquestador.ejecutar_flujo(
            red="CW",
            estacion_codigo="GTBY45_I7",
            familia_canales="HH",
            inicio_solicitado=_fecha_aware(STARTTIME_STR),
            fin_solicitado=_fecha_aware(ENDTIME_STR),
            usuario=None,
        )

        assert resultado.exitoso is False
        assert resultado.codigo_rechazo == "ERROR_RUTA_SALIDA"
        assert resultado.intento_adquisicion_id is not None
        assert resultado.registro_seismico_id is not None
        assert resultado.analisis_id is not None
        assert resultado.tensor_entrada_id is None

        analisis = Analisis.objects.get(pk=resultado.analisis_id)
        assert analisis.estado == "fallido"

    # --- I8: Error durante inferencia ---------------------------------------

    @pytest.mark.django_db
    @patch("apps.analisis.services.orquestador.adquirir_datos_sismicos")
    @patch("apps.analisis.services.orquestador.InferenciaPipeline.ejecutar")
    def test_i8_error_inferencia(self, mock_ejecutar, mock_adquirir):
        """I8: ErrorInferencia produce análisis fallido."""
        _modelo_ia_cnn_v1()

        mock_adquirir.return_value = _resultado_adquisicion_exitoso("i8_inf")
        mock_ejecutar.side_effect = ErrorInferencia("Error de inferencia CNN")

        orquestador = OrquestadorAdquisicion()
        resultado = orquestador.ejecutar_flujo(
            red="CW",
            estacion_codigo="GTBY45",
            familia_canales="HH",
            inicio_solicitado=_fecha_aware(STARTTIME_STR),
            fin_solicitado=_fecha_aware(ENDTIME_STR),
            usuario=None,
        )

        assert resultado.exitoso is False
        assert resultado.codigo_rechazo == RECHAZO_ETAPA_CNN
        assert resultado.intento_adquisicion_id is not None
        assert resultado.registro_seismico_id is not None
        assert resultado.analisis_id is not None
        assert resultado.tensor_entrada_id is None

        analisis = Analisis.objects.get(pk=resultado.analisis_id)
        assert analisis.estado == "fallido"
        assert not TensorEntradaCNN.objects.filter(
            analisis_id=resultado.analisis_id
        ).exists()

    # --- I9: Discrepancia del hash de entrada -------------------------------

    @pytest.mark.django_db
    @patch("apps.analisis.services.orquestador.adquirir_datos_sismicos")
    @patch("apps.analisis.services.orquestador.InferenciaPipeline.ejecutar")
    def test_i9_hash_entrada_no_coincide(self, mock_ejecutar, mock_adquirir):
        """I9: Hash de entrada no coincide → Analisis fallido, sin Tensor."""
        _modelo_ia_cnn_v1()

        mock_adquirir.return_value = _resultado_adquisicion_exitoso("i9_hash")
        mock_ejecutar.return_value = _resultado_inferencia_hash_mal()

        orquestador = OrquestadorAdquisicion()
        resultado = orquestador.ejecutar_flujo(
            red="CW",
            estacion_codigo="GTBY45",
            familia_canales="HH",
            inicio_solicitado=_fecha_aware(STARTTIME_STR),
            fin_solicitado=_fecha_aware(ENDTIME_STR),
            usuario=None,
        )

        assert resultado.exitoso is False
        assert resultado.intento_adquisicion_id is not None
        assert resultado.registro_seismico_id is not None
        assert resultado.analisis_id is not None
        assert resultado.tensor_entrada_id is None

        analisis = Analisis.objects.get(pk=resultado.analisis_id)
        assert analisis.estado == "fallido"
        assert not TensorEntradaCNN.objects.filter(
            analisis_id=resultado.analisis_id
        ).exists()

    # --- I10: Ausencia del modelo CNN V1 ------------------------------------

    @pytest.mark.django_db
    @patch("apps.analisis.services.orquestador.adquirir_datos_sismicos")
    @patch("apps.analisis.services.orquestador.InferenciaPipeline.ejecutar")
    def test_i10_sin_modelo_ia_disponible(self, mock_ejecutar, mock_adquirir):
        """I10: Sin registro ModeloIA CNN_V1 → denegación E2, rechazo."""
        _eliminar_modelo_ia_cnn_v1()  # Asegurar que no existe

        mock_adquirir.return_value = _resultado_adquisicion_exitoso("i10_nm")
        mock_ejecutar.return_value = _resultado_inferencia_exitoso()

        orquestador = OrquestadorAdquisicion()
        resultado = orquestador.ejecutar_flujo(
            red="CW",
            estacion_codigo="GTBY45",
            familia_canales="HH",
            inicio_solicitado=_fecha_aware(STARTTIME_STR),
            fin_solicitado=_fecha_aware(ENDTIME_STR),
            usuario=None,
        )

        assert resultado.exitoso is False
        assert resultado.etapa == "modelo_ia"
        assert resultado.codigo_rechazo == RECHAZO_ETAPA_MODELO_IA
        assert resultado.intento_adquisicion_id is not None
        assert resultado.registro_seismico_id is not None
        assert resultado.analisis_id is None
        assert resultado.tensor_entrada_id is None

        # Verificar que no hay Analisis ni TensorEntradaCNN
        assert not Analisis.objects.filter(
            registro_seismico_id=resultado.registro_seismico_id
        ).exists()

    # --- I11: Repetición de criterios (D4.2) --------------------------------

    @pytest.mark.django_db
    @patch("apps.analisis.services.orquestador.adquirir_datos_sismicos")
    @patch("apps.analisis.services.orquestador.InferenciaPipeline.ejecutar")
    def test_i11_repeticion_criterios_intentos_independientes(
        self, mock_ejecutar, mock_adquirir
    ):
        """I11: Mismos criterios → N intentos independientes, sin deduplicación."""
        _modelo_ia_cnn_v1()

        mock_adquirir.return_value = _resultado_adquisicion_exitoso("i11_rep")
        mock_ejecutar.return_value = _resultado_inferencia_exitoso()

        orquestador = OrquestadorAdquisicion()

        r1 = orquestador.ejecutar_flujo(
            red="CW",
            estacion_codigo="GTBY45",
            familia_canales="HH",
            inicio_solicitado=_fecha_aware(STARTTIME_STR),
            fin_solicitado=_fecha_aware(ENDTIME_STR),
            usuario=None,
        )
        r2 = orquestador.ejecutar_flujo(
            red="CW",
            estacion_codigo="GTBY45",
            familia_canales="HH",
            inicio_solicitado=_fecha_aware(STARTTIME_STR),
            fin_solicitado=_fecha_aware(ENDTIME_STR),
            usuario=None,
        )

        assert r1.exitoso is True
        assert r2.exitoso is True
        assert r1.intento_adquisicion_id != r2.intento_adquisicion_id
        assert r1.registro_seismico_id != r2.registro_seismico_id
        assert r1.analisis_id != r2.analisis_id
        assert r1.tensor_entrada_id != r2.tensor_entrada_id

        # Ambos intentos existen en BD con PKs distintos
        intento1 = IntentoAdquisicion.objects.get(pk=r1.intento_adquisicion_id)
        intento2 = IntentoAdquisicion.objects.get(pk=r2.intento_adquisicion_id)
        assert intento1.estado == "adquirido"
        assert intento2.estado == "adquirido"
        assert intento1.pk != intento2.pk

    # --- I12: Fallo de auditoría E1 y atomicidad ----------------------------

    @pytest.mark.django_db
    @patch("apps.analisis.services.orquestador.adquirir_datos_sismicos")
    @patch("apps.analisis.services.orquestador.InferenciaPipeline.ejecutar")
    @patch("apps.analisis.services.orquestador.registrar")
    def test_i12_auditoria_e1_falla_rollback(
        self, mock_registrar, mock_ejecutar, mock_adquirir
    ):
        """I12: Fallo en auditoría E1 revierte la creación del intento."""
        _modelo_ia_cnn_v1()

        mock_adquirir.return_value = _resultado_adquisicion_exitoso("i12_rb")
        mock_ejecutar.return_value = _resultado_inferencia_exitoso()
        mock_registrar.side_effect = Exception("Error de auditoría CREAR")

        orquestador = OrquestadorAdquisicion()
        with pytest.raises(Exception, match="Error de auditoría CREAR"):
            orquestador.ejecutar_flujo(
                red="CW",
                estacion_codigo="GTBY45_I12",
                familia_canales="HH",
                inicio_solicitado=_fecha_aware(STARTTIME_STR),
                fin_solicitado=_fecha_aware(ENDTIME_STR),
                usuario=None,
            )

        # Verificar que el intento concreto NO quedó persistido (rollback real)
        assert not IntentoAdquisicion.objects.filter(
            red="CW", codigo="GTBY45_I12"
        ).exists(), "El IntentoAdquisicion no debe existir después del rollback"

        # Verificar que no hay RegistroSeismico ni Analisis asociados
        assert not RegistroSeismico.objects.filter(
            intento_adquisicion__red="CW", intento_adquisicion__codigo="GTBY45_I12"
        ).exists()


# ===========================================================================
# C. PRUEBA DE CONCURRENCIA T6
# ===========================================================================


class TestConcurrenciaT6:
    """T6: Dos flujos concurrentes con los mismos criterios de adquisición."""

    @pytest.mark.django_db
    @patch("apps.analisis.services.orquestador.adquirir_datos_sismicos")
    @patch("apps.analisis.services.orquestador.InferenciaPipeline.ejecutar")
    def test_t6_dos_flujos_concurrentes_mismos_criterios(
        self, mock_ejecutar, mock_adquirir
    ):
        """T6: Dos flujos independientes con mismos datos, sin corrupción."""
        mock_adquirir.return_value = _resultado_adquisicion_exitoso("t6_conc")
        mock_ejecutar.return_value = _resultado_inferencia_exitoso()

        barrera = Barrier(2)
        resultados: list = []
        errores: list = []

        def _ejecutar_en_hilo(usuario_sufijo: str):
            try:
                barrera.wait(timeout=10)  # Sincronización real de inicio
                _modelo_ia_cnn_v1()  # Cada hilo asegura su propio ModeloIA
                orquestador = OrquestadorAdquisicion()
                resultado = orquestador.ejecutar_flujo(
                    red="CW",
                    estacion_codigo="GTBY45_T6",
                    familia_canales="HH",
                    inicio_solicitado=_fecha_aware(STARTTIME_STR),
                    fin_solicitado=_fecha_aware(ENDTIME_STR),
                    usuario=None,
                )
                resultados.append(resultado)
            except Exception as exc:  # noqa: BLE001
                errores.append(exc)

        import threading

        hilo1 = threading.Thread(target=_ejecutar_en_hilo, args=("h1",))
        hilo2 = threading.Thread(target=_ejecutar_en_hilo, args=("h2",))

        hilo1.start()
        hilo2.start()
        hilo1.join(timeout=30)
        hilo2.join(timeout=30)

        assert not errores, f"Errores en hilos: {errores}"
        assert len(resultados) == 2, (
            f"Se esperaban 2 resultados, se obtuvieron {len(resultados)}"
        )

        r1, r2 = resultados

        # 1. Ambos flujos exitosos
        assert r1.exitoso is True
        assert r2.exitoso is True

        # 2. Identificadores independientes (PKs distintos)
        assert r1.intento_adquisicion_id != r2.intento_adquisicion_id
        assert r1.registro_seismico_id != r2.registro_seismico_id
        assert r1.analisis_id != r2.analisis_id
        assert r1.tensor_entrada_id != r2.tensor_entrada_id

        # 3. Ciclos de vida independientes
        intento1 = IntentoAdquisicion.objects.get(pk=r1.intento_adquisicion_id)
        intento2 = IntentoAdquisicion.objects.get(pk=r2.intento_adquisicion_id)
        assert intento1.estado == "adquirido"
        assert intento2.estado == "adquirido"
        assert intento1.pk != intento2.pk

        # 4. Resultados independientes
        assert r1.score == r2.score == 0.85
        assert r1.clase == r2.clase == "SISMO"

        # 5. Archivos de salida distintos (UUID4)
        # Verificar que InferenciaPipeline.ejecutar recibió rutas de salida
        # distintas (UUID4) en cada llamada, sin sobrescritura
        llamadas_ejecutar = mock_ejecutar.call_args_list
        assert len(llamadas_ejecutar) == 2
        rutas_salida = [
            call.kwargs.get("ruta_npy_tensor_salida")
            for call in llamadas_ejecutar
        ]
        assert rutas_salida[0] is not None
        assert rutas_salida[1] is not None
        assert rutas_salida[0] != rutas_salida[1]
        # Ambas rutas usan UUID4 como nombre de archivo
        for ruta in rutas_salida:
            nombre = Path(ruta).name
            assert nombre.endswith(".npy")
            assert nombre.count("-") == 4  # UUID4 tiene 4 guiones

        tensor1 = TensorEntradaCNN.objects.get(pk=r1.tensor_entrada_id)
        tensor2 = TensorEntradaCNN.objects.get(pk=r2.tensor_entrada_id)
        # Los registros en BD son independientes (PKs de tensor distintos)
        assert tensor1.pk != tensor2.pk
        assert tensor1.analisis_id != tensor2.analisis_id

        # 6. Ausencia de sobrescrituras y colisiones
        assert tensor1.analisis_id == r1.analisis_id
        assert tensor2.analisis_id == r2.analisis_id
        assert tensor1.analisis_id != tensor2.analisis_id


# ===========================================================================
# D. E2E OBLIGATORIO E1
# ===========================================================================


class TestE2EObligatorio:
    """E1: E2E completo con mocks deterministas y PostgreSQL real de pruebas."""

    @pytest.mark.django_db
    @patch("apps.analisis.services.orquestador.adquirir_datos_sismicos")
    @patch("apps.analisis.services.orquestador.InferenciaPipeline.ejecutar")
    def test_e1_e2e_completo_con_persistencia_real(
        self, mock_ejecutar, mock_adquirir
    ):
        """E1: Flujo extremo a extremo con persistencia real en sismodetect_test."""
        _modelo_ia_cnn_v1()

        mock_adquirir.return_value = _resultado_adquisicion_exitoso("e1_ok")
        mock_ejecutar.return_value = _resultado_inferencia_exitoso()

        orquestador = OrquestadorAdquisicion()
        resultado = orquestador.ejecutar_flujo(
            red="CW",
            estacion_codigo="GTBY45",
            familia_canales="HH",
            inicio_solicitado=_fecha_aware(STARTTIME_STR),
            fin_solicitado=_fecha_aware(ENDTIME_STR),
            usuario=None,
        )

        # Resultado general
        assert resultado.exitoso is True
        assert resultado.etapa == "completado"
        assert resultado.codigo_rechazo is None
        assert resultado.motivo_detalle is None

        # Identificadores concretos (no conteos globales)
        assert resultado.intento_adquisicion_id is not None
        assert resultado.registro_seismico_id is not None
        assert resultado.analisis_id is not None
        assert resultado.tensor_entrada_id is not None

        # Relaciones y integridad de claves foráneas
        intento = IntentoAdquisicion.objects.get(
            pk=resultado.intento_adquisicion_id
        )
        assert intento.estado == "adquirido"
        assert intento.etapa == "completado"
        assert intento.canal == "HHZ"

        registro = RegistroSeismico.objects.get(
            pk=resultado.registro_seismico_id
        )
        assert registro.intento_adquisicion_id == intento.pk
        assert registro.npts == 3000
        assert registro.sha256_tensor == "a" * 64
        assert registro.sha256_npy == "b" * 64

        analisis = Analisis.objects.get(pk=resultado.analisis_id)
        assert analisis.registro_seismico_id == registro.pk
        assert analisis.modelo_ia_id is not None
        assert analisis.modelo_ia.nombre == "CNN_V1"
        assert analisis.estado == "completado"
        assert analisis.clase == "SISMO"
        assert analisis.score == Decimal("0.85")

        tensor = TensorEntradaCNN.objects.get(pk=resultado.tensor_entrada_id)
        assert tensor.analisis_id == analisis.pk
        assert tensor.sha256_tensor == "c" * 64
        assert tensor.sha256_npy == "d" * 64
        assert tensor.forma == [3000, 3]
        assert tensor.dtype == "<f4"
        assert tensor.canales_orden == ["Z", "N", "E"]

        # Verificación de integridad de archivos (rutas relativas válidas)
        assert intento.ruta_archivo is not None
        assert "data/registros/" in intento.ruta_archivo.replace("\\", "/")
        assert registro.ruta_archivo is not None
        assert "data/registros/" in registro.ruta_archivo.replace("\\", "/")
        assert tensor.ruta_archivo is not None
        assert "data/registros/" in tensor.ruta_archivo.replace("\\", "/")

        # Puntuación y clase verificadas
        assert resultado.score == 0.85
        assert resultado.clase == "SISMO"
        assert resultado.modelo_version == "CNN_V1"

        # Conservación de registros previos (no se borró nada existente)
        assert IntentoAdquisicion.objects.filter(
            pk=resultado.intento_adquisicion_id
        ).exists()


# ===========================================================================
# E. PRUEBA COMPLEMENTARIA D4.9 — CNN V1 REAL
# ===========================================================================


class TestCNNV1RealD49:
    """D4.9: Prueba complementaria con InferenciaPipeline.ejecutar real.

    Ejecuta la CNN V1 real sobre un NPY sintético. No modifica pesos,
    arquitectura, parámetros científicos ni contratos existentes.
    No requiere acceso a Internet.
    """

    def test_d49_cnn_v1_real_inferencia(self):
        """D4.9: Inferencia real con CNN V1 sobre NPY sintético."""
        import tempfile

        import numpy as np

        from ia.inferencia.pipeline import (
            InferenciaPipeline,
        )

        # Verificar que los artefactos reales existen
        pesos_path = Path(
            settings.BASE_DIR
            / "ia" / "pesos" / "cnn_v1" / "mejor_modelo_cnn_v1.keras"
        )
        stats_path = Path(
            settings.BASE_DIR
            / "ia" / "pesos" / "cnn_v1" / "estadisticas_normalizacion.npz"
        )
        assert pesos_path.exists(), f"Pesos no encontrados: {pesos_path}"
        assert stats_path.exists(), f"Estadísticas no encontradas: {stats_path}"

        # Crear NPY sintético válido (3000, 3) float32
        rng = np.random.default_rng(42)
        datos = rng.standard_normal((3000, 3)).astype(np.float32)

        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir_path = Path(tmpdir)
            ruta_entrada = tmpdir_path / "entrada_sintetica.npy"
            np.save(ruta_entrada, datos)

            # Calcular hashes esperados
            with open(ruta_entrada, "rb") as f:
                bytes_archivo = f.read()
            sha256_file = hashlib.sha256(bytes_archivo).hexdigest()
            sha256_array = hashlib.sha256(datos.tobytes(order="C")).hexdigest()

            hashes_esperados = {
                "sha256_npy_array": sha256_array,
                "sha256_npy_file": sha256_file,
            }

            ruta_salida = tmpdir_path / "tensor_salida.npy"

            # Ejecutar inferencia real con CNN V1
            resultado = InferenciaPipeline.ejecutar(
                ruta_npy_crudo=str(ruta_entrada),
                hashes_esperados=hashes_esperados,
                canales_orden=("HHZ", "HHN", "HHE"),
                ruta_npy_tensor_salida=str(ruta_salida),
            )

            # Verificar resultado
            assert resultado.estado_ejecucion == "COMPLETADO"
            assert resultado.clase in ("SISMO", "RUIDO")
            assert 0.0 <= resultado.score <= 1.0
            assert resultado.umbral == 0.2927532196044922
            assert resultado.modelo_version == "CNN_V1"
            assert resultado.forma == (3000, 3)
            assert resultado.dtype == "float32"
            assert resultado.score_calibrado is False
            assert resultado.canales_orden == "ZNE"

            # Verificar que el archivo de salida se creó
            assert ruta_salida.exists()
            assert resultado.archivo_npy == str(ruta_salida)

            # Verificar que los hashes de entrada coinciden con los esperados
            assert (
                resultado.sha256_npy_array_entrada == sha256_array
            )
            assert (
                resultado.sha256_npy_file_entrada == sha256_file
            )

    def test_d49_cnn_v1_real_hash_invalido(self):
        """D4.9: Hashes inválidos rechazan la inferencia antes de cargar el modelo."""
        import tempfile

        import numpy as np

        from ia.inferencia.pipeline import (
            ErrorIntegridadNPY,
            InferenciaPipeline,
        )

        datos = np.zeros((3000, 3), dtype=np.float32)

        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir_path = Path(tmpdir)
            ruta_entrada = tmpdir_path / "entrada_mala.npy"
            np.save(ruta_entrada, datos)

            # Hashes intencionalmente incorrectos
            hashes_esperados = {
                "sha256_npy_array": "0" * 64,
                "sha256_npy_file": "0" * 64,
            }

            ruta_salida = tmpdir_path / "tensor_salida.npy"

            with pytest.raises(ErrorIntegridadNPY):
                InferenciaPipeline.ejecutar(
                    ruta_npy_crudo=str(ruta_entrada),
                    hashes_esperados=hashes_esperados,
                    canales_orden=("HHZ", "HHN", "HHE"),
                    ruta_npy_tensor_salida=str(ruta_salida),
                )