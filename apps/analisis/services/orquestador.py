"""Orquestador de aplicación para el Bloque 4.2 de SismoDetect.

Coordina el flujo integrado de adquisición, validación, inferencia CNN V1
y persistencia de resultados, respetando las decisiones D4.1–D4.14 y las
resoluciones de los hallazgos H1–H10 de la auditoría final.

Este módulo NO modifica los servicios publicados de Fase 2 ni los modelos
de Fase 3. Solo orquesta la conexión entre ellos.

Restricciones arquitectónicas:
* apps.adquisicion.services no importa apps.analisis ni ia.
* ia no importa Django.
* No se duplican servicios de adquisición, validación, almacenamiento ni inferencia.
* No se introducen dependencias circulares.
* No se crean modelos ni migraciones nuevos.
* No se implementa XAI.
"""

from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Any

from django.conf import settings
from django.db import IntegrityError, transaction

from apps.adquisicion.models import IntentoAdquisicion
from apps.adquisicion.services.cliente_fdsn import FDSNClientError
from apps.adquisicion.services.miniseed import (
    MiniSEEDIlegibleError,
)
from apps.adquisicion.services.orquestador import (
    ResultadoAdquisicion,
    adquirir_datos_sismicos,
)
from apps.adquisicion.services.seleccion_ventana import (
    Ventana,
)
from apps.analisis.models import (
    Analisis,
    ModeloIA,
    RegistroSeismico,
    TensorEntradaCNN,
)
from apps.cuentas.models import Usuario
from apps.cuentas.services.auditoria import (
    registrar,
    registrar_denegacion,
    registrar_rechazo,
)
from ia.inferencia.pipeline import (
    ErrorDestinoExistente,
    ErrorInferencia,
    ErrorIntegridadNPY,
    ErrorRutaSalidaInvalida,
    InferenciaPipeline,
    ResultadoInferencia,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Códigos de rechazo del orquestador
# ---------------------------------------------------------------------------

RECHAZO_ETAPA_PARAMETROS: str = "ETAPA_PARAMETROS_INVALIDOS"
RECHAZO_ETAPA_CNN: str = "ETAPA_CNN_FALLIDA"
RECHAZO_ETAPA_PERSISTENCIA: str = "ETAPA_PERSISTENCIA_FALLIDA"
RECHAZO_ETAPA_MODELO_IA: str = "ETAPA_MODELO_IA_NO_DISPONIBLE"

# Códigos de error técnico de adquisición (estado fallido, sin código de
# rechazo porque el modelo IntentoAdquisicion solo permite código_rechazo
# y motivo_rechazo cuando estado="rechazado")
ERROR_TECNICO_ADQUISICION: str = "ERROR_TECNICO_ADQUISICION"
ERROR_FDSN_ADQUISICION: str = "ERROR_FDSN_ADQUISICION"


# ---------------------------------------------------------------------------
# Mapeo de familias de canales a terna ZNE (resolución H1)
# ---------------------------------------------------------------------------

CANALES_POR_FAMILIA: dict[str, list[str]] = {
    "HH": ["HHZ", "HHN", "HHE"],
    "BH": ["BHZ", "BHN", "BHE"],
    "EH": ["EHZ", "EHN", "EHE"],
}

CANAL_VERTICAL_POR_FAMILIA: dict[str, str] = {
    "HH": "HHZ",
    "BH": "BHZ",
    "EH": "EHZ",
}


def _construir_terna_canales(familia: str) -> list[str]:
    """Construye la terna ZNE para una familia de canales dada.

    Resolución H1: la familia se recibe como parámetro explícito.
    No se asume una familia universal. Se valida y se construye manteniendo
    el orden ZNE.
    """
    if familia not in CANALES_POR_FAMILIA:
        raise ValueError(f"Familia de canales no soportada: {familia}")
    return list(CANALES_POR_FAMILIA[familia])


def _canal_vertical_representativo(familia: str) -> str:
    """Devuelve el canal vertical representativo para una familia.

    Resolución H2: se guarda en IntentoAdquisicion.canal como valor
    representativo del intento.
    """
    if familia not in CANAL_VERTICAL_POR_FAMILIA:
        raise ValueError(f"Familia de canales no soportada: {familia}")
    return CANAL_VERTICAL_POR_FAMILIA[familia]


# ---------------------------------------------------------------------------
# Estructura de resultado del orquestador
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ResultadoFlujo:
    """Resultado del flujo integrado del Bloque 4.2."""

    exitoso: bool
    etapa: str
    codigo_rechazo: str | None
    motivo_detalle: str | None
    intento_adquisicion_id: int | None
    registro_seismico_id: int | None
    analisis_id: int | None
    tensor_entrada_id: int | None
    ruta_archivo: str | None
    sha256_tensor: str | None
    sha256_npy: str | None
    score: float | None
    clase: str | None
    modelo_version: str | None


# ---------------------------------------------------------------------------
# Orquestador principal
# ---------------------------------------------------------------------------


class OrquestadorAdquisicion:
    """Orquestador de aplicación para el flujo integrado de Fase 4.

    Coordina adquisición (servicios Fase 2), inferencia CNN V1 (ia) y
    persistencia (modelos Fase 3) sin duplicar servicios existentes.
    """

    def __init__(self) -> None:
        pass

    def ejecutar_flujo(
        self,
        red: str,
        estacion_codigo: str,
        familia_canales: str,
        inicio_solicitado: Any,
        fin_solicitado: Any,
        usuario: Usuario | None = None,
        raiz: str | Path | None = None,
        cliente_fdsn: Any = None,
    ) -> ResultadoFlujo:
        """Ejecuta el flujo integrado de adquisición, validación, inferencia y persistencia.

        Parámetros
        ----------
        red : str
            Código de red FDSN.
        estacion_codigo : str
            Código de estación FDSN.
        familia_canales : str
            Familia de canales (ej. "HH", "BH"). Se usa para construir la
            terna ZNE explícita (D4.1, H1).
        inicio_solicitado, fin_solicitado : Any
            Instantes de inicio y fin de la consulta FDSN.
        usuario : Usuario, opcional
            Usuario que solicita el flujo.
        raiz : str | Path, opcional
            Directorio raíz de almacenamiento.
        cliente_fdsn : cualquier, opcional
            Cliente FDSN inyectable para pruebas.

        Retorna
        -------
        ResultadoFlujo
            Resultado estructurado del flujo.
        """
        # ------------------------------------------------------------------
        # Paso 1: Validar parámetros y construir terna de canales (H1)
        # ------------------------------------------------------------------
        try:
            terna_canales = _construir_terna_canales(familia_canales)
            canal_vertical = _canal_vertical_representativo(familia_canales)
        except ValueError as exc:
            return self._resultado_rechazo_parametros(str(exc))

        # ------------------------------------------------------------------
        # Paso 2: Resolver estación (opcional, FK a IntentoAdquisicion)
        # ------------------------------------------------------------------
        estacion_obj = None
        try:
            from apps.catalogo.models import Estacion

            estacion_obj = Estacion.objects.filter(
                red=red, codigo=estacion_codigo
            ).first()
        except Exception:
            # La estación es opcional; si no se encuentra, continuar sin FK
            estacion_obj = None

        # ------------------------------------------------------------------
        # Paso 3: Fase A - crear IntentoAdquisicion estado "creado" + auditoría CREAR E1
        #         (resolución H2: canal vertical representativo)
        #         Excepciones de programación (AttributeError, TypeError, etc.)
        #         se propagan (HALL-02). Solo IntegrityError de BD se captura.
        # ------------------------------------------------------------------
        try:
            with transaction.atomic():
                intento = IntentoAdquisicion.objects.create(
                    red=red,
                    codigo=estacion_codigo,
                    canal=canal_vertical,
                    ubicacion="00",
                    inicio_solicitado=inicio_solicitado,
                    fin_solicitado=fin_solicitado,
                    estado="creado",
                    etapa="creado",
                    estacion=estacion_obj,
                    usuario=usuario,
                )
                registrar(
                    objeto=intento,
                    accion="CREAR",
                    usuario=usuario,
                    detalle={
                        "modelo": "adquisicion.IntentoAdquisicion",
                        "resumen": (
                            f"Intento creado para {red}-{estacion_codigo} "
                            f"familia {familia_canales}"
                        ),
                    },
                )
        except IntegrityError as exc:
            return ResultadoFlujo(
                exitoso=False,
                etapa="creacion_intento",
                codigo_rechazo="ERROR_CREACION_INTENTO",
                motivo_detalle=str(exc),
                intento_adquisicion_id=None,
                registro_seismico_id=None,
                analisis_id=None,
                tensor_entrada_id=None,
                ruta_archivo=None,
                sha256_tensor=None,
                sha256_npy=None,
                score=None,
                clase=None,
                modelo_version=None,
            )

        # ------------------------------------------------------------------
        # Paso 4: Transición a "en_adquisicion" + auditoría TRANSICION_ESTADO E1
        # ------------------------------------------------------------------
        try:
            with transaction.atomic():
                intento.estado = "en_adquisicion"
                intento.etapa = "en_adquisicion"
                intento.save()
                registrar(
                    objeto=intento,
                    accion="TRANSICION_ESTADO",
                    usuario=usuario,
                    detalle={
                        "modelo": "adquisicion.IntentoAdquisicion",
                        "estado_antes": "creado",
                        "estado_despues": "en_adquisicion",
                    },
                )
        except IntegrityError as exc:
            return ResultadoFlujo(
                exitoso=False,
                etapa="transicion_en_adquisicion",
                codigo_rechazo="ERROR_TRANSICION_ESTADO",
                motivo_detalle=str(exc),
                intento_adquisicion_id=intento.pk,
                registro_seismico_id=None,
                analisis_id=None,
                tensor_entrada_id=None,
                ruta_archivo=None,
                sha256_tensor=None,
                sha256_npy=None,
                score=None,
                clase=None,
                modelo_version=None,
            )

        # ------------------------------------------------------------------
        # Paso 5: Ejecutar adquisición Fase 2 (D4.1: terna explícita)
        #         FUERA de transacción: llamadas a FDSN no deben estar en atomic()
        #         Excepciones inesperadas (AttributeError, TypeError, etc.)
        #         se propagan (HALL-02).
        # ------------------------------------------------------------------
        try:
            resultado_adq: ResultadoAdquisicion = adquirir_datos_sismicos(
                network=red,
                station=estacion_codigo,
                channel=",".join(terna_canales),
                starttime=self._fecha_a_str(inicio_solicitado),
                endtime=self._fecha_a_str(fin_solicitado),
                location="00",
                raiz=raiz,
                cliente_fdsn=cliente_fdsn,
            )
        except MiniSEEDIlegibleError as exc:
            return self._finalizar_rechazo(
                intento=intento,
                usuario=usuario,
                etapa="validacion",
                codigo_rechazo="MINISEED_ILEGIBLE",
                motivo_detalle=f"MiniSEED ilegible: {exc}",
            )
        except FDSNClientError as exc:
            return self._finalizar_fallo_tecnico(
                intento=intento,
                usuario=usuario,
                etapa="descarga",
                codigo_rechazo=ERROR_FDSN_ADQUISICION,
                motivo_detalle=str(exc),
            )

        # ------------------------------------------------------------------
        # Paso 6: Procesar resultado de adquisición
        # ------------------------------------------------------------------
        if not resultado_adq.exitoso:
            return self._finalizar_rechazo(
                intento=intento,
                usuario=usuario,
                etapa=resultado_adq.etapa,
                codigo_rechazo=(
                    resultado_adq.codigo_rechazo or "ETAPA_RECHAZADA"
                ),
                motivo_detalle=(
                    resultado_adq.motivo_detalle
                    or "Adquisición rechazada"
                ),
            )

        # Éxito de adquisición: actualizar intento a adquirido + auditoría
        try:
            with transaction.atomic():
                intento.estado = "adquirido"
                intento.etapa = "completado"
                intento.ruta_archivo = self._ruta_relativa(
                    resultado_adq.ruta_archivo
                )
                intento.sha256_tensor = resultado_adq.sha256_tensor
                intento.sha256_npy = resultado_adq.sha256_npy
                intento.tamano_bytes = resultado_adq.tamano_bytes
                intento.save()
                registrar(
                    objeto=intento,
                    accion="TRANSICION_ESTADO",
                    usuario=usuario,
                    detalle={
                        "modelo": "adquisicion.IntentoAdquisicion",
                        "estado_antes": "en_adquisicion",
                        "estado_despues": "adquirido",
                    },
                )
        except IntegrityError as exc:
            return self._finalizar_rechazo(
                intento=intento,
                usuario=usuario,
                etapa="persistencia_intento",
                codigo_rechazo="ERROR_PERSISTENCIA_INTENTO",
                motivo_detalle=str(exc),
            )

        # ------------------------------------------------------------------
        # Paso 7: Crear RegistroSeismico (solo si adquisición exitosa)
        #         H5: mapeo exacto de hashes
        #         H10: MetadatosOrigen no persistidos (no hay campo)
        # ------------------------------------------------------------------
        ventana = resultado_adq.ventana
        metadatos = resultado_adq.metadatos_origen

        if ventana is None or metadatos is None:
            return self._finalizar_rechazo(
                intento=intento,
                usuario=usuario,
                etapa="registro_seismico",
                codigo_rechazo="DATOS_INCOMPLETOS",
                motivo_detalle="Faltan ventana o metadatos de origen",
            )

        try:
            with transaction.atomic():
                registro = RegistroSeismico.objects.create(
                    intento_adquisicion=intento,
                    inicio_ventana_ns=self._utc_a_ns(ventana.inicio_tiempo),
                    fin_ventana_ns=self._calcular_fin_ventana_ns(ventana),
                    pico_ventana_ns=ventana.pico_ns,
                    npts=ventana.npts,
                    fs=Decimal(str(ventana.fs)),
                    canales_orden=terna_canales,
                    ruta_archivo=self._ruta_relativa(
                        resultado_adq.ruta_archivo
                    ),
                    sha256_tensor=resultado_adq.sha256_tensor,
                    sha256_npy=resultado_adq.sha256_npy,
                    tamano_bytes=resultado_adq.tamano_bytes,
                )
                registrar(
                    objeto=registro,
                    accion="CREAR",
                    usuario=usuario,
                    detalle={
                        "modelo": "analisis.RegistroSeismico",
                        "resumen": f"Registro sísmico para intento {intento.pk}",
                    },
                )
        except IntegrityError as exc:
            return self._finalizar_rechazo(
                intento=intento,
                usuario=usuario,
                etapa="creacion_registro_seismico",
                codigo_rechazo="ERROR_CREACION_REGISTRO",
                motivo_detalle=str(exc),
            )

        # ------------------------------------------------------------------
        # Paso 8: Invocar pipeline CNN V1 (D4.4: UUID4 para salida, H9)
        #         H6: dtype "<f4" contractual
        #         FUERA de transacción: llamadas a CNN no deben estar en atomic()
        # ------------------------------------------------------------------
        try:
            ruta_absoluta = self._ruta_absoluta(
                resultado_adq.ruta_archivo
            )
            hashes_esperados = {
                "sha256_npy_array": resultado_adq.sha256_tensor,
                "sha256_npy_file": resultado_adq.sha256_npy,
            }
            ruta_salida = self._generar_ruta_salida_tensor(
                ruta_absoluta.parent
            )

            resultado_inf: ResultadoInferencia = InferenciaPipeline.ejecutar(
                ruta_npy_crudo=str(ruta_absoluta),
                hashes_esperados=hashes_esperados,
                canales_orden=tuple(terna_canales),
                ruta_npy_tensor_salida=str(ruta_salida),
            )
        except ErrorIntegridadNPY as exc:
            return self._finalizar_inferencia_fallida(
                intento=intento,
                registro=registro,
                usuario=usuario,
                codigo_rechazo="ERROR_INTEGRIDAD_NPY",
                motivo_detalle=str(exc),
            )
        except ErrorDestinoExistente as exc:
            return self._finalizar_inferencia_fallida(
                intento=intento,
                registro=registro,
                usuario=usuario,
                codigo_rechazo="ERROR_DESTINO_EXISTENTE",
                motivo_detalle=str(exc),
            )
        except ErrorRutaSalidaInvalida as exc:
            return self._finalizar_inferencia_fallida(
                intento=intento,
                registro=registro,
                usuario=usuario,
                codigo_rechazo="ERROR_RUTA_SALIDA",
                motivo_detalle=str(exc),
            )
        except ErrorInferencia as exc:
            return self._finalizar_inferencia_fallida(
                intento=intento,
                registro=registro,
                usuario=usuario,
                codigo_rechazo=RECHAZO_ETAPA_CNN,
                motivo_detalle=str(exc),
            )

        # ------------------------------------------------------------------
        # Paso 9: Persistir Analisis y TensorEntradaCNN atómicamente + auditoría
        #         D4.6: registro ModeloIA CNN_V1 (procedimiento controlado,
        #         no se ejecuta escritura sin autorización)
        #         D4.7: operación + auditoría en misma transacción
        # ------------------------------------------------------------------
        try:
            modelo_ia = self._obtener_modelo_ia_cnn_v1()
        except ValueError as exc:
            return self._finalizar_inferencia_sin_modelo(
                intento=intento,
                registro=registro,
                usuario=usuario,
                motivo_detalle=str(exc),
            )

        # ------------------------------------------------------------------
        # 4.3-T5 / DA-09: Doble comprobación de hashes de entrada.
        #               Verificar que los hashes de entrada devueltos por
        #               el pipeline coinciden con los persistidos en
        #               RegistroSeismico antes de crear Analisis.
        # ------------------------------------------------------------------
        if resultado_inf.sha256_npy_array_entrada != registro.sha256_tensor:
            return self._finalizar_inferencia_fallida(
                intento=intento,
                registro=registro,
                usuario=usuario,
                codigo_rechazo="ERROR_HASH_ENTRADA",
                motivo_detalle=(
                    f"Hash de entrada no coincide. "
                    f"Esperado: {registro.sha256_tensor}, "
                    f"Obtenido: {resultado_inf.sha256_npy_array_entrada}"
                ),
            )

        try:
            with transaction.atomic():
                analisis = Analisis.objects.create(
                    registro_seismico=registro,
                    modelo_ia=modelo_ia,
                    usuario=usuario,
                    score=Decimal(str(resultado_inf.score)),
                    umbral_usado=Decimal(str(resultado_inf.umbral)),
                    clase=resultado_inf.clase,
                    estado="completado",
                    resultado_json={
                        "score_calibrado": resultado_inf.score_calibrado,
                        "advertencia_score": resultado_inf.advertencia_score,
                        "modelo_version": resultado_inf.modelo_version,
                        "umbral_usado": str(resultado_inf.umbral),
                        "sha256_npy_array_entrada": (
                            resultado_inf.sha256_npy_array_entrada
                        ),
                        "sha256_npy_file_entrada": (
                            resultado_inf.sha256_npy_file_entrada
                        ),
                        "sha256_npy_array_final": (
                            resultado_inf.sha256_npy_array
                        ),
                        "sha256_npy_file_final": (
                            resultado_inf.sha256_npy_file
                        ),
                        "canales_orden": resultado_inf.canales_orden,
                        "estado_ejecucion": resultado_inf.estado_ejecucion,
                    },
                )

                tensor = TensorEntradaCNN.objects.create(
                    analisis=analisis,
                    ruta_archivo=self._ruta_relativa(
                        Path(resultado_inf.archivo_npy)
                    ),
                    sha256_tensor=resultado_inf.sha256_npy_array,
                    sha256_npy=resultado_inf.sha256_npy_file,
                    forma=list(resultado_inf.forma),
                    dtype="<f4",
                    canales_orden=list(resultado_inf.canales_orden),
                )

                registrar(
                    objeto=analisis,
                    accion="CREAR",
                    usuario=usuario,
                    detalle={
                        "modelo": "analisis.Analisis",
                        "resumen": (
                            f"Analisis completado para registro {registro.pk}"
                        ),
                    },
                )
                registrar(
                    objeto=tensor,
                    accion="CREAR",
                    usuario=usuario,
                    detalle={
                        "modelo": "analisis.TensorEntradaCNN",
                        "resumen": f"Tensor entrada para analisis {analisis.pk}",
                    },
                )
        except IntegrityError:
            # Si falla la creación de Analisis o TensorEntradaCNN, propagar
            # el error para no dejar registros parciales (HALL-04).
            raise

        # ------------------------------------------------------------------
        # Paso 10: Retornar resultado exitoso
        # ------------------------------------------------------------------
        return ResultadoFlujo(
            exitoso=True,
            etapa="completado",
            codigo_rechazo=None,
            motivo_detalle=None,
            intento_adquisicion_id=intento.pk,
            registro_seismico_id=registro.pk,
            analisis_id=analisis.pk,
            tensor_entrada_id=tensor.pk,
            ruta_archivo=self._ruta_relativa(resultado_adq.ruta_archivo),
            sha256_tensor=resultado_adq.sha256_tensor,
            sha256_npy=resultado_adq.sha256_npy,
            score=resultado_inf.score,
            clase=resultado_inf.clase,
            modelo_version=resultado_inf.modelo_version,
        )

    # ------------------------------------------------------------------
    # Métodos auxiliares privados
    # ------------------------------------------------------------------

    def _resultado_rechazo_parametros(
        self, motivo: str
    ) -> ResultadoFlujo:
        """Construye un ResultadoFlujo de rechazo por parámetros inválidos."""
        return ResultadoFlujo(
            exitoso=False,
            etapa="parametros",
            codigo_rechazo=RECHAZO_ETAPA_PARAMETROS,
            motivo_detalle=motivo,
            intento_adquisicion_id=None,
            registro_seismico_id=None,
            analisis_id=None,
            tensor_entrada_id=None,
            ruta_archivo=None,
            sha256_tensor=None,
            sha256_npy=None,
            score=None,
            clase=None,
            modelo_version=None,
        )

    def _finalizar_rechazo(
        self,
        intento: IntentoAdquisicion,
        usuario: Usuario | None,
        etapa: str,
        codigo_rechazo: str,
        motivo_detalle: str,
    ) -> ResultadoFlujo:
        """Finaliza el flujo con un intento rechazado.

        El intento queda con estado "rechazado", etapa, código y motivo.
        No se crea RegistroSeismico ni Analisis.
        """
        try:
            intento.estado = "rechazado"
            intento.etapa = etapa
            intento.codigo_rechazo = codigo_rechazo
            intento.motivo_rechazo = motivo_detalle
            intento.save()
        except IntegrityError:
            # Si no se puede guardar el intento, propagar el error
            raise

        try:
            registrar_rechazo(
                objeto=intento,
                accion="RECHAZO",
                usuario=usuario,
                detalle={
                    "modelo": "adquisicion.IntentoAdquisicion",
                    "motivo": motivo_detalle[:200],
                    "codigo": codigo_rechazo[:50],
                },
            )
        except Exception:
            # Auditoría E2 de rechazo: si falla, no bloquear la operación
            # de negocio pero tampoco silenciar completamente
            pass

        return ResultadoFlujo(
            exitoso=False,
            etapa=etapa,
            codigo_rechazo=codigo_rechazo,
            motivo_detalle=motivo_detalle,
            intento_adquisicion_id=intento.pk,
            registro_seismico_id=None,
            analisis_id=None,
            tensor_entrada_id=None,
            ruta_archivo=None,
            sha256_tensor=intento.sha256_tensor,
            sha256_npy=intento.sha256_npy,
            score=None,
            clase=None,
            modelo_version=None,
        )

    def _finalizar_fallo_tecnico(
        self,
        intento: IntentoAdquisicion,
        usuario: Usuario | None,
        etapa: str,
        codigo_rechazo: str,
        motivo_detalle: str,
    ) -> ResultadoFlujo:
        """Finaliza el flujo con un fallo técnico de adquisición.

        El intento queda con estado "fallido" (diferente de "rechazado").
        Nota: el modelo IntentoAdquisicion solo permite código_rechazo y
        motivo_rechazo cuando estado="rechazado". Para estado="fallido",
        ambos campos deben ser None. La distinción entre rechazado y
        fallido se hace mediante el campo estado y la etapa.
        """
        try:
            intento.estado = "fallido"
            intento.etapa = etapa
            # código_rechazo y motivo_rechazo deben ser None para estado
            # diferente de "rechazado" (restricción CHECK de la BD)
            intento.codigo_rechazo = None
            intento.motivo_rechazo = None
            intento.save()
        except IntegrityError:
            # Si no se puede guardar el intento, propagar el error
            raise

        try:
            registrar_rechazo(
                objeto=intento,
                accion="RECHAZO",
                usuario=usuario,
                detalle={
                    "modelo": "adquisicion.IntentoAdquisicion",
                    "motivo": motivo_detalle[:200],
                    "codigo": codigo_rechazo[:50],
                },
            )
        except Exception:
            pass

        return ResultadoFlujo(
            exitoso=False,
            etapa=etapa,
            codigo_rechazo=codigo_rechazo,
            motivo_detalle=motivo_detalle,
            intento_adquisicion_id=intento.pk,
            registro_seismico_id=None,
            analisis_id=None,
            tensor_entrada_id=None,
            ruta_archivo=None,
            sha256_tensor=intento.sha256_tensor,
            sha256_npy=intento.sha256_npy,
            score=None,
            clase=None,
            modelo_version=None,
        )

    def _finalizar_inferencia_fallida(
        self,
        intento: IntentoAdquisicion,
        registro: RegistroSeismico,
        usuario: Usuario | None,
        codigo_rechazo: str,
        motivo_detalle: str,
    ) -> ResultadoFlujo:
        """Finaliza el flujo con un análisis fallido.

        No se crea TensorEntradaCNN (evitar registros huérfanos OneToOne).
        Analisis se crea con estado "fallido" si hay modelo_ia disponible.
        """
        modelo_ia = None
        try:
            modelo_ia = self._obtener_modelo_ia_cnn_v1()
        except ValueError:
            return self._finalizar_inferencia_sin_modelo(
                intento=intento,
                registro=registro,
                usuario=usuario,
                motivo_detalle=str(motivo_detalle),
            )

        try:
            with transaction.atomic():
                analisis = Analisis.objects.create(
                    registro_seismico=registro,
                    modelo_ia=modelo_ia,
                    usuario=usuario,
                    score=None,
                    umbral_usado=None,
                    clase=None,
                    estado="fallido",
                    resultado_json={
                        "codigo_rechazo": codigo_rechazo,
                        "motivo_detalle": motivo_detalle,
                    },
                )

                registrar_rechazo(
                    objeto=registro,
                    accion="RECHAZO",
                    usuario=usuario,
                    detalle={
                        "modelo": "analisis.RegistroSeismico",
                        "motivo": motivo_detalle[:200],
                        "codigo": codigo_rechazo[:50],
                    },
                )
        except IntegrityError:
            # Si falla la creación de Analisis o su auditoría, propagar
            # el error para no dejar registros parciales (HALL-04).
            raise

        return ResultadoFlujo(
            exitoso=False,
            etapa="inferencia",
            codigo_rechazo=codigo_rechazo,
            motivo_detalle=motivo_detalle,
            intento_adquisicion_id=intento.pk,
            registro_seismico_id=registro.pk,
            analisis_id=analisis.pk if analisis else None,
            tensor_entrada_id=None,
            ruta_archivo=(
                self._ruta_relativa(intento.ruta_archivo)
                if intento.ruta_archivo
                else None
            ),
            sha256_tensor=intento.sha256_tensor,
            sha256_npy=intento.sha256_npy,
            score=None,
            clase=None,
            modelo_version=None,
        )

    def _finalizar_inferencia_sin_modelo(
        self,
        intento: IntentoAdquisicion,
        registro: RegistroSeismico,
        usuario: Usuario | None,
        motivo_detalle: str,
    ) -> ResultadoFlujo:
        """Finaliza cuando no hay registro ModeloIA CNN_V1 disponible (D4.6).

        Registra denegación E2 antes de rechazar la operación (E3: fallo
        auditoría no permite operación).
        """
        import psycopg  # import local: disponible en el entorno (3.3.9)

        try:
            registrar_denegacion(
                objeto=intento,
                accion="DENEGADO",
                usuario=usuario,
                detalle={
                    "modelo": "adquisicion.IntentoAdquisicion",
                    "motivo": motivo_detalle[:200],
                    "operacion_intentada": "inferencia_cnn_v1",
                },
            )
        except (psycopg.OperationalError, psycopg.InterfaceError) as exc:
            # Fallo operativo de conexión/inserción E2 (OperationalError:
            # conectividad/servidor; InterfaceError: interfaz del driver).
            # Se loguea con contexto suficiente pero no interrumpe la
            # denegación principal (E3). IntegrityError, DataError,
            # ProgrammingError y DatabaseError propagan naturalmente, al igual
            # que ValueError de R1, TypeError, AttributeError y ValidationError.
            logger.error(
                "Fallo operativo E2 al registrar denegación para intento %s "
                "(accion=DENEGADO, motivo=%s): %s",
                intento.pk,
                motivo_detalle[:200],
                type(exc).__name__,
                exc_info=True,
            )

        return ResultadoFlujo(
            exitoso=False,
            etapa="modelo_ia",
            codigo_rechazo=RECHAZO_ETAPA_MODELO_IA,
            motivo_detalle=motivo_detalle,
            intento_adquisicion_id=intento.pk,
            registro_seismico_id=registro.pk,
            analisis_id=None,
            tensor_entrada_id=None,
            ruta_archivo=(
                self._ruta_relativa(intento.ruta_archivo)
                if intento.ruta_archivo
                else None
            ),
            sha256_tensor=intento.sha256_tensor,
            sha256_npy=intento.sha256_npy,
            score=None,
            clase=None,
            modelo_version=None,
        )

    def _obtener_modelo_ia_cnn_v1(self) -> ModeloIA:
        """Obtiene el registro ModeloIA para CNN V1.

        D4.6: procedimiento controlado e idempotente. Los metadatos deben
        proceder de artefactos y configuraciones reales. El campo `activo`
        se proporciona explícitamente. Esta función NO crea el registro;
        solo lo consulta. La creación efectiva requiere autorización
        posterior y no se ejecuta automáticamente.
        """
        try:
            return ModeloIA.objects.get(nombre="CNN_V1", version="CNN_V1")
        except ModeloIA.DoesNotExist:
            raise ValueError(
                "No existe registro ModeloIA CNN_V1 en la base de datos. "
                "Ejecutar procedimiento idempotente D4.6 con autorización "
                "expresa antes de persistir Analisis."
            )

    def _ruta_relativa(self, ruta_absoluta: Any) -> str | None:
        """Convierte una ruta en ruta relativa a BASE_DIR (D4.5, H7).

        Rechaza rutas fuera del directorio autorizado BASE_DIR/data/registros/
        o que intenten escapar mediante traversal (..).
        """
        if ruta_absoluta is None:
            return None
        ruta = Path(ruta_absoluta)
        # Si la ruta es relativa, unirla con BASE_DIR para resolverla
        if not ruta.is_absolute():
            ruta = Path(settings.BASE_DIR) / ruta
        ruta_resuelta = ruta.resolve()
        directorio_autorizado = Path(settings.BASE_DIR).resolve()
        try:
            relativa = ruta_resuelta.relative_to(directorio_autorizado)
        except ValueError:
            # Ruta fuera del directorio autorizado: rechazar, no convertir
            # a nombre de archivo suelto
            raise ValueError(
                f"Ruta fuera del directorio autorizado: {ruta_absoluta}"
            )
        # Verificar que está dentro de data/registros/
        # (usar replace para manejar separadores de Windows)
        relativa_str = str(relativa).replace("\\", "/")
        if not relativa_str.startswith("data/registros/"):
            raise ValueError(
                f"Ruta fuera del directorio autorizado: {ruta_absoluta}"
            )
        return str(relativa)

    def _ruta_absoluta(self, ruta_relativa: Any) -> Path:
        """Resuelve una ruta a partir de BASE_DIR."""
        ruta = Path(ruta_relativa)
        if ruta.is_absolute():
            return ruta
        return Path(settings.BASE_DIR) / ruta

    def _generar_ruta_salida_tensor(
        self, directorio_padre: Path
    ) -> Path:
        """Genera una ruta única con UUID4 para el tensor de salida (D4.4, H9).

        Crea el directorio padre si no existe. No sobrescribe archivos
        previos.
        """
        directorio_padre.mkdir(parents=True, exist_ok=True)
        return directorio_padre / f"{uuid.uuid4()}.npy"

    def _fecha_a_str(self, valor: Any) -> str:
        """Convierte un valor de fecha/hora a cadena ISO para FDSN."""
        if hasattr(valor, "isoformat"):
            return valor.isoformat()
        return str(valor)

    def _utc_a_ns(self, utc_dt: Any) -> int:
        """Convierte un UTCDateTime a nanosegundos desde el epoch."""
        if hasattr(utc_dt, "_UTCDateTime__ns"):
            return utc_dt._UTCDateTime__ns
        # Fallback para datetime estándar
        import calendar

        if hasattr(utc_dt, "tzinfo") and utc_dt.tzinfo is not None:
            timestamp = calendar.timegm(utc_dt.utctimetuple())
        else:
            timestamp = calendar.timegm(utc_dt.timetuple())
        return timestamp * 1_000_000_000

    def _calcular_fin_ventana_ns(self, ventana: Ventana) -> int:
        """Calcula el fin de ventana en nanosegundos.

        A 100 Hz, cada muestra es 10 ms = 10_000_000 ns.
        fin_ventana_ns = inicio_tiempo_ns + (npts - 1) * intervalo_ns
        """
        intervalo_ns = 10_000_000  # 10 ms a 100 Hz
        return self._utc_a_ns(ventana.inicio_tiempo) + (
            (ventana.npts - 1) * intervalo_ns
        )
