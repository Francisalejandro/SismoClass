"""Servicio de ejecución de análisis de registros sísmicos (Subbloque 5.7.2).

Coordina la ejecución de InferenciaPipeline sobre un RegistroSeismico existente,
la persistencia de Analisis y TensorEntradaCNN, y la gestión segura de archivos
NPY de salida.

No ejecuta adquisición FDSN ni repite servicios de adquisición. Solo ejecuta
inferencia sobre registros ya adquiridos.
"""

from __future__ import annotations

import logging
import os
import tempfile
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from django.conf import settings
from django.db import IntegrityError, transaction

from apps.analisis.models import Analisis, ModeloIA, RegistroSeismico, TensorEntradaCNN
from apps.cuentas.models import Usuario
from apps.cuentas.services.auditoria import registrar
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
# Códigos de rechazo del servicio de ejecución de análisis
# ---------------------------------------------------------------------------

EJECUCION_ERRO_REGISTRO_NO_ENCONTRADO = "REGISTRO_NO_ENCONTRADO"
EJECUCION_ERRO_PERMISOS = "PERMISOS_INSUFICIENTES"
EJECUCION_ERRO_MODELO_NO_DISPONIBLE = "MODELO_IA_NO_DISPONIBLE"
EJECUCION_ERRO_ARCHIVO_NPY_NO_ENCONTRADO = "NPY_ENTRADA_NO_ENCONTRADO"
EJECUCION_ERRO_ARCHIVO_NPY_INVALIDO = "NPY_ENTRADA_INVALIDO"
EJECUCION_ERRO_INFERENCIA = "ERRO_INFERENCIA"
EJECUCION_ERRO_PERSISTENCIA = "ERRO_PERSISTENCIA"
EJECUCION_ERRO_PUBLICACION_ARCHIVO = "ERRO_PUBLICACION_ARCHIVO"

# Directorio de archivos NPY de salida
DIRECTORIO_SALIDA_TENSOR = Path(settings.BASE_DIR) / "data" / "registros"


@dataclass(frozen=True)
class ResultadoEjecucionAnalisis:
    """Resultado de la ejecución de un análisis."""

    exitoso: bool
    analisis_id: int | None
    tensor_entrada_id: int | None
    estado: str
    codigo_rechazo: str | None
    motivo_detalle: str | None
    ruta_archivo: str | None
    sha256_tensor: str | None
    sha256_npy: str | None
    score: float | None
    clase: str | None
    umbral_usado: float | None


class EjecucionAnalisis:
    """Ejecuta el análisis de un RegistroSeismico existente.

    Coordina la inferencia de InferenciaPipeline, la persistencia de
    Analisis y TensorEntradaCNN, y la gestión segura de archivos NPY
    de salida.
    """

    def __init__(self) -> None:
        pass

    def ejecutar(
        self,
        registro_seismico: RegistroSeismico,
        usuario: Usuario | None,
        modelo_ia: ModeloIA,
    ) -> ResultadoEjecucionAnalisis:
        """Ejecuta el análisis de un registro sísmico existente.

        Parámetros
        ----------
        registro_seismico : RegistroSeismico
            Registro sísmico existente cuya ventana NPY se analizará.
        usuario : Usuario | None
            Usuario que solicita el análisis.
        modelo_ia : ModeloIA
            Modelo de IA a utilizar para la inferencia.

        Retorna
        -------
        ResultadoEjecucionAnalisis
            Resultado estructurado de la ejecución.
        """
        # ------------------------------------------------------------------
        # Paso 1: Validar que el registro tenga archivo NPY de entrada
        # ------------------------------------------------------------------
        ruta_archivo_entrada = self._ruta_absoluta(registro_seismico.ruta_archivo)
        if not ruta_archivo_entrada.exists():
            logger.warning(
                "Archivo NPY de entrada no encontrado registro_id=%s ruta=%s",
                registro_seismico.pk,
                registro_seismico.ruta_archivo,
            )
            return self._resultado_error(
                registro_seismico,
                usuario,
                etapa="archivo_entrada",
                codigo_rechazo=EJECUCION_ERRO_ARCHIVO_NPY_NO_ENCONTRADO,
                motivo_detalle=(
                    "No se encontró el archivo de entrada del registro "
                    "sísmico."
                ),
            )

        # ------------------------------------------------------------------
        # Paso 2: Ejecutar InferenciaPipeline sobre el NPY existente
        #         Escribe el tensor final en un archivo temporal.
        # ------------------------------------------------------------------
        ruta_salida_temp = self._ruta_salida_temporal()
        try:
            resultado_inf = InferenciaPipeline.ejecutar(
                ruta_npy_crudo=str(ruta_archivo_entrada),
                hashes_esperados={
                    "sha256_npy_array": registro_seismico.sha256_tensor,
                    "sha256_npy_file": registro_seismico.sha256_npy,
                },
                canales_orden=tuple(registro_seismico.canales_orden),
                ruta_npy_tensor_salida=str(ruta_salida_temp),
            )
        except ErrorIntegridadNPY as exc:
            logger.warning(
                "NPY de entrada inválido registro_id=%s tipo_error=%s detalle=%s",
                registro_seismico.pk,
                type(exc).__name__,
                exc,
            )
            return self._resultado_error(
                registro_seismico,
                usuario,
                etapa="inferencia",
                codigo_rechazo=EJECUCION_ERRO_ARCHIVO_NPY_INVALIDO,
                motivo_detalle=(
                    "El archivo de entrada del registro sísmico no es válido."
                ),
            )
        except ErrorInferencia as exc:
            logger.warning(
                "Error de inferencia registro_id=%s tipo_error=%s detalle=%s",
                registro_seismico.pk,
                type(exc).__name__,
                exc,
            )
            return self._resultado_error(
                registro_seismico,
                usuario,
                etapa="inferencia",
                codigo_rechazo=EJECUCION_ERRO_INFERENCIA,
                motivo_detalle="No se pudo completar la inferencia del análisis.",
            )

        # ------------------------------------------------------------------
        # Paso 3: Publicar archivo definitivo ANTES de la transacción BD.
        #         Si falla la publicación, no hay cambios en BD que compensar.
        # ------------------------------------------------------------------
        ruta_definitiva = (
            Path(settings.BASE_DIR)
            / "data"
            / "registros"
            / f"{uuid.uuid4().hex}.npy"
        )
        ruta_definitiva.parent.mkdir(parents=True, exist_ok=True)
        try:
            self._publicar_archivo_definitivo(
                ruta_temporal=ruta_salida_temp,
                ruta_definitiva=ruta_definitiva,
            )
        except Exception as exc:
            # Limpiar archivo temporal si la publicación falló antes de
            # eliminarlo en _publicar_archivo_definitivo
            self._limpiar_temporal(ruta_temporal=ruta_salida_temp)
            logger.warning(
                "Error al publicar archivo definitivo registro_id=%s "
                "tipo_error=%s detalle=%s",
                registro_seismico.pk,
                type(exc).__name__,
                exc,
            )
            return self._resultado_error(
                registro_seismico,
                usuario,
                etapa="publicacion_archivo",
                codigo_rechazo=EJECUCION_ERRO_PUBLICACION_ARCHIVO,
                motivo_detalle=(
                    "No se pudo guardar el archivo de salida del análisis."
                ),
            )

        # Verificar que el archivo definitivo existe tras la publicación
        if not ruta_definitiva.exists():
            return self._resultado_error(
                registro_seismico,
                usuario,
                etapa="publicacion_archivo",
                codigo_rechazo=EJECUCION_ERRO_PUBLICACION_ARCHIVO,
                motivo_detalle=(
                    "El archivo definitivo no se creó tras la publicación."
                ),
            )

        # ------------------------------------------------------------------
        # Paso 4: Persistir Analisis y TensorEntradaCNN atómicamente.
        #         Si falla la persistencia, retirar el archivo publicado
        #         como compensación (la transacción SQL no cubre filesystem).
        # ------------------------------------------------------------------
        try:
            with transaction.atomic():
                analisis = Analisis.objects.create(
                    registro_seismico=registro_seismico,
                    modelo_ia=modelo_ia,
                    usuario=usuario,
                    score=resultado_inf.score,
                    umbral_usado=resultado_inf.umbral,
                    clase=resultado_inf.clase,
                    estado="completado",
                    resultado_json={
                        "score_calibrado": resultado_inf.score_calibrado,
                        "advertencia_score": resultado_inf.advertencia_score,
                        "modelo_version": resultado_inf.modelo_version,
                        "sha256_npy_array_entrada": (
                            resultado_inf.sha256_npy_array_entrada
                        ),
                        "sha256_npy_file_entrada": (
                            resultado_inf.sha256_npy_file_entrada
                        ),
                        "sha256_npy_array_final": resultado_inf.sha256_npy_array,
                        "sha256_npy_file_final": resultado_inf.sha256_npy_file,
                        "canales_orden": resultado_inf.canales_orden,
                        "estado_ejecucion": resultado_inf.estado_ejecucion,
                    },
                )

                tensor = TensorEntradaCNN.objects.create(
                    analisis=analisis,
                    ruta_archivo=self._ruta_relativa(ruta_definitiva),
                    sha256_tensor=resultado_inf.sha256_npy_array,
                    sha256_npy=resultado_inf.sha256_npy_file,
                    forma=list(resultado_inf.forma),
                    dtype=str(resultado_inf.dtype),
                    canales_orden=list(resultado_inf.canales_orden),
                )

                registrar(
                    objeto=analisis,
                    accion="CREAR",
                    usuario=usuario,
                    detalle={
                        "modelo": "analisis.Analisis",
                        "resumen": (
                            f"Analisis completado para registro "
                            f"{registro_seismico.pk}"
                        ),
                    },
                )
                registrar(
                    objeto=tensor,
                    accion="CREAR",
                    usuario=usuario,
                    detalle={
                        "modelo": "analisis.TensorEntradaCNN",
                        "resumen": (
                            f"Tensor entrada para analisis {analisis.pk}"
                        ),
                    },
                )
        except Exception as exc:
            # COMPENSACIÓN: eliminar el archivo publicado si la BD falló
            try:
                if ruta_definitiva.exists():
                    ruta_definitiva.unlink()
            except OSError:
                pass
            logger.error(
                "Error de persistencia al ejecutar análisis registro_id=%s "
                "tipo_error=%s detalle=%s",
                registro_seismico.pk,
                type(exc).__name__,
                exc,
                exc_info=True,
            )
            return self._resultado_error(
                registro_seismico,
                usuario,
                etapa="persistencia",
                codigo_rechazo=EJECUCION_ERRO_PERSISTENCIA,
                motivo_detalle="No se pudo guardar el resultado del análisis.",
            )

        # ------------------------------------------------------------------
        # Paso 5: Retornar resultado exitoso
        # ------------------------------------------------------------------
        return ResultadoEjecucionAnalisis(
            exitoso=True,
            analisis_id=analisis.pk,
            tensor_entrada_id=tensor.pk,
            estado="completado",
            codigo_rechazo=None,
            motivo_detalle=None,
            ruta_archivo=self._ruta_relativa(ruta_definitiva),
            sha256_tensor=resultado_inf.sha256_npy_array,
            sha256_npy=resultado_inf.sha256_npy_file,
            score=resultado_inf.score,
            clase=resultado_inf.clase,
            umbral_usado=resultado_inf.umbral,
        )

    # ------------------------------------------------------------------
    # Métodos auxiliares privados
    # ------------------------------------------------------------------

    def _ruta_absoluta(self, ruta_relativa: str) -> Path:
        """Convierte una ruta relativa a ruta absoluta basada en BASE_DIR."""
        ruta = Path(ruta_relativa)
        if ruta.is_absolute():
            return ruta
        return Path(settings.BASE_DIR) / ruta

    def _ruta_relativa(self, ruta_absoluta: Path) -> str:
        """Convierte una ruta absoluta en ruta relativa a BASE_DIR."""
        ruta = Path(ruta_absoluta)
        if not ruta.is_absolute():
            ruta = Path(settings.BASE_DIR) / ruta
        ruta_resuelta = ruta.resolve()
        directorio_autorizado = Path(settings.BASE_DIR).resolve()
        try:
            relativa = ruta_resuelta.relative_to(directorio_autorizado)
        except ValueError:
            raise ValueError(
                f"Ruta fuera del directorio autorizado: {ruta_absoluta}"
            )
        relativa_str = str(relativa).replace("\\", "/")
        if not relativa_str.startswith("data/registros/"):
            raise ValueError(
                f"Ruta fuera del directorio autorizado: {ruta_absoluta}"
            )
        return relativa_str

    def _ruta_salida_temporal(self) -> Path:
        """Genera una ruta temporal única para el NPY de salida."""
        nombre_temporal = f".tensor_{uuid.uuid4().hex}.tmp"
        ruta_temporal = Path(settings.BASE_DIR) / "data" / "registros" / "tmp" / nombre_temporal
        ruta_temporal.parent.mkdir(parents=True, exist_ok=True)
        return ruta_temporal

    def _publicar_archivo_definitivo(
        self, ruta_temporal: Path, ruta_definitiva: Path
    ) -> None:
        """Publica el archivo temporal en su ubicación definitiva.

        Usa enlace duro atómico en POSIX para evitar sobrescrituras y
        garantiza que el archivo fuente se elimina tras la publicación.
        """
        if os.name == "nt":
            try:
                os.replace(ruta_temporal, ruta_definitiva)
            except FileExistsError as exc:
                raise ErrorDestinoExistente(
                    "La ruta del tensor de salida ya existe y no se permite "
                    f"sobrescribirla: {ruta_definitiva}"
                ) from exc
            except OSError as exc:
                raise ErrorInferencia(
                    f"No se pudo publicar el NPY final en '{ruta_definitiva}': {exc}"
                ) from exc
        else:
            try:
                os.link(
                    ruta_temporal, ruta_definitiva, follow_symlinks=False
                )
            except FileExistsError as exc:
                raise ErrorDestinoExistente(
                    "La ruta del tensor de salida ya existe y no se permite "
                    f"sobrescribirla: {ruta_definitiva}"
                ) from exc
            except OSError as exc:
                raise ErrorInferencia(
                    f"No se pudo publicar el NPY final en '{ruta_definitiva}': {exc}"
                ) from exc
        try:
            os.unlink(ruta_temporal)
        except FileNotFoundError:
            pass
        except OSError as exc:
            raise ErrorInferencia(
                f"El NPY final quedó publicado, pero no se pudo eliminar el "
                f"archivo temporal '{ruta_temporal}': {exc}"
            ) from exc

    def _limpiar_temporal(
        self, ruta_temporal: Path | None
    ) -> None:
        """Elimina un archivo temporal si existe y pertenece a esta ejecución."""
        if ruta_temporal is None:
            return
        try:
            os.unlink(ruta_temporal)
        except FileNotFoundError:
            pass
        except OSError:
            pass

    def _resultado_error(
        self,
        registro_seismico: RegistroSeismico,
        usuario: Usuario | None,
        etapa: str,
        codigo_rechazo: str,
        motivo_detalle: str,
    ) -> ResultadoEjecucionAnalisis:
        """Construye un ResultadoEjecucionAnalisis con error."""
        return ResultadoEjecucionAnalisis(
            exitoso=False,
            analisis_id=None,
            tensor_entrada_id=None,
            estado=etapa,
            codigo_rechazo=codigo_rechazo,
            motivo_detalle=motivo_detalle,
            ruta_archivo=None,
            sha256_tensor=None,
            sha256_npy=None,
            score=None,
            clase=None,
            umbral_usado=None,
        )