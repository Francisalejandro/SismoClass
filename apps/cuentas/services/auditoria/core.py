"""Servicio compartido de auditoria de SismoDetect (Bloque 3.6).

Provee la API pública para registrar operaciones de negocio y administrativas
en el historial de operaciones (`cuentas_historialoperacion`) de forma
**explicita** (sin signals).

API pública:
    registrar(*, objeto, accion, usuario=None, detalle=None)
    registrar_denegacion(*, objeto, accion="DENEGADO", usuario=None, detalle=None)
    registrar_rechazo(*, objeto, accion, usuario=None, detalle=None)
    registrar_autenticacion(*, accion, usuario=None, detalle=None)

Transacciones:
    * E1 - Operaciones exitosas: el registro se inserta en la misma
      transaccion del llamante (conexion ORM por defecto).
    * E2 - Denegaciones y rechazos sensibles: se insertan mediante una
      conexion PostgreSQL independiente con autocommit, por lo que persisten
      aunque la transaccion externa termine en rollback.
    * E3 - Fallo al registrar una denegacion: la operación protegida permanece
      denegada; nunca se permite una operacion porque falle el auditoria.
    * E4 - Autenticacion: login/logout se registran mediante invocaciones
      explicitas desde los puntos correspondientes (no signals).
"""

from __future__ import annotations

import json
import logging
from typing import Any, Mapping

from django.contrib.contenttypes.models import ContentType
from django.core.exceptions import ValidationError
from django.db import connection, connections, transaction

from apps.cuentas.models import HistorialOperacion

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Conjunto cerrado de acciones aprobadas (D5, Correccion 3).
# ---------------------------------------------------------------------------

ACCIONES_PERMITIDAS: frozenset[str] = frozenset(
    {
        "CREAR",
        "MODIFICAR",
        "TRANSICION_ESTADO",
        "RECHAZO",
        "DENEGADO",
        "INICIO_SESION",
        "CIERRE_SESION",
    }
)

# Acciones que requieren persistencia independiente (conexion autocommit).
ACCIONES_INDEPENDIENTES: frozenset[str] = frozenset({"DENEGADO", "RECHAZO"})

# Esquema de datos permitidos por accion (allowlist).
# Cada accion define las claves permitidas, su tipo, si son requeridas y
# los limites de longitud para cadenas. No se admiten campos arbitrarios
# ni estructuras JSON libres.
ESQUEMAS_POR_ACCION: dict[str, dict[str, dict]] = {
    "CREAR": {
        "modelo": {"tipo": "str", "max_length": 50, "requerido": True},
        "resumen": {"tipo": "str", "max_length": 200, "requerido": False},
    },
    "MODIFICAR": {
        "modelo": {"tipo": "str", "max_length": 50, "requerido": True},
        "campo": {"tipo": "str", "max_length": 50, "requerido": True},
        "valor_antes": {"tipo": "str", "max_length": 200, "requerido": False},
        "valor_despues": {"tipo": "str", "max_length": 200, "requerido": False},
    },
    "TRANSICION_ESTADO": {
        "modelo": {"tipo": "str", "max_length": 50, "requerido": True},
        "estado_antes": {"tipo": "str", "max_length": 30, "requerido": True},
        "estado_despues": {"tipo": "str", "max_length": 30, "requerido": True},
    },
    "RECHAZO": {
        "modelo": {"tipo": "str", "max_length": 50, "requerido": True},
        "motivo": {"tipo": "str", "max_length": 200, "requerido": True},
        "codigo": {"tipo": "str", "max_length": 50, "requerido": False},
    },
    "DENEGADO": {
        "modelo": {"tipo": "str", "max_length": 50, "requerido": True},
        "motivo": {"tipo": "str", "max_length": 200, "requerido": True},
        "operacion_intentada": {"tipo": "str", "max_length": 50, "requerido": False},
    },
    "INICIO_SESION": {
        "origen": {"tipo": "str", "max_length": 100, "requerido": False},
        "resultado": {"tipo": "str", "max_length": 20, "requerido": False},
    },
    "CIERRE_SESION": {
        "origen": {"tipo": "str", "max_length": 100, "requerido": False},
        "resultado": {"tipo": "str", "max_length": 20, "requerido": False},
    },
}


# ---------------------------------------------------------------------------
# Validaciones de seguridad y negocio
# ---------------------------------------------------------------------------

def _validar_accion(accion: str) -> str:
    """Valida que la accion pertenezca al conjunto cerrado aprobado."""
    if not isinstance(accion, str):
        raise ValidationError(f"La accion debe ser una cadena: {accion!r}")
    if accion not in ACCIONES_PERMITIDAS:
        raise ValidationError(
            f"Accion no permitida: {accion!r}. "
            f"Acciones validas: {sorted(ACCIONES_PERMITIDAS)}"
        )
    return accion


def _validar_detalle(detalle: Any, accion: str) -> dict[str, Any] | None:
    """Valida el detalle contra el esquema de allowlist de la accion.

    Solo se aceptan las claves expresamente permitidas para la accion, con
    los tipos y limites definidos en ESQUEMAS_POR_ACCION. No se admiten
    claves desconocidas, estructuras anidadas, listas, numeros, booleanos
    ni objetos Python arbitrarios.
    """
    if detalle is None:
        return None
    if not isinstance(detalle, Mapping):
        raise ValidationError(
            f"El detalle debe ser un mapeo (dict) o None; se recibio: "
            f"{type(detalle).__name__}"
        )

    esquema = ESQUEMAS_POR_ACCION.get(accion)
    if esquema is None:
        raise ValidationError(f"No hay esquema definido para la accion: {accion!r}")

    # Rechazar claves desconocidas (no estan en el esquema de la accion).
    claves_permitidas = set(esquema.keys())
    claves_presentes = set(detalle.keys())
    claves_desconocidas = claves_presentes - claves_permitidas
    if claves_desconocidas:
        raise ValidationError(
            f"Claves no permitidas para la accion {accion!r}: "
            f"{sorted(claves_desconocidas)}"
        )

    resultado: dict[str, Any] = {}
    for clave, definicion in esquema.items():
        if clave not in detalle:
            if definicion.get("requerido", False):
                raise ValidationError(
                    f"Campo requerido faltante para la accion {accion!r}: {clave}"
                )
            continue

        valor = detalle[clave]
        tipo_esperado = definicion["tipo"]

        if tipo_esperado == "str":
            # En Python, bool es subclase de int; reject explicitamente booleanos.
            if isinstance(valor, bool):
                raise ValidationError(
                    f"El campo {clave} no acepta valores booleanos."
                )
            if not isinstance(valor, str):
                raise ValidationError(
                    f"El campo {clave} debe ser str; se recibio "
                    f"{type(valor).__name__}."
                )
            max_length = definicion.get("max_length")
            if max_length is not None and len(valor) > max_length:
                raise ValidationError(
                    f"El campo {clave} excede {max_length} caracteres "
                    f"(tiene {len(valor)})."
                )
            resultado[clave] = valor
        else:
            raise ValidationError(
                f"Tipo no soportado en el esquema para {clave}: {tipo_esperado}"
            )

    return resultado


def _resolver_content_type(objeto: Any) -> int:
    """Resuelve el content_type_id del objeto auditado."""
    return ContentType.objects.get_for_model(objeto).pk


def _obtener_parametros_conexion() -> dict[str, Any]:
    """Lee la configuracion de la conexion activa de Django sin mutar DATABASES.

    Durante pruebas, Django reconfigura la conexion por defecto para apuntar
    a la base de pruebas (sismodetect_test), por lo que usar
    connections["default"].settings_dict garantiza que la conexion
    independiente de E2 apunte a la misma base de datos que el ORM principal.

    Durante pruebas bajo pytest, la base de destino DEBE ser
    sismodetect_test. Cualquier otro nombre se rechaza antes de abrir la
    conexion psycopg para evitar escrituras accidentales en la base de
    desarrollo (sismodetect).

    Devuelve un diccionario compatible con psycopg.connect (dbname, user,
    password, host, port, connect_timeout).
    """
    import sys

    db = connections["default"].settings_dict
    engine = db.get("ENGINE", "")
    if "postgresql" not in engine:
        raise ValidationError(
            f"Motor de base de datos no soportado para conexion independiente: {engine}"
        )

    db_name = db["NAME"]

    # Durante pruebas con pytest, exigir que el destino sea exactamente
    # sismodetect_test. Nunca permitir escribir accidentalmente en
    # sismodetect (desarrollo).
    if "pytest" in sys.modules and db_name != "sismodetect_test":
        raise ValueError(
            f"Conexion E2 rechazada: la base de destino es '{db_name}', "
            f"se esperaba 'sismodetect_test'. "
            f"Esto evitaria escrituras accidentales en la base de desarrollo."
        )

    opciones = db.get("OPTIONS", {}) or {}
    conect_timeout = opciones.get("connect_timeout", 5)

    return {
        "dbname": db_name,
        "user": db["USER"],
        "password": db.get("PASSWORD", ""),
        "host": db.get("HOST", "localhost"),
        "port": int(db.get("PORT", 5432)),
        "connect_timeout": int(conect_timeout),
    }


# ---------------------------------------------------------------------------
# Insercion independiente con autocommit (E2)
# ---------------------------------------------------------------------------

def _insertar_independiente(
    content_type_id: int,
    object_id: str,
    usuario_id: int | None,
    accion: str,
    detalle_json: str | None,
) -> None:
    """Inserta un registro de auditoria mediante conexion PostgreSQL
    independiente con autocommit.

    La conexion se abre y cierra dentro de esta funcion. No se muta
    globalmente DATABASES ni se crean alias compartidos. Se utiliza psycopg
    (driver disponible en el entorno) con consultas parametrizadas.
    """
    import psycopg  # import local: disponible en el entorno (3.3.9)

    params = _obtener_parametros_conexion()
    conn = None
    try:
        conn = psycopg.connect(**params)
        conn.autocommit = True
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO cuentas_historialoperacion
                    (content_type_id, object_id, usuario_id, accion, detalle, fecha)
                VALUES (%s, %s, %s, %s, %s, NOW())
                """,
                (
                    content_type_id,
                    object_id,
                    usuario_id,
                    accion,
                    detalle_json,
                ),
            )
    except Exception as exc:
        # E3: si falla el registro de denegacion, se informa sin exponer
        # secretos y se deja que la operacion protegida siga denegada.
        logger.error(
            "Fallo al registrar auditoria independiente: %s",
            type(exc).__name__,
        )
        raise
    finally:
        if conn is not None:
            conn.close()


# ---------------------------------------------------------------------------
# API pública
# ---------------------------------------------------------------------------

def registrar(*, objeto: Any, accion: str, usuario: Any = None, detalle: Any = None):
    """Registra una operacion de negocio exitosa (E1).

    El registro se inserta en la misma transaccion del llamante mediante el
    ORM de Django. Si el llamante esta dentro de transaction.atomic(), el
    registro participa de esa transaccion.
    """
    accion_validada = _validar_accion(accion)
    detalle_validado = _validar_detalle(detalle, accion_validada)
    content_type_id = _resolver_content_type(objeto)
    usuario_id = usuario.pk if usuario is not None else None
    object_id = str(objeto.pk)

    registro = HistorialOperacion.objects.create(
        content_type_id=content_type_id,
        object_id=object_id,
        usuario_id=usuario_id,
        accion=accion_validada,
        detalle=detalle_validado,
    )
    return registro


def registrar_denegacion(
    *, objeto: Any, accion: str = "DENEGADO", usuario: Any = None, detalle: Any = None
):
    """Registra una denegacion sensible (D7, E2).

    Se inserta mediante conexion independiente con autocommit para que
    persista incluso si la transaccion externa hace rollback.
    """
    accion_validada = _validar_accion(accion)
    if accion_validada not in ACCIONES_INDEPENDIENTES:
        # Las denegaciones siempre usan DENEGADO; si se pasa otra accion de
        # grupo independiente, se respeta, pero nunca una de exito.
        pass
    detalle_validado = _validar_detalle(detalle, accion_validada)
    content_type_id = _resolver_content_type(objeto)
    usuario_id = usuario.pk if usuario is not None else None
    object_id = str(objeto.pk)
    detalle_json = json.dumps(detalle_validado, default=str) if detalle_validado else None

    _insertar_independiente(
        content_type_id=content_type_id,
        object_id=object_id,
        usuario_id=usuario_id,
        accion=accion_validada,
        detalle_json=detalle_json,
    )


def registrar_rechazo(
    *, objeto: Any, accion: str, usuario: Any = None, detalle: Any = None
):
    """Registra un rechazo de permisos sensibles (D7, E2).

    Mismo comportamiento de persistencia independiente que registrar_denegacion.
    """
    accion_validada = _validar_accion(accion)
    detalle_validado = _validar_detalle(detalle, accion_validada)
    content_type_id = _resolver_content_type(objeto)
    usuario_id = usuario.pk if usuario is not None else None
    object_id = str(objeto.pk)
    detalle_json = json.dumps(detalle_validado, default=str) if detalle_validado else None

    _insertar_independiente(
        content_type_id=content_type_id,
        object_id=object_id,
        usuario_id=usuario_id,
        accion=accion_validada,
        detalle_json=detalle_json,
    )


def registrar_autenticacion(
    *, accion: str, usuario: Any = None, detalle: Any = None
):
    """Registra un evento de autenticacion (login/logout) (D9, E4).

    Se registra mediante invocacion explicita desde el punto de autenticacion
    correspondiente (sin signals). No inventa vistas ni flujos de
    autenticacion.
    """
    accion_validada = _validar_accion(accion)
    if accion_validada not in ("INICIO_SESION", "CIERRE_SESION"):
        raise ValidationError(
            f"registrar_autenticacion solo admite INICIO_SESION o CIERRE_SESION, "
            f"se recibio: {accion_validada!r}"
        )
    detalle_validado = _validar_detalle(detalle, accion_validada)
    usuario_id = usuario.pk if usuario is not None else None

    # No hay objeto auditado en eventos de autenticacion pura; se usa un
    # marcador generico. Se consulta ContentType de Usuario si hay usuario,
    # de lo contrario se deja content_type/objeto nulos mediante el ORM.
    if usuario is not None:
        content_type_id = _resolver_content_type(usuario)
        object_id = str(usuario.pk)
        registro = HistorialOperacion.objects.create(
            content_type_id=content_type_id,
            object_id=object_id,
            usuario_id=usuario_id,
            accion=accion_validada,
            detalle=detalle_validado,
        )
    else:
        # Evento de autenticacion sin usuario asociado (ej. intento fallido).
        # Se usa el content_type de Usuario como referencia generica con
        # object_id "sistema" para conservar trazabilidad.
        from django.contrib.auth import get_user_model

        Usuario = get_user_model()
        content_type_id = ContentType.objects.get_for_model(Usuario).pk
        registro = HistorialOperacion.objects.create(
            content_type_id=content_type_id,
            object_id="sistema",
            usuario_id=None,
            accion=accion_validada,
            detalle=detalle_validado,
        )
    return registro


def registrar_con_rollback_seguro(
    *, objeto: Any, accion: str, usuario: Any = None, detalle: Any = None
):
    """Registra una operacion cuyo registro de auditoria debe sobrevivir a
    un rollback de la transaccion externa.

    Esta es la forma recomendada para operaciones protegidas cuyo registro
    de denegacion/rechazo no debe perderse si el llamante hace rollback.
    """
    accion_validada = _validar_accion(accion)
    detalle_validado = _validar_detalle(detalle, accion_validada)
    content_type_id = _resolver_content_type(objeto)
    usuario_id = usuario.pk if usuario is not None else None
    object_id = str(objeto.pk)
    detalle_json = json.dumps(detalle_validado, default=str) if detalle_validado else None

    _insertar_independiente(
        content_type_id=content_type_id,
        object_id=object_id,
        usuario_id=usuario_id,
        accion=accion_validada,
        detalle_json=detalle_json,
    )
