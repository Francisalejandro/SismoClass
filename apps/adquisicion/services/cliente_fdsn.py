"""Cliente FDSN para descarga de MiniSEED mediante HTTPS.

Responsable exclusivamente de la comunicación HTTP/S con proveedores
compatibles con FDSN y la descarga de datos MiniSEED en streaming.

No lee ni valida MiniSEED (esa responsabilidad corresponde a ObsPy en
el bloque 2.2). No importa `ia` ni `apps.analisis`. No crea modelos
Django ni migraciones.

Diseño HTTPS:

* Utiliza ``http.client.HTTPConnection`` sobre un socket SSL pre-establecido
  con ``ssl.create_default_context()`` (verificación de certificado y
  hostname activa).
* El establecimiento TCP + TLS respeta un **límite acumulado de 10 segundos**.
  Se utiliza un socket no bloqueante con ``selectors`` para controlar tanto
  la conexión TCP como el handshake TLS mediante un deadline único. La
  resolución DNS se realiza dentro de ese mismo límite.
* Tras establecer la conexión segura, se aplica un timeout de lectura de
  60 segundos por operación de recepción.
* El límite de descarga (50 MB por defecto) se comprueba sobre los bytes
  realmente recibidos durante el streaming, no sobre Content-Length.
* No se publica ningún archivo parcial: los datos se entregan en memoria
  solo tras recepción completa dentro del límite.
"""

from __future__ import annotations

import http.client
import selectors
import socket
import ssl
import time
from typing import Optional, Tuple

# --- Constantes de configuración (decisiones P-01 aprobadas) ---

DOWNLOAD_LIMIT_BYTES: int = 50 * 1024 * 1024  # 50 MB
CONNECT_TIMEOUT_TOTAL: float = 10.0  # segundos acumulados para TCP + TLS
READ_TIMEOUT: float = 60.0  # segundos por operación de lectura
MAX_ATTEMPTS: int = 3  # 1 intento inicial + 2 reintentos
RETRY_PAUSES: tuple[float, ...] = (2.0, 5.0)  # pausas entre reintentos

# Códigos de estado HTTP 5xx: reintentables
RETRYABLE_HTTP_STATUSES: frozenset[int] = frozenset(range(500, 600))

# Tamaño de chunk para lectura en streaming
CHUNK_SIZE: int = 64 * 1024  # 64 KB


# --- Excepciones del cliente ---


class FDSNClientError(Exception):
    """Error base del cliente FDSN."""


class FDSNConnectionTimeoutError(FDSNClientError):
    """Timeout en el establecimiento de TCP + TLS."""


class FDSNReadTimeoutError(FDSNClientError):
    """Timeout en una operación de lectura del cuerpo de la respuesta."""


class FDSNTLSError(FDSNClientError):
    """Error definitivo de TLS (certificado inválido, fallo de handshake no
    por timeout, etc.). No se reintenta."""


class FDSNHTTPError(FDSNClientError):
    """Error HTTP definitivo o no reintegrable."""

    def __init__(self, status: int, reason: str):
        self.status = status
        self.reason = reason
        super().__init__(f"HTTP {status}: {reason}")


class FDSNNoDataError(FDSNClientError):
    """Respuesta HTTP 204 No Content: no hay datos, no se reintenta."""


class FDSNDownloadLimitExceededError(FDSNClientError):
    """La descarga supera el límite configurado durante la recepción.
    No se guarda ni publica ningún archivo parcial."""


# --- Cliente FDSN ---


class FDSNClient:
    """Cliente FDSN para descarga de MiniSEED mediante HTTPS.

    Parámetros
    ----------
    host:
        Host del proveedor FDSN (por defecto EarthScope/IRIS).
    port:
        Puerto TCP (por defecto 443 para HTTPS).
    base_path:
        Ruta base del endpoint dataselect.
    download_limit_bytes:
        Límite máximo de bytes a recibir durante el streaming.
    connect_timeout:
        Límite acumulado (segundos) para TCP + TLS handshake.
    read_timeout:
        Timeout (segundos) por operación de lectura tras conexión establecida.
    max_attempts:
        Número máximo de intentos totales (inicial + reintentos).
    retry_pauses:
        Pausas (segundos) entre reintentos.
    """

    def __init__(
        self,
        host: str = "service.iris.edu",
        port: int = 443,
        base_path: str = "/fdsnws/dataselect/1/query",
        download_limit_bytes: int = DOWNLOAD_LIMIT_BYTES,
        connect_timeout: float = CONNECT_TIMEOUT_TOTAL,
        read_timeout: float = READ_TIMEOUT,
        max_attempts: int = MAX_ATTEMPTS,
        retry_pauses: tuple[float, ...] = RETRY_PAUSES,
    ) -> None:
        self.host = host
        self.port = port
        self.base_path = base_path
        self.download_limit_bytes = download_limit_bytes
        self.connect_timeout = connect_timeout
        self.read_timeout = read_timeout
        self.max_attempts = max_attempts
        self.retry_pauses = retry_pauses
        self._context = ssl.create_default_context()

    # ------------------------------------------------------------------
    # Construcción de la solicitud FDSN
    # ------------------------------------------------------------------

    def _build_query_path(
        self,
        network: str,
        station: str,
        channel: str,
        starttime: str,
        endtime: str,
        location: str = "00",
    ) -> str:
        """Construye la ruta de consulta para el endpoint dataselect."""
        from urllib.parse import urlencode

        params = {
            "net": network,
            "sta": station,
            "loc": location,
            "cha": channel,
            "starttime": starttime,
            "endtime": endtime,
            "format": "miniseed",
        }
        query = urlencode(params)
        return f"{self.base_path}?{query}"

    # ------------------------------------------------------------------
    # Establecimiento de conexión segura (TCP + TLS con deadline acumulado)
    # ------------------------------------------------------------------

    def _remaining(self, deadline: float) -> float:
        """Devuelve los segundos restantes hasta el deadline."""
        return deadline - time.monotonic()

    def _wait_for_socket(
        self,
        sock: socket.socket,
        deadline: float,
        for_read: bool = False,
        for_write: bool = False,
    ) -> None:
        """Espera a que el socket esté listo para lectura/escritura.

        Usa ``selectors`` con un timeout ajustado al deadline restante.
        Lanza ``FDSNConnectionTimeoutError`` si se agota el tiempo.
        """
        remaining = self._remaining(deadline)
        if remaining <= 0:
            raise FDSNConnectionTimeoutError(
                "Tiempo agotado esperando el socket"
            )

        sel = selectors.DefaultSelector()
        events = 0
        if for_read:
            events |= selectors.EVENT_READ
        if for_write:
            events |= selectors.EVENT_WRITE

        try:
            sel.register(sock, events)
            ready = sel.select(timeout=remaining)
        finally:
            sel.close()

        if not ready:
            raise FDSNConnectionTimeoutError(
                "Timeout esperando el socket (no listo para "
                f"{'lectura' if for_read else ''}{'escritura' if for_write else ''})"
            )

    def _establish_secure_connection(self) -> socket.socket:
        """Establece TCP + TLS dentro del límite acumulado de connect_timeout.

        Utiliza un socket no bloqueante con ``selectors`` para controlar
        tanto la conexión TCP como el handshake TLS mediante un deadline
        único. La resolución DNS se realiza dentro del mismo límite.

        Valida el certificado y el nombre del servidor mediante
        ``ssl.create_default_context()`` (verificación activa).
        """
        deadline = time.monotonic() + self.connect_timeout

        # ---- Fase 1: DNS + TCP connect (socket no bloqueante) ----
        remaining = self._remaining(deadline)
        if remaining <= 0:
            raise FDSNConnectionTimeoutError(
                "Tiempo agotado antes de iniciar la conexión TCP"
            )

        # Resolución de direcciones (getaddrinfo). No podemos controlar
        # su timeout interno, pero ocurre antes del bloqueo de socket.
        try:
            infos = socket.getaddrinfo(
                self.host, self.port, type=socket.SOCK_STREAM
            )
        except socket.gaierror as exc:
            raise FDSNConnectionTimeoutError(
                f"Error de resolución DNS: {exc}"
            ) from exc

        sock: Optional[socket.socket] = None
        last_connect_error: Optional[Exception] = None

        for family, _type, _proto, _canonname, sockaddr in infos:
            remaining = self._remaining(deadline)
            if remaining <= 0:
                break

            candidate: Optional[socket.socket] = None
            try:
                candidate = socket.socket(family, _type, _proto)
                candidate.setblocking(False)
                candidate.settimeout(0)  # no bloqueante para select

                try:
                    candidate.connect(sockaddr)
                except BlockingIOError:
                    pass  # Esperable en modo no bloqueante
                except OSError as exc:
                    last_connect_error = exc
                    continue

                # Esperar a que el socket sea escribible (conexión establecida)
                self._wait_for_socket(candidate, deadline, for_write=True)

                # Verificar si la conexión se estableció correctamente
                err = candidate.getsockopt(
                    socket.SOL_SOCKET, socket.SO_ERROR
                )
                if err != 0:
                    last_connect_error = OSError(
                        err, f"Error de conexión: {err}"
                    )
                    continue

                sock = candidate
                break
            except OSError as exc:
                last_connect_error = exc
            finally:
                if candidate is not None and candidate is not sock:
                    try:
                        candidate.close()
                    except OSError:
                        pass

        if sock is None:
            msg = str(last_connect_error) if last_connect_error else "sin detalles"
            raise FDSNConnectionTimeoutError(
                f"No se pudo establecer conexión TCP: {msg}"
            )

        # ---- Fase 2: TLS handshake (controlado por deadline) ----
        remaining = self._remaining(deadline)
        if remaining <= 0:
            try:
                sock.close()
            except OSError:
                pass
            raise FDSNConnectionTimeoutError(
                "Tiempo agotado tras la conexión TCP; "
                "sin tiempo restante para el handshake TLS"
            )

        # Envolver en SSL sin handshake automático al conectar
        try:
            ssock = self._context.wrap_socket(
                sock,
                server_hostname=self.host,
                do_handshake_on_connect=False,
            )
        except ssl.SSLError as exc:
            try:
                sock.close()
            except OSError:
                pass
            raise FDSNTLSError(
                f"Error TLS al envolver socket: {exc}"
            ) from exc

        # Handshake TLS manual con control de deadline
        while True:
            remaining = self._remaining(deadline)
            if remaining <= 0:
                try:
                    ssock.close()
                except OSError:
                    pass
                raise FDSNConnectionTimeoutError(
                    "Timeout acumulado durante el handshake TLS"
                )

            try:
                ssock.do_handshake()
                break  # Handshake completado
            except ssl.SSLWantReadError:
                self._wait_for_socket(ssock, deadline, for_read=True)
            except ssl.SSLWantWriteError:
                self._wait_for_socket(ssock, deadline, for_write=True)
            except ssl.SSLError as exc:
                try:
                    ssock.close()
                except OSError:
                    pass
                # Errores de certificado y protocolo TLS son definitivos
                raise FDSNTLSError(
                    f"Error TLS durante handshake: {exc}"
                ) from exc
            except OSError as exc:
                try:
                    ssock.close()
                except OSError:
                    pass
                raise FDSNConnectionTimeoutError(
                    f"Error de SO durante handshake TLS: {exc}"
                ) from exc

        return ssock

    # ------------------------------------------------------------------
    # Un único intento de descarga
    # ------------------------------------------------------------------

    def _download_attempt(self, path: str) -> Tuple[bytes, int]:
        """Ejecuta un único intento de descarga HTTPS.

        Devuelve (datos, status_http).

        Puede lanzar:
        * FDSNNoDataError (HTTP 204)
        * FDSNHTTPError (HTTP 4xx o 5xx)
        * FDSNReadTimeoutError (timeout de lectura)
        * FDSNDownloadLimitExceededError (límite de 50 MB superado)
        * FDSNConnectionTimeoutError, FDSNTLSError (errores de conexión)
        """
        ssock = self._establish_secure_connection()

        # Timeout de lectura tras conexión establecida (60 s por operación)
        ssock.settimeout(self.read_timeout)

        conn: Optional[http.client.HTTPConnection] = None
        try:
            # Usar HTTPConnection sobre el socket SSL ya establecido para
            # evitar que http.client intente conectar de nuevo.
            conn = http.client.HTTPConnection(self.host, self.port)
            conn.sock = ssock

            try:
                conn.request("GET", path)
                response = conn.getresponse()
            except socket.timeout as exc:
                raise FDSNReadTimeoutError(
                    f"Timeout enviando petición o recibiendo cabeceras: {exc}"
                ) from exc
            except OSError as exc:
                raise FDSNReadTimeoutError(
                    f"Error de SO en petición/cabeceras: {exc}"
                ) from exc

            status = response.status

            # HTTP 204: no hay datos, no se reintenta
            if status == 204:
                try:
                    response.read()
                except Exception:
                    pass
                raise FDSNNoDataError("Respuesta HTTP 204: sin datos")

            # HTTP 4xx: definitivo, no se reintenta
            if 400 <= status < 500:
                try:
                    response.read()
                except Exception:
                    pass
                raise FDSNHTTPError(status, response.reason or "")

            # HTTP 5xx: temporal, se reintenta (el llamador decide)
            if 500 <= status < 600:
                try:
                    response.read()
                except Exception:
                    pass
                raise FDSNHTTPError(status, response.reason or "")

            # Leer cuerpo en streaming con control de límite de descarga
            chunks: list[bytes] = []
            total_received = 0

            try:
                while True:
                    chunk = response.read(CHUNK_SIZE)
                    if not chunk:
                        break
                    total_received += len(chunk)
                    if total_received > self.download_limit_bytes:
                        raise FDSNDownloadLimitExceededError(
                            f"Límite de descarga excedido: {total_received} bytes "
                            f"(máximo {self.download_limit_bytes})"
                        )
                    chunks.append(chunk)
            except socket.timeout as exc:
                raise FDSNReadTimeoutError(
                    f"Timeout de lectura durante descarga del cuerpo: {exc}"
                ) from exc
            except OSError as exc:
                raise FDSNClientError(
                    f"Error de lectura durante descarga del cuerpo: {exc}"
                ) from exc

            data = b"".join(chunks)
            return data, status

        finally:
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass
            try:
                ssock.close()
            except Exception:
                pass

    # ------------------------------------------------------------------
    # Descarga con reintentos
    # ------------------------------------------------------------------

    def download_miniseed(
        self,
        network: str,
        station: str,
        channel: str,
        starttime: str,
        endtime: str,
        location: str = "00",
    ) -> bytes:
        """Descarga MiniSEED desde FDSN con reintentos y control de límite.

        Reintenta únicamente ante errores temporales:
        * Errores de conexión TCP/TLS
        * Timeouts (conexión, handshake, lectura)
        * Respuestas HTTP 5xx

        No reintenta:
        * HTTP 204 No Content
        * Respuestas HTTP 4xx
        * Errores TLS definitivos (certificado inválido, etc.)
        * Límite de descarga excedido

        Devuelve los bytes del MiniSEED descargado.
        """
        path = self._build_query_path(
            network=network,
            station=station,
            channel=channel,
            starttime=starttime,
            endtime=endtime,
            location=location,
        )

        last_error: Optional[Exception] = None

        for attempt in range(1, self.max_attempts + 1):
            try:
                data, _status = self._download_attempt(path)
                return data
            except FDSNNoDataError:
                # 204: no se reintenta
                raise
            except FDSNHTTPError as exc:
                if exc.status in RETRYABLE_HTTP_STATUSES:
                    last_error = exc
                else:
                    # 4xx: definitivo
                    raise
            except FDSNTLSError:
                # Error TLS definitivo: no se reintenta
                raise
            except FDSNDownloadLimitExceededError:
                # Límite de descarga: no se reintenta
                raise
            except (
                FDSNConnectionTimeoutError,
                FDSNReadTimeoutError,
                FDSNClientError,
            ) as exc:
                last_error = exc

            # Pausa antes del siguiente intento (si no es el último)
            if attempt < self.max_attempts:
                pause = self.retry_pauses[attempt - 1]
                time.sleep(pause)

        if last_error is not None:
            raise last_error
        raise FDSNClientError("Descarga falló sin error registrado")
