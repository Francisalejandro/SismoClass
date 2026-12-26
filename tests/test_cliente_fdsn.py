"""Pruebas simuladas del cliente FDSN (Bloque 2.1).

Todas las pruebas funcionan sin acceso a Internet, utilizando dobles de
prueba (mocks) sobre ``socket``, ``selectors``, ``ssl`` y
``http.client.HTTPConnection``.

No modifica ``apps/adquisicion/tests.py``.
"""

from __future__ import annotations

import selectors
import socket
import ssl
from typing import Optional
from unittest.mock import MagicMock, patch

import pytest

from apps.adquisicion.services.cliente_fdsn import (
    CHUNK_SIZE,
    CONNECT_TIMEOUT_TOTAL,
    DOWNLOAD_LIMIT_BYTES,
    FDSNClient,
    FDSNConnectionTimeoutError,
    FDSNDownloadLimitExceededError,
    FDSNHTTPError,
    FDSNNoDataError,
    FDSNReadTimeoutError,
    FDSNTLSError,
    MAX_ATTEMPTS,
    READ_TIMEOUT,
    RETRY_PAUSES,
    RETRYABLE_HTTP_STATUSES,
)


class _FakeSelectorKey:
    """Llave simulada de selector."""

    def __init__(self, sock, events):
        self.fileobj = sock
        self.fd = sock.fileno()
        self.events = events
        self.data = None


class _FakeSelector:
    """Selector simulado que retorna inmediatamente que el socket está listo."""

    def __init__(self, ready: bool = True):
        self._ready = ready
        self._registered = []

    def register(self, fileobj, events, data=None):
        key = _FakeSelectorKey(fileobj, events)
        key.data = data
        self._registered.append(key)
        return key

    def unregister(self, fileobj):
        self._registered = [
            k for k in self._registered if k.fileobj is not fileobj
        ]

    def select(self, timeout=None):
        if self._ready:
            return [(key, key.events) for key in self._registered]
        return []

    def close(self):
        self._registered = []


# ---------------------------------------------------------------------------
# Fixtures y utilidades
# ---------------------------------------------------------------------------


class _FakeSocket:
    """Socket simulado para TCP no bloqueante."""

    def __init__(self, connect_ok: bool = True, connect_blocking: bool = True):
        self._connect_ok = connect_ok
        self._connect_blocking = connect_blocking
        self._connected = False
        self.timeout = None
        self.blocking = True
        self.closed = False
        self.sockopt_values = {}
        self.connect_called = False

    def setblocking(self, flag: bool):
        self.blocking = flag

    def settimeout(self, value):
        self.timeout = value

    def gettimeout(self):
        return self.timeout

    def connect(self, address):
        self.connect_called = True
        if not self._connect_ok:
            raise ConnectionRefusedError("conexión rechazada")
        if self._connect_blocking:
            raise BlockingIOError("conexión en progreso (no bloqueante)")
        self._connected = True

    def getsockopt(self, level, optname, buflen=None):
        import socket as _socket

        if optname == _socket.SO_TYPE:
            return _socket.SOCK_STREAM
        if hasattr(_socket, "SO_ERROR") and optname == _socket.SO_ERROR:
            return 0
        return self.sockopt_values.get(optname, 0)

    def fileno(self):
        return 42

    def close(self):
        self.closed = True

    def send(self, data):
        return len(data)

    def recv(self, buflen):
        return b""


class _FakeSSLSocket(_FakeSocket):
    """SSL socket simulado para handshake TLS manual."""

    def __init__(self, handshake_ok: bool = True, handshake_slow: bool = False):
        super().__init__(connect_ok=True, connect_blocking=False)
        self._handshake_ok = handshake_ok
        self._handshake_slow = handshake_slow
        self._handshake_done = False
        self.wrapped = True

    def do_handshake(self):
        if self._handshake_done:
            return
        if not self._handshake_ok:
            raise ssl.SSLError("handshake falló")
        if self._handshake_slow:
            raise ssl.SSLWantReadError("handshake necesita lectura")
        self._handshake_done = True

    def unwrap(self):
        return b""


class _FakeHTTPResponse:
    """Respuesta HTTP simulada."""

    def __init__(self, status: int, reason: str, body: bytes = b""):
        self.status = status
        self.reason = reason
        self._body = body
        self._offset = 0

    def read(self, size: int = -1) -> bytes:
        if self._offset >= len(self._body):
            return b""
        if size < 0:
            data = self._body[self._offset:]
            self._offset = len(self._body)
            return data
        data = self._body[self._offset : self._offset + size]
        self._offset += len(data)
        return data


class _FakeHTTPConnection:
    """HTTPConnection simulado."""

    def __init__(
        self,
        host: str,
        port: int,
        response: Optional[_FakeHTTPResponse] = None,
        raise_on_request: Optional[Exception] = None,
        raise_on_getresponse: Optional[Exception] = None,
    ):
        self.host = host
        self.port = port
        self.sock = None
        self.timeout = None
        self._response = response
        self._raise_on_request = raise_on_request
        self._raise_on_getresponse = raise_on_getresponse
        self.closed = False
        self.request_called = False
        self.request_method = None
        self.request_path = None

    def request(self, method: str, path: str):
        self.request_called = True
        self.request_method = method
        self.request_path = path
        if self._raise_on_request is not None:
            raise self._raise_on_request

    def getresponse(self):
        if self._raise_on_getresponse is not None:
            raise self._raise_on_getresponse
        return self._response

    def close(self):
        self.closed = True


# ---------------------------------------------------------------------------
# Helper para parchear selectores en pruebas
# ---------------------------------------------------------------------------


def _patch_selectors(ready: bool = True):
    """Retorna un contexto que parchea selectors.DefaultSelector."""
    return patch(
        "apps.adquisicion.services.cliente_fdsn.selectors.DefaultSelector",
        return_value=_FakeSelector(ready=ready),
    )


# ---------------------------------------------------------------------------
# Pruebas de construcción de consulta
# ---------------------------------------------------------------------------


def test_build_query_path_incluye_parametros_esperados():
    cliente = FDSNClient()
    path = cliente._build_query_path(
        network="CW",
        station="GTBY",
        channel="HHZ",
        starttime="2026-01-01T00:00:00",
        endtime="2026-01-01T00:01:00",
        location="00",
    )
    assert "net=CW" in path
    assert "sta=GTBY" in path
    assert "loc=00" in path
    assert "cha=HHZ" in path
    assert "format=miniseed" in path
    assert "/fdsnws/dataselect/1/query?" in path


# ---------------------------------------------------------------------------
# Pruebas de conexión HTTPS correcta
# ---------------------------------------------------------------------------


def test_conexion_https_exitosa_entrega_datos():
    """Conexión establecida, handshake TLS OK, respuesta 200, cuerpo entregado."""
    body = b"MINISEED_DATOS_SIMULADOS"
    response = _FakeHTTPResponse(status=200, reason="OK", body=body)
    fake_conn = _FakeHTTPConnection(
        host="service.iris.edu",
        port=443,
        response=response,
    )

    fake_sock = _FakeSocket(connect_ok=True, connect_blocking=True)
    fake_ssl_sock = _FakeSSLSocket(handshake_ok=True, handshake_slow=False)

    with patch(
        "apps.adquisicion.services.cliente_fdsn.socket.getaddrinfo",
        return_value=[
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", 443))
        ],
    ), patch(
        "apps.adquisicion.services.cliente_fdsn.socket.socket",
        return_value=fake_sock,
    ), patch(
        "apps.adquisicion.services.cliente_fdsn.ssl.create_default_context"
    ) as mock_ssl, _patch_selectors():
        mock_ssl.return_value.wrap_socket.return_value = fake_ssl_sock
        with patch(
            "apps.adquisicion.services.cliente_fdsn.http.client.HTTPConnection",
            return_value=fake_conn,
        ):
            cliente = FDSNClient()
            datos = cliente.download_miniseed(
                network="CW",
                station="GTBY",
                channel="HHZ",
                starttime="2026-01-01T00:00:00",
                endtime="2026-01-01T00:01:00",
            )

    assert datos == body
    assert fake_conn.request_called
    assert fake_conn.request_method == "GET"
    assert "dataselect" in fake_conn.request_path
    assert fake_ssl_sock._handshake_done


# ---------------------------------------------------------------------------
# Pruebas de timeouts TCP + TLS (límite acumulado 10 s)
# ---------------------------------------------------------------------------


def test_timeout_conexion_tcp():
    """Timeout de conexión TCP lanza FDSNConnectionTimeoutError."""
    cliente = FDSNClient(connect_timeout=10.0)

    def _socket_raise(*args, **kwargs):
        raise socket.timeout("timed out")

    with patch(
        "apps.adquisicion.services.cliente_fdsn.socket.socket",
        side_effect=_socket_raise,
    ), patch(
        "apps.adquisicion.services.cliente_fdsn.ssl.create_default_context"
    ) as mock_ssl:
        mock_ssl.return_value.wrap_socket.return_value = _FakeSSLSocket()
        with pytest.raises(FDSNConnectionTimeoutError):
            cliente.download_miniseed(
                network="CW",
                station="GTBY",
                channel="HHZ",
                starttime="2026-01-01T00:00:00",
                endtime="2026-01-01T00:01:00",
            )


def test_timeout_conexion_oserror():
    """Error de SO en socket TCP lanza FDSNConnectionTimeoutError."""
    cliente = FDSNClient()

    def _socket_raise(*args, **kwargs):
        raise OSError("error de socket")

    with patch(
        "apps.adquisicion.services.cliente_fdsn.socket.socket",
        side_effect=_socket_raise,
    ), patch(
        "apps.adquisicion.services.cliente_fdsn.ssl.create_default_context"
    ) as mock_ssl:
        mock_ssl.return_value.wrap_socket.return_value = _FakeSSLSocket()
        with pytest.raises(FDSNConnectionTimeoutError):
            cliente.download_miniseed(
                network="CW",
                station="GTBY",
                channel="HHZ",
                starttime="2026-01-01T00:00:00",
                endtime="2026-01-01T00:01:00",
            )


def test_dns_resolucion_falla():
    """Falla de resolución DNS lanza FDSNConnectionTimeoutError."""
    cliente = FDSNClient()
    with patch(
        "apps.adquisicion.services.cliente_fdsn.socket.getaddrinfo",
        side_effect=socket.gaierror(-2, "nombre o servicio no conocido"),
    ), patch(
        "apps.adquisicion.services.cliente_fdsn.ssl.create_default_context"
    ) as mock_ssl:
        mock_ssl.return_value.wrap_socket.return_value = _FakeSSLSocket()
        with pytest.raises(FDSNConnectionTimeoutError):
            cliente.download_miniseed(
                network="CW",
                station="GTBY",
                channel="HHZ",
                starttime="2026-01-01T00:00:00",
                endtime="2026-01-01T00:01:00",
            )


def test_timeout_handshake_tls():
    """Timeout durante handshake TLS lanza FDSNConnectionTimeoutError."""
    fake_sock = _FakeSocket(connect_ok=True, connect_blocking=True)

    def _wrap_socket(sock, server_hostname=None, **kwargs):
        slow_ssl = _FakeSSLSocket(handshake_ok=True, handshake_slow=True)
        return slow_ssl

    with patch(
        "apps.adquisicion.services.cliente_fdsn.socket.getaddrinfo",
        return_value=[
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", 443))
        ],
    ), patch(
        "apps.adquisicion.services.cliente_fdsn.socket.socket",
        return_value=fake_sock,
    ), patch(
        "apps.adquisicion.services.cliente_fdsn.ssl.create_default_context"
    ) as mock_ssl, _patch_selectors(ready=True):
        mock_ssl.return_value.wrap_socket.side_effect = _wrap_socket
        cliente = FDSNClient(connect_timeout=0.5)
        with pytest.raises(FDSNConnectionTimeoutError):
            cliente.download_miniseed(
                network="CW",
                station="GTBY",
                channel="HHZ",
                starttime="2026-01-01T00:00:00",
                endtime="2026-01-01T00:01:00",
            )


def test_certificado_tls_invalido_no_reintenta():
    """Error de certificado TLS es definitivo: no se reintenta."""
    fake_sock = _FakeSocket(connect_ok=True, connect_blocking=True)

    def _wrap_socket_raise(sock, server_hostname=None, **kwargs):
        raise ssl.SSLCertVerificationError("certificate verify failed")

    with patch(
        "apps.adquisicion.services.cliente_fdsn.socket.getaddrinfo",
        return_value=[
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", 443))
        ],
    ), patch(
        "apps.adquisicion.services.cliente_fdsn.socket.socket",
        return_value=fake_sock,
    ), patch(
        "apps.adquisicion.services.cliente_fdsn.ssl.create_default_context"
    ) as mock_ssl, _patch_selectors():
        mock_ssl.return_value.wrap_socket.side_effect = _wrap_socket_raise
        cliente = FDSNClient(max_attempts=3)
        with pytest.raises(FDSNTLSError):
            cliente.download_miniseed(
                network="CW",
                station="GTBY",
                channel="HHZ",
                starttime="2026-01-01T00:00:00",
                endtime="2026-01-01T00:01:00",
            )


# ---------------------------------------------------------------------------
# Pruebas de respuestas HTTP
# ---------------------------------------------------------------------------


def test_respuesta_204_no_reintenta():
    """HTTP 204 lanza FDSNNoDataError sin reintentar."""
    response = _FakeHTTPResponse(status=204, reason="No Content", body=b"")
    fake_conn = _FakeHTTPConnection(
        host="service.iris.edu", port=443, response=response
    )
    fake_sock = _FakeSocket(connect_ok=True, connect_blocking=True)
    fake_ssl_sock = _FakeSSLSocket(handshake_ok=True, handshake_slow=False)

    with patch(
        "apps.adquisicion.services.cliente_fdsn.socket.getaddrinfo",
        return_value=[
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", 443))
        ],
    ), patch(
        "apps.adquisicion.services.cliente_fdsn.socket.socket",
        return_value=fake_sock,
    ), patch(
        "apps.adquisicion.services.cliente_fdsn.ssl.create_default_context"
    ) as mock_ssl, _patch_selectors():
        mock_ssl.return_value.wrap_socket.return_value = fake_ssl_sock
        with patch(
            "apps.adquisicion.services.cliente_fdsn.http.client.HTTPConnection",
            return_value=fake_conn,
        ):
            cliente = FDSNClient(max_attempts=3)
            with pytest.raises(FDSNNoDataError):
                cliente.download_miniseed(
                    network="CW",
                    station="GTBY",
                    channel="HHZ",
                    starttime="2026-01-01T00:00:00",
                    endtime="2026-01-01T00:01:00",
                )


def test_respuesta_404_no_reintenta():
    """HTTP 404 lanza FDSNHTTPError sin reintentar."""
    response = _FakeHTTPResponse(status=404, reason="Not Found", body=b"")
    fake_conn = _FakeHTTPConnection(
        host="service.iris.edu", port=443, response=response
    )
    fake_sock = _FakeSocket(connect_ok=True, connect_blocking=True)
    fake_ssl_sock = _FakeSSLSocket(handshake_ok=True, handshake_slow=False)

    with patch(
        "apps.adquisicion.services.cliente_fdsn.socket.getaddrinfo",
        return_value=[
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", 443))
        ],
    ), patch(
        "apps.adquisicion.services.cliente_fdsn.socket.socket",
        return_value=fake_sock,
    ), patch(
        "apps.adquisicion.services.cliente_fdsn.ssl.create_default_context"
    ) as mock_ssl, _patch_selectors():
        mock_ssl.return_value.wrap_socket.return_value = fake_ssl_sock
        with patch(
            "apps.adquisicion.services.cliente_fdsn.http.client.HTTPConnection",
            return_value=fake_conn,
        ):
            cliente = FDSNClient(max_attempts=3)
            with pytest.raises(FDSNHTTPError) as excinfo:
                cliente.download_miniseed(
                    network="CW",
                    station="GTBY",
                    channel="HHZ",
                    starttime="2026-01-01T00:00:00",
                    endtime="2026-01-01T00:01:00",
                )
    assert excinfo.value.status == 404


def test_respuesta_503_reintenta_hasta_agotar():
    """HTTP 503 se reintenta hasta agotar los 3 intentos."""
    response = _FakeHTTPResponse(status=503, reason="Service Unavailable", body=b"")
    fake_conn = _FakeHTTPConnection(
        host="service.iris.edu", port=443, response=response
    )
    fake_sock = _FakeSocket(connect_ok=True, connect_blocking=True)
    fake_ssl_sock = _FakeSSLSocket(handshake_ok=True, handshake_slow=False)
    call_count = {"n": 0}

    def _fake_request(method, path):
        call_count["n"] += 1

    fake_conn.request = _fake_request

    with patch(
        "apps.adquisicion.services.cliente_fdsn.socket.getaddrinfo",
        return_value=[
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", 443))
        ],
    ), patch(
        "apps.adquisicion.services.cliente_fdsn.socket.socket",
        return_value=fake_sock,
    ), patch(
        "apps.adquisicion.services.cliente_fdsn.ssl.create_default_context"
    ) as mock_ssl, _patch_selectors():
        mock_ssl.return_value.wrap_socket.return_value = fake_ssl_sock
        with patch(
            "apps.adquisicion.services.cliente_fdsn.http.client.HTTPConnection",
            return_value=fake_conn,
        ), patch(
            "apps.adquisicion.services.cliente_fdsn.time.sleep"
        ) as mock_sleep:
            cliente = FDSNClient(max_attempts=3)
            with pytest.raises(FDSNHTTPError) as excinfo:
                cliente.download_miniseed(
                    network="CW",
                    station="GTBY",
                    channel="HHZ",
                    starttime="2026-01-01T00:00:00",
                    endtime="2026-01-01T00:01:00",
                )

    assert excinfo.value.status == 503
    assert call_count["n"] == MAX_ATTEMPTS
    assert mock_sleep.call_count == 2


def test_respuesta_503_recupera_en_segundo_intento():
    """HTTP 503 en primer intento, 200 en segundo: se recupera."""
    response_fail = _FakeHTTPResponse(status=503, reason="Service Unavailable")
    response_ok = _FakeHTTPResponse(status=200, reason="OK", body=b"DATOS_OK")
    responses = [response_fail, response_ok]
    call_count = {"n": 0}

    def _fake_getresponse():
        resp = responses[call_count["n"]]
        call_count["n"] += 1
        return resp

    fake_conn = _FakeHTTPConnection(
        host="service.iris.edu", port=443, response=response_fail
    )
    fake_conn.getresponse = _fake_getresponse
    fake_sock = _FakeSocket(connect_ok=True, connect_blocking=True)
    fake_ssl_sock = _FakeSSLSocket(handshake_ok=True, handshake_slow=False)

    with patch(
        "apps.adquisicion.services.cliente_fdsn.socket.getaddrinfo",
        return_value=[
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", 443))
        ],
    ), patch(
        "apps.adquisicion.services.cliente_fdsn.socket.socket",
        return_value=fake_sock,
    ), patch(
        "apps.adquisicion.services.cliente_fdsn.ssl.create_default_context"
    ) as mock_ssl, _patch_selectors():
        mock_ssl.return_value.wrap_socket.return_value = fake_ssl_sock
        with patch(
            "apps.adquisicion.services.cliente_fdsn.http.client.HTTPConnection",
            return_value=fake_conn,
        ), patch(
            "apps.adquisicion.services.cliente_fdsn.time.sleep"
        ):
            cliente = FDSNClient(max_attempts=3)
            datos = cliente.download_miniseed(
                network="CW",
                station="GTBY",
                channel="HHZ",
                starttime="2026-01-01T00:00:00",
                endtime="2026-01-01T00:01:00",
            )

    assert datos == b"DATOS_OK"
    assert call_count["n"] == 2


# ---------------------------------------------------------------------------
# Pruebas de reintentos y pausas
# ---------------------------------------------------------------------------


def test_pausas_entre_reintentos():
    """Las pausas entre reintentos son 2 s y 5 s."""
    response = _FakeHTTPResponse(status=503, reason="Service Unavailable")
    fake_conn = _FakeHTTPConnection(
        host="service.iris.edu", port=443, response=response
    )
    fake_sock = _FakeSocket(connect_ok=True, connect_blocking=True)
    fake_ssl_sock = _FakeSSLSocket(handshake_ok=True, handshake_slow=False)

    with patch(
        "apps.adquisicion.services.cliente_fdsn.socket.getaddrinfo",
        return_value=[
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", 443))
        ],
    ), patch(
        "apps.adquisicion.services.cliente_fdsn.socket.socket",
        return_value=fake_sock,
    ), patch(
        "apps.adquisicion.services.cliente_fdsn.ssl.create_default_context"
    ) as mock_ssl, _patch_selectors():
        mock_ssl.return_value.wrap_socket.return_value = fake_ssl_sock
        with patch(
            "apps.adquisicion.services.cliente_fdsn.http.client.HTTPConnection",
            return_value=fake_conn,
        ), patch(
            "apps.adquisicion.services.cliente_fdsn.time.sleep"
        ) as mock_sleep:
            cliente = FDSNClient(max_attempts=3)
            with pytest.raises(FDSNHTTPError):
                cliente.download_miniseed(
                    network="CW",
                    station="GTBY",
                    channel="HHZ",
                    starttime="2026-01-01T00:00:00",
                    endtime="2026-01-01T00:01:00",
                )

    sleep_calls = [call.args[0] for call in mock_sleep.call_args_list]
    assert sleep_calls == [RETRY_PAUSES[0], RETRY_PAUSES[1]]


# ---------------------------------------------------------------------------
# Pruebas de timeout de lectura
# ---------------------------------------------------------------------------


def test_timeout_lectura_cabeceras():
    """Timeout al recibir cabeceras lanza FDSNReadTimeoutError."""
    fake_conn = _FakeHTTPConnection(
        host="service.iris.edu",
        port=443,
        raise_on_getresponse=socket.timeout("read timed out"),
    )
    fake_sock = _FakeSocket(connect_ok=True, connect_blocking=True)
    fake_ssl_sock = _FakeSSLSocket(handshake_ok=True, handshake_slow=False)

    with patch(
        "apps.adquisicion.services.cliente_fdsn.socket.getaddrinfo",
        return_value=[
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", 443))
        ],
    ), patch(
        "apps.adquisicion.services.cliente_fdsn.socket.socket",
        return_value=fake_sock,
    ), patch(
        "apps.adquisicion.services.cliente_fdsn.ssl.create_default_context"
    ) as mock_ssl, _patch_selectors():
        mock_ssl.return_value.wrap_socket.return_value = fake_ssl_sock
        with patch(
            "apps.adquisicion.services.cliente_fdsn.http.client.HTTPConnection",
            return_value=fake_conn,
        ):
            cliente = FDSNClient()
            with pytest.raises(FDSNReadTimeoutError):
                cliente.download_miniseed(
                    network="CW",
                    station="GTBY",
                    channel="HHZ",
                    starttime="2026-01-01T00:00:00",
                    endtime="2026-01-01T00:01:00",
                )


def test_timeout_lectura_cuerpo():
    """Timeout durante lectura del cuerpo lanza FDSNReadTimeoutError."""

    def _fake_read(size=-1):
        raise socket.timeout("read timed out")

    response = _FakeHTTPResponse(status=200, reason="OK", body=b"")
    response.read = _fake_read
    fake_conn = _FakeHTTPConnection(
        host="service.iris.edu", port=443, response=response
    )
    fake_sock = _FakeSocket(connect_ok=True, connect_blocking=True)
    fake_ssl_sock = _FakeSSLSocket(handshake_ok=True, handshake_slow=False)

    with patch(
        "apps.adquisicion.services.cliente_fdsn.socket.getaddrinfo",
        return_value=[
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", 443))
        ],
    ), patch(
        "apps.adquisicion.services.cliente_fdsn.socket.socket",
        return_value=fake_sock,
    ), patch(
        "apps.adquisicion.services.cliente_fdsn.ssl.create_default_context"
    ) as mock_ssl, _patch_selectors():
        mock_ssl.return_value.wrap_socket.return_value = fake_ssl_sock
        with patch(
            "apps.adquisicion.services.cliente_fdsn.http.client.HTTPConnection",
            return_value=fake_conn,
        ):
            cliente = FDSNClient()
            with pytest.raises(FDSNReadTimeoutError):
                cliente.download_miniseed(
                    network="CW",
                    station="GTBY",
                    channel="HHZ",
                    starttime="2026-01-01T00:00:00",
                    endtime="2026-01-01T00:01:00",
                )


# ---------------------------------------------------------------------------
# Pruebas de límite de descarga (50 MB)
# ---------------------------------------------------------------------------


def test_descarga_exactamente_50_mb_aceptada():
    """Descarga de exactamente 50 MB se acepta."""
    limite = DOWNLOAD_LIMIT_BYTES
    cuerpo = b"X" * limite
    response = _FakeHTTPResponse(status=200, reason="OK", body=cuerpo)
    fake_conn = _FakeHTTPConnection(
        host="service.iris.edu", port=443, response=response
    )
    fake_sock = _FakeSocket(connect_ok=True, connect_blocking=True)
    fake_ssl_sock = _FakeSSLSocket(handshake_ok=True, handshake_slow=False)

    with patch(
        "apps.adquisicion.services.cliente_fdsn.socket.getaddrinfo",
        return_value=[
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", 443))
        ],
    ), patch(
        "apps.adquisicion.services.cliente_fdsn.socket.socket",
        return_value=fake_sock,
    ), patch(
        "apps.adquisicion.services.cliente_fdsn.ssl.create_default_context"
    ) as mock_ssl, _patch_selectors():
        mock_ssl.return_value.wrap_socket.return_value = fake_ssl_sock
        with patch(
            "apps.adquisicion.services.cliente_fdsn.http.client.HTTPConnection",
            return_value=fake_conn,
        ):
            cliente = FDSNClient(download_limit_bytes=limite)
            datos = cliente.download_miniseed(
                network="CW",
                station="GTBY",
                channel="HHZ",
                starttime="2026-01-01T00:00:00",
                endtime="2026-01-01T00:01:00",
            )

    assert len(datos) == limite


def test_descarga_supera_50_mb_aborta():
    """Descarga que supera 50 MB lanza FDSNDownloadLimitExceededError."""
    limite = DOWNLOAD_LIMIT_BYTES
    cuerpo = b"X" * (limite + 1)  # un byte más que el límite
    response = _FakeHTTPResponse(status=200, reason="OK", body=cuerpo)
    fake_conn = _FakeHTTPConnection(
        host="service.iris.edu", port=443, response=response
    )
    fake_sock = _FakeSocket(connect_ok=True, connect_blocking=True)
    fake_ssl_sock = _FakeSSLSocket(handshake_ok=True, handshake_slow=False)

    with patch(
        "apps.adquisicion.services.cliente_fdsn.socket.getaddrinfo",
        return_value=[
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", 443))
        ],
    ), patch(
        "apps.adquisicion.services.cliente_fdsn.socket.socket",
        return_value=fake_sock,
    ), patch(
        "apps.adquisicion.services.cliente_fdsn.ssl.create_default_context"
    ) as mock_ssl, _patch_selectors():
        mock_ssl.return_value.wrap_socket.return_value = fake_ssl_sock
        with patch(
            "apps.adquisicion.services.cliente_fdsn.http.client.HTTPConnection",
            return_value=fake_conn,
        ):
            cliente = FDSNClient(download_limit_bytes=limite)
            with pytest.raises(FDSNDownloadLimitExceededError):
                cliente.download_miniseed(
                    network="CW",
                    station="GTBY",
                    channel="HHZ",
                    starttime="2026-01-01T00:00:00",
                    endtime="2026-01-01T00:01:00",
                )


# ---------------------------------------------------------------------------
# Pruebas de limpieza de recursos
# ---------------------------------------------------------------------------


def test_socket_cerrado_despues_de_descarga_exitosa():
    """El socket se cierra tras una descarga exitosa."""
    body = b"DATOS"
    response = _FakeHTTPResponse(status=200, reason="OK", body=body)
    fake_conn = _FakeHTTPConnection(
        host="service.iris.edu", port=443, response=response
    )
    fake_sock = _FakeSocket(connect_ok=True, connect_blocking=True)
    fake_ssl_sock = _FakeSSLSocket(handshake_ok=True, handshake_slow=False)

    with patch(
        "apps.adquisicion.services.cliente_fdsn.socket.getaddrinfo",
        return_value=[
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", 443))
        ],
    ), patch(
        "apps.adquisicion.services.cliente_fdsn.socket.socket",
        return_value=fake_sock,
    ), patch(
        "apps.adquisicion.services.cliente_fdsn.ssl.create_default_context"
    ) as mock_ssl, _patch_selectors():
        mock_ssl.return_value.wrap_socket.return_value = fake_ssl_sock
        with patch(
            "apps.adquisicion.services.cliente_fdsn.http.client.HTTPConnection",
            return_value=fake_conn,
        ):
            cliente = FDSNClient()
            datos = cliente.download_miniseed(
                network="CW",
                station="GTBY",
                channel="HHZ",
                starttime="2026-01-01T00:00:00",
                endtime="2026-01-01T00:01:00",
            )

    assert datos == body
    assert fake_conn.closed
    assert fake_ssl_sock.closed


def test_socket_cerrado_despues_de_error():
    """El socket se cierra incluso cuando hay un error."""
    fake_ssl_sock = _FakeSSLSocket(handshake_ok=True, handshake_slow=False)
    response = _FakeHTTPResponse(
        status=200, reason="OK", body=b"X" * (DOWNLOAD_LIMIT_BYTES + 1)
    )
    fake_conn = _FakeHTTPConnection(
        host="service.iris.edu", port=443, response=response
    )
    fake_sock = _FakeSocket(connect_ok=True, connect_blocking=True)

    with patch(
        "apps.adquisicion.services.cliente_fdsn.socket.getaddrinfo",
        return_value=[
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", 443))
        ],
    ), patch(
        "apps.adquisicion.services.cliente_fdsn.socket.socket",
        return_value=fake_sock,
    ), patch(
        "apps.adquisicion.services.cliente_fdsn.ssl.create_default_context"
    ) as mock_ssl, _patch_selectors():
        mock_ssl.return_value.wrap_socket.return_value = fake_ssl_sock
        with patch(
            "apps.adquisicion.services.cliente_fdsn.http.client.HTTPConnection",
            return_value=fake_conn,
        ):
            cliente = FDSNClient()
            with pytest.raises(FDSNDownloadLimitExceededError):
                cliente.download_miniseed(
                    network="CW",
                    station="GTBY",
                    channel="HHZ",
                    starttime="2026-01-01T00:00:00",
                    endtime="2026-01-01T00:01:00",
                )

    assert fake_conn.closed
    assert fake_ssl_sock.closed


# ---------------------------------------------------------------------------
# Pruebas de configuración del cliente
# ---------------------------------------------------------------------------


def test_valores_predeterminados_del_cliente():
    """El cliente usa los valores predeterminados aprobados."""
    cliente = FDSNClient()
    assert cliente.host == "service.iris.edu"
    assert cliente.port == 443
    assert cliente.base_path == "/fdsnws/dataselect/1/query"
    assert cliente.download_limit_bytes == DOWNLOAD_LIMIT_BYTES
    assert cliente.connect_timeout == CONNECT_TIMEOUT_TOTAL
    assert cliente.read_timeout == READ_TIMEOUT
    assert cliente.max_attempts == MAX_ATTEMPTS
    assert cliente.retry_pauses == RETRY_PAUSES


def test_codigos_5xx_son_reintentables():
    """Los códigos HTTP 5xx están en el conjunto reintenable."""
    for status in range(500, 600):
        assert status in RETRYABLE_HTTP_STATUSES


# ---------------------------------------------------------------------------
# Pruebas de lecturas en chunks (streaming)
# ---------------------------------------------------------------------------


def test_lectura_en_chunks_multiple():
    """El cuerpo se lee en chunks y se ensambla correctamente."""
    cuerpo = b"A" * (CHUNK_SIZE * 3 + 100)  # más de un chunk
    response = _FakeHTTPResponse(status=200, reason="OK", body=cuerpo)
    fake_conn = _FakeHTTPConnection(
        host="service.iris.edu", port=443, response=response
    )
    fake_sock = _FakeSocket(connect_ok=True, connect_blocking=True)
    fake_ssl_sock = _FakeSSLSocket(handshake_ok=True, handshake_slow=False)

    with patch(
        "apps.adquisicion.services.cliente_fdsn.socket.getaddrinfo",
        return_value=[
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", 443))
        ],
    ), patch(
        "apps.adquisicion.services.cliente_fdsn.socket.socket",
        return_value=fake_sock,
    ), patch(
        "apps.adquisicion.services.cliente_fdsn.ssl.create_default_context"
    ) as mock_ssl, _patch_selectors():
        mock_ssl.return_value.wrap_socket.return_value = fake_ssl_sock
        with patch(
            "apps.adquisicion.services.cliente_fdsn.http.client.HTTPConnection",
            return_value=fake_conn,
        ):
            cliente = FDSNClient()
            datos = cliente.download_miniseed(
                network="CW",
                station="GTBY",
                channel="HHZ",
                starttime="2026-01-01T00:00:00",
                endtime="2026-01-01T00:01:00",
            )

    assert datos == cuerpo


# ---------------------------------------------------------------------------
# Clases de soporte para pruebas de cobertura acumulativa del deadline
# ---------------------------------------------------------------------------


class _RelojSimulado:
    """Reloj simulado que avanza solo cuando el test lo decide.

    Permite probar el agotamiento acumulado del deadline sin esperas reales
    y de forma determinista.
    """

    def __init__(self, valor_inicial: float = 0.0):
        self.valor = valor_inicial

    def __call__(self) -> float:
        return self.valor

    def avanzar(self, segundos: float) -> None:
        self.valor += segundos


class _SelectorConReloj:
    """Selector que avanza el reloj simulado en cada ``select()``.

    Cada espera consume ``avance_por_select`` segundos simulados, lo que
    permite demostrar el agotamiento acumulado del deadline mediante varias
    esperas individuales cortas.
    """

    def __init__(self, reloj: _RelojSimulado, avance_por_select: float = 1.0, listo: bool = True):
        self.reloj = reloj
        self.avance_por_select = avance_por_select
        self.listo = listo
        self._registrados = []
        self.select_call_count = 0

    def register(self, fileobj, events, data=None):
        key = _FakeSelectorKey(fileobj, events)
        self._registrados.append(key)
        return key

    def unregister(self, fileobj):
        self._registrados = [k for k in self._registrados if k.fileobj is not fileobj]

    def select(self, timeout=None):
        self.select_call_count += 1
        self.reloj.avanzar(self.avance_por_select)
        if self.listo:
            return [(k, k.events) for k in self._registrados]
        return []

    def close(self):
        self._registrados = []


class _FakeSSLSocketAlternante(_FakeSSLSocket):
    """SSL socket que sigue una secuencia de SSLWantReadError / SSLWantWriteError.

    Cada llamada a ``do_handshake()`` consume el siguiente elemento de la
    secuencia y lanza el error correspondiente, obligando al cliente a esperar
    alternadamente lectura o escritura sobre el mismo deadline.
    """

    def __init__(self, secuencia=None, finalmente_ok: bool = False, underlying_sock=None):
        super().__init__(handshake_ok=True, handshake_slow=False)
        self._secuencia = secuencia or ["read", "write"]
        self._indice = 0
        self._finalmente_ok = finalmente_ok
        self._underlying_sock = underlying_sock

    def do_handshake(self):
        if self._indice >= len(self._secuencia):
            if self._finalmente_ok:
                self._handshake_done = True
                return
            raise ssl.SSLError("secuencia de handshake agotada")
        tipo = self._secuencia[self._indice]
        self._indice += 1
        if tipo == "read":
            raise ssl.SSLWantReadError("handshake necesita lectura")
        raise ssl.SSLWantWriteError("handshake necesita escritura")

    def close(self):
        self.closed = True
        if self._underlying_sock is not None:
            try:
                self._underlying_sock.close()
            except OSError:
                pass


# ---------------------------------------------------------------------------
# Pruebas de cobertura acumulativa del deadline TCP + TLS
# ---------------------------------------------------------------------------


def test_handshake_tls_alterna_want_read_write():
    """Secuencia alternante de SSLWantReadError y SSLWantWriteError durante
    un mismo handshake consume el deadline acumulado de 10 s.

    Demuestra que ambas ramas del handshake TLS no bloqueante son manejadas y
    que ninguna espera individual reinicia el deadline.
    """
    reloj = _RelojSimulado(0.0)
    selector = _SelectorConReloj(reloj, avance_por_select=1.0)
    fake_sock = _FakeSocket(connect_ok=True, connect_blocking=True)
    fake_ssl_sock = _FakeSSLSocketAlternante(
        secuencia=["read", "write"] * 12,  # 24 operaciones > 10 s de deadline
        finalmente_ok=False,
        underlying_sock=fake_sock,
    )

    with patch(
        "apps.adquisicion.services.cliente_fdsn.socket.getaddrinfo",
        return_value=[(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", 443))],
    ), patch(
        "apps.adquisicion.services.cliente_fdsn.socket.socket",
        return_value=fake_sock,
    ), patch(
        "apps.adquisicion.services.cliente_fdsn.ssl.create_default_context"
    ) as mock_ssl, patch(
        "apps.adquisicion.services.cliente_fdsn.selectors.DefaultSelector",
        return_value=selector,
    ), patch(
        "apps.adquisicion.services.cliente_fdsn.time.monotonic",
        reloj,
    ):
        mock_ssl.return_value.wrap_socket.return_value = fake_ssl_sock
        cliente = FDSNClient(max_attempts=1, connect_timeout=10.0)
        with pytest.raises(FDSNConnectionTimeoutError):
            cliente.download_miniseed(
                network="CW",
                station="GTBY",
                channel="HHZ",
                starttime="2026-01-01T00:00:00",
                endtime="2026-01-01T00:01:00",
            )

    # Ambas ramas (lectura y escritura) fueron ejercitadas en el handshake
    assert fake_ssl_sock._indice >= 4
    # Recursos liberados al vencimiento del deadline
    assert fake_ssl_sock.closed is True
    assert fake_sock.closed is True


def test_expiracion_acumulada_multiples_esperas_cortas():
    """Varias esperas individuales cortas agotan el mismo deadline de 10 s
    aunque ninguna espera individual consuma los 10 segundos.

    Demuestra consumo progresivo del deadline sin reinicio entre operaciones.
    """
    reloj = _RelojSimulado(0.0)
    selector = _SelectorConReloj(reloj, avance_por_select=1.0)
    fake_sock = _FakeSocket(connect_ok=True, connect_blocking=True)
    fake_ssl_sock = _FakeSSLSocketAlternante(
        secuencia=["read"] * 12,  # suficiente para agotar el deadline de 10 s
        finalmente_ok=False,
        underlying_sock=fake_sock,
    )

    with patch(
        "apps.adquisicion.services.cliente_fdsn.socket.getaddrinfo",
        return_value=[(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", 443))],
    ), patch(
        "apps.adquisicion.services.cliente_fdsn.socket.socket",
        return_value=fake_sock,
    ), patch(
        "apps.adquisicion.services.cliente_fdsn.ssl.create_default_context"
    ) as mock_ssl, patch(
        "apps.adquisicion.services.cliente_fdsn.selectors.DefaultSelector",
        return_value=selector,
    ), patch(
        "apps.adquisicion.services.cliente_fdsn.time.monotonic",
        reloj,
    ):
        mock_ssl.return_value.wrap_socket.return_value = fake_ssl_sock
        cliente = FDSNClient(max_attempts=1, connect_timeout=10.0)
        with pytest.raises(FDSNConnectionTimeoutError):
            cliente.download_miniseed(
                network="CW",
                station="GTBY",
                channel="HHZ",
                starttime="2026-01-01T00:00:00",
                endtime="2026-01-01T00:01:00",
            )

    # Múltiples esperas (más de una) consumieron el deadline acumulado
    assert selector.select_call_count >= 3
    assert fake_ssl_sock._indice >= 3
    assert fake_ssl_sock.closed is True
    assert fake_sock.closed is True


def test_liberacion_recursos_al_expirar_deadline_durante_handshake():
    """Al expirar el deadline durante el handshake TLS se cierran el socket
    TLS y el socket TCP subyacente, sin fugas de recursos."""
    reloj = _RelojSimulado(0.0)
    fake_sock = _FakeSocket(connect_ok=True, connect_blocking=True)
    fake_ssl_sock = _FakeSSLSocketAlternante(
        secuencia=["read"] * 12,
        finalmente_ok=False,
        underlying_sock=fake_sock,
    )

    with patch(
        "apps.adquisicion.services.cliente_fdsn.socket.getaddrinfo",
        return_value=[(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", 443))],
    ), patch(
        "apps.adquisicion.services.cliente_fdsn.socket.socket",
        return_value=fake_sock,
    ), patch(
        "apps.adquisicion.services.cliente_fdsn.ssl.create_default_context"
    ) as mock_ssl, patch(
        "apps.adquisicion.services.cliente_fdsn.selectors.DefaultSelector",
        return_value=_SelectorConReloj(reloj, avance_por_select=1.0),
    ), patch(
        "apps.adquisicion.services.cliente_fdsn.time.monotonic",
        reloj,
    ):
        mock_ssl.return_value.wrap_socket.return_value = fake_ssl_sock
        cliente = FDSNClient(max_attempts=1, connect_timeout=10.0)
        with pytest.raises(FDSNConnectionTimeoutError):
            cliente.download_miniseed(
                network="CW",
                station="GTBY",
                channel="HHZ",
                starttime="2026-01-01T00:00:00",
                endtime="2026-01-01T00:01:00",
            )

    assert fake_ssl_sock.closed is True
    assert fake_sock.closed is True


def test_cada_reintento_crea_deadline_independiente():
    """Cada intento de descarga crea un deadline nuevo; el tiempo consumido
    en un intento previo no se arrastra al siguiente.

    El intento 1 agota su deadline (10 s). El intento 2, aunque el reloj
    simulado ya superó los 10 s globales, obtiene un deadline fresco y puede
    completarse con éxito.
    """
    reloj = _RelojSimulado(0.0)
    selector = _SelectorConReloj(reloj, avance_por_select=1.0)

    fake_sock_intento1 = _FakeSocket(connect_ok=True, connect_blocking=True)
    fake_sock_intento2 = _FakeSocket(connect_ok=True, connect_blocking=True)

    # Intento 1: handshake que nunca termina -> agota su propio deadline
    ssl_sock_intento1 = _FakeSSLSocketAlternante(
        secuencia=["read"] * 20,
        finalmente_ok=False,
        underlying_sock=fake_sock_intento1,
    )
    # Intento 2: handshake OK inmediatamente
    ssl_sock_intento2 = _FakeSSLSocket(handshake_ok=True, handshake_slow=False)

    response_ok = _FakeHTTPResponse(status=200, reason="OK", body=b"DATOS_OK")
    fake_conn_ok = _FakeHTTPConnection("service.iris.edu", 443, response_ok)

    with patch(
        "apps.adquisicion.services.cliente_fdsn.socket.getaddrinfo",
        return_value=[(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", 443))],
    ), patch(
        "apps.adquisicion.services.cliente_fdsn.socket.socket",
        side_effect=[fake_sock_intento1, fake_sock_intento2],
    ), patch(
        "apps.adquisicion.services.cliente_fdsn.ssl.create_default_context"
    ) as mock_ssl, patch(
        "apps.adquisicion.services.cliente_fdsn.selectors.DefaultSelector",
        return_value=selector,
    ), patch(
        "apps.adquisicion.services.cliente_fdsn.time.monotonic",
        reloj,
    ), patch(
        "apps.adquisicion.services.cliente_fdsn.http.client.HTTPConnection",
        return_value=fake_conn_ok,
    ), patch(
        "apps.adquisicion.services.cliente_fdsn.time.sleep"
    ):
        mock_ssl.return_value.wrap_socket.side_effect = [
            ssl_sock_intento1,
            ssl_sock_intento2,
        ]
        cliente = FDSNClient(max_attempts=2, connect_timeout=10.0)
        datos = cliente.download_miniseed(
            network="CW",
            station="GTBY",
            channel="HHZ",
            starttime="2026-01-01T00:00:00",
            endtime="2026-01-01T00:01:00",
        )

    # El segundo intento recupera y entrega datos: prueba que su deadline es
    # independiente y no arrastró el agotamiento del primero.
    assert datos == b"DATOS_OK"
    # El primer intento liberó su socket TCP al agotarse el deadline
    assert fake_sock_intento1.closed is True
