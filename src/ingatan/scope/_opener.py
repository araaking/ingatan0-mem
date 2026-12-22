"""The urllib side of `_net`, imported only when a request is actually made."""

from __future__ import annotations

import contextlib
import http.client
import socket
import urllib.request
from typing import Any

from ingatan.scope._net import _DEFAULT_TIMEOUT, Deadline, RedirectRefused


def _watched(base: type[http.client.HTTPConnection], deadline: Deadline) -> Any:
    """`base` with its socket handed to `deadline` before TCP connect and TLS handshake."""

    def _create_watched_connection(
        address: tuple[str, int],
        timeout: Any = _DEFAULT_TIMEOUT,
        source_address: tuple[str, int] | None = None,
    ) -> socket.socket:
        rem = deadline.remaining()
        if deadline.expired or rem <= 0:
            raise TimeoutError("request deadline expired")
        host, port = address
        err: OSError | None = None
        for res in socket.getaddrinfo(host, port, 0, socket.SOCK_STREAM):
            af, socktype, proto, _canonname, sa = res
            sock: socket.socket | None = None
            try:
                sock = socket.socket(af, socktype, proto)
                deadline.watch(sock)
                if deadline.expired:
                    raise TimeoutError("request deadline expired")
                eff = deadline.remaining()
                if isinstance(timeout, (int, float)) and not isinstance(timeout, bool):
                    eff = min(float(timeout), eff)
                if eff <= 0:
                    raise TimeoutError("request deadline expired")
                sock.settimeout(eff)
                if source_address is not None:
                    sock.bind(source_address)
                sock.connect(sa)
                err = None
                return sock
            except OSError as exc:
                err = exc
                if sock is not None:
                    with contextlib.suppress(OSError):
                        sock.close()
        if err is not None:
            raise err
        raise OSError("getaddrinfo returns an empty list")

    class Watched(base):  # type: ignore[valid-type, misc]
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            self._create_connection = _create_watched_connection

        def connect(self) -> None:
            if deadline.expired or deadline.remaining() <= 0:
                raise TimeoutError("request deadline expired")
            super().connect()
            if self.sock is not None:
                deadline.watch(self.sock)

    return Watched


class RefuseRedirects(urllib.request.HTTPRedirectHandler):
    """A redirect is refused, never followed."""

    # Python 3.10 has no 308 handler, so a 308 surfaces as a plain HTTP error: refuse it
    # like the others, with the same message, on every version.
    http_error_308 = urllib.request.HTTPRedirectHandler.http_error_302

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
        newurl: str,
    ) -> urllib.request.Request | None:
        with contextlib.suppress(Exception):
            fp.close()
        raise RedirectRefused(code, newurl)


class _HTTPHandler(urllib.request.HTTPHandler):
    def __init__(self, deadline: Deadline) -> None:
        super().__init__()
        self._deadline = deadline

    def http_open(self, req: urllib.request.Request) -> http.client.HTTPResponse:
        return self.do_open(_watched(http.client.HTTPConnection, self._deadline), req)


class _HTTPSHandler(urllib.request.HTTPSHandler):
    def __init__(self, deadline: Deadline) -> None:
        super().__init__()
        self._deadline = deadline

    def https_open(self, req: urllib.request.Request) -> http.client.HTTPResponse:
        # The default context: certificates and host names are verified.
        context = getattr(self, "_context", None)
        return self.do_open(
            _watched(http.client.HTTPSConnection, self._deadline), req, context=context
        )


def build_opener(deadline: Deadline, *, skip_proxy: bool) -> urllib.request.OpenerDirector:
    """An opener that refuses redirects, watches the socket against `deadline`, and,
    with `skip_proxy`, reaches the host directly without the environment proxy."""
    handlers: list[urllib.request.BaseHandler] = [
        RefuseRedirects(),
        _HTTPHandler(deadline),
        _HTTPSHandler(deadline),
    ]
    if skip_proxy:
        # An empty proxy map: no `HTTP_PROXY` of the environment is used for this request.
        handlers.append(urllib.request.ProxyHandler({}))
    return urllib.request.build_opener(*handlers)
