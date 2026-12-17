"""Shared host classification for loopback/private URL validation (SSRF guards).

One canonical pair of helpers, used by the HTTP validation in `scope`, `search.embed`,
`extract.llm`, `search.local` and `mcp.http`, so every plain-http allowance decides the
same way. Pure stdlib; nothing in this module imports a higher layer.
"""

from __future__ import annotations

import contextlib
import http.client
import ipaddress
import math
import socket
import threading
import time
import urllib.parse
import urllib.request
from types import TracebackType
from typing import Any

__all__ = [
    "Deadline",
    "RedirectRefused",
    "RefuseRedirects",
    "build_opener",
    "is_loopback_host",
    "is_private_or_loopback_host",
]


def _normalize(host: str | None) -> str:
    return (host or "").strip().rstrip(".").strip("[]").casefold()


def _address(name: str) -> ipaddress.IPv4Address | ipaddress.IPv6Address | None:
    try:
        addr = ipaddress.ip_address(name)
    except ValueError:
        return None
    mapped = getattr(addr, "ipv4_mapped", None)
    if mapped is not None:
        return mapped
    return addr


def _is_localhost(name: str) -> bool:
    return name == "localhost" or (name.endswith(".localhost") and len(name) > len(".localhost"))


def is_loopback_host(host: str | None) -> bool:
    """Whether `host` names this machine: `localhost` (or any `*.localhost`) or a loopback IP."""
    name = _normalize(host)
    if not name:
        return False
    if _is_localhost(name):
        return True
    addr = _address(name)
    return addr is not None and addr.is_loopback


def is_private_or_loopback_host(host: str | None, *, allow_link_local: bool = False) -> bool:
    """Whether `host` is loopback or private (RFC 1918), excluding link-local, `0.0.0.0`,
    and reserved addresses.

    `is_link_local` is excluded for plain-http SSRF guards (cloud metadata lives at
    `169.254.169.254`, which `ipaddress` reports as `is_private`); callers that only
    bypass a proxy may pass `allow_link_local=True`.
    """
    name = _normalize(host)
    if not name:
        return False
    if _is_localhost(name):
        return True
    addr = _address(name)
    if addr is None or addr.is_unspecified:
        return False
    if addr.is_loopback:
        return True
    if addr.is_link_local and not allow_link_local:
        return False
    return addr.is_private and not addr.is_reserved


# ---- total-call deadline and no-redirect opener (shared by search.embed, extract.llm) ----


class RedirectRefused(Exception):
    """The endpoint answered with a redirect, which is never followed."""

    def __init__(self, code: int, location: str) -> None:
        parsed = urllib.parse.urlsplit(location)
        # Only where it points, not its path or query: those can carry tokens of their own.
        self.target = f"{parsed.scheme}://{parsed.netloc}" if parsed.netloc else "another path"
        self.code = code
        super().__init__(f"HTTP {code} redirect to {self.target}")


class Deadline:
    """Shuts the request's socket once `seconds` have passed, whatever it is waiting for.

    A socket timeout only bounds each read, and a reply that trickles in one byte at a time
    starts it again with every byte. This bounds the call as a whole.
    """

    def __init__(self, seconds: float) -> None:
        if (
            isinstance(seconds, bool)
            or not isinstance(seconds, (int, float))
            or not math.isfinite(seconds)
            or seconds <= 0
        ):
            raise ValueError(
                f"Deadline must be a positive finite number of seconds, got {seconds!r}."
            )
        self.seconds = float(seconds)
        self.expired = False
        self._end: float | None = None
        self._sockets: list[socket.socket] = []
        self._lock = threading.Lock()
        self._timer = threading.Timer(self.seconds, self._expire)
        self._timer.daemon = True

    def remaining(self) -> float:
        if self.expired:
            return 0.0
        if self._end is None:
            return self.seconds
        return max(0.0, self._end - time.monotonic())

    def watch(self, sock: socket.socket) -> None:
        with self._lock:
            self._sockets.append(sock)
            if self.expired:
                _shut(sock)

    def _expire(self) -> None:
        with self._lock:
            self.expired = True
            for sock in self._sockets:
                _shut(sock)

    def __enter__(self) -> Deadline:
        self._end = time.monotonic() + self.seconds
        self._timer.start()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self._timer.cancel()


def _shut(sock: socket.socket) -> None:
    with contextlib.suppress(OSError):
        sock.shutdown(socket.SHUT_RDWR)


_DEFAULT_TIMEOUT: Any = getattr(socket, "_GLOBAL_DEFAULT_TIMEOUT", None)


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
