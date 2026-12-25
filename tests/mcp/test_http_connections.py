"""HTTP mode: a client without a token cannot use up the connections of the others."""

from __future__ import annotations

import contextlib
import http.client
import json
import socket
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest

try:
    import uvicorn

    from ingatan.mcp import http as http_mod
except ImportError as exc:  # pragma: no cover - only on machines that block pydantic_core
    if "Application Control" in str(exc):
        pytest.skip(f"the mcp SDK cannot be imported here: {exc}", allow_module_level=True)
    raise

from ingatan import tokens

LIMIT = 20
_BRIEF = json.dumps(
    {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "brief"}}
).encode()


@pytest.fixture
def server(ingatan_home: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[tuple[int, str]]:
    """`run_http` as the CLI starts it, on a free port, with room for `LIMIT` connections."""
    monkeypatch.setenv(http_mod.HTTP_LIMIT_CONCURRENCY_ENV, str(LIMIT))
    raw, _ = tokens.add(ingatan_home, "tokoku", "claude-code")
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        port = int(sock.getsockname()[1])
    started: list[uvicorn.Server] = []

    class _Server(uvicorn.Server):
        def __init__(self, config: uvicorn.Config) -> None:
            super().__init__(config)
            started.append(self)

    monkeypatch.setattr(uvicorn, "Server", _Server)
    thread = threading.Thread(target=http_mod.run_http, kwargs={"port": port}, daemon=True)
    thread.start()
    try:
        for _ in range(200):
            with contextlib.suppress(OSError):
                socket.create_connection(("127.0.0.1", port), timeout=1).close()
                break
            time.sleep(0.05)
        yield port, raw
    finally:
        started[0].should_exit = True
        thread.join(timeout=15)


def _brief(port: int, token: str) -> int:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    try:
        conn.request(
            "POST",
            "/mcp",
            _BRIEF,
            {
                "Authorization": f"Bearer {token}",
                "Content-Type": "application/json",
                "Accept": "application/json, text/event-stream",
            },
        )
        return conn.getresponse().status
    finally:
        conn.close()


def _nothing(_sock: socket.socket) -> None:
    pass


def _half_a_head(sock: socket.socket) -> None:
    sock.sendall(b"POST /mcp HTTP/1.1\r\nHost: x\r\n")


def _refused_then_half_a_head(sock: socket.socket) -> None:
    # The keep-alive timer of the server stops at the first byte of a second request.
    sock.sendall(b"GET /mcp HTTP/1.1\r\nHost: x\r\n\r\n")
    assert sock.recv(4096).startswith(b"HTTP/1.1 4")  # 401, later 429
    sock.sendall(b"POST /mcp HTTP/1.1\r\n")


@pytest.mark.parametrize("act", [_nothing, _half_a_head, _refused_then_half_a_head])
def test_silent_connections_do_not_lock_out_a_valid_token(
    server: tuple[int, str], act: Callable[[socket.socket], None]
) -> None:
    port, token = server
    assert _brief(port, token) == 200
    held: list[socket.socket] = []
    try:
        for _ in range(3 * LIMIT):
            sock = socket.create_connection(("127.0.0.1", port), timeout=5)
            act(sock)
            held.append(sock)
        for _ in range(5):
            assert _brief(port, token) == 200
    finally:
        for sock in held:
            sock.close()


def test_a_body_that_never_ends_is_given_up(
    server: tuple[int, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    port, token = server
    monkeypatch.setattr(http_mod, "BODY_TIMEOUT_SECONDS", 0.3)
    with socket.create_connection(("127.0.0.1", port), timeout=10) as sock:
        sock.sendall(
            b"POST /mcp HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\n"
            b"Accept: application/json, text/event-stream\r\nContent-Length: 5000\r\n"
            b"Authorization: Bearer " + token.encode() + b"\r\n\r\n{"
        )
        answer = b""
        while chunk := sock.recv(4096):
            answer += chunk
    assert answer.startswith(b"HTTP/1.1 408")
    assert _brief(port, token) == 200
