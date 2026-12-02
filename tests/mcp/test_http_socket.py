"""HTTP mode over a real loopback socket (the in-process twin is tests/mcp/test_http.py).

This test does what ASGITransport cannot: bind a real TCP port, connect over
127.0.0.1, initialize, list tools, and remember/recall a fact. It does not
cover reverse proxies or Tailscale — those remain not verified.
"""

from __future__ import annotations

import contextlib
import json
import socket
import threading
import time
from pathlib import Path

import httpx2
import pytest

try:
    import uvicorn

    from ingatan.mcp.http import build_app
except ImportError as exc:  # pragma: no cover - only on machines that block pydantic_core
    if "Application Control" in str(exc):
        pytest.skip(f"the mcp SDK cannot be imported here: {exc}", allow_module_level=True)
    raise

from ingatan import tokens

JSON_HEADERS = {
    "content-type": "application/json",
    "accept": "application/json, text/event-stream",
}


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def rpc(base: str, token: str | None, method: str, params: dict | None = None, request_id: int = 1):
    body = {"jsonrpc": "2.0", "method": method, "params": params or {}, "id": request_id}
    headers = dict(JSON_HEADERS)
    if token is not None:
        headers["authorization"] = f"Bearer {token}"
    with httpx2.Client(base_url=base, timeout=10) as client:
        return client.post("/mcp", content=json.dumps(body).encode(), headers=headers)


def test_http_round_trip_over_a_real_socket(ingatan_home: Path) -> None:
    raw, _t = tokens.add(ingatan_home, "kopi", "claude-mac")
    port = _free_port()
    base = f"http://127.0.0.1:{port}"
    config = uvicorn.Config(build_app(ingatan_home), host="127.0.0.1", port=port, log_level="error")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True, name="ingatan-http-test")
    thread.start()
    try:
        with httpx2.Client(base_url=base, timeout=1) as probe:
            for _ in range(100):
                with contextlib.suppress(Exception):  # connection refused until bound
                    resp = probe.get("/healthz")
                    if resp.status_code == 200:
                        break
                time.sleep(0.05)
            else:
                pytest.fail("HTTP server did not bind within 5 seconds")

        assert rpc(base, None, "initialize").status_code == 401

        init = rpc(
            base,
            raw,
            "initialize",
            {
                "protocolVersion": "2025-06-18",
                "capabilities": {},
                "clientInfo": {"name": "socket-test", "version": "0"},
            },
        )
        assert init.status_code == 200, init.text

        listed = rpc(base, raw, "tools/list")
        assert listed.status_code == 200, listed.text
        names = [t["name"] for t in listed.json()["result"]["tools"]]
        assert names == [
            "brief",
            "recall",
            "remember",
            "supersede",
            "confirm",
            "retract",
            "forget",
            "history",
        ]

        saved = rpc(
            base,
            raw,
            "tools/call",
            {
                "name": "remember",
                "arguments": {
                    "text": "Harga kopi susu naik jadi Rp 18.000.",
                    "keywords": ["kopi", "harga"],
                    "tier": "business",
                },
            },
        )
        assert saved.status_code == 200, saved.text

        found = rpc(
            base, raw, "tools/call", {"name": "recall", "arguments": {"query": "harga kopi"}}
        )
        assert found.status_code == 200, found.text
        text = "\n".join(
            part["text"] for part in found.json()["result"]["content"] if part["type"] == "text"
        )
        assert "kopi susu" in text
    finally:
        server.should_exit = True
        thread.join(timeout=10)
    assert not thread.is_alive()
