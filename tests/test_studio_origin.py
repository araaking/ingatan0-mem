"""Studio has no login: a web page the user visits must not be able to read it."""

from __future__ import annotations

import http.client
import socket
import threading
import time
from pathlib import Path

import pytest

from ingatan import facts, studio
from ingatan.scope import Scope, open_context

SECRET_PRICE = "Harga grosir kopi Rp 12.345"


@pytest.fixture
def port(ingatan_home: Path) -> int:
    scope = Scope(business="tokoku", agent="claude-code", home=ingatan_home)
    with open_context(scope) as ctx:
        facts.remember(ctx, SECRET_PRICE, tier="business")
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        free = int(sock.getsockname()[1])
    ctx = open_context(Scope("tokoku", "claude-code", ingatan_home, read_only=True))
    threading.Thread(
        target=studio.serve_studio, args=(ctx,), kwargs={"port": free}, daemon=True
    ).start()
    return free


def _get(port: int, headers: dict[str, str], target: str = "/") -> tuple[int, str]:
    for _ in range(100):
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        try:
            conn.request("GET", target, headers=headers)
            answer = conn.getresponse()
            return answer.status, answer.read().decode("utf-8")
        except ConnectionRefusedError:
            time.sleep(0.05)
        finally:
            conn.close()
    raise AssertionError("Studio did not start")


@pytest.mark.parametrize(
    "host", ["evil.example", "evil.example:{port}", "127.0.0.1.evil.example", "localhost.evil", ""]
)
def test_a_rebound_host_name_gets_nothing(port: int, host: str) -> None:
    status, body = _get(port, {"Host": host.format(port=port)})
    assert status == 403
    assert "12.345" not in body


@pytest.mark.parametrize("host", ["127.0.0.1:{port}", "localhost:{port}", "[::1]:{port}"])
def test_the_local_names_still_work(port: int, host: str) -> None:
    status, body = _get(port, {"Host": host.format(port=port), "Sec-Fetch-Site": "none"})
    assert status == 200
    assert "12.345" in body


@pytest.mark.parametrize("site", ["cross-site", "same-site"])
def test_a_request_made_by_another_site_is_refused(port: int, site: str) -> None:
    status, body = _get(port, {"Sec-Fetch-Site": site}, "/?q=grosir")
    assert status == 403
    assert "12.345" not in body


def test_a_studio_opened_to_the_network_accepts_addresses_and_its_own_name() -> None:
    allowed = studio._host_allowed
    assert allowed("192.168.1.5:8766", "0.0.0.0")
    assert allowed("toko-server:8766", "toko-server")
    assert allowed(f"{socket.gethostname()}:8766", "0.0.0.0")
    assert not allowed("evil.example:8766", "0.0.0.0")
    assert not allowed(f"{socket.gethostname()}.evil.example", "127.0.0.1")
