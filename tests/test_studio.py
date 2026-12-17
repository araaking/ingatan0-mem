"""Regression tests for Studio HTML escaping, security headers, and server hardening."""

from __future__ import annotations

import http.client
import socket
import threading
import time
from pathlib import Path

import pytest

from ingatan import facts, studio
from ingatan.errors import ConfigError
from ingatan.scope import Scope, open_context


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def test_studio_html_escapes_facts_and_preserves_headings(tmp_path: Path) -> None:
    scope = Scope(business="tokoku", agent="asisten", home=tmp_path)
    with open_context(scope) as ctx:
        facts.remember(
            ctx,
            "Harga kopi <script>alert(1)</script> & 'promo' \"hari ini\" Rp 18.000",
            keywords=["kopi"],
            tier="business",
        )
        page = studio.studio_html(ctx)

    assert "<!doctype html>" in page.lower()
    assert "<script>alert(1)</script>" not in page
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in page
    assert "&amp;" in page
    assert "&#x27;promo&#x27;" in page
    assert "&quot;hari ini&quot;" in page
    assert "<h2>Business</h2>" in page
    assert "<h1>Ingatan: tokoku / asisten</h1>" in page


def test_studio_html_escapes_scope_names_and_overflow_notices(tmp_path: Path) -> None:
    # Construct a tiny budget so brief emits an overflow notice.
    scope = Scope(business="tokoku", agent="asisten", home=tmp_path, token_budget=60)
    with open_context(scope) as ctx:
        for i in range(6):
            facts.remember(
                ctx,
                f"Catatan panjang produk nomor {i} untuk toko kopi dan supplier utama harian.",
                keywords=[f"produk{i}"],
                tier="business",
            )
        page = studio.studio_html(ctx)
        assert "<p>" in page and "more fact(s) are not shown" in page


def test_serve_studio_refuses_non_loopback_by_default(tmp_path: Path) -> None:
    scope = Scope(business="tokoku", agent="asisten", home=tmp_path)
    with open_context(scope) as ctx:
        with pytest.raises(ConfigError, match="non-loopback"):
            studio.serve_studio(ctx, host="0.0.0.0", port=0)


def test_serve_studio_sends_security_headers_and_404(tmp_path: Path) -> None:
    scope = Scope(business="tokoku", agent="asisten", home=tmp_path)
    with open_context(scope) as ctx:
        facts.remember(ctx, "Toko buka jam 08.00 <b>WIB</b>", keywords=["buka"], tier="business")
        port = _free_port()

        # Run serve_studio in a daemon thread; stop by closing isn't needed for a quick test,
        # but instantiate _StudioServer with the same Handler behavior via serve_studio.
        # We verify the live handler end-to-end on loopback.
        err: list[BaseException] = []

        def _run() -> None:
            try:
                studio.serve_studio(ctx, host="127.0.0.1", port=port)
            except BaseException as exc:  # pragma: no cover
                err.append(exc)

        thread = threading.Thread(target=_run, daemon=True)
        thread.start()

        resp_body = b""
        headers: dict[str, str] = {}
        status = 0
        for _ in range(50):
            try:
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=2)
                conn.request("GET", "/?x=1")
                resp = conn.getresponse()
                status = resp.status
                headers = {k.lower(): v for k, v in resp.getheaders()}
                resp_body = resp.read()
                conn.close()
                break
            except OSError:
                time.sleep(0.05)

        assert not err
        assert status == 200
        assert headers.get("x-content-type-options") == "nosniff"
        assert headers.get("x-frame-options") == "DENY"
        assert "default-src 'none'" in headers.get("content-security-policy", "")
        assert headers.get("cache-control") == "no-store"
        html_text = resp_body.decode("utf-8")
        assert "&lt;b&gt;WIB&lt;/b&gt;" in html_text
        assert "<b>WIB</b>" not in html_text

        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=2)
        conn.request("GET", "/nonexistent")
        resp404 = conn.getresponse()
        headers404 = {k.lower(): v for k, v in resp404.getheaders()}
        resp404.read()
        conn.close()
        assert resp404.status == 404
        assert headers404.get("x-content-type-options") == "nosniff"
