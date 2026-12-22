"""Tests for P1.6b: read-only `ingatan studio` CLI, search/filter UI, CSP, and byte stability."""

from __future__ import annotations

import http.client
import socket
import threading
import time
from collections.abc import Callable
from pathlib import Path

import click
import pytest
from typer.testing import Result

from ingatan import facts, studio
from ingatan.errors import ConfigError
from ingatan.scope import Scope, open_context

Invoke = Callable[..., Result]


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _snapshot_files(root: Path) -> dict[Path, bytes]:
    return {p.relative_to(root): p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()}


def _http_get(port: int, target: str) -> tuple[int, dict[str, str], bytes]:
    last_err: OSError | None = None
    for _ in range(50):
        try:
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=3)
            conn.request("GET", target)
            resp = conn.getresponse()
            headers = {k.lower(): v for k, v in resp.getheaders()}
            body = resp.read()
            conn.close()
            return resp.status, headers, body
        except OSError as exc:
            last_err = exc
            time.sleep(0.05)
    raise AssertionError(f"Studio HTTP server did not respond: {last_err}")


def test_studio_refuses_non_loopback_without_flag(
    invoke: Invoke, configured: None, ingatan_home: Path
) -> None:
    scope = Scope(business="tokoku", agent="claude-code", home=ingatan_home)
    with open_context(scope) as ctx, pytest.raises(ConfigError, match="non-loopback"):
        studio.serve_studio(ctx, host="0.0.0.0")

    res = invoke("studio", "--host", "0.0.0.0")
    assert res.exit_code == 1
    assert "non-loopback" in res.output


def test_studio_help_lists_expected_options(invoke: Invoke) -> None:
    res = invoke("studio", "--help")
    assert res.exit_code == 0, res.output
    shown = click.unstyle(res.output)  # CI makes typer colour its help
    assert "--port" in shown
    assert "--host" in shown
    assert "--allow-non-loopback" in shown


def test_studio_live_loopback_search_filter_csp_and_zero_writes(ingatan_home: Path) -> None:
    write_scope = Scope(business="tokoku", agent="claude-code", home=ingatan_home)
    with open_context(write_scope) as ctx:
        facts.remember(
            ctx,
            "Harga kopi <script>alert(1)</script> Rp 18.000",
            keywords=["kopi", "harga"],
            tier="business",
            kind="stable",
        )
        facts.remember(
            ctx,
            "Promo kopi kedaluwarsa Rp 12.000",
            keywords=["kopi", "promo"],
            tier="business",
            kind="volatile",
            review_after="2020-01-01T00:00:00Z",
        )
        facts.remember(
            ctx,
            "Ongkir kopi ke Bandung adalah Rp 15.000 per kg.",
            keywords=["ongkir", "kopi", "bandung"],
            entities=["Bandung"],
            tier="business",
            kind="volatile",
        )
        facts.remember(
            ctx,
            "Ongkir kopi ke Bandung adalah Rp 19.000 per kg.",
            keywords=["ongkir", "kopi", "bandung"],
            entities=["Bandung"],
            tier="business",
            kind="volatile",
        )
        ctx.business.execute(
            "INSERT INTO notes (path, heading, text, file_hash, created_at) "
            "VALUES (?, ?, ?, 'h1', '2026-05-01T00:00:00Z')",
            (
                "docs/menu.md",
                "Daftar <b>Kopi</b>",
                "Catatan kopi spesial <img src=x onerror=alert(1)>",
            ),
        )

    before = _snapshot_files(ingatan_home)
    port = _free_port()
    ro_scope = Scope(business="tokoku", agent="claude-code", home=ingatan_home, read_only=True)
    ro_ctx = open_context(ro_scope)
    try:
        thread = threading.Thread(
            target=lambda: studio.serve_studio(ro_ctx, host="127.0.0.1", port=port),
            daemon=True,
        )
        thread.start()

        expected_csp = "default-src 'none'; style-src 'unsafe-inline'; frame-ancestors 'none'"

        status, headers, body = _http_get(port, "/")
        html_root = body.decode("utf-8")
        assert status == 200
        assert headers.get("content-security-policy") == expected_csp
        assert headers.get("x-content-type-options") == "nosniff"
        assert headers.get("x-frame-options") == "DENY"
        assert "<script" not in html_root.lower()
        assert "&lt;script&gt;alert(1)&lt;/script&gt;" in html_root

        status_q, headers_q, body_q = _http_get(port, "/?q=kopi")
        html_q = body_q.decode("utf-8")
        assert status_q == 200
        assert headers_q.get("content-security-policy") == expected_csp
        assert "&lt;script&gt;alert(1)&lt;/script&gt;" in html_q
        assert "docs/menu.md" in html_q

        status_cf, headers_cf, body_cf = _http_get(port, "/?filter=check_first")
        html_cf = body_cf.decode("utf-8")
        assert status_cf == 200
        assert headers_cf.get("content-security-policy") == expected_csp
        assert "Promo kopi kedaluwarsa" in html_cf

        status_conf, headers_conf, body_conf = _http_get(port, "/?filter=conflict")
        html_conf = body_conf.decode("utf-8")
        assert status_conf == 200
        assert headers_conf.get("content-security-policy") == expected_csp
        assert "Ongkir kopi ke Bandung" in html_conf

        status_notes, headers_notes, body_notes = _http_get(port, "/?filter=notes")
        html_notes = body_notes.decode("utf-8")
        assert status_notes == 200
        assert headers_notes.get("content-security-policy") == expected_csp
        assert "&lt;b&gt;Kopi&lt;/b&gt;" in html_notes
        assert "<img " not in html_notes

        status_404, headers_404, _ = _http_get(port, "/other")
        assert status_404 == 404
        assert headers_404.get("content-security-policy") == expected_csp
        assert headers_404.get("x-content-type-options") == "nosniff"
    finally:
        ro_ctx.close()

    after = _snapshot_files(ingatan_home)
    assert after == before
