"""F7: token-budgeted recall assembly and in-memory session recall ledger."""

from __future__ import annotations

import asyncio
import json
from collections.abc import MutableMapping
from pathlib import Path
from typing import Any

import pytest

try:
    from mcp import Client
except ImportError as exc:  # pragma: no cover
    if "Application Control" in str(exc):
        pytest.skip(f"the mcp SDK cannot be imported here: {exc}", allow_module_level=True)
    raise

from ingatan import facts, search, tokens
from ingatan.mcp.http import build_app
from ingatan.mcp.server import build_server
from ingatan.scope import Context, Scope, open_context
from ingatan.search.assemble import (
    RecallLedger,
    estimate_tokens,
    fact_fingerprint,
)


def _run(coro: Any) -> Any:
    return asyncio.run(asyncio.wait_for(coro, 60))


def _text(res: Any) -> str:
    return "\n".join(part.text for part in res.content if part.type == "text")


def test_budgeted_recall_degrades_full_to_compact_to_ids_and_tracks_use_count(ctx: Context) -> None:
    ids: list[str] = []
    for i in range(6):
        res = facts.remember(
            ctx,
            f"Aturan operasional kopi nomor {i}: prosedur standar penyeduhan harian cabang {i} "
            "memerlukan kalibrasi gilingan dan suhu air tepat 92 derajat celcius.",
            keywords=["kopi", "operasional", "prosedur"],
            tier="business",
            check_conflicts=False,
        )
        assert res.fact_id is not None
        ids.append(res.fact_id)

    async def go() -> str:
        async with Client(build_server(ctx)) as client:
            # Budget tight enough to force degradation across levels.
            res = await client.call_tool(
                "recall",
                {"query": "aturan operasional kopi prosedur", "limit": 6, "max_tokens": 140},
            )
            return _text(res)

    out = _run(go())
    assert "also matched:" in out
    # No fact line is truncated mid-word.
    for line in out.splitlines():
        if line.startswith("[f_"):
            assert "92 derajat celcius." in line

    # Only actually rendered facts had their use_count incremented.
    id_only_part = out.split("also matched:", 1)[1].splitlines()[0]
    id_only_ids = [s.strip() for s in id_only_part.split(",") if s.strip()]
    assert id_only_ids
    for fid in id_only_ids:
        row = ctx.business.execute("SELECT use_count FROM facts WHERE id = ?", (fid,)).fetchone()
        assert row["use_count"] == 0


def test_session_ledger_suppresses_unchanged_and_reshows_changed_fact(ctx: Context) -> None:
    r1 = facts.remember(
        ctx, "Harga kopi susu Rp 18.000", keywords=["kopi", "harga"], tier="business"
    )
    assert r1.fact_id is not None

    async def go() -> tuple[str, str, str]:
        server = build_server(ctx)
        async with Client(server) as client:
            first = _text(await client.call_tool("recall", {"query": "harga kopi susu"}))
            second = _text(
                await client.call_tool("recall", {"query": "harga kopi susu", "skip_served": True})
            )
            # Change the fact's status (pin it -> fingerprint changes) and recall again.
            assert r1.fact_id is not None
            facts.set_pinned(ctx, r1.fact_id, True)
            third = _text(
                await client.call_tool("recall", {"query": "harga kopi susu", "skip_served": True})
            )
            return first, second, third

    first, second, third = _run(go())
    assert "Harga kopi susu Rp 18.000" in first
    assert f"already shown in this session: {r1.fact_id}" in second
    assert "Harga kopi susu Rp 18.000" not in second
    # Changed fact is shown again even with skip_served=True!
    assert "Harga kopi susu Rp 18.000" in third
    assert "already shown in this session:" not in third

    # A restarted server starts with an empty ledger.
    async def after_restart() -> str:
        async with Client(build_server(ctx)) as client:
            return _text(
                await client.call_tool("recall", {"query": "harga kopi susu", "skip_served": True})
            )

    restarted = _run(after_restart())
    assert "Harga kopi susu Rp 18.000" in restarted


def test_http_sessions_do_not_share_recall_ledger(ingatan_home: Path) -> None:
    scope = Scope("tokoku", "claude-http", ingatan_home)
    with open_context(scope) as ctx:
        r = facts.remember(
            ctx, "Jam buka toko 08.00 WIB", keywords=["jam", "buka"], tier="business"
        )
        assert r.fact_id is not None
        fid = r.fact_id

    raw, _ = tokens.add(ingatan_home, "tokoku", "claude-http")
    app = build_app(ingatan_home)

    async def call_http(session_id: str, skip_served: bool) -> str:
        body = json.dumps(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {
                    "name": "recall",
                    "arguments": {"query": "jam buka toko", "skip_served": skip_served},
                },
            }
        ).encode("utf-8")
        sent: list[MutableMapping[str, Any]] = []
        done = False

        async def receive() -> dict[str, Any]:
            nonlocal done
            if not done:
                done = True
                return {"type": "http.request", "body": body, "more_body": False}
            return {"type": "http.request", "body": b"", "more_body": False}

        async def send(msg: MutableMapping[str, Any]) -> None:
            sent.append(msg)

        asgi_scope = {
            "type": "http",
            "method": "POST",
            "path": "/mcp",
            "headers": [
                (b"authorization", f"Bearer {raw}".encode("ascii")),
                (b"content-type", b"application/json"),
                (b"accept", b"application/json, text/event-stream"),
                (b"x-ingatan-session", session_id.encode("ascii")),
            ],
            "client": ("127.0.0.1", 12345),
        }
        await app(asgi_scope, receive, send)
        payload = b"".join(m.get("body", b"") for m in sent if m["type"] == "http.response.body")
        return json.loads(payload.decode("utf-8"))["result"]["content"][0]["text"]

    async def run_check() -> None:
        async with app.lifespan():
            # Session A sees the fact in full, then suppressed on repeat.
            s1 = await call_http("sess-A", False)
            assert "Jam buka toko 08.00 WIB" in s1
            s1_again = await call_http("sess-A", True)
            assert f"already shown in this session: {fid}" in s1_again
            # Session B has its own ledger and still sees the fact in full!
            s2 = await call_http("sess-B", True)
            assert "Jam buka toko 08.00 WIB" in s2

    _run(run_check())


def test_ledger_ttl_expiry() -> None:
    now = [100.0]
    ledger = RecallLedger(ttl_seconds=10.0, clock=lambda: now[0])
    hit = search.FactHit("f_000000000001", "t", "business", {}, "2026-11-11", "valid", [], [], 1.0)
    fp = fact_fingerprint(hit)
    ledger.record(hit.id, fp)
    assert ledger.was_shown(hit.id, fp) is True
    now[0] += 11.0
    assert ledger.was_shown(hit.id, fp) is False
    assert estimate_tokens("abcd" * 5) == 5
