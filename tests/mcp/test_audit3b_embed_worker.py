"""The fill worker also serves an embedding scope that is not deferred.

`remember` queues a fact whose embedding failed (the model was not up yet, a rate limit), and a
server wakes the worker for every scope that has embeddings on, so such a queue is drained
without anyone having to turn `defer` on.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Awaitable
from pathlib import Path
from typing import TypeVar

import pytest

try:
    import httpx2

    from ingatan.mcp.http import build_app
    from ingatan.mcp.server import background_fill, build_multi_server
    from mcp import Client
except ImportError as exc:  # pragma: no cover - only on machines that block pydantic_core
    if "Application Control" in str(exc):
        pytest.skip(f"the mcp SDK cannot be imported here: {exc}", allow_module_level=True)
    raise

from ingatan import tokens
from ingatan.facts import backfill
from ingatan.scope import EmbeddingConfig, Scope

T = TypeVar("T")


def run_async(awaitable: Awaitable[T], timeout: float = 90) -> T:
    async def guarded() -> T:
        return await asyncio.wait_for(awaitable, timeout)

    return asyncio.run(guarded())


def _scope(home: Path) -> Scope:
    return Scope(
        business="tokoku",
        agent="claude-code",
        home=home,
        embeddings=EmbeddingConfig(provider="local", defer=False),
    )


def test_background_fill_wakes_the_worker_for_a_scope_that_is_not_deferred(
    ingatan_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    notified: list[Scope] = []
    monkeypatch.setattr(backfill, "notify", notified.append)
    scope = _scope(ingatan_home)
    with background_fill([scope]):
        pass
    assert notified == [scope]


def test_multi_server_wakes_the_worker_when_a_business_is_opened_without_defer(
    ingatan_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    notified: list[str] = []
    monkeypatch.setattr(backfill, "notify", lambda scope: notified.append(scope.business))
    server, opened = build_multi_server(
        ["toko-a", "toko-b"],
        agent="hermes",
        home=ingatan_home,
        embeddings=EmbeddingConfig(provider="local", defer=False),
    )

    async def go() -> None:
        async with Client(server) as client:
            await client.call_tool("brief", {"business": "toko-a"})
            await client.call_tool("brief", {"business": "toko-a"})

    try:
        run_async(go())
    finally:
        for ctx in opened.values():
            ctx.close()
    assert notified == ["toko-a"]  # once, when its files were opened; toko-b never was


def test_http_scope_server_wakes_the_worker_without_defer(
    ingatan_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("INGATAN_EMBED_PROVIDER", "local")
    monkeypatch.delenv("INGATAN_EMBED_DEFER", raising=False)
    notified: list[str] = []
    monkeypatch.setattr(backfill, "notify", lambda scope: notified.append(scope.business))
    raw, _ = tokens.add(ingatan_home, "tokoku", "claude-mac")
    app = build_app(ingatan_home)
    body = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {"name": "brief", "arguments": {}},
    }
    headers = {
        "content-type": "application/json",
        "accept": "application/json, text/event-stream",
        "authorization": f"Bearer {raw}",
    }

    async def go() -> None:
        async with app.lifespan():
            transport = httpx2.ASGITransport(app=app)
            async with httpx2.AsyncClient(transport=transport, base_url="http://t") as client:
                response = await client.post("/mcp", content=json.dumps(body), headers=headers)
                assert response.status_code == 200, response.text

    run_async(go())
    assert notified == ["tokoku"]
