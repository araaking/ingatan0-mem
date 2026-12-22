"""A damaged store: the server stays up and says what is wrong; the hook says it once."""

from __future__ import annotations

import asyncio
import io
import json
import os
import sys
from collections.abc import Awaitable
from pathlib import Path
from typing import Any, TypeVar

import pytest

try:
    import httpx2
    from mcp.client.stdio import StdioServerParameters

    from ingatan.mcp.http import build_app
    from mcp import Client
except ImportError as exc:  # pragma: no cover - only on machines that block pydantic_core
    if "Application Control" in str(exc):
        pytest.skip(f"the mcp SDK cannot be imported here: {exc}", allow_module_level=True)
    raise

from tests import damage

from ingatan import tokens
from ingatan.db import health
from ingatan.integrations.claude_code import hooks
from ingatan.mcp.server import build_server
from ingatan.scope import open_context

T = TypeVar("T")


def run_async(awaitable: Awaitable[T], timeout: float = 90) -> T:
    async def guarded() -> T:
        return await asyncio.wait_for(awaitable, timeout)

    return asyncio.run(guarded())


def text_of(result: Any) -> str:
    return "\n".join(part.text for part in result.content if part.type == "text")


def test_a_damaged_search_index_is_named_by_the_tool_error(ingatan_home: Path) -> None:
    path = damage.build(ingatan_home)
    damage.search_structure(path)

    async def go() -> Any:
        with open_context(damage.scope(ingatan_home)) as ctx:
            async with Client(build_server(ctx)) as client:
                return await client.call_tool("remember", {"text": "satu catatan baru"})

    result = run_async(go())

    assert result.is_error
    assert "tokoku.db is damaged: nothing is being saved" in text_of(result)
    assert "`ingatan repair`" in text_of(result) and str(ingatan_home) not in text_of(result)
    assert list(health.read(ingatan_home)) == ["tokoku.db"]


def test_serve_on_a_damaged_store_answers_and_recovers(ingatan_home: Path, tmp_path: Path) -> None:
    path = damage.build(ingatan_home, 5)
    good = path.read_bytes()
    damage.header(path)
    env = {
        "INGATAN_HOME": str(ingatan_home),
        "INGATAN_BUSINESS": "tokoku",
        "INGATAN_AGENT": "claude-code",
        "INGATAN_EMBED_PROVIDER": "none",
    }
    for key in ("PYTHONPATH", "SYSTEMROOT", "TEMP", "TMP"):
        if key in os.environ:
            env[key] = os.environ[key]
    params = StdioServerParameters(
        command=sys.executable, args=["-m", "ingatan.mcp.server"], env=env, cwd=tmp_path
    )

    async def go() -> tuple[Any, Any, Any]:
        async with Client(params) as client:
            tools = (await client.list_tools()).tools
            broken = await client.call_tool("recall", {"query": "pemasok beras"})
            path.write_bytes(good)  # what a repair or restore does
            fixed = await client.call_tool("recall", {"query": "pemasok beras"})
            return tools, broken, fixed

    tools, broken, fixed = run_async(go())

    assert len(tools) == 8
    assert broken.is_error and "tokoku.db is damaged" in text_of(broken)
    assert not fixed.is_error and "pemasok" in text_of(fixed)


def test_http_answers_for_a_missing_store_without_naming_paths(ingatan_home: Path) -> None:
    path = damage.build(ingatan_home, 3)
    token, _ = tokens.add(ingatan_home, "tokoku", "claude-code")
    for suffix in ("", "-wal", "-shm"):
        path.with_name(path.name + suffix).unlink(missing_ok=True)

    async def go() -> dict[str, Any]:
        app = build_app(ingatan_home)
        async with app.lifespan():
            transport = httpx2.ASGITransport(app=app)
            async with httpx2.AsyncClient(transport=transport, base_url="http://test") as client:
                response = await client.post(
                    "/mcp",
                    json={
                        "jsonrpc": "2.0",
                        "id": 1,
                        "method": "tools/call",
                        "params": {"name": "brief", "arguments": {}},
                    },
                    headers={
                        "authorization": f"Bearer {token}",
                        "accept": "application/json, text/event-stream",
                    },
                )
                assert response.status_code == 200, response.text
                return response.json()["result"]

    result = run_async(go())

    said = json.dumps(result)
    assert result["isError"] and "tokoku.db is missing or empty" in said
    assert str(ingatan_home) not in said and not path.exists()


def test_session_start_says_the_memory_is_damaged(
    ingatan_home: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    path = damage.build(ingatan_home, 5)
    damage.header(path)
    monkeypatch.setenv("INGATAN_BUSINESS", "tokoku")
    monkeypatch.setenv("INGATAN_AGENT", "claude-code")

    def start() -> str:
        payload = json.dumps({"session_id": "s1", "source": "startup"})
        monkeypatch.setattr(sys, "stdin", io.StringIO(payload))
        assert hooks.run("session-start") == 0
        return capsys.readouterr().out

    start()  # the first session finds out: opening fails and leaves the marker
    said = json.loads(start())["hookSpecificOutput"]["additionalContext"]

    assert said.count("\n") == 0 and "tokoku.db is damaged" in said
