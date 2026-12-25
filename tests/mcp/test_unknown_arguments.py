"""An argument that a tool does not have is reported, and another business is refused."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest

try:
    from mcp import Client
except ImportError as exc:  # pragma: no cover - only on machines that block pydantic_core
    if "Application Control" in str(exc):
        pytest.skip(f"the mcp SDK cannot be imported here: {exc}", allow_module_level=True)
    raise

from ingatan.mcp.arguments import ignored_line
from ingatan.mcp.server import build_multi_server, build_server
from ingatan.scope import Scope, open_context


def call(server: Any, tool: str, **arguments: Any) -> tuple[str, bool]:
    async def go() -> tuple[str, bool]:
        async with Client(server) as client:
            result = await client.call_tool(tool, arguments)
            parts = [part.text for part in result.content if part.type == "text"]
            return "\n".join(parts), bool(result.is_error)

    return asyncio.run(asyncio.wait_for(go(), 60))


@pytest.fixture
def ctx_a(ingatan_home: Path):
    with open_context(Scope(business="toko-a", agent="asisten", home=ingatan_home)) as opened:
        yield opened


def _count(ctx: Any) -> int:
    return ctx.business.execute("SELECT count(*) FROM facts").fetchone()[0]


def test_unknown_arguments_are_named_without_their_values(ctx_a) -> None:
    text, failed = call(
        build_server(ctx_a),
        "remember",
        text="Diskon member 10 persen",
        tier="business",
        expires_at="2026-12-31",
    )
    assert not failed and "Saved as f_" in text
    assert "no such argument: expires_at." in text and "2026-12-31" not in text
    text, failed = call(build_server(ctx_a), "recall", query="diskon member", tier="global")
    assert not failed and "Diskon member 10 persen" in text and "no such argument: tier." in text


@pytest.mark.parametrize(("key", "value"), [("business", "toko-b"), ("agent", "lain")])
def test_a_call_for_someone_else_saves_nothing(ctx_a, key, value) -> None:
    arguments = {"text": "Diskon member 10 persen", "tier": "business", key: value}
    text, failed = call(build_server(ctx_a), "remember", **arguments)
    assert failed and "Nothing was done" in text and value not in text
    assert _count(ctx_a) == 0
    text, failed = call(build_server(ctx_a), "recall", query="diskon", **{key: value})
    assert failed


def test_naming_the_servers_own_scope_is_accepted_silently(ctx_a) -> None:
    text, failed = call(
        build_server(ctx_a),
        "remember",
        text="Diskon member 10 persen",
        tier="business",
        business="toko-a",
        agent="asisten",
    )
    assert not failed and "Saved as f_" in text and "argument" not in text
    assert _count(ctx_a) == 1


def test_known_arguments_add_nothing(ctx_a) -> None:
    text, _ = call(build_server(ctx_a), "recall", query="diskon", limit=3)
    assert "argument" not in text


def test_the_multi_business_server_keeps_its_business_argument(ingatan_home: Path) -> None:
    server, opened = build_multi_server(["toko-a", "toko-b"], agent="asisten", home=ingatan_home)
    try:
        text, failed = call(server, "remember", business="toko-b", text="Buka jam 9", top_k=1)
        assert not failed and "Saved as f_" in text and "no such argument: top_k." in text
        text, failed = call(server, "brief", business="toko-b", agent="lain")
        assert failed and "Nothing was done" in text
    finally:
        for ctx in opened.values():
            ctx.close()


def test_the_line_stays_short_and_on_one_line() -> None:
    line = ignored_line([f"arg{i}" for i in range(9)] + ["z\n## Judul" + "x" * 500])
    assert line.endswith("and 5 more.") and "arg4" in line and "arg5" not in line
    line = ignored_line(["z\n## Judul" + "x" * 500])
    assert "\n" not in line and len(line) < 120
