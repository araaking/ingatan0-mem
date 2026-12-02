"""The eighth tool, `retract`, in the single-business and the multi-business server."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any, TypeVar

import pytest

try:
    from mcp import Client
except ImportError as exc:  # pragma: no cover - only on machines that block pydantic_core
    if "Application Control" in str(exc):
        pytest.skip(f"the mcp SDK cannot be imported here: {exc}", allow_module_level=True)
    raise

from ingatan import facts
from ingatan.mcp.server import build_multi_server, build_server
from ingatan.scope import Context, Scope, open_context

T = TypeVar("T")
MakeContext = Callable[..., Context]

WRONG = "Harga grosir kopi susu literan Rp 85.000 per botol"


def run_async(awaitable: Awaitable[T], timeout: float = 90) -> T:
    async def guarded() -> T:
        return await asyncio.wait_for(awaitable, timeout)

    return asyncio.run(guarded())


def text_of(result: Any) -> str:
    return "\n".join(part.text for part in result.content if part.type == "text")


def _tools(server: Any) -> dict[str, Any]:
    async def go() -> dict[str, Any]:
        async with Client(server) as client:
            return {t.name: t for t in (await client.list_tools()).tools}

    return run_async(go())


def test_retract_tool_schema_has_the_bounds_of_confirm(ingatan_home: Path) -> None:
    with open_context(Scope(business="tokoku", agent="asisten", home=ingatan_home)) as ctx:
        single = _tools(build_server(ctx))["retract"]
    multi_server, opened = build_multi_server(["toko-a"], agent="asisten", home=ingatan_home)
    try:
        multi = _tools(multi_server)["retract"]
    finally:
        for c in opened.values():
            c.close()
    props = single.input_schema["properties"]
    assert set(props) == {"id", "reason"}
    assert sorted(single.input_schema["required"]) == ["id", "reason"]
    assert props["id"]["maxLength"] == 64 and props["reason"]["maxLength"] == 2000
    assert "never true" in single.description and "supersede" in single.description
    assert set(multi.input_schema["properties"]) == {"business", "id", "reason"}
    assert sorted(multi.input_schema["required"]) == ["business", "id", "reason"]


def test_an_agent_retracts_over_mcp_and_the_same_statement_is_refused(ctx: Context) -> None:
    fact_id = facts.remember(
        ctx, WRONG, tier="business", entities=["kopi susu"], keywords=["harga"]
    ).fact_id
    assert fact_id is not None

    async def go() -> tuple[Any, Any, Any]:
        async with Client(build_server(ctx)) as client:
            retracted = await client.call_tool(
                "retract", {"id": fact_id, "reason": "Pemilik bilang PDF salah cetak"}
            )
            again = await client.call_tool(
                "remember",
                {
                    "text": WRONG,
                    "tier": "business",
                    "entities": ["kopi susu"],
                    "keywords": ["harga"],
                },
            )
            closed = await client.call_tool(
                "recall", {"query": "harga grosir kopi susu", "include_closed": True}
            )
            return retracted, again, closed

    retracted, again, closed = run_async(go())
    assert not retracted.is_error and "Retracted" in text_of(retracted)
    assert "Not saved" in text_of(again) and "salah cetak" in text_of(again)
    assert "status: retracted" in text_of(closed)
    assert "salah cetak" not in text_of(closed)  # the reason is for history only


def test_retract_over_mcp_refuses_an_overlong_reason(ctx: Context) -> None:
    async def go() -> Any:
        async with Client(build_server(ctx)) as client:
            return await client.call_tool("retract", {"id": "f_000000000000", "reason": "x" * 2001})

    result = run_async(go())
    assert result.is_error and "validation error" in text_of(result).casefold()


def test_multi_business_retract_stays_in_the_named_business(ingatan_home: Path) -> None:
    server, opened = build_multi_server(["toko-a", "toko-b"], agent="asisten", home=ingatan_home)

    async def go() -> tuple[Any, Any, Any]:
        async with Client(server) as client:
            saved = await client.call_tool(
                "remember", {"business": "toko-a", "text": WRONG, "tier": "business"}
            )
            fact_id = text_of(saved).split("Saved as ")[1].split(".")[0]
            wrong_business = await client.call_tool(
                "retract", {"business": "toko-b", "id": fact_id, "reason": "salah"}
            )
            right = await client.call_tool(
                "retract", {"business": "toko-a", "id": fact_id, "reason": "salah"}
            )
            not_allowed = await client.call_tool(
                "retract", {"business": "kantor", "id": fact_id, "reason": "salah"}
            )
            return wrong_business, right, not_allowed

    try:
        wrong_business, right, not_allowed = run_async(go())
    finally:
        for c in opened.values():
            c.close()
    assert wrong_business.is_error and "No fact" in text_of(wrong_business)
    assert not right.is_error and "Retracted" in text_of(right)
    assert not_allowed.is_error


def test_the_instructions_say_when_to_retract(ctx: Context) -> None:
    from ingatan.mcp import server as mcp_server

    assert "retract" in mcp_server.INSTRUCTIONS
    assert "retract" in mcp_server.FORGET_DOC and "retract" in mcp_server.SUPERSEDE_DOC
