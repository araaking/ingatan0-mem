"""A fact saved over MCP records the session of the connection that saved it."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Iterator
from pathlib import Path

import httpx2
import pytest

from ingatan import audit, facts, search, tokens
from ingatan.db import conversation_session, is_server_session
from ingatan.mcp import server
from ingatan.mcp.http import build_app
from ingatan.scope import Context, Scope, open_context
from mcp import Client


@pytest.fixture
def ctx(ingatan_home: Path) -> Iterator[Context]:
    context = open_context(Scope("tokoku", "agent-a", ingatan_home))
    yield context
    context.close()


def _source(ctx: Context, fact_id: str) -> dict[str, object]:
    row = ctx.business.execute("SELECT source FROM facts WHERE id = ?", (fact_id,)).fetchone()
    return json.loads(row["source"])


def _save(ctx: Context, text: str, session: str | None) -> str:
    result = facts.remember(ctx, text, source={"session": session} if session else None)
    assert result.fact_id
    return result.fact_id


def test_labels_and_server_tags_are_not_a_conversation() -> None:
    assert conversation_session("session_3") == "session_3"
    for value in (None, "", "cli", "pi-session", server.new_session_tag()):
        assert conversation_session(value) == ""
    assert not is_server_session("mcp-notes")


def test_client_session_name_is_not_stored_as_is() -> None:
    tag = server.new_session_tag("client chosen name")
    assert is_server_session(tag)
    assert tag == server.new_session_tag("client chosen name")
    assert tag != server.new_session_tag("another name")


def test_tagged_fact_is_shown_without_the_tag(ctx: Context) -> None:
    tag = server.new_session_tag()
    fact_id = _save(ctx, "Gudang toko-a tutup hari Minggu", tag)
    assert _source(ctx, fact_id)["session"] == tag
    text = server._exec_recall(ctx, "gudang toko-a", details=True)
    assert fact_id in text
    assert tag not in text
    assert tag not in server._exec_history(ctx, fact_id)


def test_tagged_facts_are_not_neighbouring_turns(ctx: Context) -> None:
    tag = server.new_session_tag()
    first = _save(ctx, "Gudang toko-a tutup hari Minggu", tag)
    _save(ctx, "Budi memegang kunci lemari arsip", tag)
    result = search.recall(ctx, "gudang toko-a", limit=1)
    assert [hit.id for hit in result.facts] == [first]
    assert not result.related


def test_undo_and_forget_work_on_a_tagged_fact(ctx: Context) -> None:
    _save(ctx, "Ongkir ke Bandung sembilan ribu", server.new_session_tag())
    audit.undo(ctx, audit.entries(ctx)[-1].id)
    assert not search.recall(ctx, "ongkir bandung").facts
    other = _save(ctx, "Ongkir ke Medan dua puluh ribu", server.new_session_tag())
    facts.forget(ctx, other, by_user=True)
    assert not search.recall(ctx, "ongkir medan").facts


def test_remember_over_mcp_records_one_tag_per_server(ctx: Context) -> None:
    async def go() -> None:
        async with Client(server.build_server(ctx)) as client:
            await client.call_tool("remember", {"text": "Gudang toko-a tutup hari Minggu"})
            await client.call_tool("remember", {"text": "Budi memegang kunci lemari arsip"})

    asyncio.run(asyncio.wait_for(go(), 60))
    rows = ctx.business.execute("SELECT source_session, source FROM facts").fetchall()
    assert len({row["source_session"] for row in rows}) == 1
    assert is_server_session(rows[0]["source_session"])
    assert json.loads(rows[0]["source"])["session"] == rows[0]["source_session"]


def test_http_records_the_session_the_client_names_and_none_otherwise(
    ingatan_home: Path,
) -> None:
    token, _ = tokens.add(ingatan_home, "tokoku", "agent-a")

    async def post(client: httpx2.AsyncClient, text: str, **headers: str) -> None:
        body = {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": "remember", "arguments": {"text": text}},
        }
        response = await client.post(
            "/mcp",
            json=body,
            headers={
                "accept": "application/json, text/event-stream",
                "authorization": f"Bearer {token}",
                **headers,
            },
        )
        assert response.status_code == 200, response.text

    async def go() -> None:
        app = build_app(ingatan_home)
        async with app.lifespan():
            transport = httpx2.ASGITransport(app=app)
            async with httpx2.AsyncClient(
                transport=transport, base_url="http://testserver"
            ) as client:
                await post(client, "Gudang toko-a tutup hari Minggu", **{"x-ingatan-session": "a"})
                await post(client, "Budi memegang kunci lemari", **{"x-ingatan-session": "b"})
                await post(client, "Ongkir ke Medan dua puluh ribu")

    asyncio.run(asyncio.wait_for(go(), 60))
    context = open_context(Scope("tokoku", "agent-a", ingatan_home))
    try:
        rows = context.business.execute("SELECT source_session FROM facts ORDER BY seq").fetchall()
    finally:
        context.close()
    assert [row[0] for row in rows] == [
        server.new_session_tag("a"),
        server.new_session_tag("b"),
        None,
    ]
