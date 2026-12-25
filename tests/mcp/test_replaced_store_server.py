"""A server whose store is replaced while it runs opens the new files, or says what is wrong."""

from __future__ import annotations

import asyncio
import os
import re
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

from tests.db.test_replaced_store import drop_log, spare_copy, texts

from ingatan import db, facts
from ingatan.facts import create
from ingatan.mcp.server import build_multi_server, build_server
from ingatan.scope import Context, Scope, db_path, open_context

pytestmark = pytest.mark.skipif(
    os.name == "nt", reason="an open file cannot be replaced on Windows"
)

T = TypeVar("T")


def run_async(awaitable: Awaitable[T], timeout: float = 90) -> T:
    async def guarded() -> T:
        return await asyncio.wait_for(awaitable, timeout)

    return asyncio.run(guarded())


def text_of(result: Any) -> str:
    return "\n".join(part.text for part in result.content if part.type == "text")


def repair_by_hand(path: Path) -> None:
    """What happened on a real store: the old copy moved aside with its log deleted."""
    spare = spare_copy(path)
    aside = path.parent / "backups" / "pre-repair-lama"
    aside.mkdir(parents=True)
    path.rename(aside / path.name)
    drop_log(path)
    spare.rename(path)


def swap(path: Path) -> None:
    spare = spare_copy(path)
    drop_log(path)
    os.replace(spare, path)


def move_database_only(path: Path) -> None:
    spare = spare_copy(path)
    path.rename(path.with_name("lama.bin"))
    spare.rename(path)


@pytest.mark.parametrize("replace", [repair_by_hand, swap, move_database_only, drop_log])
def test_a_running_server_saves_into_the_file_that_is_there_now(
    ctx: Context, replace: Callable[[Path], None], capsys: pytest.CaptureFixture[str]
) -> None:
    path = db_path(ctx.scope.home, "tokoku")
    facts.remember(ctx, "pemasok beras adalah Toko Makmur", kind="stable")

    async def go() -> list[Any]:
        async with Client(build_server(ctx)) as client:
            await client.call_tool("recall", {"query": "pemasok beras"})
            replace(path)
            return [
                await client.call_tool("remember", {"text": "gudang pindah ke Jalan Melati"}),
                await client.call_tool("brief", {}),
                await client.call_tool("recall", {"query": "pemasok beras"}),
            ]

    saved, brief_text, found = run_async(go())

    assert not saved.is_error and not brief_text.is_error and not found.is_error
    assert "Toko Makmur" in text_of(found)
    assert texts(path) == {"pemasok beras adalah Toko Makmur", "gudang pindah ke Jalan Melati"}
    assert capsys.readouterr().err.count("was moved or replaced while the server") == 1


def test_a_server_whose_file_was_taken_away_says_so_and_recovers(ctx: Context) -> None:
    path = db_path(ctx.scope.home, "tokoku")
    facts.remember(ctx, "pemasok beras adalah Toko Makmur", kind="stable")

    async def go() -> list[Any]:
        async with Client(build_server(ctx)) as client:
            path.rename(path.with_name("lama.bin"))
            gone = [
                await client.call_tool("recall", {"query": "pemasok beras"}),
                await client.call_tool("remember", {"text": "gudang pindah ke Jalan Melati"}),
            ]
            path.with_name("lama.bin").rename(path)
            return [*gone, await client.call_tool("recall", {"query": "pemasok beras"})]

    missing, refused, back = run_async(go())

    for result in (missing, refused):
        assert result.is_error and "tokoku.db is missing or empty" in text_of(result)
        assert "nothing is being saved" in text_of(result)
    assert not back.is_error and "Toko Makmur" in text_of(back)


def test_a_file_replaced_during_a_call_is_not_reported_as_saved(
    ctx: Context, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = db_path(ctx.scope.home, "tokoku")
    real = create.create_fact

    def slow(*args: Any, **kwargs: Any) -> str:
        monkeypatch.setattr(create, "create_fact", real)
        fact_id = real(*args, **kwargs)
        os.replace(spare, path)
        return fact_id

    async def go() -> tuple[Any, Any]:
        async with Client(build_server(ctx)) as client:
            monkeypatch.setattr(create, "create_fact", slow)
            text = {"text": "gudang pindah ke Jalan Melati"}
            return await client.call_tool("remember", text), await client.call_tool(
                "remember", text
            )

    spare = spare_copy(path)
    first, second = run_async(go())

    assert first.is_error and "was not saved. Try again" in text_of(first)
    assert not second.is_error and texts(path) == {"gudang pindah ke Jalan Melati"}


def test_the_multi_server_follows_each_business_and_the_shared_file(ingatan_home: Path) -> None:
    names = ["toko-a", "toko-b"]
    for name in names:
        with open_context(Scope(business=name, agent="claude-code", home=ingatan_home)) as ctx:
            facts.remember(ctx, f"kasir {name} bernama Budi", kind="stable")
    server, opened = build_multi_server(names, agent="claude-code", home=ingatan_home)

    async def call(client: Any, tool: str, business: str, **arguments: Any) -> str:
        result = await client.call_tool(tool, {"business": business, **arguments})
        assert not result.is_error, text_of(result)
        return text_of(result)

    async def go() -> None:
        async with Client(server) as client:
            for name in names:
                await call(client, "recall", name, query="kasir")
            swap(db_path(ingatan_home, "toko-a"))
            await call(client, "remember", "toko-a", text="rak susu ada di lorong dua")
            assert "lorong dua" not in await call(client, "recall", "toko-b", query="rak susu")
            assert not db.was_replaced(opened["toko-b"].business)
            # The file both businesses share: each context has to let go of the old one.
            swap(db_path(ingatan_home, "global"))
            for name in names:
                await call(
                    client,
                    "remember",
                    name,
                    text=f"aturan dari {name}",
                    tier="global",
                    kind="stable",
                )

    try:
        run_async(go())
    finally:
        for ctx in opened.values():
            ctx.close()

    assert texts(db_path(ingatan_home, "toko-a")) == {
        "kasir toko-a bernama Budi",
        "rak susu ada di lorong dua",
    }
    assert texts(db_path(ingatan_home, "toko-b")) == {"kasir toko-b bernama Budi"}
    assert texts(db_path(ingatan_home, "global")) == {"aturan dari toko-a", "aturan dari toko-b"}


def test_a_deleted_shared_log_never_gives_two_contexts_different_logs(ingatan_home: Path) -> None:
    names = ["toko-a", "toko-b"]
    server, opened = build_multi_server(names, agent="claude-code", home=ingatan_home)
    replies: list[str] = []

    async def go() -> None:
        async with Client(server) as client:
            for name in names:
                await client.call_tool("brief", {"business": name})
            drop_log(db_path(ingatan_home, "global"))
            for name in [*names, *names]:
                text = f"aturan {len(replies)} dari {name}"
                result = await client.call_tool(
                    "remember", {"business": name, "text": text, "tier": "global"}
                )
                assert result.is_error == ("was deleted while" in text_of(result))
                replies.append("" if result.is_error else text)

    try:
        run_async(go())
    finally:
        for ctx in opened.values():
            ctx.close()

    assert replies[0] == "" and all(replies[1:])  # the first waits for the other to let go
    assert texts(db_path(ingatan_home, "global")) == set(replies[1:])


def test_the_reply_names_no_path(ctx: Context) -> None:
    path = db_path(ctx.scope.home, "tokoku")

    async def go() -> Any:
        async with Client(build_server(ctx, remote=True)) as client:
            with open_context(ctx.scope):  # the embedding worker, say
                drop_log(path)
                return await client.call_tool("brief", {})

    result = run_async(go())
    assert result.is_error and "tokoku.db was deleted" in text_of(result)
    assert not re.search(r"/\w+/", text_of(result))
