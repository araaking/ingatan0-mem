"""The eight tools, in-process (fast, detailed) and as a real subprocess (end to end)."""

from __future__ import annotations

import asyncio
import json
import os
import re
import sqlite3
import subprocess
import sys
from collections.abc import Awaitable
from pathlib import Path
from typing import Any, TypeVar

import pytest

try:
    from mcp.client.stdio import StdioServerParameters

    from mcp import Client
except ImportError as exc:  # pragma: no cover - only on machines that block pydantic_core
    if "Application Control" in str(exc):
        pytest.skip(f"the mcp SDK cannot be imported here: {exc}", allow_module_level=True)
    raise

from ingatan import episodes, facts
from ingatan.mcp.server import build_server
from ingatan.scope import Context, Scope, open_context

T = TypeVar("T")
TOOLS = ["brief", "recall", "remember", "supersede", "confirm", "retract", "forget", "history"]
FACT_ID = re.compile(r"f_[0-9a-f]{12}")


def run_async(awaitable: Awaitable[T], timeout: float = 90) -> T:
    async def guarded() -> T:
        return await asyncio.wait_for(awaitable, timeout)

    return asyncio.run(guarded())


def text_of(result: Any) -> str:
    return "\n".join(part.text for part in result.content if part.type == "text")


def property_names(schema: Any) -> list[str]:
    """Every property name anywhere inside a JSON schema, at any depth."""
    names: list[str] = []
    if isinstance(schema, dict):
        for key, value in schema.items():  # pyright: ignore[reportUnknownVariableType]
            if key == "properties" and isinstance(value, dict):
                names.extend(value)  # pyright: ignore[reportUnknownArgumentType]
            names.extend(property_names(value))
    elif isinstance(schema, list):
        for item in schema:  # pyright: ignore[reportUnknownVariableType]
            names.extend(property_names(item))
    return names


def forbidden(names: list[str]) -> list[str]:
    return [n for n in names if re.search(r"business|agent|tenant|scope", n, re.IGNORECASE)]


def call(ctx: Context, name: str, arguments: dict[str, Any] | None = None) -> Any:
    async def go() -> Any:
        async with Client(build_server(ctx)) as client:
            return await client.call_tool(name, arguments or {})

    return run_async(go())


# ----------------------------------------------------------- in-process


def test_exactly_eight_tools_with_descriptions(ctx: Context) -> None:
    async def go() -> list[Any]:
        async with Client(build_server(ctx)) as client:
            return (await client.list_tools()).tools

    tools = run_async(go())
    assert sorted(t.name for t in tools) == sorted(TOOLS)
    for tool in tools:
        assert tool.description
        assert len(tool.description) > 80, tool.name


def test_no_schema_has_a_business_or_agent_field(ctx: Context) -> None:
    async def go() -> list[Any]:
        async with Client(build_server(ctx)) as client:
            return (await client.list_tools()).tools

    for tool in run_async(go()):
        assert forbidden(property_names(tool.input_schema)) == [], tool.name
    # `tier` is the only scope-like choice, and keywords is optional in the schema.
    schemas = {t.name: t.input_schema for t in run_async(go())}
    assert "tier" in schemas["remember"]["properties"]
    assert "keywords" not in schemas["remember"].get("required", [])
    assert schemas["remember"]["required"] == ["text"]


def test_schema_walker_catches_nested_fields() -> None:
    nested = {"properties": {"a": {"items": {"properties": {"Business_Name": {}}}}}}
    assert forbidden(property_names(nested)) == ["Business_Name"]


def test_descriptions_teach_the_agent(ctx: Context) -> None:
    async def go() -> dict[str, str]:
        async with Client(build_server(ctx)) as client:
            return {t.name: t.description or "" for t in (await client.list_tools()).tools}

    docs = run_async(go())
    remember = docs["remember"].lower()
    for word in ("synonym", "root word", "indonesian", "supersede", "confirm", "other fact id"):
        assert word in remember
    assert "check first" in docs["brief"].lower()
    assert "once" in docs["brief"].lower()
    assert "possible conflict" in docs["recall"].lower()
    assert "reason" in docs["confirm"].lower()
    assert "cannot be undone" in docs["forget"].lower()


def test_remember_without_keywords_auto_extracts_and_saves(ctx: Context) -> None:
    result = call(ctx, "remember", {"text": "Harga kopi susu Rp 18.000"})
    assert not result.is_error
    assert FACT_ID.search(text_of(result)) is not None
    assert ctx.business.execute("SELECT count(*) FROM facts").fetchone()[0] == 1
    assert "Harga kopi susu" in text_of(call(ctx, "recall", {"query": "kopi susu"}))


def test_recall_lists_id_text_source_date_status(ctx: Context) -> None:
    saved = call(ctx, "remember", {"text": "Harga kopi susu Rp 18.000", "keywords": ["kopi"]})
    fact_id = FACT_ID.search(text_of(saved))
    assert fact_id is not None
    out = text_of(call(ctx, "recall", {"query": "kopi"}))
    assert f"[{fact_id.group(0)}] Harga kopi susu Rp 18.000" in out
    assert "source: claude-code" in out
    assert re.search(r"date: \d{4}-\d{2}-\d{2}", out)
    assert "status: valid" in out
    assert "Document excerpts" not in out


def test_recall_with_no_match_suggests_other_wordings(ctx: Context) -> None:
    out = text_of(call(ctx, "recall", {"query": "tidak ada apa apa"}))
    assert "No facts found" in out
    assert "synonyms" in out


def test_document_excerpts_come_in_a_separate_labelled_block(ctx: Context) -> None:
    ctx.business.execute(
        "INSERT INTO notes (path, heading, text, file_hash, created_at) VALUES "
        "('c:/docs/menu.md', 'Menu kopi', 'Daftar kopi: espresso dan latte', 'h', "
        "'2026-11-11T09:00:00Z')"
    )
    call(ctx, "remember", {"text": "Kopi favorit pelanggan adalah latte", "keywords": ["kopi"]})
    out = text_of(call(ctx, "recall", {"query": "kopi"}))
    facts_part, _, notes_part = out.partition("Document excerpts")
    assert "Kopi favorit pelanggan" in facts_part
    assert "espresso" not in facts_part
    assert "not facts" in notes_part
    assert "c:/docs/menu.md > Menu kopi" in notes_part
    assert "espresso dan latte" in notes_part


def test_conflict_and_check_first_hints_are_in_recall(ctx: Context) -> None:
    call(
        ctx,
        "remember",
        {
            "text": "Kopi susu Rp 18.000",
            "keywords": ["kopi"],
            "entities": ["kopi susu"],
            "kind": "stable",
        },
    )
    second = text_of(
        call(
            ctx,
            "remember",
            {
                "text": "Kopi susu Rp 20.000",
                "keywords": ["kopi"],
                "entities": ["kopi susu"],
                "kind": "stable",
            },
        )
    )
    assert "Similar facts:" in second
    out = text_of(call(ctx, "recall", {"query": "kopi susu"}))
    assert "status: possible conflict" in out
    assert "supersede(old, new)" in out


def test_business_tier_remember_saves_directly_by_default(ctx: Context) -> None:
    out = text_of(
        call(
            ctx,
            "remember",
            {"text": "Jam buka toko 08.00", "keywords": ["jam"], "tier": "business"},
        )
    )
    assert FACT_ID.search(out) is not None
    assert "Jam buka toko 08.00" in text_of(call(ctx, "recall", {"query": "jam buka"}))


def test_business_tier_remember_returns_a_proposal_when_approval_required(
    approval_ctx: Context,
) -> None:
    ctx = approval_ctx
    out = text_of(
        call(
            ctx,
            "remember",
            {"text": "Jam buka toko 08.00", "keywords": ["jam"], "tier": "business"},
        )
    )
    assert re.search(r"p_[0-9a-f]{12}", out)
    assert "waiting for the user's approval" in out
    assert "No facts found" in text_of(call(ctx, "recall", {"query": "jam buka"}))
    assert "waiting for the user: 1" in text_of(call(ctx, "brief"))


def test_forget_and_history_and_errors(ctx: Context) -> None:
    saved = text_of(call(ctx, "remember", {"text": "Nomor rahasia 12345", "keywords": ["nomor"]}))
    fact_id = FACT_ID.search(saved)
    assert fact_id is not None
    forgotten = call(ctx, "forget", {"id": fact_id.group(0)})
    assert not forgotten.is_error
    assert text_of(forgotten).startswith(f"Forgot {fact_id.group(0)}")
    assert "12345" not in text_of(call(ctx, "history", {"id_or_entity": fact_id.group(0)}))
    missing = call(ctx, "forget", {"id": "f_000000000000"})
    assert missing.is_error
    assert "f_000000000000" in text_of(missing)


def test_forget_of_a_business_fact_is_refused(ctx: Context, insert_fact: Any) -> None:
    fact_id = insert_fact(ctx.business, text="fakta bisnis", tier="business")
    result = call(ctx, "forget", {"id": fact_id})
    assert result.is_error
    assert ctx.business.execute("SELECT count(*) FROM facts").fetchone()[0] == 1


def test_confirm_without_a_reason_is_an_error(ctx: Context) -> None:
    saved = text_of(call(ctx, "remember", {"text": "Harga gula Rp 15.000", "keywords": ["gula"]}))
    fact_id = FACT_ID.search(saved)
    assert fact_id is not None
    result = call(ctx, "confirm", {"id": fact_id.group(0), "reason": "  "})
    assert result.is_error


def test_brief_tool_offers_episodes(ctx: Context) -> None:
    episodes.record(ctx, "tolong catat harga kopi naik", "Baik, harga kopi naik jadi 20 ribu")
    out = text_of(call(ctx, "brief"))
    assert "## Episodes to digest" in out
    assert "harga kopi naik" in out


def test_tools_use_only_the_fixed_scope(ctx: Context, make_ctx: Any) -> None:
    other = make_ctx(agent="hermes")
    call(other, "remember", {"text": "rahasia hermes", "keywords": ["rahasia"]})
    assert "No facts found" in text_of(call(ctx, "recall", {"query": "rahasia hermes"}))
    assert "rahasia hermes" not in text_of(call(ctx, "brief"))


# --------------------------------------------------------------- end to end


def server_env(home: Path, **extra: str) -> dict[str, str]:
    env = {"INGATAN_HOME": str(home)}
    for key in ("PYTHONPATH", "SYSTEMROOT", "TEMP", "TMP"):  # PYTHONPATH: odd dev setups
        if key in os.environ:
            env[key] = os.environ[key]
    env.update(extra)
    return env


def params(home: Path, cwd: Path) -> StdioServerParameters:
    return StdioServerParameters(
        command=sys.executable,
        args=["-m", "ingatan.mcp.server"],
        env=server_env(home, INGATAN_BUSINESS="demo", INGATAN_AGENT="e2e-agent"),
        cwd=cwd,
    )


def test_end_to_end_over_stdio(ingatan_home: Path, tmp_path: Path) -> None:
    async def scenario() -> None:
        async with Client(params(ingatan_home, tmp_path)) as client:
            tools = (await client.list_tools()).tools
            assert sorted(t.name for t in tools) == sorted(TOOLS)
            assert len(tools) == 8
            for tool in tools:
                assert forbidden(property_names(tool.input_schema)) == [], tool.name

            async def use(name: str, **arguments: Any) -> Any:
                return await client.call_tool(name, arguments)

            auto_kw = await use("remember", text="Jam operasional gudang 08.00")
            assert not auto_kw.is_error
            assert FACT_ID.search(text_of(auto_kw)) is not None

            first = text_of(
                await use(
                    "remember",
                    text="Harga kopi susu Rp 18.000",
                    keywords=["kopi", "harga", "price"],
                    entities=["kopi susu"],
                )
            )
            old_id = FACT_ID.search(first)
            assert old_id is not None
            second = text_of(
                await use(
                    "remember",
                    text="Harga kopi susu Rp 20.000",
                    keywords=["kopi", "harga", "price"],
                    entities=["kopi susu"],
                )
            )
            new_id = FACT_ID.search(second)
            assert new_id is not None
            assert old_id.group(0) in second  # listed as similar

            recalled = text_of(await use("recall", query="harga kopi susu"))
            assert old_id.group(0) in recalled
            assert new_id.group(0) in recalled
            assert "possible conflict" in recalled

            brief = text_of(await use("brief"))
            assert brief.startswith("# Ingatan brief: demo / e2e-agent")
            assert "waiting for the user: 0" in brief
            assert new_id.group(0) in brief

            done = await use("supersede", old=old_id.group(0), new=new_id.group(0))
            assert not done.is_error
            after = text_of(await use("recall", query="harga kopi susu"))
            assert old_id.group(0) not in after
            assert new_id.group(0) in after

            confirmed = await use(
                "confirm", id=new_id.group(0), reason="Dicek langsung dengan pemilik toko"
            )
            assert not confirmed.is_error

            history = text_of(await use("history", id_or_entity=old_id.group(0)))
            assert "supersede" in history
            assert "create" in history
            by_entity = text_of(await use("history", id_or_entity="kopi susu"))
            assert new_id.group(0) in by_entity

            gone = await use("forget", id=new_id.group(0))
            assert not gone.is_error
            assert new_id.group(0) not in text_of(await use("recall", query="harga kopi susu"))

    run_async(scenario(), timeout=180)


def test_stdout_carries_only_protocol(ingatan_home: Path, tmp_path: Path) -> None:
    env = {**os.environ, **server_env(ingatan_home, INGATAN_BUSINESS="demo", INGATAN_AGENT="a1")}
    proc = subprocess.Popen(
        [sys.executable, "-m", "ingatan.mcp.server"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        cwd=tmp_path,
        env=env,
    )
    assert proc.stdin is not None
    request = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": {
            "protocolVersion": "2025-06-18",
            "capabilities": {},
            "clientInfo": {"name": "probe", "version": "0"},
        },
    }
    # communicate() writes and closes stdin itself; closing it first breaks Python 3.10 on POSIX.
    out, _err = proc.communicate((json.dumps(request) + "\n").encode(), timeout=60)
    lines = [line for line in out.decode("utf-8").splitlines() if line.strip()]
    assert lines, "the server answered nothing"
    for line in lines:
        assert json.loads(line)["jsonrpc"] == "2.0"


def test_config_error_goes_to_stderr_with_a_nonzero_exit(
    ingatan_home: Path, tmp_path: Path
) -> None:
    env = {**os.environ, **server_env(ingatan_home)}
    env.pop("INGATAN_BUSINESS", None)
    env.pop("INGATAN_AGENT", None)
    done = subprocess.run(
        [sys.executable, "-m", "ingatan.mcp.server"],
        input=b"",
        capture_output=True,
        cwd=tmp_path.anchor,  # no `.ingatan.toml` of this machine is above it
        env=env,
        timeout=60,
    )
    assert done.returncode != 0
    assert done.stdout == b""
    err = done.stderr.decode("utf-8")
    assert "INGATAN_BUSINESS" in err
    assert ".ingatan.toml" in err


def test_server_module_does_not_open_a_scope_on_import() -> None:
    from ingatan.mcp import server

    assert callable(server.run)
    assert callable(server.build_server)


def test_open_context_scope_matches_the_server_scope(ingatan_home: Path) -> None:
    ctx = open_context(Scope(business="x", agent="y", home=ingatan_home))
    try:
        assert build_server(ctx).name == "ingatan"
    finally:
        ctx.close()


def test_opening_is_retried_while_another_process_creates_the_files(
    monkeypatch: pytest.MonkeyPatch, ingatan_home: Path
) -> None:
    from ingatan.mcp import server

    real = server.open_context
    calls: list[int] = []

    def flaky(scope: Scope) -> Context:
        calls.append(1)
        if len(calls) < 3:
            raise sqlite3.OperationalError("database is locked")
        return real(scope)

    monkeypatch.setattr(server, "open_context", flaky)
    monkeypatch.setattr("ingatan.scope.time.sleep", lambda _seconds: None)
    ctx = server._open_with_retry(Scope(business="x", agent="y", home=ingatan_home))  # pyright: ignore[reportPrivateUsage]
    ctx.close()
    assert len(calls) == 3


def test_other_database_errors_are_not_retried(
    monkeypatch: pytest.MonkeyPatch, ingatan_home: Path
) -> None:
    from ingatan.mcp import server

    def broken(scope: Scope) -> Context:
        raise sqlite3.OperationalError("disk I/O error")

    monkeypatch.setattr(server, "open_context", broken)
    with pytest.raises(sqlite3.OperationalError):
        server._open_with_retry(Scope(business="x", agent="y", home=ingatan_home))  # pyright: ignore[reportPrivateUsage]


# ----------------------------------------------------------- deferred embedding


def test_background_fill_runs_the_worker_and_catches_up(
    ingatan_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import threading
    import time

    from ingatan.facts import backfill
    from ingatan.mcp.server import background_fill
    from ingatan.scope import EmbeddingConfig
    from ingatan.search import embed as embed_store

    def fake(cfg: EmbeddingConfig, text: str, *, is_query: bool) -> list[float]:
        return [1.0, 0.0, 0.0]

    monkeypatch.setattr(embed_store, "_embed_raw", fake)
    scope = Scope(
        business="tokoku",
        agent="claude-code",
        home=ingatan_home,
        embeddings=EmbeddingConfig(provider="local", defer=True),
    )

    def alive() -> list[str]:
        return [t.name for t in threading.enumerate() if t.name == "ingatan-backfill"]

    with open_context(scope) as ctx:
        # Saved before any server ran: only the queue row says a vector is owed.
        saved = facts.remember(ctx, "Ongkir ke Bandung Rp 15.000 per kg.", entities=["ongkir"])
        assert ctx.business.execute("SELECT count(*) FROM fact_embeddings").fetchone()[0] == 0
        with background_fill([scope]):
            assert alive() == ["ingatan-backfill"]
            deadline = time.monotonic() + 3
            row = None
            while row is None and time.monotonic() < deadline:
                row = ctx.business.execute(
                    "SELECT fact_id FROM fact_embeddings WHERE fact_id = ?", (saved.fact_id,)
                ).fetchone()
                if row is None:
                    time.sleep(0.02)
            assert row is not None
        assert alive() == []
        assert backfill.last_worker_error() == ""


def test_background_fill_leaves_a_scope_without_defer_alone(
    ingatan_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from ingatan.facts import backfill
    from ingatan.mcp.server import background_fill

    notified: list[Scope] = []
    monkeypatch.setattr(backfill, "notify", notified.append)
    scope = Scope(business="tokoku", agent="claude-code", home=ingatan_home)
    with background_fill([scope]):
        pass
    assert notified == []


def test_multi_server_catches_up_when_a_business_is_opened(
    ingatan_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from ingatan.facts import backfill
    from ingatan.mcp.server import build_multi_server
    from ingatan.scope import EmbeddingConfig

    notified: list[str] = []
    monkeypatch.setattr(backfill, "notify", lambda scope: notified.append(scope.business))
    server, opened = build_multi_server(
        ["toko-a", "toko-b"],
        agent="hermes",
        home=ingatan_home,
        embeddings=EmbeddingConfig(provider="local", defer=True),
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


# ----------------------------------------------------------- the shared model process


@pytest.fixture
def unreachable_process(ingatan_home: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    """A server told to use the shared model process, which cannot be reached."""
    from ingatan.scope import EmbeddingConfig
    from ingatan.search import local, shared

    def unreachable(texts: Any, **_kwargs: Any) -> list[list[float]]:
        raise shared.Unavailable("the shared embedding process is not running")

    def in_process(texts: Any, **_kwargs: Any) -> list[list[float]]:
        raise AssertionError(
            "falling back to a model inside the server brings back the memory `shared` saves"
        )

    monkeypatch.setattr(shared, "embed", unreachable)
    monkeypatch.setattr(local, "embed", in_process)
    scope = Scope(
        business="tokoku",
        agent="claude-code",
        home=ingatan_home,
        embeddings=EmbeddingConfig(provider="local", shared=True),
    )
    with open_context(scope) as ctx:
        yield ctx


def test_remember_saves_when_the_process_is_unreachable(unreachable_process: Context) -> None:
    from ingatan import search

    result = call(
        unreachable_process,
        "remember",
        {"text": "Ongkir ke Bandung Rp 15.000 per kg.", "entities": ["ongkir Bandung"]},
    )
    assert not result.is_error, text_of(result)
    assert FACT_ID.search(text_of(result))
    assert "not running" in search.last_embed_error()


def test_recall_answers_from_words_when_the_process_is_unreachable(
    unreachable_process: Context,
) -> None:
    from ingatan import search

    saved = call(
        unreachable_process,
        "remember",
        {"text": "Ongkir ke Bandung Rp 15.000 per kg.", "entities": ["ongkir Bandung"]},
    )
    fact_id = FACT_ID.search(text_of(saved))
    assert fact_id is not None
    result = call(unreachable_process, "recall", {"query": "ongkir Bandung"})
    assert not result.is_error, text_of(result)
    assert fact_id.group(0) in text_of(result)
    assert "not running" in search.last_embed_error()
    count = unreachable_process.business.execute("SELECT count(*) FROM fact_embeddings")
    assert count.fetchone()[0] == 0


# ----------------------------------------------------------- input bounds and fairness


@pytest.mark.parametrize(
    ("name", "arguments"),
    [
        # The reason used to be unbounded, and redacting it ran before anything else.
        ("confirm", {"id": "f_000000000000", "reason": "a." * 1001}),
        ("confirm", {"id": "f_" + "0" * 63, "reason": "masih benar"}),
        ("supersede", {"old": "f_" + "0" * 63, "new": "f_000000000000"}),
        ("supersede", {"old": "f_000000000000", "new": "f_" + "0" * 63}),
        ("forget", {"id": "f_" + "0" * 63}),
        ("history", {"id_or_entity": "x" * 501}),
        ("recall", {"query": "kopi", "as_of": "2026-01-01" + " " * 60}),
        ("remember", {"text": "Kopi susu Rp18.000", "review_after": "2026-01-01" + " " * 60}),
        # An episode id beyond SQLite's INTEGER used to fail deep inside with OverflowError.
        ("remember", {"text": "Kopi susu Rp18.000", "episode": 2**70}),
        ("remember", {"text": "Kopi susu Rp18.000", "episode": 0}),
        ("remember", {"text": "Kopi susu Rp18.000", "part_of": ["f_" + "0" * 63]}),
        ("remember", {"text": "Kopi susu Rp18.000", "related_to": ["f_" + "0" * 63]}),
        (
            "remember",
            {"text": "Kopi susu Rp18.000", "part_of": [f"f_{i:012x}" for i in range(101)]},
        ),
        (
            "remember",
            {"text": "Kopi susu Rp18.000", "related_to": [f"f_{i:012x}" for i in range(101)]},
        ),
    ],
)
def test_oversized_or_out_of_range_arguments_are_refused_by_the_schema(
    ctx: Context, name: str, arguments: dict[str, Any]
) -> None:
    result = call(ctx, name, arguments)
    assert result.is_error
    assert "validation error" in text_of(result).casefold()


def test_every_tool_of_both_servers_bounds_its_text_arguments(ingatan_home: Path) -> None:
    from ingatan.mcp.server import build_multi_server

    with open_context(Scope(business="tokoku", agent="asisten", home=ingatan_home)) as ctx:
        single = build_server(ctx)
        multi, opened = build_multi_server(["toko-a"], agent="asisten", home=ingatan_home)

        async def go() -> list[Any]:
            tools: list[Any] = []
            for server in (single, multi):
                async with Client(server) as client:
                    tools.extend((await client.list_tools()).tools)
            return tools

        tools = run_async(go())
        for ctx_opened in opened.values():
            ctx_opened.close()
    for tool in tools:
        for prop, schema in tool.input_schema["properties"].items():
            options = schema.get("anyOf", [schema])
            for option in options:
                if option.get("type") == "string" and "enum" not in option:
                    assert "maxLength" in option, (tool.name, prop)
                if option.get("type") == "integer" and prop == "episode":
                    assert (option.get("minimum"), option.get("maximum")) == (1, 2**63 - 1)


def test_calls_waiting_on_a_busy_business_do_not_hold_worker_threads(
    make_ctx: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Calls queued on one business wait as coroutines, not as threads of the shared pool.

    Before, each queued call took a worker thread and then waited on the context lock in
    it, so a few calls on one slow business filled the pool and every other business of an
    HTTP server stalled behind them.
    """
    import concurrent.futures
    import time

    from ingatan import brief

    busy = make_ctx(business="toko-a")
    other = make_ctx(business="toko-b")
    real_build = brief.build

    def slow_for_toko_a(context: Context) -> str:
        if context.scope.business == "toko-a":
            time.sleep(0.4)
        return real_build(context)

    monkeypatch.setattr(brief, "build", slow_for_toko_a)

    async def go() -> float:
        loop = asyncio.get_running_loop()
        loop.set_default_executor(concurrent.futures.ThreadPoolExecutor(max_workers=3))
        async with Client(build_server(busy)) as a_client, Client(build_server(other)) as b_client:
            queued = [asyncio.create_task(a_client.call_tool("brief", {})) for _ in range(6)]
            await asyncio.sleep(0.1)
            started = loop.time()
            result = await b_client.call_tool("brief", {})
            waited = loop.time() - started
            assert not result.is_error
            await asyncio.gather(*queued)
        return waited

    assert run_async(go()) < 0.3


def test_the_multi_business_server_carries_the_episode_share(ingatan_home: Path) -> None:
    from ingatan.mcp.server import build_multi_server

    multi, opened = build_multi_server(
        ["toko-a"], agent="asisten", home=ingatan_home, episode_share=0.0
    )

    async def go() -> None:
        async with Client(multi) as client:
            await client.call_tool("brief", {"business": "toko-a"})

    run_async(go())
    try:
        assert opened["toko-a"].scope.episode_share == 0.0
    finally:
        for ctx_opened in opened.values():
            ctx_opened.close()


def test_run_reads_the_episode_share_for_the_multi_business_server(
    ingatan_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from ingatan.mcp import server as server_module

    ingatan_home.mkdir(parents=True, exist_ok=True)
    (ingatan_home / "config.toml").write_text("[brief]\nepisode_share = 0.35\n", encoding="utf-8")
    monkeypatch.setenv("INGATAN_BUSINESSES", "toko-a")
    monkeypatch.setenv("INGATAN_AGENT", "asisten")
    seen: dict[str, Any] = {}

    def fake_build(businesses: list[str], **kwargs: Any) -> Any:
        seen.update(kwargs)
        raise SystemExit(0)

    monkeypatch.setattr(server_module, "build_multi_server", fake_build)
    with pytest.raises(SystemExit):
        server_module.run()
    assert seen["episode_share"] == 0.35


def test_single_and_multi_server_tool_schemas_match_except_business(
    ingatan_home: Path,
) -> None:
    from ingatan.mcp.server import build_multi_server

    with open_context(Scope(business="tokoku", agent="asisten", home=ingatan_home)) as ctx:
        single = build_server(ctx)
        multi, opened = build_multi_server(["toko-a"], agent="asisten", home=ingatan_home)

        async def go() -> dict[tuple[int, str], Any]:
            schemas: dict[tuple[int, str], Any] = {}
            for server in (single, multi):
                async with Client(server) as client:
                    for tool in (await client.list_tools()).tools:
                        schemas[(id(server), tool.name)] = tool.input_schema
            return schemas

        flat = run_async(go())
        for ctx_opened in opened.values():
            ctx_opened.close()
    single_schemas = {name: schema for (which, name), schema in flat.items() if which == id(single)}
    multi_schemas = {name: schema for (which, name), schema in flat.items() if which == id(multi)}
    assert sorted(single_schemas) == sorted(multi_schemas)
    for name, single_schema in single_schemas.items():
        multi_schema = multi_schemas[name]
        single_props = single_schema.get("properties", {})
        multi_props = multi_schema.get("properties", {})
        assert multi_props == {
            **single_props,
            "business": multi_props["business"],
        }, name
        single_required = list(single_schema.get("required", []))
        assert multi_schema.get("required") == ["business", *single_required], name


def test_remember_links_part_of_in_single_and_multi_server(ingatan_home: Path) -> None:
    from ingatan.mcp.server import build_multi_server

    with open_context(Scope(business="tokoku", agent="asisten", home=ingatan_home)) as ctx:
        single = build_server(ctx)
        multi, opened = build_multi_server(["toko-a"], agent="asisten", home=ingatan_home)

        async def go() -> tuple[dict[str, Any], dict[str, Any]]:
            single_now: dict[str, Any] = {}
            async with Client(single) as client:
                whole = await client.call_tool(
                    "remember", {"text": "Gudang utama toko.", "entities": ["gudang"]}
                )
                assert not whole.is_error
                whole_id = FACT_ID.search(text_of(whole)).group(0)  # type: ignore[union-attr]
                part = await client.call_tool(
                    "remember",
                    {
                        "text": "Rak gula ada di gudang utama.",
                        "part_of": [whole_id],
                    },
                )
                assert not part.is_error
                bad = await client.call_tool(
                    "remember",
                    {"text": "Rak kopi belum jelas.", "part_of": ["f_000000000000"]},
                )
                assert bad.is_error
                single_now["whole"] = whole_id
            multi_now: dict[str, Any] = {}
            async with Client(multi) as client:
                whole = await client.call_tool(
                    "remember",
                    {"business": "toko-a", "text": "Gudang toko-a.", "entities": ["gudang"]},
                )
                assert not whole.is_error
                whole_id = FACT_ID.search(text_of(whole)).group(0)  # type: ignore[union-attr]
                part = await client.call_tool(
                    "remember",
                    {
                        "business": "toko-a",
                        "text": "Rak gula toko-a ada di gudang.",
                        "part_of": [whole_id],
                    },
                )
                assert not part.is_error
                multi_now["whole"] = whole_id
            return single_now, multi_now

        single_now, _multi_now = run_async(go())
        for ctx_opened in opened.values():
            ctx_opened.close()
        edge_single = ctx.business.execute(
            "SELECT relation FROM edges WHERE dst_id = ?", (single_now["whole"],)
        ).fetchone()
        assert edge_single["relation"] == "part_of"


def test_retract_forget_descriptions_and_link_bounds(ingatan_home: Path) -> None:
    from ingatan.mcp.server import build_multi_server

    with open_context(Scope(business="tokoku", agent="asisten", home=ingatan_home)) as ctx:
        single = build_server(ctx)
        multi, opened = build_multi_server(["toko-a"], agent="asisten", home=ingatan_home)

        async def go() -> list[dict[str, Any]]:
            schemas: list[dict[str, Any]] = []
            for server in (single, multi):
                async with Client(server) as client:
                    schemas.append(
                        {t.name: t.input_schema for t in (await client.list_tools()).tools}
                    )
            return schemas

        both = run_async(go())
        for ctx_opened in opened.values():
            ctx_opened.close()

    for schemas in both:
        retract_reason_desc = schemas["retract"]["properties"]["reason"]["description"]
        confirm_reason_desc = schemas["confirm"]["properties"]["reason"]["description"]
        forget_id_desc = schemas["forget"]["properties"]["id"]["description"]
        assert "never true" in retract_reason_desc
        assert "still holds" not in retract_reason_desc
        assert "still holds" in confirm_reason_desc
        assert "delete" in forget_id_desc
        for field_name in ("related_to", "part_of"):
            prop = schemas["remember"]["properties"][field_name]
            array_opts = [opt for opt in prop["anyOf"] if opt.get("type") == "array"]
            assert len(array_opts) == 1
            assert array_opts[0]["maxItems"] == 100
            assert array_opts[0]["items"]["maxLength"] == 64


def test_remember_part_of_queues_proposal_links_when_approval_required(
    approval_ctx: Context, insert_fact: Any
) -> None:
    from ingatan import proposals

    ctx = approval_ctx
    whole_id = insert_fact(ctx.business, tier="business", text="Gudang utama toko buka jam 08.00.")

    out = text_of(
        call(
            ctx,
            "remember",
            {
                "text": "Rak gula berada di gudang utama.",
                "tier": "business",
                "part_of": [whole_id],
            },
        )
    )
    pid_match = re.search(r"p_[0-9a-f]{12}", out)
    assert pid_match is not None
    pending = proposals.pending(ctx)
    assert len(pending) == 1
    assert pending[0].id == pid_match.group(0)
    assert pending[0].payload["links"] == [{"to": whole_id, "relation": "part_of"}]

    approved_id = proposals.approve(ctx, pending[0].id)
    rows = ctx.business.execute(
        "SELECT src_id, dst_id, relation FROM edges WHERE src_id = ?", (approved_id,)
    ).fetchall()
    assert [(r["src_id"], r["dst_id"], r["relation"]) for r in rows] == [
        (approved_id, whole_id, "part_of")
    ]


def test_a_database_error_reaches_the_client_without_sqlite_internals(
    capsys: pytest.CaptureFixture[str],
) -> None:
    from ingatan.mcp.server import _error

    leaked = _error(sqlite3.IntegrityError("UNIQUE constraint failed: facts.id"))
    busy = _error(sqlite3.OperationalError("database is locked"))
    assert "facts.id" not in str(leaked) and "UNIQUE" not in str(leaked)
    assert "busy" in str(busy)
    assert "facts.id" in capsys.readouterr().err  # the operator still sees it


def test_a_remote_client_sees_only_the_folder_and_name_of_a_note() -> None:
    from ingatan.mcp.server import _note_location

    assert _note_location("/home/budi/proyekku/docs/a.md", remote=True) == "docs/a.md"
    assert _note_location("C:\\Users\\budi\\docs\\a.md", remote=True) == "docs/a.md"
    assert _note_location("/home/budi/docs/a.md", remote=False) == "/home/budi/docs/a.md"
