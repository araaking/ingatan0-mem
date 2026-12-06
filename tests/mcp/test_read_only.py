"""F2: read-only tokens, read-only server, MCP annotations, and schema budget."""

from __future__ import annotations

import asyncio
import json
import sqlite3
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

from ingatan import db, episodes, facts, tokens
from ingatan.errors import ConfigError, SchemaError
from ingatan.mcp.http import build_app
from ingatan.mcp.server import TOOL_SPECS, build_multi_server, build_server
from ingatan.scope import Context, Scope, open_context, resolve_scope


def _run(coro: Any) -> Any:
    return asyncio.run(asyncio.wait_for(coro, 60))


def _text(result: Any) -> str:
    return "\n".join(part.text for part in result.content if part.type == "text")


def test_hidden_tools_equal_writes_and_match_annotations(ctx: Context) -> None:
    async def list_tools(server: Any) -> list[Any]:
        async with Client(server) as client:
            return (await client.list_tools()).tools

    full_tools = _run(list_tools(build_server(ctx)))
    ro_scope = Scope(ctx.scope.business, ctx.scope.agent, ctx.scope.home, read_only=True)
    with open_context(ro_scope) as ro_ctx:
        ro_tools = _run(list_tools(build_server(ro_ctx)))

    full_names = {t.name for t in full_tools}
    ro_names = {t.name for t in ro_tools}
    hidden = full_names - ro_names

    spec_writes = {s.name for s in TOOL_SPECS if s.writes}
    assert hidden == spec_writes
    assert ro_names == {"brief", "recall", "history"}

    # Every tool carries MCP annotations consistent with `spec.writes` and `spec.destructive`.
    for tool in full_tools:
        assert tool.annotations is not None, tool.name
        is_ro = bool(tool.annotations.read_only_hint)
        assert is_ro == (tool.name not in spec_writes), tool.name
        assert bool(tool.annotations.destructive_hint) == (tool.name == "forget"), tool.name

    # Single-business read-only server still exposes no business/agent field.
    for tool in ro_tools:
        props = set(tool.input_schema.get("properties", {}))
        assert "business" not in props and "agent" not in props


def test_default_tool_schema_size_is_within_budget(ctx: Context) -> None:
    """Pin the total serialized size of the default MCP tool schema (FEATURE_PLAN budget)."""

    async def measure() -> int:
        async with Client(build_server(ctx)) as client:
            tools = (await client.list_tools()).tools
        total = 0
        for tool in tools:
            payload = {
                "name": tool.name,
                "description": tool.description,
                "inputSchema": tool.input_schema,
            }
            total += len(json.dumps(payload, ensure_ascii=False))
        return total

    total_chars = _run(measure())
    # Baseline measured in FEATURE_PLAN is ~10,700 chars; keep default schema compact.
    assert total_chars < 14_000, f"Default MCP tool schema grew to {total_chars} chars"


def test_read_only_session_leaves_data_folder_byte_for_byte_unchanged(
    ingatan_home: Path,
) -> None:
    rw_scope = Scope("tokoku", "claude-code", ingatan_home)
    with open_context(rw_scope) as rw_ctx:
        res = facts.remember(
            rw_ctx, "Harga kopi susu Rp 18.000", keywords=["kopi", "harga"], tier="business"
        )
        assert res.fact_id is not None
        episodes.record(rw_ctx, "Tanya harga kopi", "Harga Rp 18.000")

    def snapshot(folder: Path) -> dict[str, bytes]:
        return {
            str(p.relative_to(folder)): p.read_bytes()
            for p in sorted(folder.rglob("*"))
            if p.is_file()
        }

    before = snapshot(ingatan_home)
    ro_scope = Scope("tokoku", "claude-code", ingatan_home, read_only=True)
    with open_context(ro_scope) as ro_ctx:
        # PRAGMA query_only is active on both connections.
        for conn in ro_ctx.connections():
            assert conn.execute("PRAGMA query_only").fetchone()[0] == 1
            with pytest.raises(sqlite3.OperationalError):
                conn.execute("DELETE FROM facts")

        async def exercise() -> None:
            async with Client(build_server(ro_ctx)) as client:
                brief_out = _text(await client.call_tool("brief", {}))
                assert "Harga kopi susu Rp 18.000" in brief_out
                assert "Episodes to digest" not in brief_out
                recall_out = _text(await client.call_tool("recall", {"query": "kopi"}))
                assert "Harga kopi susu Rp 18.000" in recall_out
                assert res.fact_id is not None
                hist_out = _text(await client.call_tool("history", {"id_or_entity": res.fact_id}))
                assert res.fact_id in hist_out
                # Write tools are not registered and cannot be called.
                remember_res = await client.call_tool("remember", {"text": "Tidak boleh"})
                assert remember_res.is_error

        _run(exercise())

    after = snapshot(ingatan_home)
    assert after == before

    # Confirm use_count and episodes.offered stayed at 0.
    with open_context(rw_scope) as check_ctx:
        fact = check_ctx.business.execute("SELECT use_count FROM facts").fetchone()
        ep = check_ctx.business.execute("SELECT offered FROM episodes").fetchone()
        assert fact["use_count"] == 0
        assert ep["offered"] == 0


def test_read_only_missing_or_old_database_errors_without_creating_files(
    ingatan_home: Path,
) -> None:
    ro_scope = Scope("belumada", "claude-code", ingatan_home, read_only=True)
    with pytest.raises(ConfigError, match="does not exist"):
        open_context(ro_scope)
    assert not ingatan_home.exists()

    # Old schema version raises SchemaError and leaves bytes untouched.
    ingatan_home.mkdir(parents=True)
    old_db = ingatan_home / "lama.db"
    conn = sqlite3.connect(str(old_db))
    conn.execute("PRAGMA user_version = 1")
    conn.commit()
    conn.close()
    before = old_db.read_bytes()
    with pytest.raises(SchemaError, match="cannot be migrated in read-only mode"):
        db.connect(old_db, read_only=True)
    assert old_db.read_bytes() == before


def test_read_only_token_format_and_http_enforcement(ingatan_home: Path) -> None:
    rw_scope = Scope("tokoku", "viewer", ingatan_home)
    with open_context(rw_scope) as rw_ctx:
        facts.remember(rw_ctx, "Jam buka toko 08.00", keywords=["jam"], tier="business")

    raw_ro, rec_ro = tokens.add(ingatan_home, "tokoku", "viewer", "Dashboard", read_only=True)
    assert rec_ro.read_only is True
    # tokens.json uses version 2 without a top-level "tokens" list so older Ingatan refuses it.
    doc = json.loads(tokens.tokens_path(ingatan_home).read_text(encoding="utf-8"))
    assert doc["version"] == 2
    assert "tokens" not in doc
    assert doc["entries"][0]["read_only"] is True

    store = tokens.TokenStore(ingatan_home)
    resolved = store.lookup(raw_ro)
    assert resolved is not None and resolved.read_only is True

    # HTTP mode: read-only token sees only 3 tools and cannot call remember.
    app = build_app(ingatan_home)

    async def http_call(
        token: str, method: str, params: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        body = json.dumps(
            {"jsonrpc": "2.0", "id": 1, "method": method, "params": params or {}}
        ).encode("utf-8")
        sent: list[MutableMapping[str, Any]] = []
        sent_body = False

        async def receive() -> dict[str, Any]:
            nonlocal sent_body
            if not sent_body:
                sent_body = True
                return {"type": "http.request", "body": body, "more_body": False}
            return {"type": "http.request", "body": b"", "more_body": False}

        async def send(msg: MutableMapping[str, Any]) -> None:
            sent.append(msg)

        scope = {
            "type": "http",
            "method": "POST",
            "path": "/mcp",
            "headers": [
                (b"authorization", f"Bearer {token}".encode("ascii")),
                (b"content-type", b"application/json"),
                (b"accept", b"application/json, text/event-stream"),
            ],
            "client": ("127.0.0.1", 12345),
        }
        await app(scope, receive, send)
        payload = b"".join(m.get("body", b"") for m in sent if m["type"] == "http.response.body")
        return json.loads(payload.decode("utf-8"))

    async def run_http_checks() -> None:
        async with app.lifespan():
            listed = await http_call(raw_ro, "tools/list")
            names = {t["name"] for t in listed["result"]["tools"]}
            assert names == {"brief", "recall", "history"}

            recalled = await http_call(
                raw_ro, "tools/call", {"name": "recall", "arguments": {"query": "jam buka"}}
            )
            assert "Jam buka toko 08.00" in recalled["result"]["content"][0]["text"]

            denied = await http_call(
                raw_ro, "tools/call", {"name": "remember", "arguments": {"text": "coba tulis"}}
            )
            assert "error" in denied or denied["result"].get("isError") is True

    _run(run_http_checks())


def test_read_only_config_and_multi_server(
    tmp_path: Path, ingatan_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    proj = tmp_path / "proj"
    proj.mkdir()
    (proj / ".ingatan.toml").write_text(
        'business = "tokoku"\nagent = "a1"\n[server]\nread_only = true\n', encoding="utf-8"
    )
    scope = resolve_scope(proj, env={"INGATAN_HOME": str(ingatan_home)})
    assert scope.read_only is True

    # Home config read_only=true cannot be turned off by project config.
    ingatan_home.mkdir(parents=True, exist_ok=True)
    (ingatan_home / "config.toml").write_text("[server]\nread_only = true\n", encoding="utf-8")
    (proj / ".ingatan.toml").write_text(
        'business = "tokoku"\nagent = "a1"\n[server]\nread_only = false\n', encoding="utf-8"
    )
    scope2 = resolve_scope(proj, env={"INGATAN_HOME": str(ingatan_home)})
    assert scope2.read_only is True

    # Multi-business server in read-only mode exposes only the 3 read tools.
    server, opened = build_multi_server(["tokoku"], agent="a1", home=ingatan_home, read_only=True)

    async def check_multi() -> set[str]:
        async with Client(server) as client:
            return {t.name for t in (await client.list_tools()).tools}

    assert _run(check_multi()) == {"brief", "recall", "history"}
    for c in opened.values():
        c.close()


def _seed(home: Path) -> None:
    """Create the databases: a read-only server never creates them."""
    with open_context(Scope("tokoku", "viewer", home)) as seed_ctx:
        facts.remember(seed_ctx, "Jam buka toko 08.00", keywords=["jam"], tier="business")


async def _http_rpc(app: Any, token: str, method: str, params: dict[str, Any] | None = None) -> Any:
    import httpx2

    transport = httpx2.ASGITransport(app=app)
    async with httpx2.AsyncClient(transport=transport, base_url="http://t") as client:
        return await client.post(
            "/mcp",
            content=json.dumps(
                {"jsonrpc": "2.0", "id": 1, "method": method, "params": params or {}}
            ).encode(),
            headers={
                "authorization": f"Bearer {token}",
                "content-type": "application/json",
                "accept": "application/json, text/event-stream",
            },
        )


def test_env_read_only_makes_http_read_only_for_an_ordinary_token(
    ingatan_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _seed(ingatan_home)
    raw, _ = tokens.add(ingatan_home, "tokoku", "viewer")
    monkeypatch.setenv("INGATAN_READ_ONLY", "1")
    app = build_app(ingatan_home)

    async def go() -> None:
        async with app.lifespan():
            listed = (await _http_rpc(app, raw, "tools/list")).json()
            assert {t["name"] for t in listed["result"]["tools"]} == {"brief", "recall", "history"}
            denied = (
                await _http_rpc(
                    app, raw, "tools/call", {"name": "remember", "arguments": {"text": "x"}}
                )
            ).json()
            assert "error" in denied or denied["result"].get("isError") is True

    _run(go())


def test_env_read_only_zero_overrides_home_config_but_not_a_read_only_token(
    ingatan_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ingatan_home.mkdir(parents=True, exist_ok=True)
    (ingatan_home / "config.toml").write_text("[server]\nread_only = true\n", encoding="utf-8")
    _seed(ingatan_home)
    raw_rw, _ = tokens.add(ingatan_home, "tokoku", "writer")
    raw_ro, _ = tokens.add(ingatan_home, "tokoku", "viewer", read_only=True)
    monkeypatch.setenv("INGATAN_READ_ONLY", "0")
    app = build_app(ingatan_home)

    async def go() -> None:
        async with app.lifespan():
            ro = (await _http_rpc(app, raw_ro, "tools/list")).json()
            assert {t["name"] for t in ro["result"]["tools"]} == {"brief", "recall", "history"}
            rw = (await _http_rpc(app, raw_rw, "tools/list")).json()
            assert "remember" in {t["name"] for t in rw["result"]["tools"]}

    _run(go())


def test_eviction_keeps_a_server_when_the_home_config_sets_read_only(ingatan_home: Path) -> None:
    ingatan_home.mkdir(parents=True, exist_ok=True)
    (ingatan_home / "config.toml").write_text("[server]\nread_only = true\n", encoding="utf-8")
    _seed(ingatan_home)
    raw, _ = tokens.add(ingatan_home, "tokoku", "viewer")
    app = build_app(ingatan_home)

    async def go() -> None:
        async with app.lifespan():
            assert (await _http_rpc(app, raw, "tools/list")).status_code == 200
            before = dict(app._servers)  # pyright: ignore[reportPrivateUsage]
            assert before
            await app._evict_stale_scopes(include_idle=True)  # pyright: ignore[reportPrivateUsage]
            after = dict(app._servers)  # pyright: ignore[reportPrivateUsage]
            assert after == before

    _run(go())
