"""HTTP mode, in process: the ASGI app is driven through `httpx2.ASGITransport`, no socket.

`httpx2` is the HTTP client the `mcp` SDK itself depends on. Requests are raw JSON-RPC over
the SDK's stateless streamable HTTP, so each call is one POST and the tests do not depend
on how a client negotiates a session.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
from collections.abc import AsyncIterator, Awaitable, Callable, MutableMapping
from pathlib import Path
from typing import Any, TypeVar

import pytest

try:
    import httpx2

    from ingatan.mcp.http import build_app, is_loopback
except ImportError as exc:  # pragma: no cover - only on machines that block pydantic_core
    if "Application Control" in str(exc):
        pytest.skip(f"the mcp SDK cannot be imported here: {exc}", allow_module_level=True)
    raise

from ingatan import tokens
from ingatan.scope import Context

T = TypeVar("T")
MakeContext = Callable[..., Context]
InsertFact = Callable[..., str]

TOOLS = ["brief", "recall", "remember", "supersede", "confirm", "retract", "forget", "history"]
MAX_BODY = 1024 * 1024
JSON_HEADERS = {
    "content-type": "application/json",
    "accept": "application/json, text/event-stream",
}
UNAUTHORIZED = {"error": "unauthorized"}


def run_async(awaitable: Awaitable[T], timeout: float = 90) -> T:
    async def guarded() -> T:
        return await asyncio.wait_for(awaitable, timeout)

    return asyncio.run(guarded())


@contextlib.asynccontextmanager
async def serving(home: Path) -> AsyncIterator[httpx2.AsyncClient]:
    """The app with its lifespan running, and a client wired straight to it."""
    app = build_app(home)
    async with app.lifespan():
        transport = httpx2.ASGITransport(app=app)
        async with httpx2.AsyncClient(transport=transport, base_url="http://testserver") as client:
            yield client


def bearer(token: str) -> dict[str, str]:
    return {"authorization": f"Bearer {token}"}


async def rpc(
    client: httpx2.AsyncClient,
    token: str,
    method: str,
    params: dict[str, Any] | None = None,
    request_id: int | None = 1,
) -> httpx2.Response:
    body: dict[str, Any] = {"jsonrpc": "2.0", "method": method, "params": params or {}}
    if request_id is not None:
        body["id"] = request_id
    return await client.post(
        "/mcp", content=json.dumps(body).encode(), headers={**JSON_HEADERS, **bearer(token)}
    )


async def initialize(client: httpx2.AsyncClient, token: str) -> dict[str, Any]:
    response = await rpc(
        client,
        token,
        "initialize",
        {
            "protocolVersion": "2025-06-18",
            "capabilities": {},
            "clientInfo": {"name": "ingatan-test", "version": "0"},
        },
    )
    assert response.status_code == 200, response.text
    return response.json()["result"]


async def list_tools(client: httpx2.AsyncClient, token: str) -> list[dict[str, Any]]:
    response = await rpc(client, token, "tools/list")
    assert response.status_code == 200, response.text
    return response.json()["result"]["tools"]


async def tool(client: httpx2.AsyncClient, token: str, name: str, arguments: dict[str, Any]) -> str:
    response = await rpc(client, token, "tools/call", {"name": name, "arguments": arguments})
    assert response.status_code == 200, response.text
    result = response.json()["result"]
    assert not result.get("isError"), result
    return "\n".join(part["text"] for part in result["content"] if part["type"] == "text")


# ---------------------------------------------------------------- authentication


def test_missing_malformed_and_unknown_tokens_get_the_same_401(ingatan_home: Path) -> None:
    valid, _ = tokens.add(ingatan_home, "kopi", "claude-mac")
    unknown = tokens.new_secret()

    async def go() -> list[httpx2.Response]:
        async with serving(ingatan_home) as client:
            attempts: list[dict[str, str]] = [
                {},  # missing
                {"authorization": ""},
                {"authorization": "Bearer"},
                {"authorization": "Bearer "},
                {"authorization": f"Bearer {valid} extra"},
                {"authorization": f"Basic {valid}"},  # right secret, wrong scheme
                {"authorization": f"Token {valid}"},
                {"authorization": valid},  # no scheme at all
                {"authorization": f"Bearer {'x' * 5000}"},  # absurdly long
                {"authorization": f"Bearer {unknown}"},  # well formed, not stored
                {"authorization": f"Bearer {valid[:-1]}"},  # one character short
            ]
            return [
                await client.post("/mcp", content=b"{}", headers={**JSON_HEADERS, **headers})
                for headers in attempts
            ]

    responses = run_async(go())
    assert len(responses) == 11
    for response in responses:
        assert response.status_code == 401
        assert response.headers["www-authenticate"] == "Bearer"
        assert response.headers["content-type"] == "application/json"
        assert response.json() == UNAUTHORIZED
    assert len({r.content for r in responses}) == 1  # byte for byte the same body


def test_every_method_on_mcp_needs_a_token(ingatan_home: Path) -> None:
    tokens.add(ingatan_home, "kopi", "claude-mac")

    async def go() -> list[int]:
        async with serving(ingatan_home) as client:
            return [
                (await client.request(method, "/mcp")).status_code
                for method in ("GET", "POST", "DELETE", "OPTIONS", "PUT")
            ]

    assert run_async(go()) == [401] * 5


def test_only_post_is_served_on_mcp_and_a_get_does_not_hang(ingatan_home: Path) -> None:
    secret, _ = tokens.add(ingatan_home, "kopi", "claude-mac")

    async def go() -> list[httpx2.Response]:
        async with serving(ingatan_home) as client:
            return [
                await asyncio.wait_for(
                    client.request(method, "/mcp", headers=bearer(secret)), timeout=5
                )
                for method in ("GET", "DELETE", "PUT")
            ]

    for response in run_async(go()):
        assert response.status_code == 405
        assert response.headers["allow"] == "POST"


def test_a_server_with_no_tokens_lets_nobody_in(ingatan_home: Path) -> None:
    async def go() -> httpx2.Response:
        async with serving(ingatan_home) as client:
            return await rpc(client, tokens.new_secret(), "tools/list")

    assert run_async(go()).status_code == 401


def test_failed_auth_is_throttled(ingatan_home: Path) -> None:
    tokens.add(ingatan_home, "kopi", "claude-mac")

    async def go() -> list[int]:
        async with serving(ingatan_home) as client:
            return [(await client.post("/mcp", json={"x": 1})).status_code for _ in range(35)]

    codes = run_async(go())
    assert codes[:30] == [401] * 30
    assert codes[30] == 429


def test_healthz_answers_without_a_token_and_says_nothing_else(ingatan_home: Path) -> None:
    tokens.add(ingatan_home, "kopi", "claude-mac")

    async def go() -> tuple[httpx2.Response, httpx2.Response, httpx2.Response]:
        async with serving(ingatan_home) as client:
            return (
                await client.get("/healthz"),
                await client.head("/healthz"),
                await client.post("/healthz"),
            )

    got, head, posted = run_async(go())
    assert got.status_code == 200
    assert got.json() == {"status": "ok"}
    assert head.status_code == 200 and head.content == b""
    assert posted.status_code == 405


def test_other_paths_are_404_without_leaking_anything(ingatan_home: Path) -> None:
    async def go() -> list[httpx2.Response]:
        async with serving(ingatan_home) as client:
            return [await client.get(path) for path in ("/", "/mcp/", "/admin", "/tokens.json")]

    for response in run_async(go()):
        assert response.status_code == 404
        assert response.json() == {"error": "not found"}


# ---------------------------------------------------------------- tools over HTTP


def test_a_full_round_trip_with_a_valid_token(ingatan_home: Path) -> None:
    raw, _ = tokens.add(ingatan_home, "kopi", "claude-mac")

    async def go() -> tuple[dict[str, Any], list[dict[str, Any]], str, str, int]:
        async with serving(ingatan_home) as client:
            info = await initialize(client, raw)
            note = await rpc(client, raw, "notifications/initialized", request_id=None)
            tools_listed = await list_tools(client, raw)
            saved = await tool(
                client,
                raw,
                "remember",
                {
                    "text": "Harga kopi susu naik jadi Rp 18.000 mulai Senin",
                    "keywords": ["harga", "kopi", "susu", "price"],
                },
            )
            found = await tool(client, raw, "recall", {"query": "harga kopi susu"})
            return info, tools_listed, saved, found, note.status_code

    info, listed, saved, found, note_status = run_async(go())
    assert info["serverInfo"]["name"] == "ingatan"
    assert note_status == 202
    assert sorted(t["name"] for t in listed) == sorted(TOOLS)
    assert saved.startswith("Saved as f_")
    assert "Harga kopi susu naik jadi Rp 18.000 mulai Senin" in found
    assert "source: claude-mac" in found
    assert "status: valid" in found


def test_exactly_eight_tools_and_no_scope_parameters(ingatan_home: Path) -> None:
    raw, _ = tokens.add(ingatan_home, "kopi", "claude-mac")

    async def go() -> list[dict[str, Any]]:
        async with serving(ingatan_home) as client:
            return await list_tools(client, raw)

    listed = run_async(go())
    assert len(listed) == 8
    assert sorted(t["name"] for t in listed) == sorted(TOOLS)
    for entry in listed:
        assert entry["description"]
        # Parameter names only: the `tier` values of `remember` legitimately say "agent".
        names = {name.lower() for name in entry["inputSchema"].get("properties", {})}
        assert not names & {"business", "agent", "tenant", "scope"}, entry["name"]


def test_two_agents_of_one_business_do_not_see_each_others_agent_facts(
    ingatan_home: Path,
) -> None:
    first, _ = tokens.add(ingatan_home, "kopi", "agent-one")
    second, _ = tokens.add(ingatan_home, "kopi", "agent-two")

    async def go() -> tuple[str, str, str, str]:
        async with serving(ingatan_home) as client:
            await tool(
                client,
                first,
                "remember",
                {"text": "Catatan pribadi satu: pemasok zebraone", "keywords": ["zebraone"]},
            )
            await tool(
                client,
                second,
                "remember",
                {"text": "Catatan pribadi dua: pemasok zebratwo", "keywords": ["zebratwo"]},
            )
            return (
                await tool(client, first, "recall", {"query": "zebraone"}),
                await tool(client, first, "recall", {"query": "zebratwo"}),
                await tool(client, second, "recall", {"query": "zebratwo"}),
                await tool(client, second, "recall", {"query": "zebraone"}),
            )

    own_one, other_one, own_two, other_two = run_async(go())
    assert "zebraone" in own_one and "zebratwo" not in own_one
    assert "No facts found" in other_one  # the message echoes the query word
    assert "zebratwo" in own_two
    assert "No facts found" in other_two


def test_business_facts_are_shared_per_business_and_global_facts_by_all(
    ingatan_home: Path, make_ctx: MakeContext, insert_fact: InsertFact
) -> None:
    kopi_a, _ = tokens.add(ingatan_home, "kopi", "agent-one")
    kopi_b, _ = tokens.add(ingatan_home, "kopi", "agent-two")
    teh_a, _ = tokens.add(ingatan_home, "teh", "agent-one")
    kopi_ctx = make_ctx(agent="agent-one", business="kopi")
    insert_fact(kopi_ctx.business, text="Fakta bisnis kopi: cabang giraffekopi", tier="business")
    insert_fact(kopi_ctx.glob, text="Fakta global: kebiasaan okapiglobal", tier="global")

    async def go() -> dict[str, str]:
        async with serving(ingatan_home) as client:
            return {
                "kopi_a business": await tool(client, kopi_a, "recall", {"query": "giraffekopi"}),
                "kopi_b business": await tool(client, kopi_b, "recall", {"query": "giraffekopi"}),
                "teh_a business": await tool(client, teh_a, "recall", {"query": "giraffekopi"}),
                "kopi_a global": await tool(client, kopi_a, "recall", {"query": "okapiglobal"}),
                "teh_a global": await tool(client, teh_a, "recall", {"query": "okapiglobal"}),
            }

    got = run_async(go())
    assert "giraffekopi" in got["kopi_a business"]
    assert "giraffekopi" in got["kopi_b business"]
    assert "No facts found" in got["teh_a business"]
    assert "okapiglobal" in got["kopi_a global"]
    assert "okapiglobal" in got["teh_a global"]


def test_the_scope_comes_from_the_token_only(ingatan_home: Path) -> None:
    """Query strings, headers and body fields cannot move a request to another scope."""
    raw, _ = tokens.add(ingatan_home, "kopi", "agent-one")
    tokens.add(ingatan_home, "teh", "agent-two")

    async def go() -> str:
        async with serving(ingatan_home) as client:
            await tool(
                client,
                raw,
                "remember",
                {"text": "Rahasia kopi: pemasok lemurkopi", "keywords": ["lemurkopi"]},
            )
            response = await client.post(
                "/mcp?business=teh&agent=agent-two",
                content=json.dumps(
                    {
                        "jsonrpc": "2.0",
                        "id": 1,
                        "method": "tools/call",
                        "params": {
                            "name": "recall",
                            "arguments": {"query": "lemurkopi"},
                            "business": "teh",
                            "agent": "agent-two",
                        },
                    }
                ).encode(),
                headers={
                    **JSON_HEADERS,
                    **bearer(raw),
                    "x-ingatan-business": "teh",
                    "x-ingatan-agent": "agent-two",
                },
            )
            assert response.status_code == 200, response.text
            return response.text

    assert "lemurkopi" in run_async(go())


def test_a_revoked_token_gets_401_on_the_next_request(ingatan_home: Path) -> None:
    keep, _ = tokens.add(ingatan_home, "kopi", "agent-one")
    doomed, record = tokens.add(ingatan_home, "kopi", "agent-two")

    async def go() -> tuple[int, int, int]:
        async with serving(ingatan_home) as client:
            before = await rpc(client, doomed, "tools/list")
            tokens.revoke(ingatan_home, record.id)
            after = await rpc(client, doomed, "tools/list")
            kept = await rpc(client, keep, "tools/list")
            return before.status_code, after.status_code, kept.status_code

    assert run_async(go()) == (200, 401, 200)


def test_a_token_created_while_the_server_runs_works(ingatan_home: Path) -> None:
    tokens.add(ingatan_home, "kopi", "agent-one")

    async def go() -> int:
        async with serving(ingatan_home) as client:
            late, _ = tokens.add(ingatan_home, "teh", "agent-late")
            return (await rpc(client, late, "tools/list")).status_code

    assert run_async(go()) == 200


def test_a_body_above_one_mib_is_refused_with_413(ingatan_home: Path) -> None:
    raw, _ = tokens.add(ingatan_home, "kopi", "claude-mac")
    padding = " " * (MAX_BODY + 1)

    async def go() -> tuple[int, int]:
        async with serving(ingatan_home) as client:
            big = await client.post(
                "/mcp",
                content=('{"jsonrpc": "2.0", "id": 1, "method": "tools/list"}' + padding).encode(),
                headers={**JSON_HEADERS, **bearer(raw)},
            )
            small = await rpc(client, raw, "tools/list")
            return big.status_code, small.status_code

    assert run_async(go()) == (413, 200)


def test_an_oversized_body_without_a_token_is_still_401(ingatan_home: Path) -> None:
    tokens.add(ingatan_home, "kopi", "claude-mac")

    async def go() -> int:
        async with serving(ingatan_home) as client:
            response = await client.post(
                "/mcp", content=b" " * (MAX_BODY + 1), headers=JSON_HEADERS
            )
            return response.status_code

    assert run_async(go()) == 401


def test_a_non_loopback_host_header_is_not_rejected_by_the_sdk(ingatan_home: Path) -> None:
    raw, _ = tokens.add(ingatan_home, "kopi", "claude-mac")

    async def go() -> list[int]:
        async with serving(ingatan_home) as client:
            statuses: list[int] = []
            for host in ("memory.example.net", "100.64.0.7:8765", "10.0.0.5"):
                response = await client.post(
                    "/mcp",
                    content=b'{"jsonrpc": "2.0", "id": 1, "method": "tools/list"}',
                    headers={**JSON_HEADERS, **bearer(raw), "host": host},
                )
                statuses.append(response.status_code)
            return statuses

    assert run_async(go()) == [200, 200, 200]


def test_the_token_never_appears_in_a_response(ingatan_home: Path) -> None:
    raw, _ = tokens.add(ingatan_home, "kopi", "claude-mac")

    async def go() -> list[httpx2.Response]:
        async with serving(ingatan_home) as client:
            return [
                await rpc(client, raw, "tools/list"),
                await rpc(client, raw, "no/such/method"),
                await client.post(
                    "/mcp", content=b"not json", headers={**JSON_HEADERS, **bearer(raw)}
                ),
                await client.post("/mcp", content=b"{}", headers=bearer(f"{raw}x")),
            ]

    for response in run_async(go()):
        assert raw not in response.text
        assert raw not in json.dumps(dict(response.headers))


def test_the_context_of_a_scope_is_opened_once_and_closed_on_shutdown(
    ingatan_home: Path,
) -> None:
    raw, _ = tokens.add(ingatan_home, "kopi", "claude-mac")
    app = build_app(ingatan_home)

    async def go() -> tuple[int, int]:
        async with app.lifespan():
            transport = httpx2.ASGITransport(app=app)
            async with httpx2.AsyncClient(transport=transport, base_url="http://t") as client:
                for _ in range(3):
                    assert (await rpc(client, raw, "tools/list")).status_code == 200
            running = len(app._servers)  # pyright: ignore[reportPrivateUsage]
        return running, len(app._servers)  # pyright: ignore[reportPrivateUsage]

    assert run_async(go()) == (1, 0)


def test_the_lifespan_protocol_starts_and_stops_cleanly(ingatan_home: Path) -> None:
    """What uvicorn does: a `lifespan` scope, startup, then shutdown."""
    app = build_app(ingatan_home)

    async def go() -> list[str]:
        sent: list[str] = []
        inbox: asyncio.Queue[dict[str, str]] = asyncio.Queue()
        await inbox.put({"type": "lifespan.startup"})

        async def receive() -> dict[str, str]:
            return await inbox.get()

        async def send(message: MutableMapping[str, Any]) -> None:
            sent.append(message["type"])
            if message["type"] == "lifespan.startup.complete":
                await inbox.put({"type": "lifespan.shutdown"})

        await app({"type": "lifespan"}, receive, send)
        return sent

    assert run_async(go()) == ["lifespan.startup.complete", "lifespan.shutdown.complete"]


# ---------------------------------------------------------------- helpers


@pytest.mark.parametrize(
    ("host", "expected"),
    [
        ("127.0.0.1", True),
        ("127.5.5.5", True),
        ("::1", True),
        ("[::1]", True),
        ("localhost", True),
        ("LOCALHOST", True),
        ("0.0.0.0", False),
        ("::", False),
        ("192.168.1.10", False),
        ("100.64.0.7", False),
        ("memory.example.net", False),
        ("", False),
    ],
)
def test_is_loopback(host: str, expected: bool) -> None:
    assert is_loopback(host) is expected


def test_the_fill_worker_runs_for_as_long_as_the_app_does(ingatan_home: Path) -> None:
    import threading

    def alive() -> list[str]:
        return [t.name for t in threading.enumerate() if t.name == "ingatan-backfill"]

    async def go() -> list[str]:
        async with serving(ingatan_home):
            return alive()

    assert alive() == []
    assert run_async(go()) == ["ingatan-backfill"]
    assert alive() == []


def test_in_flight_request_drains_before_evicted_scope_server_closes(
    ingatan_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    raw, rec = tokens.add(ingatan_home, "kopi", "claude-mac")
    app = build_app(ingatan_home)

    async def go() -> None:
        async with app.lifespan():
            transport = httpx2.ASGITransport(app=app)
            async with httpx2.AsyncClient(transport=transport, base_url="http://t") as client:
                assert (await rpc(client, raw, "tools/list")).status_code == 200
                srv = app._servers[("kopi", "claude-mac")]  # pyright: ignore[reportPrivateUsage]
                entered = asyncio.Event()
                release = asyncio.Event()
                orig_handle = srv.manager.handle_request
                closed_early: list[bool] = []

                async def gated_handle(
                    scope: MutableMapping[str, Any], receive: Any, send: Any
                ) -> None:
                    entered.set()
                    await release.wait()
                    closed_early.append(srv.stop.is_set())
                    await orig_handle(scope, receive, send)

                monkeypatch.setattr(srv.manager, "handle_request", gated_handle)
                req_task = asyncio.create_task(rpc(client, raw, "tools/list"))
                await entered.wait()

                tokens.revoke(ingatan_home, rec.id)
                assert app.tokens.lookup(raw) is None
                evict_task = asyncio.create_task(
                    app._evict_revoked_scopes()  # pyright: ignore[reportPrivateUsage]
                )
                await asyncio.sleep(0.05)
                assert not evict_task.done()
                assert not srv.stop.is_set()

                release.set()
                resp = await req_task
                assert resp.status_code == 200
                assert closed_early == [False]
                await evict_task

    run_async(go())


def test_scope_open_error_returns_503_json(
    ingatan_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import sqlite3

    raw, _ = tokens.add(ingatan_home, "kopi", "claude-mac")
    app = build_app(ingatan_home)

    def broken_open(_scope: Any) -> Any:
        raise sqlite3.OperationalError("simulated lock")

    monkeypatch.setattr("ingatan.mcp.http.open_context", broken_open)

    async def go() -> tuple[int, dict[str, str]]:
        async with app.lifespan():
            transport = httpx2.ASGITransport(app=app)
            async with httpx2.AsyncClient(transport=transport, base_url="http://t") as client:
                resp = await rpc(client, raw, "tools/list")
                return resp.status_code, resp.json()

    status, body = run_async(go())
    assert status == 503
    assert body == {"error": "service unavailable"}


# ---------------------------------------------------------------- throttling and failures


def test_failed_attempts_from_an_ip_never_lock_out_a_valid_token(ingatan_home: Path) -> None:
    # 30 plain POSTs with no token is what any web page can send to 127.0.0.1. Before,
    # the throttle ran before the token check and answered 429 to the valid token too.
    raw, _ = tokens.add(ingatan_home, "kopi", "claude-mac")

    async def go() -> tuple[list[int], int, int]:
        async with serving(ingatan_home) as client:
            failed = [
                (
                    await client.post("/mcp", content=b"x", headers={"content-type": "text/plain"})
                ).status_code
                for _ in range(31)
            ]
            valid = (await rpc(client, raw, "tools/list")).status_code
            still_bad = (await rpc(client, tokens.new_secret(), "tools/list")).status_code
            return failed, valid, still_bad

    failed, valid, still_bad = run_async(go())
    assert failed[:30] == [401] * 30 and failed[30] == 429
    assert valid == 200
    assert still_bad == 429


def test_a_broken_home_config_is_a_503_not_an_unauthorized_token(
    ingatan_home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # Before: 401 "unauthorized" for a valid token, counted as a failed attempt (429 later),
    # and nothing told the operator what was wrong.
    raw, _ = tokens.add(ingatan_home, "kopi", "claude-mac")
    (ingatan_home / "config.toml").write_text("[embeddings]\ntimeout = -1\n", encoding="utf-8")

    async def go() -> tuple[list[httpx2.Response], int]:
        async with serving(ingatan_home) as client:
            responses = [await rpc(client, raw, "tools/list") for _ in range(32)]
            unknown = (await rpc(client, tokens.new_secret(), "tools/list")).status_code
            return responses, unknown

    responses, unknown = run_async(go())
    assert {r.status_code for r in responses} == {503}
    assert responses[0].json() == {"error": "service unavailable"}
    assert "timeout" not in responses[0].text  # the detail is for the operator only
    assert unknown == 401  # a wrong token is still just unauthorized
    err = capsys.readouterr().err
    assert err.count("[embeddings] timeout") == 1  # once, not once per request


def test_closing_an_evicted_scope_does_not_block_the_event_loop(ingatan_home: Path) -> None:
    """A tool call still holding the context lock must not freeze every other request.

    Before, the eviction closed the context on the event loop, and `close` waited there for
    the lock that the worker thread held.
    """
    import threading
    import time

    raw, record = tokens.add(ingatan_home, "kopi", "claude-mac")
    app = build_app(ingatan_home)
    app.DRAIN_TIMEOUT_SECONDS = 0.05

    async def go() -> float:
        async with app.lifespan():
            transport = httpx2.ASGITransport(app=app)
            async with httpx2.AsyncClient(transport=transport, base_url="http://t") as client:
                assert (await rpc(client, raw, "tools/list")).status_code == 200
            server = app._servers[("kopi", "claude-mac")]  # pyright: ignore[reportPrivateUsage]
            held = threading.Event()

            def busy_tool_call() -> None:
                with server.context.lock:
                    held.set()
                    time.sleep(1.5)

            worker = threading.Thread(target=busy_tool_call)
            worker.start()
            held.wait()
            tokens.revoke(ingatan_home, record.id)
            evicting = asyncio.create_task(
                app._evict_revoked_scopes()  # pyright: ignore[reportPrivateUsage]
            )
            loop = asyncio.get_running_loop()
            started = loop.time()
            for _ in range(10):
                await asyncio.sleep(0.02)
            ticked = loop.time() - started
            await evicting
            worker.join()
            return ticked

    assert run_async(go()) < 1.0


def test_revoked_scope_is_evicted_by_background_sweep_without_401(
    ingatan_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from ingatan.mcp.http import HTTPApp

    raw_a, rec_a = tokens.add(ingatan_home, "toko-a", "claude-mac")
    tokens.add(ingatan_home, "toko-b", "claude-mac")
    monkeypatch.setattr(HTTPApp, "EVICT_INTERVAL_SECONDS", 0.05)
    app = build_app(ingatan_home)

    async def go() -> None:
        async with app.lifespan():
            transport = httpx2.ASGITransport(app=app)
            async with httpx2.AsyncClient(transport=transport, base_url="http://t") as client:
                assert (await rpc(client, raw_a, "tools/list")).status_code == 200
                assert ("toko-a", "claude-mac") in app._servers  # pyright: ignore[reportPrivateUsage]
                tokens.revoke(ingatan_home, rec_a.id)
                for _ in range(100):
                    if ("toko-a", "claude-mac") not in app._servers:  # pyright: ignore[reportPrivateUsage]
                        break
                    await asyncio.sleep(0.05)
                assert ("toko-a", "claude-mac") not in app._servers  # pyright: ignore[reportPrivateUsage]

    run_async(go())


def test_revoked_scope_evicted_on_subsequent_valid_request(ingatan_home: Path) -> None:
    raw_a, rec_a = tokens.add(ingatan_home, "toko-a", "claude-mac")
    raw_b, _ = tokens.add(ingatan_home, "toko-b", "claude-mac")
    app = build_app(ingatan_home)

    async def go() -> None:
        async with app.lifespan():
            transport = httpx2.ASGITransport(app=app)
            async with httpx2.AsyncClient(transport=transport, base_url="http://t") as client:
                assert (await rpc(client, raw_a, "tools/list")).status_code == 200
                assert ("toko-a", "claude-mac") in app._servers  # pyright: ignore[reportPrivateUsage]
                tokens.revoke(ingatan_home, rec_a.id)
                assert (await rpc(client, raw_b, "tools/list")).status_code == 200
                for _ in range(100):
                    if ("toko-a", "claude-mac") not in app._servers:  # pyright: ignore[reportPrivateUsage]
                        break
                    await asyncio.sleep(0.01)
                assert ("toko-a", "claude-mac") not in app._servers  # pyright: ignore[reportPrivateUsage]

    run_async(go())


def test_idle_scope_server_evicted_after_ttl_and_reopened(
    ingatan_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from ingatan.mcp.http import HTTPApp

    raw, _ = tokens.add(ingatan_home, "kopi", "claude-mac")
    monkeypatch.setattr(HTTPApp, "EVICT_INTERVAL_SECONDS", 0.05)
    monkeypatch.setattr(HTTPApp, "IDLE_TTL_SECONDS", 0.05)
    app = build_app(ingatan_home)

    async def go() -> None:
        async with app.lifespan():
            transport = httpx2.ASGITransport(app=app)
            async with httpx2.AsyncClient(transport=transport, base_url="http://t") as client:
                assert (await rpc(client, raw, "tools/list")).status_code == 200
                assert ("kopi", "claude-mac") in app._servers  # pyright: ignore[reportPrivateUsage]
                for _ in range(100):
                    if ("kopi", "claude-mac") not in app._servers:  # pyright: ignore[reportPrivateUsage]
                        break
                    await asyncio.sleep(0.05)
                assert ("kopi", "claude-mac") not in app._servers  # pyright: ignore[reportPrivateUsage]
                assert (await rpc(client, raw, "tools/list")).status_code == 200
                assert ("kopi", "claude-mac") in app._servers  # pyright: ignore[reportPrivateUsage]

    run_async(go())


def test_scope_start_retries_transient_lock_and_succeeds(
    ingatan_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import sqlite3

    from ingatan.scope import open_context as real_open_context

    raw, _ = tokens.add(ingatan_home, "kopi", "claude-mac")
    app = build_app(ingatan_home)
    app.OPEN_DELAY_SECONDS = 0.0
    calls: list[int] = []

    def flaky_open(scope: Any) -> Any:
        calls.append(1)
        if len(calls) <= 2:
            raise sqlite3.OperationalError("database is locked")
        return real_open_context(scope)

    monkeypatch.setattr("ingatan.mcp.http.open_context", flaky_open)

    async def go() -> int:
        async with app.lifespan():
            transport = httpx2.ASGITransport(app=app)
            async with httpx2.AsyncClient(transport=transport, base_url="http://t") as client:
                resp = await rpc(client, raw, "tools/list")
                return resp.status_code

    assert run_async(go()) == 200
    assert len(calls) == 3


def test_scope_start_retry_exhaustion_returns_503_json(
    ingatan_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import sqlite3

    raw, _ = tokens.add(ingatan_home, "kopi", "claude-mac")
    app = build_app(ingatan_home)
    app.OPEN_ATTEMPTS = 3
    app.OPEN_DELAY_SECONDS = 0.0
    calls: list[int] = []

    def always_locked(_scope: Any) -> Any:
        calls.append(1)
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr("ingatan.mcp.http.open_context", always_locked)

    async def go() -> tuple[int, dict[str, str]]:
        async with app.lifespan():
            transport = httpx2.ASGITransport(app=app)
            async with httpx2.AsyncClient(transport=transport, base_url="http://t") as client:
                resp = await rpc(client, raw, "tools/list")
                return resp.status_code, resp.json()

    status, body = run_async(go())
    assert len(calls) == 3
    assert status == 503
    assert body == {"error": "service unavailable"}


def test_valid_request_does_not_block_on_revoked_scope_drain(
    ingatan_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Revoking one scope must never stall an unrelated caller behind its drain wait."""
    raw_a, rec_a = tokens.add(ingatan_home, "toko-a", "claude-mac")
    raw_b, _ = tokens.add(ingatan_home, "toko-b", "claude-mac")
    app = build_app(ingatan_home)
    app.DRAIN_TIMEOUT_SECONDS = 5.0

    async def go() -> None:
        async with app.lifespan():
            transport = httpx2.ASGITransport(app=app)
            async with httpx2.AsyncClient(transport=transport, base_url="http://t") as client:
                assert (await rpc(client, raw_a, "tools/list")).status_code == 200
                srv_a = app._servers[("toko-a", "claude-mac")]  # pyright: ignore[reportPrivateUsage]
                entered = asyncio.Event()
                release = asyncio.Event()
                orig_handle = srv_a.manager.handle_request

                async def gated_handle(
                    scope: MutableMapping[str, Any], receive: Any, send: Any
                ) -> None:
                    entered.set()
                    await release.wait()
                    await orig_handle(scope, receive, send)

                monkeypatch.setattr(srv_a.manager, "handle_request", gated_handle)
                req_a = asyncio.create_task(rpc(client, raw_a, "tools/list"))
                await entered.wait()

                tokens.revoke(ingatan_home, rec_a.id)
                loop = asyncio.get_running_loop()
                started = loop.time()
                resp_b = await rpc(client, raw_b, "tools/list")
                elapsed = loop.time() - started
                assert resp_b.status_code == 200
                assert elapsed < 1.0
                assert not srv_a.stop.is_set()

                release.set()
                assert (await req_a).status_code == 200
                for _ in range(100):
                    if ("toko-a", "claude-mac") not in app._servers:  # pyright: ignore[reportPrivateUsage]
                        break
                    await asyncio.sleep(0.01)
                assert ("toko-a", "claude-mac") not in app._servers  # pyright: ignore[reportPrivateUsage]

    run_async(go())


def test_cancelled_eviction_still_closes_popped_servers(
    ingatan_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import sqlite3

    raw_a, rec_a = tokens.add(ingatan_home, "toko-a", "claude-mac")
    raw_b, rec_b = tokens.add(ingatan_home, "toko-b", "claude-mac")
    app = build_app(ingatan_home)
    app.DRAIN_TIMEOUT_SECONDS = 5.0

    async def go() -> None:
        async with app.lifespan():
            transport = httpx2.ASGITransport(app=app)
            async with httpx2.AsyncClient(transport=transport, base_url="http://t") as client:
                assert (await rpc(client, raw_a, "tools/list")).status_code == 200
                assert (await rpc(client, raw_b, "tools/list")).status_code == 200
                srv_a = app._servers[("toko-a", "claude-mac")]  # pyright: ignore[reportPrivateUsage]
                srv_b = app._servers[("toko-b", "claude-mac")]  # pyright: ignore[reportPrivateUsage]
                entered = asyncio.Event()
                release = asyncio.Event()
                orig_handle = srv_a.manager.handle_request

                async def gated_handle(
                    scope: MutableMapping[str, Any], receive: Any, send: Any
                ) -> None:
                    entered.set()
                    await release.wait()
                    await orig_handle(scope, receive, send)

                monkeypatch.setattr(srv_a.manager, "handle_request", gated_handle)
                req_a = asyncio.create_task(rpc(client, raw_a, "tools/list"))
                await entered.wait()

                tokens.revoke(ingatan_home, rec_a.id)
                tokens.revoke(ingatan_home, rec_b.id)
                evict_task = asyncio.create_task(
                    app._evict_revoked_scopes()  # pyright: ignore[reportPrivateUsage]
                )
                for _ in range(50):
                    if not app._servers:  # pyright: ignore[reportPrivateUsage]
                        break
                    await asyncio.sleep(0.01)
                assert not app._servers  # pyright: ignore[reportPrivateUsage]

                loop = asyncio.get_running_loop()
                started = loop.time()
                evict_task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await evict_task
                assert loop.time() - started < 1.5
                assert srv_a.stop.is_set() and srv_a.task.done()
                assert srv_b.stop.is_set() and srv_b.task.done()
                for srv in (srv_a, srv_b):
                    with pytest.raises(sqlite3.ProgrammingError, match="closed"):
                        srv.context.business.execute("SELECT 1")
                assert not app._closing  # pyright: ignore[reportPrivateUsage]

                release.set()
                await asyncio.gather(req_a, return_exceptions=True)

    run_async(go())


def test_sweep_loop_survives_transient_error(
    ingatan_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from ingatan.mcp.http import HTTPApp

    raw_a, rec_a = tokens.add(ingatan_home, "toko-a", "claude-mac")
    monkeypatch.setattr(HTTPApp, "EVICT_INTERVAL_SECONDS", 0.02)
    app = build_app(ingatan_home)

    async def go() -> None:
        async with app.lifespan():
            transport = httpx2.ASGITransport(app=app)
            async with httpx2.AsyncClient(transport=transport, base_url="http://t") as client:
                assert (await rpc(client, raw_a, "tools/list")).status_code == 200
                orig_active = app.tokens.active_scopes
                calls = 0

                def flaky_active() -> set[tuple[str, str]]:
                    nonlocal calls
                    calls += 1
                    if calls == 1:
                        raise OSError("transient read error")
                    return orig_active()

                monkeypatch.setattr(app.tokens, "active_scopes", flaky_active)
                tokens.revoke(ingatan_home, rec_a.id)
                for _ in range(100):
                    if ("toko-a", "claude-mac") not in app._servers:  # pyright: ignore[reportPrivateUsage]
                        break
                    await asyncio.sleep(0.02)
                assert calls >= 2
                assert ("toko-a", "claude-mac") not in app._servers  # pyright: ignore[reportPrivateUsage]

    run_async(go())


def test_evict_reads_active_scopes_under_lock(ingatan_home: Path) -> None:
    raw_a, _ = tokens.add(ingatan_home, "toko-a", "claude-mac")
    app = build_app(ingatan_home)

    async def go() -> None:
        async with app.lifespan():
            transport = httpx2.ASGITransport(app=app)
            async with httpx2.AsyncClient(transport=transport, base_url="http://t") as client:
                assert (await rpc(client, raw_a, "tools/list")).status_code == 200
            lock = app._lock  # pyright: ignore[reportPrivateUsage]
            assert lock is not None
            async with lock:
                evict_task = asyncio.create_task(
                    app._evict_revoked_scopes()  # pyright: ignore[reportPrivateUsage]
                )
                await asyncio.sleep(0)
                raw_b, _ = tokens.add(ingatan_home, "toko-b", "claude-mac")
                scope_b = app.tokens.lookup(raw_b)
                assert scope_b is not None
                srv_b = await app._start(scope_b)  # pyright: ignore[reportPrivateUsage]
                app._servers[("toko-b", "claude-mac")] = srv_b  # pyright: ignore[reportPrivateUsage]
            await evict_task
            assert ("toko-b", "claude-mac") in app._servers  # pyright: ignore[reportPrivateUsage]

    run_async(go())


def test_slow_cold_start_in_one_business_does_not_block_another_business(
    ingatan_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import threading

    from ingatan.scope import open_context as real_open_context

    raw_a, _ = tokens.add(ingatan_home, "toko-a", "claude-mac")
    raw_b, _ = tokens.add(ingatan_home, "toko-b", "claude-mac")
    app = build_app(ingatan_home)

    async def go() -> None:
        loop = asyncio.get_running_loop()
        a_entered = asyncio.Event()
        a_release = threading.Event()
        opened: list[tuple[str, str]] = []

        def gated_open(scope: Any) -> Context:
            opened.append((scope.business, scope.agent))
            if scope.business == "toko-a":
                loop.call_soon_threadsafe(a_entered.set)
                assert a_release.wait(timeout=10.0)
            return real_open_context(scope)

        monkeypatch.setattr("ingatan.mcp.http.open_context", gated_open)

        try:
            async with app.lifespan():
                transport = httpx2.ASGITransport(app=app)
                async with httpx2.AsyncClient(transport=transport, base_url="http://t") as client:
                    req_a = asyncio.create_task(rpc(client, raw_a, "tools/list"))
                    await a_entered.wait()

                    started = loop.time()
                    resp_b = await rpc(client, raw_b, "tools/list")
                    elapsed = loop.time() - started
                    assert resp_b.status_code == 200
                    assert elapsed < 5.0  # toko-a holds its own start for up to 10
                    assert not req_a.done()

                    a_release.set()
                    resp_a = await req_a
                    assert resp_a.status_code == 200
                    assert opened == [("toko-a", "claude-mac"), ("toko-b", "claude-mac")]
        finally:
            a_release.set()

    run_async(go())


def test_concurrent_cold_start_same_scope_opens_only_one_context(
    ingatan_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import threading

    from ingatan.scope import open_context as real_open_context

    raw_a, _ = tokens.add(ingatan_home, "toko-a", "claude-mac")
    app = build_app(ingatan_home)

    async def go() -> None:
        loop = asyncio.get_running_loop()
        a_entered = asyncio.Event()
        a_release = threading.Event()
        opened: list[tuple[str, str]] = []

        def gated_open(scope: Any) -> Context:
            opened.append((scope.business, scope.agent))
            loop.call_soon_threadsafe(a_entered.set)
            assert a_release.wait(timeout=10.0)
            return real_open_context(scope)

        monkeypatch.setattr("ingatan.mcp.http.open_context", gated_open)

        try:
            async with app.lifespan():
                transport = httpx2.ASGITransport(app=app)
                async with httpx2.AsyncClient(transport=transport, base_url="http://t") as client:
                    reqs = [asyncio.create_task(rpc(client, raw_a, "tools/list")) for _ in range(3)]
                    await a_entered.wait()
                    await asyncio.sleep(0.05)
                    assert len(opened) == 1

                    a_release.set()
                    resps = await asyncio.gather(*reqs)
                    assert [r.status_code for r in resps] == [200, 200, 200]
                    assert len(opened) == 1
        finally:
            a_release.set()

    run_async(go())


def test_evicted_scope_prunes_unlocked_scope_lock_and_lifespan_exit_closes_inflight_start(
    ingatan_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import sqlite3
    import threading

    from ingatan.scope import open_context as real_open_context

    raw_a, rec_a = tokens.add(ingatan_home, "toko-a", "claude-mac")
    raw_b, _ = tokens.add(ingatan_home, "toko-b", "claude-mac")
    app = build_app(ingatan_home)

    async def go() -> None:
        loop = asyncio.get_running_loop()
        b_entered = asyncio.Event()
        b_release = threading.Event()
        created_b: list[Context] = []

        def gated_open(scope: Any) -> Context:
            ctx = real_open_context(scope)
            if scope.business == "toko-b":
                created_b.append(ctx)
                loop.call_soon_threadsafe(b_entered.set)
                assert b_release.wait(timeout=10.0)
            return ctx

        monkeypatch.setattr("ingatan.mcp.http.open_context", gated_open)

        try:
            async with app.lifespan():
                transport = httpx2.ASGITransport(app=app)
                async with httpx2.AsyncClient(transport=transport, base_url="http://t") as client:
                    assert (await rpc(client, raw_a, "tools/list")).status_code == 200
                    assert ("toko-a", "claude-mac") in app._scope_locks  # pyright: ignore[reportPrivateUsage]
                    tokens.revoke(ingatan_home, rec_a.id)
                    await app._evict_revoked_scopes()  # pyright: ignore[reportPrivateUsage]
                    assert ("toko-a", "claude-mac") not in app._scope_locks  # pyright: ignore[reportPrivateUsage]

                scope_b = app.tokens.lookup(raw_b)
                assert scope_b is not None
                start_task = asyncio.create_task(
                    app._server_for(scope_b)  # pyright: ignore[reportPrivateUsage]
                )
                await b_entered.wait()

            assert not app._scope_locks  # pyright: ignore[reportPrivateUsage]
            b_release.set()
            with pytest.raises(RuntimeError, match="not running"):
                await start_task
            assert len(created_b) == 1
            with pytest.raises(sqlite3.ProgrammingError, match="closed"):
                created_b[0].business.execute("SELECT 1")
            assert not app._closing  # pyright: ignore[reportPrivateUsage]
        finally:
            b_release.set()

    run_async(go())


def test_sweep_with_a_broken_config_still_evicts_revoked_scopes_and_marks_the_sweep(
    ingatan_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from ingatan.errors import ConfigError

    raw, rec = tokens.add(ingatan_home, "kopi", "claude-mac")
    app = build_app(ingatan_home)

    async def go() -> None:
        async with app.lifespan():
            transport = httpx2.ASGITransport(app=app)
            async with httpx2.AsyncClient(transport=transport, base_url="http://t") as client:
                assert (await rpc(client, raw, "tools/list")).status_code == 200
                assert ("kopi", "claude-mac") in app._servers  # pyright: ignore[reportPrivateUsage]

                def broken() -> set[tuple[str, str, bool]]:
                    raise ConfigError("config.toml is broken")

                monkeypatch.setattr(app.tokens, "active_scope_keys", broken)
                app._last_evict_at = 0.0  # pyright: ignore[reportPrivateUsage]
                tokens.revoke(ingatan_home, rec.id)
                await app._evict_stale_scopes(include_idle=True)  # pyright: ignore[reportPrivateUsage]
                assert app._last_evict_at > 0.0  # pyright: ignore[reportPrivateUsage]
                assert not app._servers  # pyright: ignore[reportPrivateUsage]

    run_async(go())


def test_limit_concurrency_is_configurable(
    ingatan_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from ingatan.errors import ConfigError
    from ingatan.mcp.http import HTTP_LIMIT_CONCURRENCY, resolve_limit_concurrency

    monkeypatch.delenv("INGATAN_HTTP_LIMIT_CONCURRENCY", raising=False)
    assert resolve_limit_concurrency(ingatan_home) == HTTP_LIMIT_CONCURRENCY
    ingatan_home.mkdir(parents=True, exist_ok=True)
    (ingatan_home / "config.toml").write_text(
        "[server]\nhttp_limit_concurrency = 500\n", encoding="utf-8"
    )
    assert resolve_limit_concurrency(ingatan_home) == 500
    monkeypatch.setenv("INGATAN_HTTP_LIMIT_CONCURRENCY", "50")
    assert resolve_limit_concurrency(ingatan_home) == 50
    monkeypatch.setenv("INGATAN_HTTP_LIMIT_CONCURRENCY", "0")
    with pytest.raises(ConfigError):
        resolve_limit_concurrency(ingatan_home)
    monkeypatch.setenv("INGATAN_HTTP_LIMIT_CONCURRENCY", "banyak")
    with pytest.raises(ConfigError):
        resolve_limit_concurrency(ingatan_home)
