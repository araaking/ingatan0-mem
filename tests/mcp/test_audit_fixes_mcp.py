"""Regression tests for MCP server & HTTP security and reliability fixes."""

from __future__ import annotations

import asyncio
import time
from pathlib import Path
from typing import Any

import pytest

try:
    import uvicorn

    from ingatan.mcp import http as http_mod
    from ingatan.mcp import server as server_mod
except ImportError as exc:  # pragma: no cover - optional when mcp/uvicorn not installed
    pytest.skip(f"mcp/uvicorn not available: {exc}", allow_module_level=True)

from ingatan import brief, facts, tokens
from ingatan.extract import llm
from ingatan.scope import Scope, open_context
from ingatan.search import RecallLedger


def test_error_sanitizes_unexpected_exceptions_and_remote_llm_errors(
    capsys: pytest.CaptureFixture[str],
) -> None:
    err = server_mod._error(RuntimeError("/home/user/secret/path boom"), remote=True)  # pyright: ignore[reportPrivateUsage]
    assert "/home/user" not in str(err)
    assert "boom" not in str(err)
    assert "internal error" in str(err).lower()
    assert "boom" in capsys.readouterr().err

    llm_err = llm.Unreachable(
        "The ollama model m at http://10.0.0.5:11434 did not answer: OSError: refused",
        remote_message="The configured LLM endpoint could not be reached.",
    )
    remote_out = server_mod._error(llm_err, remote=True)  # pyright: ignore[reportPrivateUsage]
    assert "10.0.0.5" not in str(remote_out)
    assert "could not be reached" in str(remote_out)

    local_out = server_mod._error(llm_err, remote=False)  # pyright: ignore[reportPrivateUsage]
    assert "10.0.0.5" in str(local_out)


def test_record_brief_ledger_batches_queries(tmp_path: Path) -> None:
    with open_context(Scope(business="tokoku", agent="asisten", home=tmp_path)) as ctx:
        f1 = facts.remember(ctx, "Toko buka jam 08.00.", keywords=["buka"], tier="business")
        f2 = facts.remember(ctx, "Preferensi bahasa Indonesia.", keywords=["bahasa"], tier="global")
        assert f1.fact_id and f2.fact_id
        text = brief.build(ctx, offer_episodes=False)
        ledger = RecallLedger()
        server_mod._record_brief_ledger(ctx, text, ledger)  # pyright: ignore[reportPrivateUsage]
        assert f1.fact_id in ledger._entries  # pyright: ignore[reportPrivateUsage]
        assert f2.fact_id in ledger._entries  # pyright: ignore[reportPrivateUsage]


def test_run_multi_business_wires_llm_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    home.mkdir()
    (home / "config.toml").write_text(
        '[llm]\nprovider = "ollama"\nmodel = "qwen-test"\n',
        encoding="utf-8",
    )
    monkeypatch.setenv("INGATAN_HOME", str(home))
    monkeypatch.setenv("INGATAN_BUSINESSES", "toko-a,toko-b")
    monkeypatch.setenv("INGATAN_AGENT", "asisten")
    seen: dict[str, Any] = {}

    def fake_build(businesses: list[str], **kwargs: Any) -> Any:
        seen["businesses"] = businesses
        seen.update(kwargs)
        raise SystemExit(0)

    monkeypatch.setattr(server_mod, "build_multi_server", fake_build)
    with pytest.raises(SystemExit):
        server_mod.run()
    assert seen["businesses"] == ["toko-a", "toko-b"]
    assert seen["llm"].provider == "ollama"
    assert seen["llm"].model == "qwen-test"


def test_bearer_token_rejects_oversized_header_early() -> None:
    oversized = b"Bearer " + b"x" * (http_mod.MAX_TOKEN_CHARS + 100)
    assert http_mod._bearer_token({"headers": [(b"authorization", oversized)]}) is None  # pyright: ignore[reportPrivateUsage]


def test_run_http_disables_proxy_headers_by_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    tokens.add(home, "tokoku", "asisten")
    configs: list[dict[str, Any]] = []

    class _FakeConfig:
        def __init__(self, app: Any, **kwargs: Any) -> None:
            configs.append({"app": app, **kwargs})

    class _FakeServer:
        def __init__(self, config: Any) -> None:
            self.config = config

        def run(self) -> None:
            return None

    monkeypatch.setenv("INGATAN_HOME", str(home))
    monkeypatch.delenv("INGATAN_HTTP_FORWARDED_ALLOW_IPS", raising=False)
    monkeypatch.delenv("FORWARDED_ALLOW_IPS", raising=False)
    monkeypatch.setattr(uvicorn, "Config", _FakeConfig)
    monkeypatch.setattr(uvicorn, "Server", _FakeServer)

    http_mod.run_http()
    assert configs[-1]["proxy_headers"] is False
    assert configs[-1]["forwarded_allow_ips"] is None

    http_mod.run_http(forwarded_allow_ips="127.0.0.1")
    assert configs[-1]["proxy_headers"] is True
    assert configs[-1]["forwarded_allow_ips"] == "127.0.0.1"


def test_failed_auth_with_many_addresses_costs_the_same_each(tmp_path: Path) -> None:
    """Past the cap, every refused request used to walk the whole table."""
    app = http_mod.build_app(tmp_path)
    for i in range(http_mod.MAX_THROTTLED_ADDRESSES):
        app._note_failed_auth({"client": (f"2001:db8::{i:x}", 1)})  # pyright: ignore[reportPrivateUsage]
    started = time.perf_counter()
    for i in range(5_000):
        app._note_failed_auth({"client": (f"2001:db8:1::{i:x}", 1)})  # pyright: ignore[reportPrivateUsage]
    assert time.perf_counter() - started < 1.0  # it was about 5 s
    assert len(app._failed_auth) == http_mod.MAX_THROTTLED_ADDRESSES  # pyright: ignore[reportPrivateUsage]
    assert "2001:db8::0" not in app._failed_auth  # pyright: ignore[reportPrivateUsage]


def test_failed_auth_evicts_expired_entries_before_active(tmp_path: Path) -> None:
    app = http_mod.build_app(tmp_path)
    # Seed 10,000 expired IPs plus one active IP.
    old_ts = 0.0
    for i in range(10_000):
        app._failed_auth[f"10.0.{i // 256}.{i % 256}"] = [old_ts]  # pyright: ignore[reportPrivateUsage]
    app._note_failed_auth({"client": ("192.0.2.99", 1234)})  # pyright: ignore[reportPrivateUsage]
    assert "192.0.2.99" in app._failed_auth  # pyright: ignore[reportPrivateUsage]
    assert len(app._failed_auth) == 1  # pyright: ignore[reportPrivateUsage]


def test_close_server_defers_stop_when_drain_times_out_with_active_request(
    tmp_path: Path,
) -> None:
    app = http_mod.build_app(tmp_path)
    app.DRAIN_TIMEOUT_SECONDS = 0.05

    async def go() -> None:
        with open_context(Scope(business="tokoku", agent="asisten", home=tmp_path)) as ctx:
            stop = asyncio.Event()

            async def _noop() -> None:
                await stop.wait()

            task = asyncio.create_task(_noop())
            srv = http_mod._ScopeServer(  # pyright: ignore[reportPrivateUsage]
                context=ctx,
                manager=None,  # type: ignore[arg-type]
                stop=stop,
                task=task,
                active_requests=1,
            )
            app._lock = asyncio.Lock()  # pyright: ignore[reportPrivateUsage]
            await app._close_server(srv, drain=True)  # pyright: ignore[reportPrivateUsage]
            # Must NOT stop mid-flight while active_requests > 0.
            assert not srv.stop.is_set()
            assert srv.closing is True
            assert id(srv) in app._closing  # pyright: ignore[reportPrivateUsage]

            # Releasing the final request schedules background close cleanly.
            app._release_server(srv)  # pyright: ignore[reportPrivateUsage]
            if app._close_tasks:  # pyright: ignore[reportPrivateUsage]
                await asyncio.gather(*app._close_tasks)  # pyright: ignore[reportPrivateUsage]
            assert srv.stop.is_set()
            assert id(srv) not in app._closing  # pyright: ignore[reportPrivateUsage]

    asyncio.run(go())
