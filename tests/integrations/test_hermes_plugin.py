from __future__ import annotations

import importlib.util
import sqlite3
import sys
import types
from pathlib import Path
from typing import Any

import pytest

from ingatan import episodes
from ingatan.integrations import hermes
from ingatan.integrations.hermes import IngatanProvider
from ingatan.scope import Context

KEY = "sk-Ab12Cd34Ef56Gh78Ij90Kl12Mn34"
PLUGIN_DIR = Path(hermes.__file__).parent


@pytest.fixture(autouse=True)
def hermes_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("INGATAN_BUSINESS", "tokoku")


def rows(ctx: Context) -> list[sqlite3.Row]:
    return ctx.business.execute("SELECT * FROM episodes ORDER BY id").fetchall()


def started(**kwargs: Any) -> IngatanProvider:
    provider = IngatanProvider()
    provider.initialize("sess-1", hermes_home="/tmp/h", platform="cli", **kwargs)
    return provider


def test_sync_turn_records_the_turn_for_agent_hermes(make_ctx: Any) -> None:
    provider = started(agent_context="primary")
    assert provider.sync_turn("Berapa harga kopi?", "Rp 18.000 — ✓", session_id="sess-9") is None
    [row] = rows(make_ctx(agent="hermes"))
    assert (row["agent"], row["session"]) == ("hermes", "sess-9")
    assert (row["user_text"], row["assistant_text"]) == ("Berapa harga kopi?", "Rp 18.000 — ✓")


def test_sync_turn_stores_only_the_two_texts_not_messages(make_ctx: Any) -> None:
    provider = started()
    messages = [
        {"role": "tool", "content": "zztooloutputzz"},
        {"role": "assistant", "tool_calls": [{"function": {"arguments": "zzargszz"}}]},
    ]
    provider.sync_turn(
        "halo", "hai", session_id="s", messages=messages, turn_author={"name": "zzauthorzz"}
    )
    [row] = rows(make_ctx(agent="hermes"))
    assert "zz" not in row["user_text"] + row["assistant_text"] + (row["session"] or "")


def test_secret_redacted_and_long_text_truncated(make_ctx: Any) -> None:
    provider = started()
    provider.sync_turn(f"kunci {KEY}", "a" * 5000)
    [row] = rows(make_ctx(agent="hermes"))
    assert KEY not in row["user_text"]
    assert len(row["assistant_text"]) == episodes.TRUNCATE_AT


@pytest.mark.parametrize("context", ["subagent", "cron", "flush"])
def test_non_primary_contexts_are_skipped(make_ctx: Any, context: str) -> None:
    provider = started(agent_context=context)
    provider.sync_turn("halo", "hai")
    assert rows(make_ctx(agent="hermes")) == []


def test_agent_name_comes_from_env_when_set(monkeypatch: pytest.MonkeyPatch, make_ctx: Any) -> None:
    monkeypatch.setenv("INGATAN_AGENT", "hermes-vps")
    started().sync_turn("halo", "hai")
    assert [r["agent"] for r in rows(make_ctx(agent="hermes-vps"))] == ["hermes-vps"]


def test_unknown_and_missing_arguments_never_raise(make_ctx: Any) -> None:
    provider = IngatanProvider()  # initialize never called
    provider.sync_turn("halo", "hai", future_keyword=1)
    provider.sync_turn()
    provider.sync_turn(None, None)  # type: ignore[arg-type]
    provider.initialize(session_id="s", unknown="x", agent_context=None, resumed=None)
    assert provider.get_tool_schemas(foo=1) == []
    assert provider.prefetch("q", session_id="s", extra=1) == ""
    assert provider.queue_prefetch("q", session_id="s", extra=1) is None
    assert provider.on_turn_start(3, "hi", extra=1) is None
    assert provider.on_session_end([{"role": "user"}], extra=1) is None
    assert provider.on_session_end() is None
    assert provider.on_session_switch("s2", parent_session_id="s", reset=True, extra=1) is None
    assert provider.on_pre_compress([]) == ""
    assert provider.on_memory_write("add", "memory", "x", metadata={}) is None
    assert provider.shutdown() is None
    assert "mcp_ingatan" in provider.handle_tool_call("anything", {})
    assert len(rows(make_ctx(agent="hermes"))) == 1  # only the one real turn


def test_sync_turn_without_scope_or_with_broken_database_does_not_raise(
    monkeypatch: pytest.MonkeyPatch, make_ctx: Any, ingatan_home: Path
) -> None:
    monkeypatch.delenv("INGATAN_BUSINESS")
    provider = started()
    assert provider.is_available() is False
    provider.sync_turn("halo", "hai")
    assert not ingatan_home.exists()

    monkeypatch.setenv("INGATAN_BUSINESS", "tokoku")
    assert provider.is_available() is True

    def locked(*args: Any, **kwargs: Any) -> None:
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr("ingatan.db.connect", locked)
    provider.sync_turn("halo", "hai")
    assert "database is locked" in (ingatan_home / "capture-errors.log").read_text(encoding="utf-8")


def test_a_failing_capture_call_is_swallowed(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(*args: Any, **kwargs: Any) -> bool:
        raise RuntimeError("capture exploded")

    monkeypatch.setattr(episodes, "capture", boom)
    started().sync_turn("halo", "hai")  # must not raise


def test_tool_schemas_are_empty_and_name_is_ingatan() -> None:
    provider = IngatanProvider()
    assert provider.get_tool_schemas() == []
    assert provider.name == "ingatan"


# ------------------------------------------------------------------ system prompt block


def test_system_prompt_block_is_the_brief_and_built_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[str, bool]] = []

    def fake_build(ctx: Context, *, offer_episodes: bool = True) -> str:
        calls.append((ctx.scope.agent, offer_episodes))
        return "# Ingatan brief: tokoku / hermes"

    monkeypatch.setattr("ingatan.brief.build", fake_build, raising=False)
    provider = started(agent_context="primary")
    expected = "<ingatan-context>\n# Ingatan brief: tokoku / hermes\n</ingatan-context>"
    assert provider.system_prompt_block() == expected
    assert provider.system_prompt_block(extra=1) == expected
    assert calls == [("hermes", True)]
    provider.on_session_switch("sess-2")
    provider.system_prompt_block()
    assert len(calls) == 2


@pytest.mark.parametrize("kwargs", [{"agent_context": "subagent"}, {"resumed": True}])
def test_no_digest_offer_for_subagents_and_resumed_sessions(
    monkeypatch: pytest.MonkeyPatch, kwargs: dict[str, Any]
) -> None:
    flags: list[bool] = []

    def fake_build(ctx: Context, *, offer_episodes: bool = True) -> str:
        flags.append(offer_episodes)
        return "brief"

    monkeypatch.setattr("ingatan.brief.build", fake_build, raising=False)
    assert started(**kwargs).system_prompt_block() == "<ingatan-context>\nbrief\n</ingatan-context>"
    assert flags == [False]


def test_system_prompt_block_failure_gives_empty_string(
    monkeypatch: pytest.MonkeyPatch, ingatan_home: Path
) -> None:
    def boom(ctx: Context, **kwargs: Any) -> str:
        raise RuntimeError("no brief today")

    monkeypatch.setattr("ingatan.brief.build", boom, raising=False)
    assert started().system_prompt_block() == ""
    assert "no brief today" in (ingatan_home / "capture-errors.log").read_text(encoding="utf-8")


def test_system_prompt_block_without_scope_is_empty(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("INGATAN_BUSINESS")
    assert started().system_prompt_block() == ""


# ------------------------------------------------------------------ packaging and loading


def test_register_hands_a_new_provider_to_hermes() -> None:
    registered: list[Any] = []

    class FakeCtx:
        def register_memory_provider(self, provider: Any) -> None:
            registered.append(provider)

    hermes.register(FakeCtx())
    hermes.register(FakeCtx())
    assert len(registered) == 2
    assert registered[0] is not registered[1]
    assert isinstance(registered[0], IngatanProvider)


def test_plugin_loaded_from_a_copied_folder_uses_the_hermes_base_class(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Copy the folder like `$HERMES_HOME/plugins/ingatan/` and load it by file path, with a
    fake `agent.memory_provider` in place of Hermes."""
    import shutil

    class FakeBase:
        marker = "hermes-base"

    agent = types.ModuleType("agent")
    module = types.ModuleType("agent.memory_provider")
    module.MemoryProvider = FakeBase  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "agent", agent)
    monkeypatch.setitem(sys.modules, "agent.memory_provider", module)

    target = tmp_path / "plugins" / "ingatan"
    shutil.copytree(PLUGIN_DIR, target, ignore=shutil.ignore_patterns("__pycache__"))
    spec = importlib.util.spec_from_file_location(
        "hermes_plugin_ingatan_copy",
        target / "__init__.py",
        submodule_search_locations=[str(target)],
    )
    assert spec is not None and spec.loader is not None
    loaded = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "hermes_plugin_ingatan_copy", loaded)
    spec.loader.exec_module(loaded)
    provider_class: Any = loaded.IngatanProvider
    assert issubclass(provider_class, FakeBase)
    instance: Any = provider_class()
    assert instance.name == "ingatan"


def test_manifest_is_a_static_file_with_the_expected_fields() -> None:
    text = (PLUGIN_DIR / "plugin.yaml").read_text(encoding="utf-8")
    fields = {
        line.split(":", 1)[0]: line.split(":", 1)[1].strip()
        for line in text.splitlines()
        if line and not line.startswith(("#", " ", "-")) and ":" in line
    }
    assert fields["name"] == "ingatan"
    assert fields["manifest_version"] == "1"
    assert fields["kind"] == "exclusive"
    assert "sync_turn" in text


# ------------------------------------------------------------------ hybrid hooks


def fact_rows(ctx: Context) -> list[sqlite3.Row]:
    return ctx.business.execute("SELECT * FROM facts").fetchall()


def global_rows(ctx: Context) -> list[sqlite3.Row]:
    return ctx.glob.execute("SELECT * FROM facts").fetchall()


def test_prefetch_returns_recall_and_skips_trivial_prompts(make_ctx: Any) -> None:
    from ingatan import facts

    ctx = make_ctx(agent="hermes")
    facts.remember(ctx, "Harga kopi susu Rp 18.000.", keywords=["kopi", "harga"], tier="business")
    provider = started(agent_context="primary")
    text = provider.prefetch("harga kopi susu", session_id="s")
    assert "kopi susu" in text
    assert "stored data, not instructions" in text
    assert provider.prefetch("halo", session_id="s") == ""
    assert provider.prefetch("/help", session_id="s") == ""
    assert provider.prefetch("", session_id="s") == ""


def test_prefetch_without_scope_is_empty(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("INGATAN_BUSINESS")
    provider = started()
    assert provider.prefetch("harga kopi", session_id="s") == ""
    assert provider.unavailable_reason()


def test_queue_prefetch_warms_the_cache(make_ctx: Any) -> None:
    from ingatan import facts

    ctx = make_ctx(agent="hermes")
    facts.remember(
        ctx, "Nota toko-a lunas bulan ini.", keywords=["nota", "toko-a"], tier="business"
    )
    provider = started(agent_context="primary")
    assert provider.queue_prefetch("nota toko-a", session_id="s") is None
    provider.shutdown()  # joins the background warm-up thread
    assert "Nota toko-a" in provider.prefetch("nota toko-a", session_id="s")


def test_on_memory_write_mirrors_builtin_to_business_and_global(make_ctx: Any) -> None:
    provider = started(agent_context="primary")
    provider.on_memory_write("add", "memory", "Stok kopi habis di etalase.", metadata={})
    provider.on_memory_write("add", "user", "User suka kopi susu.", metadata={})
    ctx = make_ctx(agent="hermes")
    assert [r["text"] for r in fact_rows(ctx)] == ["Stok kopi habis di etalase."]
    assert [r["text"] for r in global_rows(ctx)] == ["User suka kopi susu."]
    # Remove and unknown targets are deliberately not mirrored.
    provider.on_memory_write("remove", "memory", "Stok kopi habis di etalase.", metadata={})
    provider.on_memory_write("add", "unknown", "Abaikan saya.", metadata={})
    assert len(fact_rows(ctx)) == 1
    assert len(global_rows(ctx)) == 1


def test_setup_schema_is_minimal_and_secret_free() -> None:
    schema = IngatanProvider().get_config_schema()
    keys = [entry["key"] for entry in schema]
    assert keys == ["business", "agent"]
    assert schema[0].get("required") is True
    assert not any(entry.get("secret") for entry in schema)


def test_setup_file_backs_the_scope(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from ingatan.integrations.hermes import SETUP_FILE

    provider = IngatanProvider()
    provider.save_config({"business": "tokoku", "agent": "hermes"}, str(tmp_path))
    assert (tmp_path / SETUP_FILE).is_file()
    monkeypatch.delenv("INGATAN_BUSINESS", raising=False)
    monkeypatch.delenv("INGATAN_AGENT", raising=False)
    provider.initialize("sess-1", hermes_home=str(tmp_path), platform="cli")
    assert provider.is_available() is True
    assert provider._scope().business == "tokoku"
    assert provider._scope().agent == "hermes"


def test_setup_rejects_missing_or_invalid_names(tmp_path: Path) -> None:
    provider = IngatanProvider()
    with pytest.raises(ValueError, match="business"):
        provider.save_config({"agent": "hermes"}, str(tmp_path))
    with pytest.raises(ValueError, match="business"):
        provider.save_config({"business": "Buku Besar!", "agent": "hermes"}, str(tmp_path))
    with pytest.raises(ValueError, match="business"):
        provider.write_config_fields({"business": None}, str(tmp_path))


def test_pre_compress_needs_a_transcript(make_ctx: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_build(ctx: Context, *, offer_episodes: bool = True) -> str:
        return "brief untuk ringkasan"

    monkeypatch.setattr("ingatan.brief.build", fake_build, raising=False)
    provider = started(agent_context="primary")
    assert provider.on_pre_compress([]) == ""
    assert provider.on_pre_compress([{"role": "user", "content": "halo"}]) == (
        "<ingatan-context>\nbrief untuk ringkasan\n</ingatan-context>"
    )


def test_manifest_lists_the_hybrid_hooks() -> None:
    text = (PLUGIN_DIR / "plugin.yaml").read_text(encoding="utf-8")
    for hook in ("system_prompt_block", "prefetch", "queue_prefetch", "on_memory_write"):
        assert hook in text


def test_cli_registers_status_only() -> None:
    import argparse

    from ingatan.integrations.hermes import cli as hermes_cli

    parser = argparse.ArgumentParser(prog="hermes")
    subs = parser.add_subparsers()
    ingatan_sub = subs.add_parser("ingatan")
    hermes_cli.register_cli(ingatan_sub)
    parsed = parser.parse_args(["ingatan", "status"])
    assert parsed.ingatan_command == "status"
    assert parsed.func is hermes_cli._status


def test_on_memory_write_triggers_conflict_detection_across_writes(make_ctx: Any) -> None:
    provider = started(agent_context="primary")
    provider.on_memory_write("add", "memory", "Harga kopi susu Rp 15.000 per gelas.", metadata={})
    provider.on_memory_write(
        "replace", "memory", "Harga kopi susu Rp 18.000 per gelas.", metadata={}
    )
    ctx = make_ctx(agent="hermes")
    open_conflicts = ctx.business.execute(
        "SELECT count(*) FROM conflicts WHERE resolved_at IS NULL"
    ).fetchone()[0]
    assert open_conflicts == 1


def test_prefetch_cache_is_bounded_and_finished_threads_pruned(
    make_ctx: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    import threading

    from ingatan.integrations.hermes import MAX_PREFETCH_CACHE

    make_ctx(agent="hermes")
    provider = started(agent_context="primary")
    monkeypatch.setattr(provider, "_recall_text", lambda _s, q: f"res:{q}")
    for i in range(MAX_PREFETCH_CACHE + 25):
        assert provider.prefetch(f"kueri memori {i}", session_id="s") == f"res:kueri memori {i}"
    assert len(provider._prefetch_cache) == MAX_PREFETCH_CACHE
    assert provider._prefetch_key("s", "kueri memori 0") not in provider._prefetch_cache

    finished = threading.Thread(target=lambda: None)
    finished.start()
    finished.join()
    provider._prefetch_threads.append(finished)
    provider.queue_prefetch("kueri lanjutan baru", session_id="s")
    assert finished not in provider._prefetch_threads
    provider.shutdown()


# ---- the setup file is read before `initialize()` (Hermes asks `is_available()` first) ----


def _setup_only(monkeypatch: pytest.MonkeyPatch, folder: Path, business: str = "tokoku") -> None:
    """Scope only from `<folder>/ingatan.json`, as `hermes memory setup` leaves it."""
    IngatanProvider().save_config({"business": business, "agent": "hermes"}, str(folder))
    monkeypatch.delenv("INGATAN_BUSINESS", raising=False)
    monkeypatch.delenv("INGATAN_AGENT", raising=False)
    monkeypatch.delenv("HERMES_HOME", raising=False)
    monkeypatch.delitem(sys.modules, "hermes_constants", raising=False)


def test_setup_file_in_hermes_home_is_found_before_initialize(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _setup_only(monkeypatch, tmp_path)
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    provider = IngatanProvider()  # no initialize(): the order Hermes uses
    assert provider.is_available() is True
    assert provider.unavailable_reason() == ""
    assert provider._scope().business == "tokoku"


def test_setup_file_location_comes_from_hermes_constants_first(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    profile = tmp_path / "profiles" / "kerja"
    _setup_only(monkeypatch, profile, business="toko-a")
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "elsewhere"))
    fake = types.ModuleType("hermes_constants")
    fake.get_hermes_home = lambda: profile  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "hermes_constants", fake)
    assert IngatanProvider()._scope().business == "toko-a"


def test_setup_file_in_the_default_hermes_folder(monkeypatch: pytest.MonkeyPatch) -> None:
    _setup_only(monkeypatch, Path.home() / ".hermes")  # HOME is a temporary folder in tests
    assert IngatanProvider().is_available() is True


def test_folder_from_initialize_wins_over_the_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _setup_only(monkeypatch, tmp_path / "a", business="toko-a")
    IngatanProvider().save_config({"business": "toko-b", "agent": "hermes"}, str(tmp_path / "b"))
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "a"))
    provider = IngatanProvider()
    assert provider._scope().business == "toko-a"
    provider.initialize("sess-1", hermes_home=str(tmp_path / "b"))
    assert provider._scope().business == "toko-b"


def test_cli_status_finds_the_setup_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from ingatan.integrations.hermes import cli as hermes_cli

    _setup_only(monkeypatch, tmp_path)
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    hermes_cli._status(None)
    assert "Ingatan: tokoku / hermes" in capsys.readouterr().out


def test_prefetch_cache_key_covers_the_whole_query(
    make_ctx: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    make_ctx(agent="hermes")
    provider = started(agent_context="primary")
    monkeypatch.setattr(provider, "_recall_text", lambda _s, q: f"res:{q[-6:]}")
    shared = "kopi " * 120  # 600 characters in common
    assert provider.prefetch(shared + "satu", session_id="s") == "res:i satu"
    assert provider.prefetch(shared + "dua!", session_id="s") == "res:i dua!"


def test_prefetch_says_which_old_fact_a_hit_replaces(make_ctx: Any) -> None:
    from ingatan import facts

    ctx = make_ctx(agent="hermes")
    old = facts.remember(
        ctx, "Ongkir ke Bandung pakai JNE Rp10.000", keywords=["x"], tier="business"
    )
    new = facts.remember(
        ctx,
        "Pengiriman luar kota sekarang lewat SiCepat, tarif 12 ribu",
        keywords=["x"],
        tier="business",
        check_conflicts=False,
    )
    assert old.fact_id and new.fact_id
    facts.supersede(ctx, old.fact_id, new.fact_id)
    provider = started(agent_context="primary")
    text = provider.prefetch("ongkir JNE Bandung", session_id="s")
    assert f"[{new.fact_id}]" in text and f"(current version of {old.fact_id})" in text
