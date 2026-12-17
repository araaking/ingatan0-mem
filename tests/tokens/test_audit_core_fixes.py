"""Regression tests for TokenStore llm wiring, env overrides, budget validation, and locking."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from ingatan import tokens
from ingatan.errors import ConfigError


def test_lookup_wires_llm_and_env_overrides(
    ingatan_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    raw, _ = tokens.add(ingatan_home, "tokoku", "asisten")
    (ingatan_home / "config.toml").write_text(
        '[llm]\nprovider = "ollama"\nmodel = "llama3"\n'
        "[consolidate]\nmin_new_facts = 12\nmin_hours = 6\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("INGATAN_TIMEZONE", "Asia/Jakarta")
    monkeypatch.setenv("INGATAN_FEEDBACK_ENABLED", "1")
    monkeypatch.setenv("INGATAN_CONSOLIDATE_ENABLED", "true")
    monkeypatch.setenv("INGATAN_RECORD_MISSES", "yes")

    scope = tokens.TokenStore(ingatan_home).lookup(raw)
    assert scope is not None
    assert (scope.llm.provider, scope.llm.model) == ("ollama", "llama3")
    assert scope.timezone == "Asia/Jakarta"
    assert scope.feedback_enabled is True
    assert (
        scope.consolidate.enabled,
        scope.consolidate.min_new_facts,
        scope.consolidate.min_hours,
    ) == (
        True,
        12,
        6,
    )
    assert scope.record_misses is True


def test_lookup_rejects_invalid_token_budget(ingatan_home: Path) -> None:
    raw, _ = tokens.add(ingatan_home, "tokoku", "asisten")
    store = tokens.TokenStore(ingatan_home)
    for bad in ("0", "-10", "true", '"not-a-number"'):
        (ingatan_home / "config.toml").write_text(
            f"[brief]\ntoken_budget = {bad}\n", encoding="utf-8"
        )
        with pytest.raises(ConfigError, match="token_budget"):
            store.lookup(raw)


def test_token_store_concurrent_lookups_are_thread_safe(ingatan_home: Path) -> None:
    raws = [tokens.add(ingatan_home, "tokoku", f"a{i}")[0] for i in range(4)]
    store = tokens.TokenStore(ingatan_home)

    def check(idx: int) -> str:
        scope = store.lookup(raws[idx % len(raws)])
        assert scope is not None
        assert store.count() == len(raws)
        assert len(store.active_scope_keys()) == len(raws)
        return scope.agent

    with ThreadPoolExecutor(max_workers=6) as pool:
        agents = list(pool.map(check, range(24)))
    assert set(agents) == {f"a{i}" for i in range(4)}
