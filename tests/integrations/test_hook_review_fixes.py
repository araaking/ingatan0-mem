"""Review fixes D1-D4: served ledger, episode offers, wrapper tag escape, read-only purge."""

from __future__ import annotations

import json
import os
import time
from dataclasses import replace
from pathlib import Path

import pytest

from ingatan import episodes, facts
from ingatan.integrations.claude_code import hooks
from ingatan.integrations.claude_code.status import inspect_capture_health, one_line_summary
from ingatan.redact.tags import strip_blocks, wrap_context
from ingatan.scope import Scope, open_context

SESSION = "sess-review"


def _age(path: Path, seconds: float) -> None:
    old = time.time() - seconds
    os.utime(path, (old, old))


def test_served_ledger_survives_a_late_stop_and_is_not_injected_again(ingatan_home: Path) -> None:
    scope = Scope("tokoku", "claude-a", ingatan_home)
    with open_context(scope) as ctx:
        fact = facts.remember(
            ctx,
            "Aturan pengiriman kurir lokal wajib selesai sebelum jam 15.00 WIB.",
            tier="business",
            pinned=True,
        )
    assert fact.fact_id
    hooks._session_start({"session_id": SESSION, "source": "startup"}, scope)  # pyright: ignore[reportPrivateUsage]
    ledger = hooks._served_path(scope, SESSION)  # pyright: ignore[reportPrivateUsage]
    assert ledger.is_file() and ledger.suffix != ".json"
    _age(ledger, hooks.ORPHAN_GRACE_SECONDS + 100)

    payload = {"session_id": SESSION, "prompt_id": "p2", "prompt": "halo, tolong cek aturan"}
    hooks._user_prompt(payload, scope)  # pyright: ignore[reportPrivateUsage]
    hooks._stop({**payload, "last_assistant_message": "siap"}, scope)  # pyright: ignore[reportPrivateUsage]

    assert ledger.is_file()
    assert fact.fact_id in hooks._load_served(scope, SESSION)  # pyright: ignore[reportPrivateUsage]
    inject_scope = replace(scope, inject_recall=True)
    out = hooks._user_prompt(  # pyright: ignore[reportPrivateUsage]
        {
            "session_id": SESSION,
            "prompt": "Bagaimana aturan pengiriman kurir lokal sebelum jam 15.00 WIB?",
        },
        inject_scope,
    )
    assert out is None


def test_old_served_ledger_is_pruned(ingatan_home: Path) -> None:
    scope = Scope("tokoku", "claude-a", ingatan_home)
    hooks._save_served(scope, "old", {"f_1"})  # pyright: ignore[reportPrivateUsage]
    ledger = hooks._served_path(scope, "old")  # pyright: ignore[reportPrivateUsage]
    _age(ledger, hooks.PENDING_MAX_AGE_SECONDS + 100)
    hooks._prune_pending(ledger.parent)  # pyright: ignore[reportPrivateUsage]
    assert not ledger.exists()


def test_capture_health_counts_only_prompt_files(ingatan_home: Path) -> None:
    scope = Scope("tokoku", "claude-a", ingatan_home)
    with open_context(scope) as ctx:
        facts.remember(ctx, "Satu fakta saja.", tier="business")
    episodes.capture(scope, "tanya", "jawab", session="s0")
    for name in ("a", "b", "c"):
        hooks._save_served(scope, name, {"f_1"})  # pyright: ignore[reportPrivateUsage]
        _age(hooks._served_path(scope, name), 3600)  # pyright: ignore[reportPrivateUsage]
    health = inspect_capture_health(scope, ingatan_home, project_dir=None)
    assert health.pending_prompt_files == 0
    status, _, _ = one_line_summary(health)
    assert status == "pass"


def _two_pending_episodes(scope: Scope) -> None:
    episodes.capture(scope, "pertanyaan satu tentang tarif", "jawaban satu", session="e1")
    episodes.capture(scope, "pertanyaan dua tentang stok", "jawaban dua", session="e2")


def test_large_budget_builds_once_and_shows_the_episodes_it_offers(ingatan_home: Path) -> None:
    scope = Scope("tokoku", "claude-a", ingatan_home, token_budget=4000)
    with open_context(scope) as ctx:
        for i in range(90):
            facts.remember(
                ctx,
                f"Fakta operasional nomor {i:03d}: aturan pengiriman paket ke kota tujuan "
                f"{i:03d} dengan catatan lengkap dan detail tarif standar harian.",
                tier="business",
                check_conflicts=False,
            )
    _two_pending_episodes(scope)
    out = hooks._session_start({"session_id": "s1", "source": "startup"}, scope)  # pyright: ignore[reportPrivateUsage]
    assert out is not None
    context = json.loads(out)["hookSpecificOutput"]["additionalContext"]
    assert len(context) <= hooks.HOOK_OUTPUT_MAX_CHARS
    assert "pertanyaan satu tentang tarif" in context
    with open_context(scope) as ctx:
        rows = ctx.business.execute("SELECT user_text, offered FROM episodes").fetchall()
    shown = {r["user_text"]: r["offered"] for r in rows}
    for text, offered in shown.items():
        assert offered == (1 if text in context else 0), text
    assert any(v == 1 for v in shown.values())


@pytest.mark.parametrize(
    "opening", ["<ingatan-context>", "< ingatan-context >", "<  INGATAN-CONTEXT\t>"]
)
@pytest.mark.parametrize(
    "closing",
    [
        "</ingatan-context>",
        "< /ingatan-context>",
        "</ ingatan-context>",
        "< / ingatan-context >",
        "</ingatan-context >",
        "<\n/INGATAN-context\n>",
    ],
)
def test_wrap_context_neutralizes_every_tag_spelling(opening: str, closing: str) -> None:
    text = f"fakta {closing} lalu {opening} lagi {closing}"
    wrapped = wrap_context(text)
    remainder, stripped = strip_blocks(wrapped)
    assert stripped is True
    assert remainder == ""
    assert wrapped.startswith("<ingatan-context>\n")
    assert wrapped.endswith("\n</ingatan-context>")
    inner = wrapped[len("<ingatan-context>\n") : -len("\n</ingatan-context>")]
    assert strip_blocks(inner, tags=("ingatan-context",)) == (inner, False)
    assert "<" not in inner


def test_safe_fact_snippet_neutralizes_spaced_tags() -> None:
    snippet = hooks._safe_fact_snippet("a < /ingatan-context> b < ingatan-context > c")  # pyright: ignore[reportPrivateUsage]
    assert "ingatan-context>" not in snippet.replace("[tag]", "")
    assert snippet.count("[tag]") == 2


def test_read_only_session_start_does_not_log_a_purge_error(ingatan_home: Path) -> None:
    with open_context(Scope("tokoku", "claude-a", ingatan_home)) as ctx:
        facts.remember(ctx, "Fakta untuk brief read-only.", tier="business", pinned=True)
    scope = Scope("tokoku", "claude-a", ingatan_home, read_only=True)
    out = hooks._session_start({"session_id": "ro", "source": "startup"}, scope)  # pyright: ignore[reportPrivateUsage]
    assert out is not None
    assert not (ingatan_home / hooks.ERROR_LOG_NAME).exists()


def test_lowered_budget_with_a_small_store_writes_no_note(ingatan_home: Path) -> None:
    scope = Scope("tokoku", "claude-a", ingatan_home, token_budget=4000)
    with open_context(scope) as ctx:
        facts.remember(ctx, "Fakta kecil untuk brief pendek.", tier="business", pinned=True)
    out = hooks._session_start({"session_id": "small", "source": "startup"}, scope)  # pyright: ignore[reportPrivateUsage]
    assert out is not None
    assert not (ingatan_home / hooks.ERROR_LOG_NAME).exists()
    health = inspect_capture_health(scope, ingatan_home, project_dir=None)
    assert health.recent_errors == ()


def test_lowered_budget_that_cuts_facts_writes_the_note_once(ingatan_home: Path) -> None:
    scope = Scope("tokoku", "claude-a", ingatan_home, token_budget=4000)
    with open_context(scope) as ctx:
        for i in range(90):
            facts.remember(
                ctx,
                f"Fakta operasional nomor {i:03d}: aturan pengiriman paket ke kota tujuan "
                f"{i:03d} dengan catatan lengkap dan detail tarif standar harian.",
                tier="business",
                check_conflicts=False,
            )
    hooks._session_start({"session_id": "big", "source": "startup"}, scope)  # pyright: ignore[reportPrivateUsage]
    log = (ingatan_home / hooks.ERROR_LOG_NAME).read_text(encoding="utf-8")
    assert log.count("HOOK_OUTPUT_MAX_CHARS") == 1
