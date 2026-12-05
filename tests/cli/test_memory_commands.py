"""`ingatan remember / supersede / confirm / brief / status / review`: memory as the user."""

from __future__ import annotations

import json
from collections.abc import Callable
from datetime import timedelta
from typing import Any

import pytest
from typer.testing import Result

from ingatan import audit, facts, proposals, timeutil
from ingatan.scope import Context

Invoke = Callable[..., Result]
MakeContext = Callable[..., Context]


def row(ctx: Context, fact_id: str) -> Any:
    for conn in ctx.connections():
        found = conn.execute("SELECT * FROM facts WHERE id = ?", (fact_id,)).fetchone()
        if found is not None:
            return found
    raise AssertionError(fact_id)


def saved_id(result: Result) -> str:
    assert result.exit_code == 0, result.output
    words = result.stdout.split()
    return next(w.rstrip(".") for w in words if w.startswith("f_"))


@pytest.fixture
def interactive(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("ingatan.cli.commands._is_interactive", lambda: True)


# ---- remember / supersede / confirm ----------------------------------------------------


def test_remember_saves_a_business_fact_and_it_can_be_undone(
    invoke: Invoke, cli_ctx: Context
) -> None:
    fact_id = saved_id(
        invoke("remember", "Harga kopi susu Rp 18.000 per gelas", "-e", "kopi susu", "-k", "harga")
    )
    stored = row(cli_ctx, fact_id)
    assert stored["tier"] == "business"
    assert json.loads(stored["entities"]) == ["kopi susu"]
    entry = [e for e in audit.entries(cli_ctx, fact_id=fact_id) if e.op == "create"][-1]
    assert invoke("undo", str(entry.id)).exit_code == 0


def test_remember_as_the_user_skips_the_approval_queue(
    invoke: Invoke, configured: None, make_ctx: MakeContext
) -> None:
    ctx = make_ctx(require_approval=True)
    (ctx.scope.home / "config.toml").write_text("require_approval = true\n", encoding="utf-8")
    fact_id = saved_id(invoke("remember", "Gudang tutup hari Minggu"))
    assert row(ctx, fact_id)["tier"] == "business"
    assert proposals.pending(ctx) == []


def test_remember_of_a_retracted_statement_fails(invoke: Invoke, cli_ctx: Context) -> None:
    fact_id = facts.remember(cli_ctx, "Ongkir gratis ke Bandung", tier="business").fact_id
    assert fact_id is not None
    facts.retract(cli_ctx, fact_id, "salah baca", by_user=True)
    result = invoke("remember", "Ongkir gratis ke Bandung")
    assert result.exit_code == 1
    assert "retracted" in result.stdout


def test_supersede_and_confirm_from_the_terminal(invoke: Invoke, cli_ctx: Context) -> None:
    old = facts.remember(cli_ctx, "Harga roti Rp 10.000", tier="business").fact_id
    new = facts.remember(cli_ctx, "Harga roti Rp 12.000", tier="business").fact_id
    assert old is not None and new is not None
    result = invoke("supersede", old, new)
    assert result.exit_code == 0, result.output
    assert row(cli_ctx, old)["superseded_by"] == new
    confirmed = invoke("confirm", new, "--reason", "dicek di kasir")
    assert confirmed.exit_code == 0, confirmed.output
    assert any(e.op == "confirm" for e in audit.entries(cli_ctx, fact_id=new))


# ---- brief and status ------------------------------------------------------------------


def test_brief_prints_what_the_agent_sees_without_offering_episodes(
    invoke: Invoke, cli_ctx: Context
) -> None:
    from ingatan import episodes

    facts.remember(cli_ctx, "Toko buka jam 8 pagi", tier="business", pinned=True)
    episodes.record(cli_ctx, "Harga gula naik?", "Ya, jadi Rp 16.000.")
    result = invoke("brief")
    assert result.exit_code == 0, result.output
    assert "Toko buka jam 8 pagi" in result.stdout
    assert "of 1000 tokens" in result.stderr
    status = cli_ctx.business.execute("SELECT status, offered FROM episodes").fetchone()
    assert status["status"] == "pending" and not status["offered"]


def test_brief_budget_must_be_positive(invoke: Invoke, cli_ctx: Context) -> None:
    assert invoke("brief", "--budget", "0").exit_code == 1
    assert "of 50 tokens" in invoke("brief", "--budget", "50").stderr


def test_status_counts_and_points_at_the_next_step(
    invoke: Invoke, cli_ctx: Context, frozen_clock: Any
) -> None:
    due = timeutil.iso(timeutil.now() + timedelta(days=1))
    facts.remember(cli_ctx, "Harga teh Rp 5.000", tier="business", review_after=due)
    facts.remember(cli_ctx, "Catatan pribadi agen", tier="agent")
    frozen_clock.advance(days=2)
    result = invoke("status")
    assert result.exit_code == 0, result.output
    assert "Open facts: 2 (agent 1, business 1, global 0)" in result.stdout
    assert "Past their review date: 1" in result.stdout
    assert "ingatan review" in result.stdout
    data = json.loads(invoke("status", "--json").stdout)
    assert data["overdue"] == 1 and data["facts"]["business"] == 1


# ---- review ----------------------------------------------------------------------------


def _due_facts(ctx: Context, frozen_clock: Any, *texts: str) -> list[str]:
    """Facts due one hour apart, so `review` shows them in this order (most overdue first)."""
    ids = []
    for hours, text in enumerate(texts, start=1):
        due = timeutil.iso(timeutil.now() + timedelta(days=1, hours=hours))
        fact_id = facts.remember(ctx, text, tier="business", review_after=due).fact_id
        assert fact_id is not None
        ids.append(fact_id)
    frozen_clock.advance(days=3)
    return ids


def test_review_without_a_terminal_only_lists(
    invoke: Invoke, cli_ctx: Context, frozen_clock: Any
) -> None:
    (fact_id,) = _due_facts(cli_ctx, frozen_clock, "Harga beras Rp 14.000")
    result = invoke("review")
    assert result.exit_code == 0, result.output
    assert fact_id in result.stdout and "listed only" in result.stderr
    assert invoke("review", "--list").stderr == ""


def test_review_confirms_updates_retracts_and_skips(
    invoke: Invoke, cli_ctx: Context, frozen_clock: Any, interactive: None
) -> None:
    confirm_id, update_id, retract_id, skip_id = _due_facts(
        cli_ctx,
        frozen_clock,
        "Harga beras Rp 14.000",
        "Harga minyak Rp 20.000",
        "Harga telur Rp 30.000",
        "Harga garam Rp 4.000",
    )
    answers = "\n".join(
        [
            "c",
            "",  # default reason
            "u",
            "Harga minyak Rp 22.000",
            "r",
            "salah catat",
            "s",
        ]
    )
    result = invoke("review", input=answers + "\n")
    assert result.exit_code == 0, result.output
    assert row(cli_ctx, confirm_id)["review_after"] > timeutil.iso(timeutil.now())
    assert row(cli_ctx, update_id)["superseded_by"] is not None
    assert row(cli_ctx, retract_id)["retracted_at"] is not None
    assert row(cli_ctx, skip_id)["review_after"] < timeutil.iso(timeutil.now())
    assert "Done." in result.stdout


def test_review_stops_on_quit(
    invoke: Invoke, cli_ctx: Context, frozen_clock: Any, interactive: None
) -> None:
    first, second = _due_facts(cli_ctx, frozen_clock, "Harga gula Rp 15.000", "Harga kopi Rp 9.000")
    result = invoke("review", input="q\n")
    assert result.exit_code == 0, result.output
    assert "Stopped." in result.stdout
    assert row(cli_ctx, first)["review_after"] < timeutil.iso(timeutil.now())
    assert row(cli_ctx, second)["review_after"] < timeutil.iso(timeutil.now())


def test_review_with_nothing_due(invoke: Invoke, cli_ctx: Context) -> None:
    result = invoke("review")
    assert result.exit_code == 0 and "No fact is past its review date." in result.stdout
