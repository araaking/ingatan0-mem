"""A fact with a last day: it ends by itself, and the date survives undo, approval and export."""

from __future__ import annotations

import json
from collections.abc import Callable, Iterator
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pytest

from ingatan import audit, brief, facts, proposals, search, timeutil
from ingatan.errors import ValidationError
from ingatan.mcp.formatters import _recall_text
from ingatan.scope import Context

TEXT = "Sari cuti dari kasir, digantikan Budi"


@pytest.fixture(autouse=True)
def _zone(ctx: Context) -> Iterator[None]:
    ctx.scope = replace(ctx.scope, timezone="Asia/Jakarta")
    at("2026-12-25T03:00:00")
    yield
    timeutil.set_now(None)


def at(moment: str) -> None:
    timeutil.set_now(datetime.fromisoformat(moment).replace(tzinfo=timezone.utc))


def _row(ctx: Context, fact_id: str | None) -> Any:
    return ctx.business.execute("SELECT * FROM facts WHERE id = ?", (fact_id,)).fetchone()


def _found(ctx: Context) -> list[str]:
    return [h.status for h in search.recall(ctx, "sari cuti kasir", touch=False).facts]


def test_it_holds_through_its_last_local_day_and_then_expires(ctx: Context) -> None:
    saved = facts.remember(ctx, TEXT, tier="business", valid_until="2027-01-03")
    assert _row(ctx, saved.fact_id)["valid_to"] == "2027-01-03T16:59:59Z"
    at("2027-01-03T16:00:00")  # 23:00 in Jakarta
    result = search.recall(ctx, "sari cuti kasir", touch=False)
    assert "valid until: 2027-01-03" in _recall_text("sari cuti", result, False)
    assert "until 2027-01-03" in _recall_text("sari cuti", result, False, compact=True)
    assert "valid until 2027-01-03" in brief.build(ctx)
    at("2027-01-03T17:00:00")  # midnight
    assert _found(ctx) == [] and TEXT not in brief.build(ctx)
    closed = search.recall(ctx, "sari cuti kasir", include_closed=True, touch=False).facts
    assert [h.status for h in closed] == ["expired"]


@pytest.mark.parametrize("day", ["2026-12-24", "2020-01-01", "bukan tanggal"])
def test_a_day_that_is_over_is_refused(ctx: Context, day: str) -> None:
    with pytest.raises(ValidationError):
        facts.remember(ctx, TEXT, valid_until=day)
    assert ctx.business.execute("SELECT count(*) FROM facts").fetchone()[0] == 0


def test_today_is_a_valid_last_day(ctx: Context) -> None:
    assert facts.remember(ctx, TEXT, valid_until="2026-12-25").fact_id


def test_a_repeat_sets_the_date_and_undo_takes_it_back(ctx: Context) -> None:
    first = facts.remember(ctx, TEXT, tier="business").fact_id
    again = facts.remember(ctx, TEXT, tier="business", valid_until="2027-01-03").fact_id
    assert again == first and _row(ctx, first)["valid_to"] == "2027-01-03T16:59:59Z"
    facts.remember(ctx, TEXT, tier="business")  # saying it again does not remove the date
    assert _row(ctx, first)["valid_to"] == "2027-01-03T16:59:59Z"
    for entry in audit.entries(ctx, fact_id=first, newest_first=True)[:2]:
        audit.undo(ctx, entry.id)
    assert _row(ctx, first)["valid_to"] is None


def test_undo_of_the_save_closes_it_now(ctx: Context) -> None:
    saved = facts.remember(ctx, TEXT, tier="business", valid_until="2027-01-03").fact_id
    audit.undo(ctx, audit.entries(ctx, fact_id=saved)[0].id)
    assert _found(ctx) == []


def test_a_proposal_carries_the_date_and_cannot_be_approved_after_it(ctx: Context) -> None:
    def queue(day: str, text: str) -> str:
        queued = facts.remember(ctx, text, tier="business", as_proposal=True, valid_until=day)
        assert queued.proposal_id
        return queued.proposal_id

    good, late = queue("2027-01-03", TEXT), queue("2026-12-26", "Promo kopi gratis")
    at("2026-12-28T03:00:00")
    assert _row(ctx, proposals.approve(ctx, good))["valid_to"] == "2027-01-03T16:59:59Z"
    with pytest.raises(ValidationError, match="over"):
        proposals.approve(ctx, late)


def test_forget_leaves_nothing(ctx: Context) -> None:
    saved = facts.remember(ctx, TEXT, tier="business", valid_until="2027-01-03").fact_id
    assert saved
    facts.forget(ctx, saved, by_user=True)
    assert _row(ctx, saved) is None


def test_export_and_import_keep_the_last_day(
    ctx: Context, make_ctx: Callable[..., Context], tmp_path: Path
) -> None:
    from typer.testing import CliRunner

    from ingatan.cli import app

    facts.remember(ctx, TEXT, tier="business", valid_until="2027-01-03")
    records = facts.export_facts(ctx)
    assert records[0]["valid_to"] == "2027-01-03T16:59:59Z"
    file = tmp_path / "a.jsonl"
    file.write_text(json.dumps(records[0]) + "\n", encoding="utf-8")
    env = {"INGATAN_HOME": str(ctx.scope.home), "INGATAN_AGENT": ctx.scope.agent}
    done = CliRunner().invoke(app, ["import", str(file), "--business", "toko-b"], env=env)
    assert done.exit_code == 0, done.output
    row = make_ctx(business="toko-b").business.execute("SELECT valid_to FROM facts").fetchone()
    assert row["valid_to"] == "2027-01-03T16:59:59Z"
