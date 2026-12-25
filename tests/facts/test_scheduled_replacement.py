"""A fact replaced by one that starts later stays valid until that day.

`supersede` closed it at once: between the call and the day the new fact starts, memory held
nothing about the subject.
"""

from __future__ import annotations

from datetime import datetime, timezone

import pytest
from tests.conftest import FrozenClock, MakeContext

from ingatan import audit, brief, facts, proposals, search
from ingatan.errors import ValidationError
from ingatan.facts.export import export_facts
from ingatan.facts.review import open_pairs
from ingatan.scope import Context

OLD = "Harga paket kopi susu Rp 18.000 per gelas"
NEW = "Harga paket kopi susu Rp 20.000 per gelas"
BEFORE = datetime(2026, 12, 28, 3, tzinfo=timezone.utc)
AFTER = datetime(2027, 1, 2, 3, tzinfo=timezone.utc)


def save(ctx: Context, text: str, tier: str = "business", valid_from: str | None = None) -> str:
    result = facts.remember(
        ctx, text, entities=["paket kopi susu"], tier=tier, kind="stable", valid_from=valid_from
    )
    assert result.fact_id is not None
    return result.fact_id


def found(ctx: Context, as_of: str | None = None) -> list[tuple[str, str]]:
    hits = search.recall(ctx, "harga paket kopi susu", touch=False, as_of=as_of).facts
    return [(hit.id, hit.status) for hit in hits]


def last_entry(ctx: Context, op: str) -> audit.LogEntry:
    return next(e for e in audit.entries(ctx, newest_first=True) if e.op == op)


@pytest.fixture(autouse=True)
def _december(frozen_clock: FrozenClock) -> None:
    frozen_clock.set(datetime(2026, 12, 25, 3, tzinfo=timezone.utc))


@pytest.mark.parametrize("tier", ["agent", "business", "global"])
def test_the_old_fact_is_valid_until_the_new_one_starts(
    ctx: Context, frozen_clock: FrozenClock, tier: str
) -> None:
    old = save(ctx, OLD, tier)
    new = save(ctx, NEW, tier, valid_from="2027-01-01")
    result = facts.supersede(ctx, old, new)
    assert result.closed
    assert result.message == f"{old} stays valid until 2027-01-01, when {new} replaces it."

    frozen_clock.set(BEFORE)
    assert found(ctx) == [(old, "valid")]
    assert old in brief.build(ctx) and new not in brief.build(ctx)
    assert open_pairs(ctx) == []
    status = {row["id"]: (row["status"], row.get("valid_to")) for row in export_facts(ctx)}
    assert status == {old: ("open", "2027-01-01T00:00:00Z"), new: ("scheduled", None)}

    frozen_clock.set(AFTER)
    assert found(ctx) == [(new, "valid")]
    assert new in brief.build(ctx) and old not in brief.build(ctx)
    assert found(ctx, as_of="2026-12-28") == [(old, "valid (as of)")]
    history = [e.op for e in facts.history(ctx, old)]
    assert history == ["create", "supersede"]


@pytest.mark.parametrize("when", [BEFORE, AFTER])
def test_undo_takes_the_end_date_back(
    ctx: Context, frozen_clock: FrozenClock, when: datetime
) -> None:
    old = save(ctx, OLD)
    new = save(ctx, NEW, valid_from="2027-01-01")
    create = last_entry(ctx, "create")
    facts.supersede(ctx, old, new)
    frozen_clock.set(when)

    with pytest.raises(ValidationError, match="cannot be undone: later entries"):
        audit.undo(ctx, create.id)  # the old fact would end with nothing in its place
    audit.undo(ctx, last_entry(ctx, "supersede").id)
    audit.undo(ctx, create.id)

    frozen_clock.set(AFTER)
    row = ctx.business.execute("SELECT * FROM facts WHERE id = ?", (old,)).fetchone()
    assert row["valid_to"] is None and row["superseded_by"] is None
    assert [fact_id for fact_id, _ in found(ctx)] == [old]


def test_a_promoted_private_fact_keeps_its_start(ctx: Context, frozen_clock: FrozenClock) -> None:
    old = save(ctx, OLD)
    private = save(ctx, NEW, "agent", valid_from="2027-01-01")
    result = facts.supersede(ctx, old, private)
    assert "stays valid until 2027-01-01" in result.message
    frozen_clock.set(BEFORE)
    assert found(ctx) == [(old, "valid")]
    frozen_clock.set(AFTER)
    assert (result.new_id, "valid") in found(ctx) and old not in dict(found(ctx))


def test_an_approved_replacement_that_starts_later(
    make_ctx: MakeContext, frozen_clock: FrozenClock
) -> None:
    old = save(make_ctx(), OLD)
    ctx = make_ctx(require_approval=True)
    proposal = facts.remember(ctx, NEW, tier="business", kind="stable", valid_from="2027-01-01")
    assert proposal.proposal_id is not None
    facts.supersede(ctx, old, proposal.proposal_id)
    new = proposals.approve(ctx, proposal.proposal_id)
    frozen_clock.set(BEFORE)
    assert found(ctx) == [(old, "valid")]

    audit.undo(ctx, last_entry(ctx, "approve").id)
    row = ctx.business.execute("SELECT * FROM facts WHERE id = ?", (old,)).fetchone()
    assert row["valid_to"] is None and row["pending_proposal"] == proposal.proposal_id
    again = proposals.approve(ctx, proposal.proposal_id)
    assert again != new
    frozen_clock.set(AFTER)
    assert found(ctx) == [(again, "valid")]


def test_a_new_plan_for_the_same_day_replaces_the_old_plan_at_once(
    ctx: Context, frozen_clock: FrozenClock
) -> None:
    old = save(ctx, OLD)
    plan = save(ctx, NEW, valid_from="2027-01-01")
    facts.supersede(ctx, old, plan)
    better = save(ctx, "Harga paket kopi susu Rp 21.000 per gelas", valid_from="2027-01-01")
    result = facts.supersede(ctx, plan, better)
    assert result.message == f"{plan} is closed and now points to {better}."
    frozen_clock.set(BEFORE)
    assert found(ctx) == [(old, "valid")]
    frozen_clock.set(AFTER)
    assert found(ctx) == [(better, "valid")]


def test_retracting_the_plan_says_that_the_old_fact_still_ends(ctx: Context) -> None:
    old = save(ctx, OLD)
    new = save(ctx, NEW, valid_from="2027-01-01")
    facts.supersede(ctx, old, new)
    entry = last_entry(ctx, "supersede").id

    message = facts.retract(ctx, new, "kenaikan harga batal").message

    assert f"{old} was to be replaced by it and still ends on 2027-01-01" in message
    assert f"`ingatan undo {entry}`" in message
    audit.undo(ctx, entry)
    row = ctx.business.execute("SELECT valid_to FROM facts WHERE id = ?", (old,)).fetchone()
    assert row["valid_to"] is None
