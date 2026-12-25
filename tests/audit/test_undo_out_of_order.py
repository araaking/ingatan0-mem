"""Undoing an entry that is not the newest takes back that entry, and nothing recorded since."""

from __future__ import annotations

import itertools

import pytest
from tests.conftest import FrozenClock, MakeContext

from ingatan import audit, facts, proposals, search
from ingatan.scope import Context


def save(ctx: Context, text: str, tier: str = "agent") -> str:
    fact_id = facts.remember(ctx, text, tier=tier, kind="stable", check_conflicts=False).fact_id
    assert fact_id is not None
    return fact_id


def last_entry(ctx: Context) -> int:
    return audit.entries(ctx, newest_first=True)[0].id


def trust(ctx: Context) -> tuple[float, int, int] | None:
    row = ctx.business.execute("SELECT score, verified, failures FROM agent_trust").fetchone()
    return None if row is None else (round(row["score"], 6), row["verified"], row["failures"])


def outcomes(ctx: Context, clock: FrozenClock, signs: str, *, without: int = -1) -> list[int]:
    """Confirm ("+") or retract ("-") one fact per sign, ten days apart. Returns the entries."""
    entries: list[int] = []
    for n, sign in enumerate(signs):
        clock.advance(days=10)
        if n == without:
            continue
        fact_id = save(ctx, f"rak nomor {n} berisi kopi {ctx.scope.business}")
        if sign == "+":
            facts.confirm(ctx, fact_id, "dicek di gudang")
        else:
            facts.retract(ctx, fact_id, "salah hitung")
        entries.append(last_entry(ctx))
    return entries


@pytest.mark.parametrize("signs", ["".join(s) for s in itertools.product("+-", repeat=3)])
@pytest.mark.parametrize("undone", [0, 1, 2])
def test_trust_loses_only_the_outcome_that_was_undone(
    make_ctx: MakeContext, frozen_clock: FrozenClock, signs: str, undone: int
) -> None:
    ctx, never = make_ctx(business="toko-a"), make_ctx(business="toko-b")
    entries = outcomes(ctx, frozen_clock, signs)
    audit.undo(ctx, entries[undone])
    frozen_clock.advance(days=-30)
    outcomes(never, frozen_clock, signs, without=undone)
    assert trust(ctx) == pytest.approx(trust(never), abs=1e-4)

    for entry in entries:
        if entry != entries[undone]:
            audit.undo(ctx, entry)
    assert trust(ctx) is None


def test_a_doubt_does_not_come_back_when_its_source_did(ctx: Context) -> None:
    source = save(ctx, "harga beli kopi 90 ribu per kg")
    summary = facts.remember(ctx, "kopi masih untung", derived_from=[source]).fact_id
    assert summary is not None
    facts.supersede(ctx, source, save(ctx, "harga beli kopi 95 ribu per kg"))
    supersede = last_entry(ctx)
    facts.confirm(ctx, summary, "dihitung ulang")
    confirm = last_entry(ctx)

    audit.undo(ctx, supersede)
    audit.undo(ctx, confirm)

    assert search.status_of(
        ctx, ctx.business.execute("SELECT * FROM facts WHERE id = ?", (summary,)).fetchone()
    ) == ("valid")


def test_a_doubt_comes_back_while_its_source_is_still_replaced(ctx: Context) -> None:
    source = save(ctx, "harga beli kopi 90 ribu per kg")
    summary = facts.remember(ctx, "kopi masih untung", derived_from=[source]).fact_id
    assert summary is not None
    facts.supersede(ctx, source, save(ctx, "harga beli kopi 95 ribu per kg"))
    facts.confirm(ctx, summary, "dihitung ulang")
    audit.undo(ctx, last_entry(ctx))
    row = ctx.business.execute("SELECT * FROM facts WHERE id = ?", (summary,)).fetchone()
    assert search.status_of(ctx, row) == "check first"


def test_undoing_an_approval_marks_a_target_that_was_closed_before(make_ctx: MakeContext) -> None:
    ctx = make_ctx(require_approval=True)
    old = save(make_ctx(), "jam buka toko 08.00", "business")
    proposal = facts.remember(ctx, "jam buka toko 09.00", tier="business", kind="stable")
    assert proposal.proposal_id is not None
    facts.supersede(ctx, old, proposal.proposal_id)
    facts.retract(ctx, old, "salah baca", by_user=True)
    retract = last_entry(ctx)
    proposals.approve(ctx, proposal.proposal_id)

    audit.undo(ctx, last_entry(ctx))
    audit.undo(ctx, retract)

    row = ctx.business.execute("SELECT * FROM facts WHERE id = ?", (old,)).fetchone()
    assert row["valid_to"] is None and row["pending_proposal"] == proposal.proposal_id
    assert search.status_of(ctx, row) == "check first"


def test_undoing_a_promotion_leaves_no_link_of_the_copy(ctx: Context) -> None:
    shared = save(ctx, "daftar harga pemasok bulan Desember", "business")
    old = save(ctx, "harga jual kopi 18 ribu", "business")
    private = facts.remember(ctx, "harga jual kopi 20 ribu", derived_from=[shared]).fact_id
    assert private is not None
    edges = "SELECT src_id, dst_id FROM edges ORDER BY id"
    before = [tuple(r) for r in ctx.business.execute(edges)]
    facts.supersede(ctx, old, private)
    assert len(ctx.business.execute(edges).fetchall()) == len(before) + 1

    audit.undo(ctx, last_entry(ctx))

    assert [tuple(r) for r in ctx.business.execute(edges)] == before == [(private, shared)]
