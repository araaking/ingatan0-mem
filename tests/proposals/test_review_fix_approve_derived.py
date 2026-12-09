"""Approving a proposal that replaces a fact marks what was derived from it, and undo clears it."""

from __future__ import annotations

from ingatan import audit, facts, proposals
from ingatan.scope import Context


def _sources_changed(ctx: Context, fact_id: str) -> str | None:
    row = ctx.business.execute(
        "SELECT sources_changed_at FROM facts WHERE id = ?", (fact_id,)
    ).fetchone()
    return None if row is None else row["sources_changed_at"]


def test_approving_a_supersede_marks_derived_facts_and_undo_clears_the_mark(
    approval_ctx: Context,
) -> None:
    ctx = approval_ctx
    source = facts.remember(
        ctx, "Harga kopi Rp 18.000", keywords=["kopi"], tier="business", kind="stable"
    )
    assert source.proposal_id
    source_id = proposals.approve(ctx, source.proposal_id)
    derived = facts.remember(
        ctx,
        "Ringkasan menu kopi mulai Rp 18.000",
        keywords=["ringkasan"],
        tier="agent",
        derived_from=[source_id],
    ).fact_id
    assert derived is not None
    replacement = facts.remember(ctx, "Harga kopi Rp 20.000", keywords=["kopi"], tier="agent")
    assert replacement.fact_id
    queued = facts.supersede(ctx, source_id, replacement.fact_id)
    assert queued.proposal_id and not queued.closed
    assert _sources_changed(ctx, derived) is None

    new_id = proposals.approve(ctx, queued.proposal_id)
    assert new_id
    assert _sources_changed(ctx, derived) is not None

    approve_entry = next(e for e in audit.entries(ctx) if e.op == "approve" and e.fact_id == new_id)
    assert approve_entry.change is not None
    closed_after = approve_entry.change["after"]["closed"]["after"]
    assert closed_after["marked_derived"] == [derived]

    audit.undo(ctx, approve_entry.id)
    assert _sources_changed(ctx, derived) is None


def test_approving_a_retire_only_proposal_marks_derived_facts_and_undo_clears_it(
    approval_ctx: Context,
) -> None:
    ctx = approval_ctx
    ids: list[str] = []
    for text in ("Jam buka toko pukul 8", "Toko buka mulai pukul 08.00"):
        res = facts.remember(ctx, text, keywords=["jam", "buka"], tier="business", kind="stable")
        assert res.proposal_id
        ids.append(proposals.approve(ctx, res.proposal_id))
    old, keep = ids
    derived = facts.remember(
        ctx, "Rencana shift mengikuti jam buka", keywords=["shift"], derived_from=[old]
    ).fact_id
    assert derived is not None
    queued = facts.supersede(ctx, old, keep)
    assert queued.proposal_id
    proposals.approve(ctx, queued.proposal_id)
    assert _sources_changed(ctx, derived) is not None
    entry = [e for e in audit.entries(ctx) if e.op == "approve" and e.fact_id == keep][-1]
    audit.undo(ctx, entry.id)
    assert _sources_changed(ctx, derived) is None
