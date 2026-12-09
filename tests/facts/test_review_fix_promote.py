"""Promoting a private fact into a shared tier keeps its slot, basis and shared sources."""

from __future__ import annotations

from collections.abc import Callable

from ingatan import facts, proposals
from ingatan.scope import Context

MakeContext = Callable[..., Context]


def _row(ctx: Context, fact_id: str) -> dict[str, object]:
    row = ctx.business.execute("SELECT * FROM facts WHERE id = ?", (fact_id,)).fetchone()
    return dict(row)


def _sources(ctx: Context, fact_id: str) -> set[str]:
    rows = ctx.business.execute(
        "SELECT dst_id FROM edges WHERE src_id = ? AND relation = 'derived_from'", (fact_id,)
    ).fetchall()
    return {str(r["dst_id"]) for r in rows}


def _setup(ctx: Context) -> tuple[str, str, str, str]:
    shared_source = facts.remember(
        ctx, "Tarif kirim dasar Rp 10.000", keywords=["tarif"], tier="business", kind="stable"
    ).fact_id
    assert shared_source
    private_source = facts.remember(ctx, "Catatan pribadi soal tarif", keywords=["catatan"]).fact_id
    assert private_source
    old = facts.remember(
        ctx,
        "Tarif kirim Rp 12.000",
        keywords=["tarif"],
        tier="business",
        slot="tarif-kirim",
    ).fact_id
    assert old
    mine = facts.remember(
        ctx,
        "Tarif kirim Rp 15.000",
        keywords=["tarif", "kirim"],
        slot="tarif-kirim",
        derived_from=[shared_source, private_source],
    ).fact_id
    assert mine
    return shared_source, private_source, old, mine


def test_direct_promotion_carries_slot_basis_and_visible_sources(ctx: Context) -> None:
    shared_source, private_source, old, mine = _setup(ctx)
    result = facts.supersede(ctx, old, mine)
    assert result.closed
    promoted = _row(ctx, result.new_id)
    assert promoted["tier"] == "business"
    assert promoted["slot"] == "tarif-kirim"
    assert promoted["basis"] == "inferred"
    # The shared source is kept; the private one must not be cited by a shared fact.
    assert _sources(ctx, result.new_id) == {shared_source}
    assert private_source not in _sources(ctx, result.new_id)


def test_promotion_opens_a_pair_with_another_open_fact_of_the_slot(ctx: Context) -> None:
    _, _, old, mine = _setup(ctx)
    other = facts.remember(
        ctx, "Tarif kirim ekspres Rp 20.000", keywords=["ekspres"], tier="business"
    ).fact_id
    assert other
    ctx.business.execute("UPDATE facts SET slot = 'tarif-kirim' WHERE id = ?", (other,))
    ctx.business.commit()
    result = facts.supersede(ctx, old, mine)
    pairs = ctx.business.execute(
        "SELECT fact_a, fact_b FROM conflicts WHERE resolved_at IS NULL"
    ).fetchall()
    assert any({r["fact_a"], r["fact_b"]} == {result.new_id, other} for r in pairs)


def test_queued_promotion_carries_slot_basis_and_sources_through_approval(
    make_ctx: MakeContext,
) -> None:
    ctx = make_ctx(require_approval=True)
    shared_source = facts.remember(
        ctx, "Tarif kirim dasar Rp 10.000", keywords=["tarif"], tier="business", kind="stable"
    )
    assert shared_source.proposal_id
    shared_id = proposals.approve(ctx, shared_source.proposal_id)
    old_prop = facts.remember(
        ctx, "Tarif kirim Rp 12.000", keywords=["tarif"], tier="business", slot="tarif-kirim"
    )
    assert old_prop.proposal_id
    old = proposals.approve(ctx, old_prop.proposal_id)
    private_source = facts.remember(ctx, "Catatan pribadi soal tarif", keywords=["c"]).fact_id
    assert private_source
    mine = facts.remember(
        ctx,
        "Tarif kirim Rp 15.000",
        keywords=["tarif", "kirim"],
        slot="tarif-kirim",
        derived_from=[shared_id, private_source],
    ).fact_id
    assert mine
    queued = facts.supersede(ctx, old, mine)
    assert queued.proposal_id and not queued.closed
    payload = next(p for p in proposals.pending(ctx) if p.id == queued.proposal_id).payload
    assert payload["slot"] == "tarif-kirim"
    assert payload["basis"] == "inferred"
    assert payload["links"] == [{"to": shared_id, "relation": "derived_from"}]

    new_id = proposals.approve(ctx, queued.proposal_id)
    approved = _row(ctx, new_id)
    assert approved["slot"] == "tarif-kirim"
    assert approved["basis"] == "inferred"
    assert _sources(ctx, new_id) == {shared_id}
