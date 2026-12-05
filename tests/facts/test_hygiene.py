"""Memory hygiene: orphan metadata, overdue facts, tombstones, and gc."""

from __future__ import annotations

from collections.abc import Callable

from ingatan import audit, facts
from ingatan.scope import Context

MakeContext = Callable[..., Context]


def test_inspect_hygiene_counts_the_clutter(ctx: Context) -> None:
    saved = facts.remember(ctx, "Harga kopi susu Rp 9.000", tier="business", keywords=["harga"])
    assert saved.fact_id is not None
    overdue = facts.remember(
        ctx,
        "Stok kopi menipis",
        tier="business",
        kind="volatile",
        review_after="2026-01-01T09:00:00Z",
        keywords=["stok"],
    )
    assert overdue.fact_id is not None
    facts.retract(ctx, saved.fact_id, "Salah ketik dari daftar harga lama", by_user=True)
    report = facts.inspect_hygiene(ctx)
    assert report.overdue_facts >= 1
    assert report.retracted_tombstones == 1
    assert report.orphan_edges == 0
    assert report.orphan_conflicts == 0


def test_global_forget_leaves_orphans_in_the_other_business(make_ctx: MakeContext) -> None:
    toko_a = make_ctx(business="toko-a")
    toko_b = make_ctx(business="toko-b")
    whole = facts.remember(
        toko_a, "Gudang utama toko.", tier="global", entities=["gudang"], keywords=["gudang"]
    )
    assert whole.fact_id is not None
    part = facts.remember(toko_a, "Rak gula ada di gudang utama.", tier="global", keywords=["rak"])
    assert part.fact_id is not None
    facts.link_facts(toko_a, part.fact_id, whole.fact_id, relation="part_of")
    facts.forget(toko_b, whole.fact_id, by_user=True)

    report = facts.inspect_hygiene(toko_a)
    assert report.orphan_edges >= 1
    counts_before = (
        toko_a.business.execute("SELECT count(*) FROM facts").fetchone()[0],
        len(audit.entries(toko_a)),
    )
    collected = facts.collect_garbage(toko_a, dry_run=False)
    assert collected.removed_edges >= 1
    after = facts.inspect_hygiene(toko_a)
    assert after.orphan_edges == 0
    assert (
        toko_a.business.execute("SELECT count(*) FROM facts").fetchone()[0],
        len(audit.entries(toko_a)),
    ) == counts_before


def test_collect_garbage_dry_run_removes_nothing(
    make_ctx: MakeContext,
) -> None:
    ctx = make_ctx(business="toko-a")
    other = make_ctx(business="toko-b")
    whole = facts.remember(ctx, "Gudang utama toko.", tier="global", entities=["gudang"])
    assert whole.fact_id is not None
    part = facts.remember(ctx, "Rak gula ada di gudang utama.", tier="global")
    assert part.fact_id is not None
    facts.link_facts(ctx, part.fact_id, whole.fact_id, relation="part_of")
    facts.forget(other, whole.fact_id, by_user=True)
    preview = facts.collect_garbage(ctx, dry_run=True)
    assert preview.removed_edges >= 1
    assert facts.inspect_hygiene(ctx).orphan_edges == preview.removed_edges
