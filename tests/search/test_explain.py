"""`recall(explain=True)`: per-signal ranking breakdown without changing default results."""

from __future__ import annotations

from collections.abc import Callable

from ingatan import search
from ingatan.scope import Context

InsertFact = Callable[..., str]

OLD = "Ongkir Surabaya: ongkir Rp 12.000 per kg."
NEW = (
    "Mulai bulan ini tarif kirim paket reguler ke kota Surabaya naik menjadi Rp 14.000 per kg, "
    "termasuk ongkir untuk pesanan yang sudah dibayar."
)


def test_explain_false_is_empty_and_identical(ctx: Context, insert_fact: InsertFact) -> None:
    insert_fact(ctx.business, text="Harga kopi susu Rp 9.000 per botol.", entities=["kopi susu"])
    insert_fact(ctx.business, text="Harga kopi susu Rp 8.500 per botol.", entities=["kopi susu"])
    plain = search.recall(ctx, "kopi susu", limit=2, touch=False)
    explained = search.recall(ctx, "kopi susu", limit=2, touch=False, explain=True)
    assert explained.explanations.keys() == {h.id for h in plain.facts}
    assert plain.explanations == {} and plain.dropped == {}
    assert [(h.id, h.score) for h in explained.facts] == [(h.id, h.score) for h in plain.facts]


def test_explain_records_signals_and_multipliers(ctx: Context, insert_fact: InsertFact) -> None:
    fid = insert_fact(
        ctx.business,
        text="Harga kopi susu Rp 9.000 per botol.",
        entities=["kopi susu"],
        pinned=1,
    )
    result = search.recall(ctx, "kopi susu", limit=2, touch=False, explain=True)
    detail = result.explanations[fid]
    assert detail.fact_id == fid
    assert detail.final_score > 0
    assert detail.signals["word"].rank == 1
    assert detail.signals["word"].weight == 1.0
    assert detail.signals["word"].rrf_delta == 1.0 / (60 + 1)
    assert detail.coverage_bonus > 0
    assert detail.role_boost > 0
    assert detail.freshness_factor == 1.0  # stable fact: no freshness change
    assert detail.overdue_factor == 1.0
    assert detail.usage_factor == 1.0  # never used


def test_explain_marks_the_newer_conflict_fact_reordered(
    ctx: Context, insert_fact: InsertFact
) -> None:
    old = insert_fact(ctx.business, text=OLD, kind="volatile", valid_from="2026-11-01T09:00:00Z")
    new = insert_fact(ctx.business, text=NEW, kind="volatile", valid_from="2026-11-03T09:00:00Z")
    ctx.business.execute(
        "INSERT INTO conflicts (fact_a, fact_b, created_at) VALUES (?, ?, 't')", (old, new)
    )
    result = search.recall(ctx, "ongkir surabaya", touch=False, explain=True)
    assert result.explanations[new].conflict_reordered is True
    assert result.explanations[old].conflict_reordered is False
    assert [h.id for h in result.facts] == [new, old]
