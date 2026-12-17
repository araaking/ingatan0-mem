"""`recall(explain=True)`: per-signal ranking breakdown without changing default results."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest

from ingatan import search
from ingatan.scope import Context
from ingatan.search import core as search_core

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


def test_explain_exports_in_search_core_all() -> None:
    assert "RecallExplain" in search_core.__all__
    assert "SignalDetail" in search_core.__all__


def test_explain_equal_valid_from_does_not_mark_conflict_reordered(
    ctx: Context, insert_fact: InsertFact
) -> None:
    a = insert_fact(ctx.business, text=OLD, kind="volatile", valid_from="2026-11-01T09:00:00Z")
    b = insert_fact(ctx.business, text=NEW, kind="volatile", valid_from="2026-11-01T09:00:00Z")
    ctx.business.execute(
        "INSERT INTO conflicts (fact_a, fact_b, created_at) VALUES (?, ?, 't')", (a, b)
    )
    result = search.recall(ctx, "ongkir surabaya", touch=False, explain=True)
    assert result.explanations[a].conflict_reordered is False
    assert result.explanations[b].conflict_reordered is False


def test_explain_include_closed_does_not_falsely_mark_conflict_reordered(
    ctx: Context, insert_fact: InsertFact
) -> None:
    # Closed (expired) pair must not be marked reordered even when another open pair exists.
    expired_old = insert_fact(
        ctx.business,
        text=OLD,
        kind="volatile",
        valid_from="2026-11-01T09:00:00Z",
        valid_to="2026-11-02T00:00:00Z",
    )
    live_new = insert_fact(
        ctx.business,
        text=NEW,
        kind="volatile",
        valid_from="2026-11-03T09:00:00Z",
    )
    other_a = insert_fact(
        ctx.business,
        text="Ongkir surabaya via kargo laut Rp 9.000.",
        kind="volatile",
        valid_from="2026-11-01T08:00:00Z",
    )
    other_b = insert_fact(
        ctx.business,
        text="Ongkir surabaya via kargo laut naik menjadi Rp 10.000 per kg untuk kiriman.",
        kind="volatile",
        valid_from="2026-11-04T08:00:00Z",
    )
    ctx.business.execute(
        "INSERT INTO conflicts (fact_a, fact_b, created_at) VALUES (?, ?, 't')",
        (expired_old, live_new),
    )
    ctx.business.execute(
        "INSERT INTO conflicts (fact_a, fact_b, created_at) VALUES (?, ?, 't')",
        (other_a, other_b),
    )
    result = search.recall(ctx, "ongkir surabaya", include_closed=True, touch=False, explain=True)
    assert result.explanations[expired_old].conflict_reordered is False
    assert result.explanations[live_new].conflict_reordered is False


def test_explain_chain_move_marks_transitively_promoted_facts(
    ingatan_home: Any, insert_fact: InsertFact
) -> None:
    from ingatan.scope import Scope, open_context

    with open_context(Scope("tokoku", "claude-code", ingatan_home, mmr_lambda=1.0)) as ctx:
        oldest = insert_fact(
            ctx.business,
            text=OLD,
            kind="volatile",
            valid_from="2026-11-01T09:00:00Z",
        )
        newest = insert_fact(
            ctx.business,
            text="Ongkir ke Surabaya Rp 14.000 per kg paket reguler.",
            kind="volatile",
            valid_from="2026-11-03T09:00:00Z",
        )
        middle = insert_fact(
            ctx.business,
            text=NEW,
            kind="volatile",
            valid_from="2026-11-02T09:00:00Z",
        )
        # Without conflicts, score order puts `newest` ahead of `middle`.
        baseline = [h.id for h in search.recall(ctx, "ongkir surabaya", touch=False).facts]
        assert baseline.index(oldest) < baseline.index(newest) < baseline.index(middle)

        # Promoting `middle` ahead of `oldest` pushes `newest` behind `middle`, so pass 2 promotes
        # `newest` too: both `middle` and `newest` actually moved during the swap loop.
        ctx.business.execute(
            "INSERT INTO conflicts (fact_a, fact_b, created_at) VALUES (?, ?, 't')",
            (oldest, middle),
        )
        ctx.business.execute(
            "INSERT INTO conflicts (fact_a, fact_b, created_at) VALUES (?, ?, 't')",
            (middle, newest),
        )
        result = search.recall(ctx, "ongkir surabaya", touch=False, explain=True)
        assert [h.id for h in result.facts] == [newest, middle, oldest]
        assert result.explanations[newest].conflict_reordered is True
        assert result.explanations[middle].conflict_reordered is True
        assert result.explanations[oldest].conflict_reordered is False


def test_explain_score_math_has_no_duplicate_coverage_signal(
    ctx: Context, insert_fact: InsertFact, frozen_clock: Any
) -> None:
    fid = insert_fact(
        ctx.business,
        text="Harga kopi susu Rp 9.000 per botol.",
        entities=["kopi susu"],
        kind="volatile",
        pinned=1,
        valid_from="2026-11-05T09:00:00Z",
        review_after="2026-11-01T09:00:00Z",
        use_count=3,
        last_used="2026-11-10T09:00:00Z",
    )
    result = search.recall(ctx, "kopi susu", limit=2, touch=False, explain=True)
    detail = result.explanations[fid]
    assert "coverage" not in detail.signals
    assert detail.coverage_bonus > 0
    assert detail.role_boost > 0
    assert detail.freshness_factor != 1.0
    assert detail.overdue_factor < 1.0
    assert detail.usage_factor > 1.0
    base = (
        sum(s.rrf_delta for s in detail.signals.values())
        + detail.coverage_bonus
        + detail.role_boost
    )
    expected = base * detail.freshness_factor * detail.overdue_factor * detail.usage_factor
    assert detail.final_score == pytest.approx(expected, rel=1e-12, abs=1e-12)


def test_is_valid_sql_excludes_retracted_even_with_future_valid_to(
    ctx: Context, insert_fact: InsertFact, frozen_clock: Any
) -> None:
    good = insert_fact(ctx.business, text="Harga kopi susu Rp 9.000 per botol.")
    insert_fact(
        ctx.business,
        text="Harga kopi susu Rp 99.000 per botol.",
        valid_to="2999-01-01T00:00:00Z",
        retracted_at="2026-11-11T09:00:00Z",
    )
    hits = search.recall(ctx, "kopi susu", touch=False).facts
    assert [h.id for h in hits] == [good]
