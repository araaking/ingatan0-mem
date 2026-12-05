"""Write-path fixes: same text under other entities, retract siblings, far review dates,
redaction notice, and settling a conflict without certifying the fact."""

from __future__ import annotations

from typing import Any

import pytest

from ingatan import audit, facts, search
from ingatan.errors import ValidationError
from ingatan.facts import review
from ingatan.scope import Context

TEXT = "Gudang tutup setiap hari Minggu"


def row(ctx: Context, fact_id: str) -> Any:
    return ctx.business.execute("SELECT * FROM facts WHERE id = ?", (fact_id,)).fetchone()


# ---- A2 ------------------------------------------------------------------------------


def test_same_text_with_other_entities_is_saved_and_paired_with_its_twin(ctx: Context) -> None:
    first = facts.remember(ctx, TEXT, entities=["gudang"])
    assert first.fact_id is not None

    second = facts.remember(ctx, TEXT)

    assert second.fact_id is not None and second.fact_id != first.fact_id
    assert second.similar[0]["id"] == first.fact_id
    assert f"word for word the same statement as {first.fact_id}" in second.message
    pair = ctx.business.execute("SELECT fact_a, fact_b FROM conflicts WHERE resolved_at IS NULL")
    assert {(r["fact_a"], r["fact_b"]) for r in pair} == {(second.fact_id, first.fact_id)}
    hits = {h.id: h.status for h in search.recall(ctx, "gudang tutup", touch=False).facts}
    assert "possible conflict" in hits[first.fact_id]
    assert "possible conflict" in hits[second.fact_id]


def test_twin_is_not_paired_without_conflict_check_or_when_linked(ctx: Context) -> None:
    first = facts.remember(ctx, TEXT, entities=["gudang"]).fact_id
    assert first is not None
    quiet = facts.remember(ctx, TEXT, check_conflicts=False)
    assert quiet.fact_id is not None and quiet.similar == []

    other = "Toko libur setiap hari Selasa"
    a = facts.remember(ctx, other, entities=["toko"]).fact_id
    assert a is not None
    linked = facts.remember(ctx, other, related_to=[a])
    assert linked.fact_id is not None
    assert all(s["id"] != a for s in linked.similar)


def test_a_linked_twin_is_skipped_and_the_next_unlinked_twin_is_reported(ctx: Context) -> None:
    text = "Toko libur setiap hari Rabu"
    t1 = facts.remember(ctx, text, entities=["toko"]).fact_id
    t2 = facts.remember(ctx, text, entities=["libur"]).fact_id
    assert t1 and t2

    new = facts.remember(ctx, text, related_to=[t2])

    assert new.fact_id is not None
    assert [s["id"] for s in new.similar][:1] == [t1]
    assert t2 not in [s["id"] for s in new.similar]
    pairs = ctx.business.execute(
        "SELECT fact_a, fact_b FROM conflicts WHERE resolved_at IS NULL AND fact_a = ?",
        (new.fact_id,),
    ).fetchall()
    assert {r["fact_b"] for r in pairs} == {t1}


# ---- A3 ------------------------------------------------------------------------------


def test_retract_names_open_same_text_siblings_and_leaves_them_open(ctx: Context) -> None:
    f1 = facts.remember(ctx, TEXT, entities=["gudang"]).fact_id
    f2 = facts.remember(ctx, TEXT).fact_id
    assert f1 and f2

    result = facts.retract(ctx, f1, "salah catat")

    assert "1 other open fact(s) state the same" in result.message and f2 in result.message
    assert row(ctx, f2)["retracted_at"] is None and row(ctx, f2)["valid_to"] is None


def test_retract_without_siblings_says_nothing_extra(ctx: Context) -> None:
    f1 = facts.remember(ctx, TEXT, entities=["gudang"]).fact_id
    assert f1
    assert "other open" not in facts.retract(ctx, f1, "salah catat").message


# ---- A4 ------------------------------------------------------------------------------


def test_far_future_review_after_is_refused_with_the_limit(ctx: Context) -> None:
    with pytest.raises(ValidationError, match="36500"):
        facts.remember(ctx, TEXT, review_after="9999-12-31")


def test_confirm_and_repeat_do_not_overflow_on_a_huge_stored_interval(
    ctx: Context, frozen_clock: Any
) -> None:
    fact_id = facts.remember(ctx, TEXT, entities=["gudang"]).fact_id
    assert fact_id
    ctx.business.execute("UPDATE facts SET review_interval_days = 3000000 WHERE id = ?", (fact_id,))
    frozen_clock.advance(days=2)

    facts.confirm(ctx, fact_id, "dicek lagi")
    repeated = facts.remember(ctx, TEXT, entities=["gudang"])

    assert repeated.fact_id == fact_id and "refreshed" in repeated.message
    assert row(ctx, fact_id)["review_after"] is not None


# ---- A5 ------------------------------------------------------------------------------


def test_remember_says_when_part_of_the_text_was_redacted(ctx: Context) -> None:
    secret = "sk-ant-api03-" + "a1B2c3D4" * 5
    result = facts.remember(ctx, f"Kunci API toko: {secret}")
    assert result.fact_id is not None
    assert "stored as [redacted]" in result.message
    assert secret not in result.message


def test_a_plain_text_has_no_redaction_note(ctx: Context) -> None:
    assert "redacted" not in facts.remember(ctx, TEXT).message


# ---- A7 ------------------------------------------------------------------------------


def _two_stale_rivals(ctx: Context) -> tuple[str, str, Any]:
    a = facts.remember(ctx, "Tarif kurir JNE Rp 12.000", entities=["JNE"]).fact_id
    b = facts.remember(ctx, "Tarif kurir JNE Rp 15.000", entities=["JNE"]).fact_id
    assert a and b
    for fact_id in (a, b):
        ctx.business.execute(
            "UPDATE facts SET review_after = '2020-01-01T00:00:00Z' WHERE id = ?", (fact_id,)
        )
    (pair,) = review.open_pairs(ctx)
    return a, b, pair


def test_dismissing_a_pair_does_not_certify_the_fact(ctx: Context) -> None:
    a, b, pair = _two_stale_rivals(ctx)

    review.resolve_pair(ctx, pair, "dismiss")

    assert review.open_pairs(ctx) == []
    for fact_id in (a, b):
        assert row(ctx, fact_id)["review_after"] == "2020-01-01T00:00:00Z"
    hits = {h.id: h.status for h in search.recall(ctx, "tarif kurir", touch=False).facts}
    assert all("check first" in s for s in hits.values())

    entry = next(e for e in audit.entries(ctx) if e.op == "confirm")
    audit.undo(ctx, entry.id)
    assert [p.id for p in review.open_pairs(ctx)] == [pair.id]
    assert row(ctx, pair.newer_id)["review_after"] == "2020-01-01T00:00:00Z"


def test_keep_both_is_a_full_confirmation(ctx: Context) -> None:
    _, _, pair = _two_stale_rivals(ctx)

    review.resolve_pair(ctx, pair, "keep_both")

    assert review.open_pairs(ctx) == []
    newer = row(ctx, pair.newer_id)
    assert newer["review_after"] > "2026-"  # the date moved out
    hits = {h.id: h.status for h in search.recall(ctx, "tarif kurir", touch=False).facts}
    assert "check first" not in hits[pair.newer_id]

    audit.undo(ctx, next(e for e in audit.entries(ctx) if e.op == "link").id)
    audit.undo(ctx, next(e for e in audit.entries(ctx) if e.op == "confirm").id)
    assert [p.id for p in review.open_pairs(ctx)] == [pair.id]
    assert row(ctx, pair.newer_id)["review_after"] == "2020-01-01T00:00:00Z"
