"""Stemmer false roots (C5) and the same date with and without a year (C4)."""

from __future__ import annotations

from typing import Any

from ingatan.scope import Context
from ingatan.search import recall, similar_facts, stem_id
from ingatan.search.stopwords import distinct_dated_snapshots, extract_date_markers


def test_ordinal_and_possessive_lookalikes_give_no_false_root() -> None:
    assert "nama" not in stem_id.candidates("pertama")
    assert "tama" not in stem_id.candidates("pertama")
    assert "kete" not in stem_id.candidates("ketemu")


def test_real_inflections_still_stem() -> None:
    assert "kirim" in stem_id.candidates("dikirim")
    assert "ngirim" in stem_id.candidates("pengiriman")
    assert "kirim" in stem_id.candidates("pengiriman")
    assert "rumah" in stem_id.candidates("rumahku")


def test_recall_does_not_return_lookalike_roots(ctx: Context, insert_fact: Any) -> None:
    insert_fact(ctx.business, text="Nama pemilik: Budi")
    insert_fact(ctx.business, text="Ketentuan retur maksimal 7 hari")
    assert recall(ctx, "pesanan pertama", touch=False).facts == []
    assert recall(ctx, "ketemu", touch=False).facts == []


def test_a_date_with_a_year_also_reads_without_one() -> None:
    assert extract_date_markers("Update stok 28 Nov 2026") >= {"28/11/2026", "28/11"}
    assert extract_date_markers("Nov 28, 2026") >= {"28/11/2026", "28/11"}
    assert not distinct_dated_snapshots(
        "Update stok 28 Nov: gula 20 karung", "Update stok 28 Nov 2026: gula 5 karung"
    )
    assert distinct_dated_snapshots(
        "Update stok 28 Nov: gula 20 karung", "Update stok 12 Nov 2026: gula 5 karung"
    )


def test_same_day_with_and_without_a_year_is_a_possible_conflict(
    ctx: Context, insert_fact: Any
) -> None:
    old = insert_fact(
        ctx.business, text="Update stok 28 Nov: gula 20 karung", entities=["gula"], kind="volatile"
    )
    found = similar_facts(ctx, "Update stok 28 Nov 2026: gula 5 karung", ["gula"], [])
    assert [h.id for h in found] == [old]
