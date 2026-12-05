"""`similar_facts` without entities and without an embedding model (lexical fallback)."""

from __future__ import annotations

from typing import Any

from ingatan.scope import Context
from ingatan.search import similar_facts, similar_facts_after_seq


def _add(ctx: Context, insert_fact: Any, text: str, **fields: Any) -> str:
    return str(insert_fact(ctx.business, text=text, kind="volatile", **fields))


def test_same_statement_with_a_changed_figure_is_flagged_without_entities(
    ctx: Context, insert_fact: Any
) -> None:
    old = _add(ctx, insert_fact, "Harga paket A Rp 100.000 per bulan")
    _add(ctx, insert_fact, "Stok kardus disimpan di rak belakang gudang")
    found = similar_facts(ctx, "Harga paket A Rp 120.000 per bulan", [], [])
    assert [h.id for h in found] == [old]


def test_the_delta_check_agrees_with_the_main_check(ctx: Context, insert_fact: Any) -> None:
    old = _add(ctx, insert_fact, "Harga paket A Rp 100.000 per bulan")
    new_text = "Harga paket A Rp 120.000 per bulan"
    delta = similar_facts_after_seq(
        ctx, new_text, [], [], min_seq_by_conn=dict.fromkeys(ctx.connections(), 0)
    )
    assert [h.id for h in delta] == [old]
    seen = {
        conn: conn.execute("SELECT coalesce(max(seq), 0) FROM facts").fetchone()[0]
        for conn in ctx.connections()
    }
    after = similar_facts_after_seq(ctx, new_text, [], [], min_seq_by_conn=seen)
    assert after == []


def test_a_different_subject_is_not_flagged(ctx: Context, insert_fact: Any) -> None:
    # Judgement call: "paket A" and "paket B" differ by one content token, which is a
    # different subject, so the near-total overlap rule is not met and nothing is flagged.
    _add(ctx, insert_fact, "Harga paket A Rp 100.000 per bulan")
    assert similar_facts(ctx, "Harga paket B Rp 120.000 per bulan", [], []) == []


def test_shared_words_without_figures_are_not_flagged(ctx: Context, insert_fact: Any) -> None:
    _add(ctx, insert_fact, "Pengiriman paket dilakukan kurir langganan setiap pagi")
    text = "Pengiriman paket dilakukan kurir langganan setiap sore"
    assert similar_facts(ctx, text, [], []) == []


def test_the_same_figure_on_both_sides_is_not_flagged(ctx: Context, insert_fact: Any) -> None:
    _add(ctx, insert_fact, "Harga paket A Rp 100.000 per bulan")
    text = "Harga paket A Rp 100.000 per bulan sudah termasuk pajak"
    assert similar_facts(ctx, text, [], []) == []


def test_dated_snapshots_are_not_flagged(ctx: Context, insert_fact: Any) -> None:
    _add(ctx, insert_fact, "Update stok 12 Nov: gula 20 karung")
    assert similar_facts(ctx, "Update stok 28 Nov: gula 5 karung", [], []) == []


def test_different_resources_are_not_flagged(ctx: Context, insert_fact: Any) -> None:
    sheet_a = "1AbCdEfGhIjKlMnOpQrStUvWxYz0123456789"
    sheet_b = "9ZyXwVuTsRqPoNmLkJiHgFeDcBa9876543210"
    _add(ctx, insert_fact, f"Laporan penjualan bulanan di sheet {sheet_a} total 100")
    text = f"Laporan penjualan bulanan di sheet {sheet_b} total 120"
    assert similar_facts(ctx, text, [], []) == []
