"""Recall: an inflection-only hit in a long query (C2), alias phrases (C3), NFC queries (C7)."""

from __future__ import annotations

import unicodedata
from typing import Any

from ingatan.scope import Context
from ingatan.search import add_alias, recall

FILLER = [
    "Rapat mingguan tim diadakan on-site di kantor pusat",
    "Lampu gudang harus on sampai jam 22.00",
    "Mode hemat listrik on tiap akhir pekan",
    "Pesanan grosir dibayar di muka 50 persen",
    "Stok kardus disimpan di rak belakang",
    "Karyawan baru dilatih di cabang utama",
    "Jam operasional toko 09.00-17.00 WIB",
    "Supplier gula aren berasal dari Banyumas",
    "Promo akhir tahun berlaku untuk member",
    "Laporan penjualan dikirim tiap Senin pagi ke pemilik",
]


def _store(ctx: Context, insert_fact: Any, *extra: str) -> dict[str, str]:
    return {text: str(insert_fact(ctx.business, text=text)) for text in (*FILLER, *extra)}


def test_an_inflection_only_hit_survives_a_three_word_query(ctx: Context, insert_fact: Any) -> None:
    ids = _store(ctx, insert_fact, "Pengiriman tiap hari jam 15.00", "Kurir langganan: JNE")
    target = ids["Pengiriman tiap hari jam 15.00"]
    assert target in [h.id for h in recall(ctx, "kapan dikirim", touch=False).facts]
    result = recall(ctx, "kapan paket dikirim kurir", touch=False)
    assert target in [h.id for h in result.facts]


def test_an_alias_with_a_common_word_does_not_pull_in_unrelated_facts(
    ctx: Context, insert_fact: Any
) -> None:
    # Ten filler facts hold "di"; none of them may come back for the alias "cod".
    _store(ctx, insert_fact, "Pembayaran COD hanya untuk wilayah Jabodetabek")
    add_alias(ctx, "cod", "bayar di tempat")
    texts = [h.text for h in recall(ctx, "cod", touch=False).facts]
    assert texts == ["Pembayaran COD hanya untuk wilayah Jabodetabek"]


def test_alias_long_form_with_on_matches_as_a_phrase(ctx: Context, insert_fact: Any) -> None:
    _store(ctx, insert_fact, "ROAS kampanye iklan Desember ditargetkan 4x")
    add_alias(ctx, "roas", "return on ad spend")
    texts = [h.text for h in recall(ctx, "roas", touch=False).facts]
    assert texts == ["ROAS kampanye iklan Desember ditargetkan 4x"]


def test_an_alias_phrase_in_a_fact_is_found_from_the_short_form(
    ctx: Context, insert_fact: Any
) -> None:
    _store(ctx, insert_fact, "Metode bayar di tempat khusus Jabodetabek")
    add_alias(ctx, "cod", "bayar di tempat")
    texts = [h.text for h in recall(ctx, "cod", touch=False).facts]
    assert texts == ["Metode bayar di tempat khusus Jabodetabek"]


def test_a_decomposed_query_finds_the_same_as_the_composed_one(
    ctx: Context, insert_fact: Any
) -> None:
    insert_fact(ctx.business, text="Template résumé karyawan baru")
    nfc = unicodedata.normalize("NFC", "résumé")
    nfd = unicodedata.normalize("NFD", "résumé")
    assert nfd != nfc
    found = [h.id for h in recall(ctx, nfc, touch=False).facts]
    assert found
    assert [h.id for h in recall(ctx, nfd, touch=False).facts] == found
