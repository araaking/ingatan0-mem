"""A one-character word names the subject of the word before it ("toko b", "gudang 2")."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from ingatan.ingest import ingest_path
from ingatan.scope import Context
from ingatan.search import core, recall

OTHERS = [
    "Rapat mingguan tim diadakan di kantor pusat",
    "Lampu gudang harus menyala sampai jam 22.00",
    "Pesanan grosir dibayar di muka 50 persen",
    "Stok kardus disimpan di rak belakang",
    "Karyawan baru dilatih di cabang utama",
    "Jam operasional toko 09.00-17.00 WIB",
    "Supplier gula aren berasal dari Banyumas",
]


def _notes(ctx: Context, tmp_path: Path) -> None:
    doc = tmp_path / "toko.md"
    doc.write_text(
        "# Toko A\n\n## Ongkir\n\nOngkir toko ke Bandung Rp 10.000 per kg.\n\n"
        "# Toko B\n\n## Ongkir\n\nOngkir toko ke Bandung Rp 20.000 per kg.\n",
        encoding="utf-8",
    )
    assert ingest_path(ctx, doc).created >= 2


def _first_note(ctx: Context, query: str) -> str:
    notes = recall(ctx, query, touch=False).notes
    assert notes
    return notes[0].heading


def test_the_note_of_the_named_shop_comes_first(ctx: Context, tmp_path: Path) -> None:
    _notes(ctx, tmp_path)
    assert _first_note(ctx, "ongkir toko b").startswith("Toko B")
    assert _first_note(ctx, "ongkir toko a").startswith("Toko A")


def test_the_fact_of_the_named_package_comes_first(ctx: Context, insert_fact: Any) -> None:
    for text in OTHERS:
        insert_fact(ctx.business, text=text)
    a = insert_fact(ctx.business, text="Harga paket A Rp 100.000 per bulan")
    b = insert_fact(ctx.business, text="Harga paket B Rp 120.000 per bulan")
    assert recall(ctx, "harga paket b", touch=False).facts[0].id == b
    assert recall(ctx, "harga paket a", touch=False).facts[0].id == a


def test_a_digit_qualifier_names_the_subject(ctx: Context, insert_fact: Any) -> None:
    for text in OTHERS:
        insert_fact(ctx.business, text=text)
    insert_fact(ctx.business, text="Stok gudang 3 tersisa 40 karung")
    two = insert_fact(ctx.business, text="Stok gudang 2 tersisa 15 karung")
    assert recall(ctx, "stok gudang 2", touch=False).facts[0].id == two


def test_a_lone_one_character_word_has_no_qualifier_and_behaves_as_before(
    ctx: Context, insert_fact: Any
) -> None:
    a = insert_fact(ctx.business, text="Harga paket A Rp 100.000 per bulan")
    b = insert_fact(ctx.business, text="Harga paket B Rp 120.000 per bulan")
    assert core._qualifier_phrases("b") == []  # pyright: ignore[reportPrivateUsage]
    assert core._qualifier_phrases("a b") == []  # pyright: ignore[reportPrivateUsage]
    assert core._qualifier_phrases("di b") == []  # pyright: ignore[reportPrivateUsage]
    pairs = core._qualifier_phrases("toko b toko c b toko b")  # pyright: ignore[reportPrivateUsage]
    assert pairs == ["toko b", "toko c"]
    # As today, the letter alone is matched as a word.
    assert [h.id for h in recall(ctx, "b", touch=False).facts] == [b]
    assert {h.id for h in recall(ctx, "a b", touch=False).facts} == {a, b}


def test_a_qualifier_that_no_fact_holds_changes_no_ranking(
    ctx: Context, insert_fact: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    for text in OTHERS:
        insert_fact(ctx.business, text=text)
    insert_fact(ctx.business, text="Harga paket A Rp 100.000 per bulan")
    insert_fact(ctx.business, text="Harga paket A Rp 90.000 per tahun")
    insert_fact(ctx.business, text="Pesanan b dikirim besok")
    with_phrase = [h.id for h in recall(ctx, "harga paket b", touch=False).facts]
    monkeypatch.setattr(core, "_qualifier_phrases", lambda query: [])
    without = [h.id for h in recall(ctx, "harga paket b", touch=False).facts]
    assert with_phrase == without
