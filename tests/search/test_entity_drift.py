"""Tests for F10: entity name drift hints."""

from __future__ import annotations

import pytest

from ingatan import facts, search
from ingatan.scope import Context
from ingatan.search.entities import normalize_entity


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Pak Budi", "budi"),
        ("Bapak Budi", "budi"),
        ("Bu Sari", "sari"),
        ("Ibu Sari", "sari"),
        ("Mr. Santoso", "santoso"),
        ("Mrs Santoso", "santoso"),
        ("PT. Nusantara_Cargo", "pt nusantara cargo"),
    ],
)
def test_normalize_entity_honorific_table(raw: str, expected: str) -> None:
    assert normalize_entity(raw) == expected


def test_honorific_drift_hints_without_rewriting(ctx: Context) -> None:
    for i in range(3):
        facts.remember(
            ctx,
            f"Pesanan #{i} untuk Pak Budi dikirim setiap Senin.",
            keywords=["pesanan", "kirim"],
            entities=["Pak Budi"],
            tier="business",
            check_conflicts=False,
        )

    res = facts.remember(
        ctx,
        "Bapak Budi meminta faktur dikirim lewat email.",
        keywords=["faktur", "email"],
        entities=["Bapak Budi"],
        tier="business",
    )
    assert res.fact_id is not None
    assert len(res.entity_hints) == 1
    assert "entity 'Bapak Budi' looks like 'Pak Budi', which 3 facts use." in res.entity_hints[0]
    assert "Use that spelling if it is the same." in res.message

    # Nothing was rewritten automatically.
    row = ctx.business.execute("SELECT entities FROM facts WHERE id = ?", (res.fact_id,)).fetchone()
    assert "Bapak Budi" in row["entities"]


def test_short_and_low_variety_names_give_no_fuzzy_hint(ctx: Context) -> None:
    facts.remember(
        ctx, "Gudang AAAA penuh.", keywords=["gudang"], entities=["AAAA"], tier="business"
    )
    facts.remember(ctx, "Kode abcd aktif.", keywords=["kode"], entities=["abcd"], tier="business")
    facts.remember(ctx, "Paket X1 tersedia.", keywords=["paket"], entities=["X1"], tier="business")

    # Short or low-variety names that are not exact normalized matches produce no hint.
    r1 = facts.remember(
        ctx, "Gudang AAAB penuh.", keywords=["gudang"], entities=["AAAB"], tier="business"
    )
    r2 = facts.remember(
        ctx, "Kode abce aktif.", keywords=["kode"], entities=["abce"], tier="business"
    )
    r3 = facts.remember(
        ctx, "Paket X2 tersedia.", keywords=["paket"], entities=["X2"], tier="business"
    )
    assert r1.entity_hints == ()
    assert r2.entity_hints == ()
    assert r3.entity_hints == ()


def test_long_varied_typo_triggers_fuzzy_hint_and_alias_suppresses_it(ctx: Context) -> None:
    facts.remember(
        ctx,
        "Pemasok Koperasi Gayo mengirim biji arabika setiap bulan.",
        keywords=["pemasok", "arabika"],
        entities=["Koperasi Gayo Nusantara"],
        tier="business",
    )
    # Minor spelling drift on a long, varied name triggers trigram Jaccard >= 0.85.
    r_hint = facts.remember(
        ctx,
        "Kontrak Koperasi Gayo Nusantar berlaku 1 tahun.",
        keywords=["kontrak"],
        entities=["Koperasi Gayo Nusantar"],
        tier="business",
    )
    assert len(r_hint.entity_hints) == 1
    assert "Koperasi Gayo Nusantara" in r_hint.entity_hints[0]

    # Once aliased in the glossary, the hint is suppressed.
    search.add_alias(ctx, "Koperasi Gayo Nusantar", "Koperasi Gayo Nusantara")
    r_suppressed = facts.remember(
        ctx,
        "Tagihan Koperasi Gayo Nusantar jatuh tempo tanggal 10.",
        keywords=["tagihan"],
        entities=["Koperasi Gayo Nusantar"],
        tier="business",
    )
    assert r_suppressed.entity_hints == ()
