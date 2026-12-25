"""G2 dedupe + contested block."""

from __future__ import annotations

import pytest

from ingatan import facts, search
from ingatan.mcp.formatters import _recall_text
from ingatan.search.assemble import dedupe_hits


def test_exact_duplicate_collapses_to_also_matched(ctx) -> None:
    a = facts.remember(
        ctx,
        "Stok kopi habis dan perlu belanja ulang.",
        keywords=["stok"],
        entities=["kopi", "stok"],
        tier="business",
    ).fact_id
    b = facts.remember(
        ctx,
        "Stok kopi habis dan perlu belanja ulang.",
        keywords=["stok"],
        entities=["kopi", "stok"],
        tier="business",
        dedup=False,
    ).fact_id
    assert a and b
    result = search.recall(ctx, "stok kopi habis", touch=False)
    plan_hits = tuple(result.facts)
    kept, dups = dedupe_hits(plan_hits)
    assert len(kept) == 1 and len(dups) == 1
    # Ranking untouched: the kept one is still first.
    assert kept[0].id == result.facts[0].id


def test_twins_different_entities_stay(ctx) -> None:
    facts.remember(
        ctx,
        "Paket dikirim memakai ekspedisi reguler.",
        keywords=["paket"],
        entities=["paket A"],
        tier="business",
    )
    facts.remember(
        ctx,
        "Paket dikirim memakai ekspedisi reguler.",
        keywords=["paket"],
        entities=["paket B"],
        tier="business",
    )
    result = search.recall(ctx, "paket dikirim ekspedisi", touch=False)
    kept, dups = dedupe_hits(tuple(result.facts))
    assert len(kept) == 2 and dups == ()


@pytest.mark.parametrize(
    ("one", "other", "query"),
    [
        ("Stok gula 5 kg", "Stok gula 8 kg", "stok gula"),
        ("Harga kopi di toko A naik", "Harga kopi di toko B naik", "harga kopi toko"),
        (
            "Diskon member 5% berlaku semua cabang",
            "Diskon member 8% berlaku semua cabang",
            "diskon",
        ),
        (
            "Jangan deploy hari Jumat ke server produksi",
            "Boleh deploy hari Jumat ke server produksi",
            "deploy hari jumat",
        ),
        (
            "The staging database runs on Postgres 16 in the Singapore region",
            "The production database runs on Postgres 16 in the Singapore region",
            "database region",
        ),
    ],
)
@pytest.mark.parametrize("compact", [False, True])
def test_facts_that_differ_in_one_word_are_both_shown(ctx, one, other, query, compact) -> None:
    for text in (one, other):
        assert facts.remember(ctx, text, tier="business").fact_id
    text = _recall_text(query, search.recall(ctx, query, touch=False), False, compact=compact)
    assert one in text and other in text
    assert "also matched" not in text


def test_a_repeat_with_another_status_is_shown(ctx) -> None:
    text = "Gudang utama ada di Bandung."
    first = facts.remember(ctx, text, tier="business", kind="stable").fact_id
    second = facts.remember(ctx, text, tier="business", dedup=False, kind="stable").fact_id
    assert first and second
    facts.retract(ctx, first, "salah catat")
    hits = tuple(search.recall(ctx, "gudang utama", include_closed=True, touch=False).facts)
    assert {h.status for h in hits} == {"valid", "retracted"}
    assert dedupe_hits(hits) == (hits, ())


def test_contested_block_in_mcp_text(ctx) -> None:
    facts.remember(
        ctx, "Supplier Budi kirim Senin.", keywords=["supplier"], entities=["Budi"], tier="business"
    )
    facts.remember(
        ctx,
        "Supplier Budi kirim Selasa.",
        keywords=["supplier"],
        entities=["Budi"],
        tier="business",
    )
    result = search.recall(ctx, "supplier Budi", touch=False)
    text = _recall_text("supplier Budi", result, False)
    assert "[CONTESTED CLAIMS — VERIFY PROVENANCE]" in text
    assert "abstain when evidence is missing" in text
