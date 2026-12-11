"""G2 dedupe + contested block."""

from __future__ import annotations

from ingatan import facts, search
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


def test_contested_block_in_mcp_text(ctx) -> None:
    from ingatan.mcp.server import _recall_text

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
