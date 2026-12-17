"""Tests for P0.3: SKU/variant guard in similar_facts conflict detection."""

from __future__ import annotations

from ingatan import facts, search
from ingatan.scope import Context


def test_distinct_sku_and_variant_codes_are_not_flagged_as_conflicts(ctx: Context) -> None:
    cases = [
        (
            "Stok SKU-B101 di gudang utama tersisa 50 unit.",
            "Stok SKU-B102 di gudang utama tersisa 12 unit.",
            ["gudang"],
        ),
        (
            "Harga langganan paket-a1 bulanan Rp 100.000.",
            "Harga langganan paket-b2 bulanan Rp 250.000.",
            ["langganan"],
        ),
        (
            "Sensor tipe ASR1603 dipasang di ruang pendingin.",
            "Sensor tipe ASR1604 dipasang di ruang pendingin.",
            ["pendingin"],
        ),
        (
            "Berat bersih item_02 dalam kemasan adalah 200 gram.",
            "Berat bersih item_03 dalam kemasan adalah 350 gram.",
            ["kemasan"],
        ),
    ]
    for text_a, text_b, ents in cases:
        r1 = facts.remember(ctx, text_a, entities=ents, tier="business")
        r2 = facts.remember(ctx, text_b, entities=ents, tier="business")
        assert r1.fact_id and r2.fact_id
        assert r2.similar == []
        row_a = ctx.business.execute("SELECT * FROM facts WHERE id = ?", (r1.fact_id,)).fetchone()
        row_b = ctx.business.execute("SELECT * FROM facts WHERE id = ?", (r2.fact_id,)).fetchone()
        assert search.status_of(ctx, row_a) == "valid"
        assert search.status_of(ctx, row_b) == "valid"


def test_same_sku_with_changed_value_is_still_flagged_as_conflict(ctx: Context) -> None:
    r1 = facts.remember(
        ctx,
        "Stok SKU-B101 di gudang utama tersisa 50 unit.",
        entities=["gudang"],
        tier="business",
    )
    r2 = facts.remember(
        ctx,
        "Stok SKU-B101 di gudang utama tersisa 12 unit.",
        entities=["gudang"],
        tier="business",
    )
    assert r1.fact_id and r2.fact_id
    assert [s["id"] for s in r2.similar] == [r1.fact_id]

    hits = search.recall(ctx, "stok SKU-B101 gudang", touch=False).facts
    assert {h.id for h in hits} == {r1.fact_id, r2.fact_id}
    assert all("possible conflict" in h.status for h in hits)


def test_same_explicit_slot_still_conflicts_even_with_different_skus(ctx: Context) -> None:
    r1 = facts.remember(
        ctx,
        "Produk unggulan minggu ini adalah SKU-B101.",
        entities=["promo"],
        slot="promo:mingguan",
        tier="business",
    )
    r2 = facts.remember(
        ctx,
        "Produk unggulan minggu ini adalah SKU-B102.",
        entities=["promo"],
        slot="promo:mingguan",
        tier="business",
    )
    assert r1.fact_id and r2.fact_id
    assert any(s["id"] == r1.fact_id for s in r2.similar)
    row_b = ctx.business.execute("SELECT * FROM facts WHERE id = ?", (r2.fact_id,)).fetchone()
    assert "possible conflict" in search.status_of(ctx, row_b)


def test_currency_units_and_versions_are_not_treated_as_distinct_skus(ctx: Context) -> None:
    r1 = facts.remember(
        ctx,
        "Tarif kirim 15kg ke Surabaya adalah Rp18000 per dus.",
        entities=["surabaya"],
        tier="business",
    )
    r2 = facts.remember(
        ctx,
        "Tarif kirim 15kg ke Surabaya adalah Rp22000 per dus.",
        entities=["surabaya"],
        tier="business",
    )
    assert r1.fact_id and r2.fact_id
    assert [s["id"] for s in r2.similar] == [r1.fact_id]
