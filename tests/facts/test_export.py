"""Portable filtered export that preserves retracted tombstones."""

from __future__ import annotations

from collections.abc import Callable

from ingatan import facts
from ingatan.scope import Context

MakeContext = Callable[..., Context]


def test_export_respects_agent_and_business_isolation(make_ctx: MakeContext) -> None:
    mine = make_ctx(agent="claude-code", business="toko-a")
    other_agent = make_ctx(agent="hermes", business="toko-a")
    other_business = make_ctx(agent="claude-code", business="toko-b")
    visible = facts.remember(mine, "Gudang utama di Jalan Mawar.", tier="business")
    private = facts.remember(mine, "Catatan pribadi saya.", tier="agent")
    theirs = facts.remember(other_agent, "Rahasia sesi lain.", tier="agent")
    foreign = facts.remember(other_business, "Fakta toko lain.", tier="business")
    assert all(r.fact_id is not None for r in (visible, private, theirs, foreign))

    exported = facts.export_facts(mine)
    texts = {rec["text"] for rec in exported}
    assert "Gudang utama di Jalan Mawar." in texts
    assert "Catatan pribadi saya." in texts
    assert "Rahasia sesi lain." not in texts
    assert "Fakta toko lain." not in texts


def test_export_preserves_retracted_tombstones_and_excludes_forgotten_facts(
    make_ctx: MakeContext,
) -> None:
    ctx = make_ctx()
    wrong = facts.remember(ctx, "Harga kopi susu Rp 9.000", tier="business", keywords=["harga"])
    assert wrong.fact_id is not None
    facts.retract(ctx, wrong.fact_id, "Salah ketik", by_user=True)
    forgotten = facts.remember(ctx, "Uji coba sekali saja", tier="business")
    assert forgotten.fact_id is not None
    facts.forget(ctx, forgotten.fact_id, by_user=True)

    exported = facts.export_facts(ctx)
    by_text = {rec["text"]: rec for rec in exported}
    assert by_text["Harga kopi susu Rp 9.000"]["status"] == "retracted"
    assert by_text["Harga kopi susu Rp 9.000"]["retract_reason"] == "Salah ketik"
    assert "Uji coba sekali saja" not in by_text
    for record in exported:
        assert "seq" not in record and "text_key" not in record


def test_export_filters_and_includes_retracted_by_default(ctx: Context) -> None:
    facts.remember(ctx, "Aturan toko.", tier="business", keywords=["aturan"])
    facts.remember(ctx, "Skema isi pesan.", tier="global", keywords=["skema"])
    wrong = facts.remember(ctx, "Salah alamat gudang.", tier="business", keywords=["gudang"])
    assert wrong.fact_id is not None
    facts.retract(ctx, wrong.fact_id, "Pindah gedung", by_user=True)

    assert {r["tier"] for r in facts.export_facts(ctx, tiers=["global"])} == {"global"}
    assert {r["status"] for r in facts.export_facts(ctx, include_retracted=False)} == {"open"}
    assert {r["category"] for r in facts.export_facts(ctx, categories=["rule"])} == set()
    assert facts.export_facts(ctx, entities=["idak-ada"]) == []
