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


def test_export_filters_cross_agent_private_and_orphan_edge_ids(make_ctx: MakeContext) -> None:
    agent_a = make_ctx(agent="agent-a", business="toko-a")
    agent_b = make_ctx(agent="agent-b", business="toko-a")

    shared = facts.remember(agent_b, "Gudang utama di Jalan Mawar.", tier="business").fact_id
    private_b = facts.remember(agent_b, "Catatan rahasia agent-b.", tier="agent").fact_id
    assert shared is not None and private_b is not None
    facts.link_facts(agent_b, shared, private_b, relation="related_to")
    # Also inject a dangling/orphan edge row pointing to a non-existent fact ID.
    agent_b.business.execute(
        "INSERT INTO edges (src_id, dst_id, relation, created_at) VALUES (?, ?, 'part_of', 't')",
        (shared, "f_dead00000000"),
    )

    exported_a = {r["id"]: r for r in facts.export_facts(agent_a)}
    assert shared in exported_a
    assert exported_a[shared]["related_to"] == []
    assert exported_a[shared]["part_of"] == []

    exported_b = {r["id"]: r for r in facts.export_facts(agent_b)}
    assert exported_b[shared]["related_to"] == [private_b]
    assert exported_b[shared]["part_of"] == []


def test_export_includes_global_fact_edges_from_business_db(ctx: Context) -> None:
    whole = facts.remember(ctx, "Standar penulisan API.", tier="global", entities=["api"]).fact_id
    part = facts.remember(ctx, "Endpoint selalu kembalikan JSON.", tier="global").fact_id
    assert whole is not None and part is not None
    facts.link_facts(ctx, part, whole, relation="part_of")

    exported = {r["id"]: r for r in facts.export_facts(ctx, tiers=["global"])}
    assert exported[part]["part_of"] == [whole]


def test_export_include_closed_adds_valid_to_and_superseded_by_and_marks_scheduled(
    make_ctx: MakeContext,
) -> None:
    ctx = make_ctx()
    old_id = facts.remember(ctx, "Jam buka 08.00.", tier="business").fact_id
    new_id = facts.remember(ctx, "Jam buka 09.00.", tier="business").fact_id
    assert old_id is not None and new_id is not None
    facts.supersede(ctx, old_id, new_id)

    scheduled = facts.remember(
        ctx, "Promo bulan depan.", tier="business", valid_from="2099-01-01"
    ).fact_id
    assert scheduled is not None

    default_by_id = {r["id"]: r for r in facts.export_facts(ctx)}
    assert old_id not in default_by_id
    assert default_by_id[scheduled]["status"] == "scheduled"

    with_closed = {r["id"]: r for r in facts.export_facts(ctx, include_closed=True)}
    assert with_closed[old_id]["status"] == "superseded"
    assert with_closed[old_id]["superseded_by"] == new_id
    assert with_closed[old_id]["valid_to"] is not None
