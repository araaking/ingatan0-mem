"""Tests for P1.1: `fact_entities` index, auto-entity extraction, and 2-hop bridge recall."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Callable
from datetime import datetime, timedelta, timezone
from pathlib import Path

from ingatan import db, facts, search, timeutil
from ingatan.facts.entities_auto import MAX_AUTO_ENTITIES, auto_extract_entities
from ingatan.scope import Context, Scope, open_context
from ingatan.search._cache import entity_doc_freqs
from ingatan.search.entity_graph import (
    BRIDGE_MAX_IN_POOL_TEXT_CHARS,
    ENTITY_BRIDGE_WEIGHT,
    SUPER_HUB_MIN_DF,
)

MakeContext = Callable[..., Context]


def test_two_hop_bridge_recall_id_and_en_zero_keyword_overlap(ctx: Context) -> None:
    # Indonesian 2-hop: query shares 0 words with hop-2 fact.
    id_hop1 = facts.remember(
        ctx,
        "Layanan pembayaran proyekku memakai gateway MidPay.",
        keywords=["pembayaran", "layanan", "gateway"],
        entities=["MidPay"],
        tier="business",
        kind="stable",
    ).fact_id
    id_hop2 = facts.remember(
        ctx,
        "Sandbox Budi memakai batas harian lima juta rupiah.",
        keywords=["sandbox", "batas", "limit"],
        entities=["MidPay", "Budi"],
        tier="business",
        kind="stable",
    ).fact_id
    assert id_hop1 and id_hop2

    res_id = search.recall(
        ctx, "Bagaimana layanan pembayaran proyekku bekerja?", limit=3, explain=True
    )
    top3_id = [h.id for h in res_id.facts[:3]]
    assert id_hop1 in top3_id
    assert id_hop2 in top3_id
    assert "entity_bridge" in res_id.explanations[id_hop2].signals

    # English 2-hop: query shares 0 words with hop-2 fact.
    en_hop1 = facts.remember(
        ctx,
        "Order billing service uses FastPay gateway.",
        keywords=["billing", "gateway", "order"],
        entities=["FastPay"],
        tier="business",
        kind="stable",
    ).fact_id
    en_hop2 = facts.remember(
        ctx,
        "HMAC webhooks rotate monthly in Bandung.",
        keywords=["webhook", "hmac", "rotation"],
        entities=["FastPay", "Bandung"],
        tier="business",
        kind="stable",
    ).fact_id
    assert en_hop1 and en_hop2

    res_en = search.recall(
        ctx, "How is the order billing gateway configured?", limit=3, explain=True
    )
    top3_en = [h.id for h in res_en.facts[:3]]
    assert en_hop1 in top3_en
    assert en_hop2 in top3_en
    assert "entity_bridge" in res_en.explanations[en_hop2].signals


def test_auto_entity_extraction_behavior_and_respects_explicit_empty(ctx: Context) -> None:
    # Lowercase / entity-free / currency / reduplication / day-only sentences return [].
    assert auto_extract_entities("Pengiriman paket kopi arabika jalur reguler kloter 0.") == []
    assert auto_extract_entities("Harga ongkir reguler sekarang Rp 12.000.") == []
    assert auto_extract_entities("Biaya paket A Rp 150.000 per bulan.") == []
    assert auto_extract_entities("Kurir tiba-tiba datang pagi hari di hari Senin.") == []

    # Dialogue prefixes stripped; Title-Case, CamelCase, acronyms, code idents, proper nouns kept.
    extracted = auto_extract_entities(
        "User: Saya pakai MidPay dan sync_report.py bersama CV Mitra Jaya di Bandung."
    )
    assert "MidPay" in extracted
    assert "sync_report.py" in extracted
    assert "CV Mitra Jaya" in extracted
    assert "Bandung" in extracted
    assert len(extracted) <= MAX_AUTO_ENTITIES

    # Capped at MAX_AUTO_ENTITIES.
    many = auto_extract_entities(
        "User: AlphaBeta GammaDelta EpsilonZeta ThetaIota KappaLambda MuNu XiOmicron PiRho."
    )
    assert len(many) == MAX_AUTO_ENTITIES

    # Omitting entities triggers auto-extraction; passing entities=[] keeps [].
    auto_id = facts.remember(
        ctx,
        "User: Kemarin aku mendaftar ke kelompok Pottery Guild.",
        keywords=["daftar", "kelompok"],
        tier="business",
    ).fact_id
    explicit_empty_id = facts.remember(
        ctx,
        "User: Kemarin aku ikut rapat Pottery Guild di studio.",
        keywords=["rapat", "studio"],
        entities=[],
        tier="business",
    ).fact_id
    assert auto_id and explicit_empty_id

    auto_row = ctx.business.execute(
        "SELECT seq, entities FROM facts WHERE id = ?", (auto_id,)
    ).fetchone()
    empty_row = ctx.business.execute(
        "SELECT seq, entities FROM facts WHERE id = ?", (explicit_empty_id,)
    ).fetchone()
    assert json.loads(str(auto_row["entities"])) == []
    assert json.loads(str(empty_row["entities"])) == []

    auto_ents = [
        r["entity_norm"]
        for r in ctx.business.execute(
            "SELECT entity_norm FROM fact_entities WHERE fact_seq = ?",
            (int(auto_row["seq"]),),
        ).fetchall()
    ]
    empty_ents = [
        r["entity_norm"]
        for r in ctx.business.execute(
            "SELECT entity_norm FROM fact_entities WHERE fact_seq = ?",
            (int(empty_row["seq"]),),
        ).fetchall()
    ]
    assert "pottery guild" in auto_ents
    assert empty_ents == []

    # 2-hop dialogue bridge works with omitted entities while keeping facts.entities == [].
    auto_hop2_id = facts.remember(
        ctx,
        "Assistant: Pertemuan rutin Pottery Guild berlangsung di studio Bandung.",
        keywords=["pertemuan", "studio", "bandung"],
        tier="business",
    ).fact_id
    assert auto_hop2_id
    res_auto = search.recall(
        ctx, "Kelompok apa yang baru saja didaftar oleh pengguna?", limit=3, explain=True
    )
    top3_auto = [h.id for h in res_auto.facts[:3]]
    assert auto_id in top3_auto
    assert auto_hop2_id in top3_auto
    assert "entity_bridge" in res_auto.explanations[auto_hop2_id].signals


def test_superhub_and_scope_name_entities_never_bridge(ctx: Context) -> None:
    # 1) High-frequency ratio super-hub (>= 35% of >= 10 docs).
    unrelated_ids: list[str] = []
    for idx in range(10):
        fid = facts.remember(
            ctx,
            f"Inventaris rak gudang nomor {idx} berisi kardus arsip.",
            keywords=["inventaris", "gudang"],
            entities=["umum"],
            tier="business",
            check_conflicts=False,
        ).fact_id
        assert fid
        unrelated_ids.append(fid)

    # 2) Scope names (business = "tokoku", agent = "claude-code") must never bridge even on 2 facts.
    biz_a = facts.remember(
        ctx,
        "Jadwal audit kasir dilakukan tiap akhir bulan.",
        keywords=["audit", "kasir"],
        entities=["tokoku", "umum"],
        tier="business",
        check_conflicts=False,
    ).fact_id
    biz_b = facts.remember(
        ctx,
        "Lampiran stiker kemasan berwarna hijau muda.",
        keywords=["stiker", "kemasan"],
        entities=["tokoku", "claude-code"],
        tier="business",
        check_conflicts=False,
    ).fact_id
    assert biz_a and biz_b

    res = search.recall(ctx, "jadwal audit kasir akhir bulan", limit=10)
    returned_ids = {h.id for h in res.facts}
    assert biz_a in returned_ids
    assert biz_b not in returned_ids
    assert returned_ids.isdisjoint(set(unrelated_ids))

    # 3) Absolute SUPER_HUB_MIN_DF (>= 50) blocks bridge even when ratio < 35% (e.g. 52 / 180).
    for idx in range(SUPER_HUB_MIN_DF + 2):
        facts.remember(
            ctx,
            f"Log sensor suhu ruang arsip ke-{idx} normal.",
            keywords=[f"sensor{idx}", "suhu"],
            entities=["arsip_hub"],
            tier="business",
            check_conflicts=False,
        )
    for idx in range(130):
        facts.remember(
            ctx,
            f"Nomor resi pengiriman paket domestik kode_{idx} selesai.",
            keywords=[f"resi{idx}", "paket"],
            entities=[f"kurir_{idx}"],
            tier="business",
            check_conflicts=False,
        )
    anchor_id = facts.remember(
        ctx,
        "Konfigurasi printer termal kasir memakai port USB0.",
        keywords=["printer", "termal", "usb0"],
        entities=["arsip_hub"],
        tier="business",
        check_conflicts=False,
    ).fact_id
    assert anchor_id
    res_abs = search.recall(ctx, "konfigurasi printer termal usb0", limit=10)
    assert [h.id for h in res_abs.facts] == [anchor_id]


def test_bridge_enforces_strict_agent_and_business_isolation(make_ctx: MakeContext) -> None:
    alice = make_ctx(agent="agent-a", business="tokoku")
    bob = make_ctx(agent="agent-b", business="tokoku")
    other_biz = make_ctx(agent="agent-a", business="toko-b")

    # Shared business seed for both agents, plus private tier='agent' hop-2 for agent-a only.
    seed_id = facts.remember(
        alice,
        "Layanan pengiriman utama toko memakai kurir KilatExpress.",
        keywords=["pengiriman", "kurir"],
        entities=["KilatExpress"],
        tier="business",
    ).fact_id
    alice_secret_id = facts.remember(
        alice,
        "Token rahasia sandbox alpha bernilai 998877.",
        keywords=["token", "sandbox"],
        entities=["KilatExpress"],
        tier="agent",
    ).fact_id
    other_biz_id = facts.remember(
        other_biz,
        "Gudang rahasia toko-b memakai kurir yang sama.",
        keywords=["gudang", "rahasia"],
        entities=["KilatExpress"],
        tier="business",
    ).fact_id
    assert seed_id and alice_secret_id and other_biz_id

    alice_res = search.recall(alice, "layanan pengiriman utama kurir", limit=5)
    assert {h.id for h in alice_res.facts} >= {seed_id, alice_secret_id}
    assert other_biz_id not in {h.id for h in alice_res.facts}

    bob_res = search.recall(bob, "layanan pengiriman utama kurir", limit=5)
    bob_ids = {h.id for h in bob_res.facts}
    assert seed_id in bob_ids
    assert alice_secret_id not in bob_ids
    assert other_biz_id not in bob_ids


def test_bridge_as_of_respects_validity_sql(ctx: Context, frozen_clock: object) -> None:
    t0 = datetime(2026, 10, 1, 9, 0, 0, tzinfo=timezone.utc)
    t1 = t0 + timedelta(days=5)
    t2 = t0 + timedelta(days=10)

    timeutil.set_now(t0)
    seed_id = facts.remember(
        ctx,
        "Aplikasi inventaris memakai database NebulaDB.",
        keywords=["inventaris", "database"],
        entities=["NebulaDB"],
        tier="business",
        kind="stable",
    ).fact_id
    old_hop2 = facts.remember(
        ctx,
        "Port klaster lama berada pada 7400.",
        keywords=["klaster", "port"],
        entities=["NebulaDB"],
        tier="business",
        kind="stable",
    ).fact_id
    assert seed_id and old_hop2

    timeutil.set_now(t1)
    new_hop2 = facts.remember(
        ctx,
        "Port klaster baru dipindah ke 8400.",
        keywords=["klaster", "port"],
        entities=["NebulaDB"],
        tier="business",
        kind="stable",
        check_conflicts=False,
    ).fact_id
    retracted_hop2 = facts.remember(
        ctx,
        "Port klaster darurat salah catat 9999.",
        keywords=["darurat", "port"],
        entities=["NebulaDB"],
        tier="business",
        kind="stable",
        check_conflicts=False,
    ).fact_id
    assert new_hop2 and retracted_hop2
    facts.supersede(ctx, old_hop2, new_hop2)
    facts.retract(ctx, retracted_hop2, "typo", by_user=True)

    timeutil.set_now(t2)
    future_hop2 = facts.remember(
        ctx,
        "Konfigurasi port klaster edisi Desember adalah 9400.",
        keywords=["konfigurasi", "port"],
        entities=["NebulaDB"],
        tier="business",
        kind="stable",
        valid_from="2026-12-01T00:00:00Z",
        check_conflicts=False,
    ).fact_id
    assert future_hop2

    # Current recall sees seed + new_hop2, never retracted, superseded, or future.
    now_res = search.recall(ctx, "database aplikasi inventaris", limit=10)
    now_ids = {h.id for h in now_res.facts}
    assert {seed_id, new_hop2} <= now_ids
    assert old_hop2 not in now_ids
    assert retracted_hop2 not in now_ids
    assert future_hop2 not in now_ids

    # Historical as_of between t0 and t1 sees old_hop2, never new_hop2 / retracted / future.
    as_of_res = search.recall(
        ctx,
        "database aplikasi inventaris",
        limit=10,
        as_of=timeutil.iso(t0 + timedelta(days=1)),
    )
    as_of_ids = {h.id for h in as_of_res.facts}
    assert {seed_id, old_hop2} <= as_of_ids
    assert new_hop2 not in as_of_ids
    assert retracted_hop2 not in as_of_ids
    assert future_hop2 not in as_of_ids


def test_migration_0023_backfills_triggers_sync_and_pre0023_fails_open(tmp_path: Path) -> None:
    # 1) Backfill + triggers on v22 -> v23 migration.
    db_path = tmp_path / "migrate_test.db"
    raw = sqlite3.connect(str(db_path), isolation_level=None)
    try:
        raw.row_factory = sqlite3.Row
        raw.execute("PRAGMA journal_mode = WAL")
        raw.execute("PRAGMA foreign_keys = ON")
        db.migrate(raw, migrations=db.load_migrations()[:22])
        assert raw.execute("PRAGMA user_version").fetchone()[0] == 22
        raw.execute(
            "INSERT INTO facts "
            "(id, text, entities, keywords, tier, agent, kind, valid_from, source, created_at) "
            "VALUES ('f_pre23000001', 'Pre-migration fact.', '[\"  MidPay \", \"Budi\"]', "
            "'[]', 'business', 'a', 'stable', '2026-01-01T00:00:00Z', '{}', '2026-01-01T00:00:00Z')"
        )
    finally:
        raw.close()

    conn = db.connect(db_path)
    try:
        assert conn.execute("PRAGMA user_version").fetchone()[0] == db.LATEST_VERSION >= 23
        rows = conn.execute("SELECT entity_norm FROM fact_entities ORDER BY entity_norm").fetchall()
        assert [r["entity_norm"] for r in rows] == ["budi", "midpay"]

        # Trigger on UPDATE OF entities.
        conn.execute("UPDATE facts SET entities = '[\"FastPay\"]' WHERE id = 'f_pre23000001'")
        rows_after_upd = conn.execute(
            "SELECT entity_norm FROM fact_entities ORDER BY entity_norm"
        ).fetchall()
        assert [r["entity_norm"] for r in rows_after_upd] == ["fastpay"]

        # Trigger on DELETE.
        conn.execute("DELETE FROM facts WHERE id = 'f_pre23000001'")
        assert conn.execute("SELECT count(*) FROM fact_entities").fetchone()[0] == 0
    finally:
        conn.close()

    # 2) Pre-0023 borrowed DB fails open cleanly for both entity_doc_freqs and recall().
    home_v18 = tmp_path / "v18-home"
    home_v18.mkdir()
    for name in ("tokoku.db", "global.db"):
        c = sqlite3.connect(str(home_v18 / name), isolation_level=None)
        try:
            c.row_factory = sqlite3.Row
            db.migrate(c, migrations=db.load_migrations()[:18])
            if name == "tokoku.db":
                c.execute(
                    "INSERT INTO facts "
                    "(id, text, entities, keywords, tier, agent, kind, valid_from, "
                    "source, created_at, text_key) "
                    "VALUES ('f_v18a', 'Layanan pembayaran memakai MidPay.', '[\"MidPay\"]', "
                    "'[\"pembayaran\"]', 'business', 'a', 'stable', '2026-01-01T00:00:00Z', "
                    "'{}', '2026-01-01T00:00:00Z', 'k1')"
                )
        finally:
            c.close()

    borrowed_ctx = open_context(Scope("tokoku", "a", home_v18), borrowed=True)
    try:
        assert entity_doc_freqs(borrowed_ctx) == {"midpay": 1}
        res = search.recall(borrowed_ctx, "layanan pembayaran", limit=5)
        assert [h.id for h in res.facts] == ["f_v18a"]
    finally:
        borrowed_ctx.close()


def test_small_store_universal_hub_never_bridges(ctx: Context) -> None:
    menu = facts.remember(
        ctx,
        "Crème brûlée di café disajikan dingin.",
        keywords=["creme", "brulee", "cafe"],
        entities=["toko-a"],
        tier="business",
    ).fact_id
    minuman = facts.remember(
        ctx,
        "Es teh manis tersedia sepanjang hari.",
        keywords=["minuman", "teh"],
        entities=["toko-a"],
        tier="business",
    ).fact_id
    jam = facts.remember(
        ctx,
        "Jam operasional buka pukul delapan pagi.",
        keywords=["jam", "operasional"],
        entities=["toko-a"],
        tier="business",
    ).fact_id
    assert menu and minuman and jam

    res = search.recall(ctx, "creme brulee di cafe", limit=5)
    assert [h.id for h in res.facts] == [menu]


def test_auto_extract_filters_dialogue_boilerplate_and_hyphen_adjectives() -> None:
    assert (
        auto_extract_entities(
            "Wow Joanna, this dairy-free and nerve-wracking cake from Last Friday was great! "
            "Bye Joanna."
        )
        == []
    )
    assert (
        auto_extract_entities(
            "Good Morning! Thank You for the self-discovery, well-known, long-term, "
            "part-time, and check-in notes."
        )
        == []
    )

    kept = auto_extract_entities(
        "Team at CV Mitra Jaya and Pottery Guild reviewed SKU-B101 in sync_report.py via MidPay."
    )
    for expected in ("CV Mitra Jaya", "Pottery Guild", "SKU-B101", "sync_report.py", "MidPay"):
        assert expected in kept


def test_bridge_skips_long_in_pool_transcripts_but_discovers_zero_overlap_hop2(
    ctx: Context,
) -> None:
    filler = " ".join(f"fillerword{i}" for i in range(200))
    assert len(filler) > BRIDGE_MAX_IN_POOL_TEXT_CHARS

    # Rank-1 seed sharing ProjectOrion (for zero-overlap hop-2) and SharedTag (with long_b).
    seed_id = facts.remember(
        ctx,
        "Deployment pipeline release checklist verification guide.",
        keywords=["deployment", "pipeline", "release", "checklist"],
        entities=["ProjectOrion", "SharedTag"],
        tier="business",
        kind="stable",
    ).fact_id
    # Long fact A: matches all 4 query terms, does NOT share SharedTag.
    long_a = facts.remember(
        ctx,
        f"Deployment pipeline release checklist audit archive. {filler}",
        keywords=["deployment", "pipeline", "release", "checklist"],
        entities=["OtherTag"],
        tier="business",
        kind="stable",
        check_conflicts=False,
    ).fact_id
    # Long fact B (> 1200 chars): matches fewer query terms, shares SharedTag with seed.
    long_b = facts.remember(
        ctx,
        f"Deployment notes from weekly sync. {filler}",
        keywords=["deployment"],
        entities=["SharedTag"],
        tier="business",
        kind="stable",
        check_conflicts=False,
    ).fact_id
    # Zero-lexical-overlap 2-hop fact reachable only via ProjectOrion.
    hop2_id = facts.remember(
        ctx,
        "Audit log retention runs every Sunday evening.",
        keywords=["audit", "retention", "sunday"],
        entities=["ProjectOrion"],
        tier="business",
        kind="stable",
        check_conflicts=False,
    ).fact_id
    assert seed_id and long_a and long_b and hop2_id

    res = search.recall(
        ctx,
        "deployment pipeline release checklist",
        limit=10,
        explain=True,
        touch=False,
    )
    ids = [h.id for h in res.facts]
    assert seed_id in ids
    assert long_a in ids
    assert long_b in ids
    assert hop2_id in ids

    # Long already-in-pool fact B is NOT boosted by entity_bridge and stays behind long_a.
    assert ids.index(long_a) < ids.index(long_b)
    assert "entity_bridge" not in res.explanations[long_b].signals

    # Zero-overlap 2-hop fact STILL gets full ENTITY_BRIDGE_WEIGHT discovery.
    bridge_sig = res.explanations[hop2_id].signals["entity_bridge"]
    assert bridge_sig.weight == ENTITY_BRIDGE_WEIGHT


def test_bridge_does_not_resurrect_gate_rejected_long_fact_with_zombie_scores(
    ctx: Context,
) -> None:
    # Populate >= 8 facts (MIN_CORPUS_FOR_TAIL_GATE) so tail_ratio / noise gates engage.
    for idx in range(8):
        facts.remember(
            ctx,
            f"Unrelated warehouse archive log entry number {idx}.",
            keywords=[f"archive{idx}", "warehouse"],
            entities=[f"ArchiveEnt{idx}"],
            tier="business",
            kind="stable",
            check_conflicts=False,
        )

    seed_id = facts.remember(
        ctx,
        "Deployment pipeline release checklist verification guide.",
        keywords=["deployment", "pipeline", "release", "checklist"],
        entities=["SharedBridgeHub"],
        tier="business",
        kind="stable",
    ).fact_id
    # Long transcript (> 1200 chars) with only a weak single-term match ("release") so it
    # enters the pre-gate pool with word/tri scores, fails tail_ratio, and shares
    # SharedBridgeHub with seed_id. It must NOT be resurrected by entity_bridge.
    long_filler = " ".join(f"unrelatednoise{i}" for i in range(220))
    assert len(long_filler) > BRIDGE_MAX_IN_POOL_TEXT_CHARS
    rejected_long_id = facts.remember(
        ctx,
        f"Release {long_filler}",
        keywords=["unrelated"],
        entities=["SharedBridgeHub"],
        tier="business",
        kind="stable",
        check_conflicts=False,
    ).fact_id
    assert seed_id and rejected_long_id

    res = search.recall(
        ctx,
        "deployment pipeline release checklist",
        limit=10,
        explain=True,
        touch=False,
    )
    returned_ids = {h.id for h in res.facts}
    assert seed_id in returned_ids
    assert rejected_long_id not in returned_ids
    assert res.dropped.get(rejected_long_id) in {"noise_gate", "tail_ratio"}
