"""Tests for P1.2: smart-seed session-aware MMR diversity and long-identifier guard."""

from __future__ import annotations

import time
from pathlib import Path

import pytest

from ingatan import facts, search
from ingatan.scope import Context, EmbeddingConfig, Scope, open_context, resolve_scope
from ingatan.search import embed as embed_store
from ingatan.search.lexical import _Candidate
from ingatan.search.mmr import (
    MMR_CROSS_SESSION_JACC_FLOOR,
    MMR_LAMBDA,
    MMR_MAX_RERANK,
    SMART_SEED_FLOOR_RATIO,
    SMART_SEED_HIGH_RATIO,
    apply_long_identifier_eligibility,
    has_long_identifier,
    select_mmr,
)


def test_mmr_session_diversity_brings_second_session_into_top3(ingatan_home: Path) -> None:
    # Seed 5 non-conflicting facts in session s1 and 1 relevant fact in session s2.
    scope_mmr = Scope("tokoku", "asisten", ingatan_home, mmr_lambda=MMR_LAMBDA)
    with open_context(scope_mmr) as ctx:
        s1_texts = (
            "Prosedur backup server harian mencatat log proses di partisi arsip.",
            "Prosedur backup server harian mengompresi arsip sebelum transfer jauh.",
            "Prosedur backup server harian memverifikasi checksum seluruh berkas salinan.",
            "Prosedur backup server harian mengirim ringkasan status ke kanal admin.",
            "Prosedur backup server harian membersihkan berkas sementara usai selesai.",
        )
        s1_ids: list[str] = []
        for text in s1_texts:
            res = facts.remember(
                ctx,
                text,
                keywords=["prosedur", "backup", "server", "harian"],
                entities=["tokoku"],
                tier="business",
                source={"session": "s1"},
            )
            assert res.fact_id
            s1_ids.append(res.fact_id)

        s2_res = facts.remember(
            ctx,
            "Audit prosedur backup server harian diverifikasi tim keamanan eksternal.",
            keywords=["audit", "backup"],
            entities=["keamanan"],
            tier="business",
            source={"session": "s2"},
        )
        assert s2_res.fact_id

        # With MMR (0.78), s2 enters top-3.
        hits_mmr = search.recall(ctx, "prosedur backup server harian", limit=6, touch=False).facts
        top3_mmr = [h.id for h in hits_mmr[:3]]
        assert s2_res.fact_id in top3_mmr, f"Expected s2 in top-3, got {top3_mmr}"

    # Without MMR (mmr_lambda=1.0), all 5 s1 facts crowd s2 out to rank #6.
    scope_no_mmr = Scope("tokoku", "asisten", ingatan_home, mmr_lambda=1.0)
    with open_context(scope_no_mmr) as ctx_no:
        hits_plain = search.recall(
            ctx_no, "prosedur backup server harian", limit=6, touch=False
        ).facts
        ids_plain = [h.id for h in hits_plain]
        assert ids_plain.index(s2_res.fact_id) == 5
        assert set(ids_plain[:5]) == set(s1_ids)


def test_smart_seed_floor_ratio_blocks_low_score_cross_session_fact(ctx: Context) -> None:
    fid_a = facts.remember(
        ctx,
        "Jadwal pengiriman paket reguler setiap pagi.",
        tier="business",
        source={"session": "s1"},
    ).fact_id
    fid_b = facts.remember(
        ctx,
        "Jadwal pengiriman paket ekspres setiap sore.",
        tier="business",
        source={"session": "s1"},
    ).fact_id
    fid_low = facts.remember(
        ctx,
        "Catatan arsip lama gudang cadangan.",
        tier="business",
        source={"session": "s2"},
    ).fact_id
    assert fid_a and fid_b and fid_low

    rows = {
        r["id"]: _Candidate(r, ctx.business)
        for r in ctx.business.execute("SELECT * FROM facts").fetchall()
    }
    ordered = [fid_a, fid_b, fid_low]
    # fid_b >= SMART_SEED_HIGH_RATIO (0.80) and fid_low < SMART_SEED_FLOOR_RATIO (0.55).
    scores = {
        fid_a: 1.0,
        fid_b: SMART_SEED_HIGH_RATIO + 0.05,
        fid_low: SMART_SEED_FLOOR_RATIO - 0.02,
    }

    picked = select_mmr(ordered, rows, scores, limit=2, mmr_lambda=0.45)
    assert picked == [fid_a, fid_b]


def test_mmr_conflict_pair_exemption_keeps_both_in_top2(ctx: Context) -> None:
    f1 = facts.remember(
        ctx,
        "Harga paket pengiriman reguler ke Bandung Rp 15.000 per kg.",
        entities=["Bandung"],
        tier="business",
        source={"session": "s1"},
    ).fact_id
    f2 = facts.remember(
        ctx,
        "Harga paket pengiriman reguler ke Bandung Rp 18.000 per kg.",
        entities=["Bandung"],
        tier="business",
        source={"session": "s1"},
    ).fact_id
    f3 = facts.remember(
        ctx,
        "Layanan pengiriman ke kota Bandung tersedia setiap hari kerja.",
        entities=["kota"],
        tier="business",
        source={"session": "s2"},
    ).fact_id
    assert f1 and f2 and f3

    hits = search.recall(ctx, "harga paket pengiriman reguler Bandung", limit=2, touch=False).facts
    assert {h.id for h in hits} == {f1, f2}


def test_mmr_does_not_treat_none_sessions_as_same_session(ctx: Context) -> None:
    f1 = facts.remember(ctx, "Server utama memakai Ubuntu LTS.", tier="business").fact_id
    f2 = facts.remember(ctx, "Database produksi memakai PostgreSQL.", tier="business").fact_id
    f3 = facts.remember(ctx, "Cache antrean memakai Redis.", tier="business").fact_id
    assert f1 and f2 and f3

    rows = {
        r["id"]: _Candidate(r, ctx.business)
        for r in ctx.business.execute("SELECT * FROM facts").fetchall()
    }
    ordered = [f1, f2, f3]
    scores = {f1: 1.0, f2: 0.90, f3: 0.85}
    assert select_mmr(ordered, rows, scores, limit=3, mmr_lambda=0.78) == [f1, f2, f3]


def test_long_identifier_detection_and_eligibility_guard(
    ingatan_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert "ERR_4092" in has_long_identifier("Penyebab error ERR_4092 saat sinkronisasi")
    assert "sync_report.py" in has_long_identifier("Di mana fungsi utama sync_report.py?")
    assert "src/db/init.py" in has_long_identifier("Cek skema di src/db/init.py")
    assert "SKU-B101" in has_long_identifier("Stok SKU-B101 sekarang")
    assert has_long_identifier("harga kopi susu hari ini") == []

    # Unit check on apply_long_identifier_eligibility
    scope = Scope(
        "tokoku",
        "asisten",
        ingatan_home,
        embeddings=EmbeddingConfig(provider="local", model="fake-mmr"),
    )
    # Deterministic fake embeddings giving high similarity to semantic distractor.
    monkeypatch.setattr(
        embed_store,
        "embed_text",
        lambda cfg, text, is_query=False: (
            [1.0, 0.0, 0.0, 0.0]
            if ("ERR_4092" in text and "query:" in text.lower())
            or "gangguan umum" in text.lower()
            or "sync_report.py" in text.lower()
            else [0.5, 0.866, 0.0, 0.0]
        ),
    )

    with open_context(scope) as ctx:
        exact_id = facts.remember(
            ctx,
            "Kode ERR_4092 menandakan timeout koneksi ke gudang pusat.",
            keywords=["error", "timeout"],
            tier="business",
        ).fact_id
        sem_id = facts.remember(
            ctx,
            "Penanganan gangguan umum jaringan dilakukan dengan restart modem.",
            keywords=["jaringan", "modem"],
            tier="business",
        ).fact_id
        assert exact_id and sem_id

        rows = {
            r["id"]: _Candidate(r, ctx.business)
            for r in ctx.business.execute("SELECT * FROM facts").fetchall()
        }
        reordered = apply_long_identifier_eligibility(
            [sem_id, exact_id],
            rows,
            {sem_id: 0.9, exact_id: 0.5},
            query="Apa arti ERR_4092?",
            semantic_only_ids={sem_id},
        )
        assert reordered == [exact_id, sem_id]

        # End-to-end recall: exact ERR_4092 match beats semantic-only hit.
        hits = search.recall(ctx, "Apa arti ERR_4092?", limit=2, touch=False).facts
        assert hits[0].id == exact_id

        # Also test sync_report.py identifier via recall.
        script_id = facts.remember(
            ctx,
            "Skrip sync_report.py berjalan setiap jam 06:00 WIB.",
            keywords=["jadwal", "skrip"],
            tier="business",
        ).fact_id
        assert script_id
        hits_py = search.recall(ctx, "Kapan sync_report.py berjalan?", limit=2, touch=False).facts
        assert hits_py[0].id == script_id


def test_scope_parses_and_clamps_recall_mmr_lambda_and_expand_neighbors(
    tmp_path: Path, ingatan_home: Path
) -> None:
    proj = tmp_path / "proj"
    proj.mkdir()
    (proj / ".ingatan.toml").write_text(
        'business = "tokoku"\nagent = "asisten"\n'
        "[recall]\nmmr_lambda = 1.5\nexpand_neighbors = false\n",
        encoding="utf-8",
    )
    scope = resolve_scope(proj, env={"INGATAN_HOME": str(ingatan_home)})
    assert scope.mmr_lambda == 1.0
    assert scope.expand_neighbors is False

    (proj / ".ingatan.toml").write_text(
        'business = "tokoku"\nagent = "asisten"\n[recall]\nmmr_lambda = -0.5\n',
        encoding="utf-8",
    )
    scope_low = resolve_scope(proj, env={"INGATAN_HOME": str(ingatan_home)})
    assert scope_low.mmr_lambda == 0.0
    assert scope_low.expand_neighbors is True


def test_mmr_protects_cross_session_topic_overlap_and_diversifies_near_duplicates(
    ctx: Context,
) -> None:
    assert MMR_CROSS_SESSION_JACC_FLOOR == 0.45

    # 1) Cross-session moderate overlap (~0.30 Jaccard < 0.45) does NOT penalize f_topic.
    f1 = facts.remember(
        ctx,
        "alpha beta gamma delta epsilon zeta eta theta iota",
        tier="business",
        source={"session": "s1"},
        check_conflicts=False,
    ).fact_id
    # Shares 4/13 tokens with f1 -> Jaccard ~ 0.308 (< 0.45).
    f_topic = facts.remember(
        ctx,
        "alpha beta gamma delta kappa lambda mu nu xi",
        tier="business",
        source={"session": "s2"},
        check_conflicts=False,
    ).fact_id
    # Completely disjoint fact in s3, slightly lower base score than f_topic.
    f_other = facts.remember(
        ctx,
        "omicron pi rho sigma tau upsilon phi chi psi",
        tier="business",
        source={"session": "s3"},
        check_conflicts=False,
    ).fact_id
    # Near-duplicate cross-session fact (8/10 shared -> Jaccard = 0.80 >= 0.70).
    f_dup = facts.remember(
        ctx,
        "alpha beta gamma delta epsilon zeta eta theta omega",
        tier="business",
        source={"session": "s4"},
        check_conflicts=False,
    ).fact_id
    assert f1 and f_topic and f_other and f_dup

    rows = {
        r["id"]: _Candidate(r, ctx.business)
        for r in ctx.business.execute("SELECT * FROM facts").fetchall()
    }

    # With moderate cross-session overlap protected, f_topic stays ahead of f_other.
    picked_topic = select_mmr(
        [f1, f_topic, f_other],
        rows,
        {f1: 1.0, f_topic: 0.90, f_other: 0.87},
        limit=3,
        mmr_lambda=MMR_LAMBDA,
    )
    assert picked_topic == [f1, f_topic, f_other]

    # Near-duplicate cross-session fact (jacc >= 0.70) IS penalized below f_other.
    picked_dup = select_mmr(
        [f1, f_dup, f_other],
        rows,
        {f1: 1.0, f_dup: 0.90, f_other: 0.87},
        limit=3,
        mmr_lambda=MMR_LAMBDA,
    )
    assert picked_dup == [f1, f_other, f_dup]


def test_mmr_limit_50_preserves_tail_order_and_is_fast(ctx: Context) -> None:
    padding = " ".join(f"padword{i}" for i in range(600))
    assert len(padding) > 5000

    fids: list[str] = []
    scores: dict[str, float] = {}
    for idx in range(50):
        # First 20 alternate sessions with distinct vocab; all 50 are > 5,000 chars.
        text = f"topic{idx} unique{idx} session{idx % 5} {padding}"
        fid = facts.remember(
            ctx,
            text,
            tier="business",
            source={"session": f"sess-{idx % 5}"},
            check_conflicts=False,
        ).fact_id
        assert fid
        fids.append(fid)
        scores[fid] = 1.0 - idx * 0.01

    rows = {
        r["id"]: _Candidate(r, ctx.business)
        for r in ctx.business.execute("SELECT * FROM facts").fetchall()
    }

    t0 = time.perf_counter()
    picked = select_mmr(fids, rows, scores, limit=50, mmr_lambda=MMR_LAMBDA)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    assert len(picked) == 50
    head_set = set(picked[:MMR_MAX_RERANK])
    expected_tail = [fid for fid in fids if fid not in head_set]
    assert picked[MMR_MAX_RERANK:] == expected_tail
    assert elapsed_ms < 50.0, f"select_mmr took {elapsed_ms:.2f} ms (expected < 50 ms)"


def test_mmr_preserves_high_score_multi_turn_evidence_over_weak_distractors(
    ctx: Context,
) -> None:
    assert MMR_MAX_RERANK == 5
    assert SMART_SEED_HIGH_RATIO == 0.70
    assert SMART_SEED_FLOOR_RATIO == 0.62

    gold_specs = [
        ("gold-s1", 1.00, "Pembelian proyek pertama tercatat 4 unit perangkat jaringan."),
        ("gold-s1", 0.96, "Pembelian proyek kedua tercatat 3 unit server cadangan."),
        ("gold-s1", 0.94, "Pembelian proyek ketiga tercatat 2 unit switch rak."),
        ("gold-s1", 0.88, "Pembelian proyek keempat tercatat 5 unit kabel serat."),
        ("gold-s2", 0.84, "Ringkasan pembelian proyek cabang berjumlah 6 unit router."),
        ("gold-s1", 0.78, "Pembelian proyek kelima tercatat 1 unit panel daya."),
    ]
    distractor_specs = [
        ("dist-s3", 0.52, "Catatan jadwal piket kebersihan gudang timur."),
        ("dist-s4", 0.50, "Daftar menu rapat mingguan divisi administrasi."),
        ("dist-s5", 0.48, "Arsip kunjungan tamu kantor bulan lalu."),
        ("dist-s6", 0.46, "Pengumuman pemeliharaan pendingin ruangan lantai dua."),
        ("dist-s7", 0.45, "Notulen diskusi pengadaan alat tulis kantor."),
    ]

    gold_ids: list[str] = []
    distractor_ids: list[str] = []
    sessions_by_id: dict[str, str] = {}
    scores: dict[str, float] = {}

    for sess, score, text in gold_specs:
        fid = facts.remember(
            ctx,
            text,
            tier="business",
            source={"session": sess},
            check_conflicts=False,
        ).fact_id
        assert fid
        gold_ids.append(fid)
        sessions_by_id[fid] = sess
        scores[fid] = score

    for sess, score, text in distractor_specs:
        fid = facts.remember(
            ctx,
            text,
            tier="business",
            source={"session": sess},
            check_conflicts=False,
        ).fact_id
        assert fid
        distractor_ids.append(fid)
        sessions_by_id[fid] = sess
        scores[fid] = score

    ordered = sorted([*gold_ids, *distractor_ids], key=lambda fid: scores[fid], reverse=True)
    rows = {
        r["id"]: _Candidate(r, ctx.business)
        for r in ctx.business.execute("SELECT * FROM facts").fetchall()
    }

    picked = select_mmr(ordered, rows, scores, limit=len(ordered), mmr_lambda=MMR_LAMBDA)

    top5_sessions = {sessions_by_id[fid] for fid in picked[:5]}
    assert {"gold-s1", "gold-s2"}.issubset(top5_sessions)
    assert set(picked[:6]) == set(gold_ids)
    assert set(picked[6:]) == set(distractor_ids)
    assert picked[6:] == distractor_ids
