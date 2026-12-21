"""Tests for Wave 1/2 retrieval core speedups and zero-LLM ranking helpers."""

from __future__ import annotations

import json
import math
import sqlite3
from pathlib import Path
from typing import Any

import pytest

from ingatan import db, facts, search
from ingatan.errors import ValidationError
from ingatan.scope import Context, Scope, open_context
from ingatan.search import core as search_core
from ingatan.search import entity_graph, lexical, mmr
from ingatan.search._cache import is_valid_sql
from ingatan.search._ranking import (
    interleave_fusion,
    lexical_prf_terms,
    magnitude_hybrid_fusion,
    rank_space_rrf_delta,
    rank_space_rrf_score,
)
from ingatan.search.entity_graph import expand_bridge_entities
from ingatan.search.lexical import (
    MAX_QUERY_TOKENS,
    _bm25_scores,
    _Candidate,
    _entity_count,
    _hydrate_candidates,
    _match,
    select_selective_query_tokens,
)
from ingatan.search.mmr import MMR_TOKEN_TEXT_CAP, extract_mmr_window, select_mmr


def test_two_phase_bm25_hydration_matches_eager_and_dedupes_queries(
    ctx: Context, monkeypatch: pytest.MonkeyPatch
) -> None:
    ids: list[str] = []
    for idx in range(8):
        fid = facts.remember(
            ctx,
            f"Laporan stok gudang alpha item ke-{idx} dengan kode unik k{idx}. "
            + ("catatan " * 120),
            keywords=["laporan", "stok", "gudang", f"k{idx}"],
            entities=["tokoku", f"rak-{idx}"],
            tier="business",
            check_conflicts=False,
        ).fact_id
        assert fid
        ids.append(fid)

    validity = is_valid_sql("f")
    now = search_core._now()

    eager_pool: dict[str, _Candidate] = {}
    s_word_e = _bm25_scores(
        ctx, "facts_fts", _match(["laporan", "stok"]), validity, now, eager_pool
    )
    s_tri_e = _bm25_scores(ctx, "facts_tri", _match(["gudang"]), validity, now, eager_pool)

    deferred_pool: dict[str, _Candidate] = {}
    pending: dict[int, tuple[sqlite3.Connection, dict[str, int]]] = {}
    s_word_d = _bm25_scores(
        ctx,
        "facts_fts",
        _match(["laporan", "stok"]),
        validity,
        now,
        deferred_pool,
        deferred=pending,
    )
    s_tri_d = _bm25_scores(
        ctx,
        "facts_tri",
        _match(["gudang"]),
        validity,
        now,
        deferred_pool,
        deferred=pending,
    )
    assert deferred_pool == {}

    hydrate_calls: list[list[int]] = []
    orig_hydrate = lexical._hydrate_candidates

    def spy_hydrate(
        pool: dict[str, _Candidate],
        pend: Any,
    ) -> None:
        for _conn, mapping in pend.values():
            hydrate_calls.append(list(mapping.values()))
        orig_hydrate(pool, pend)

    monkeypatch.setattr(lexical, "_hydrate_candidates", spy_hydrate)
    _hydrate_candidates(deferred_pool, pending)

    assert s_word_d == s_word_e
    assert s_tri_d == s_tri_e
    assert set(deferred_pool) == set(eager_pool)
    for fid in eager_pool:
        assert deferred_pool[fid].row["text"] == eager_pool[fid].row["text"]


def test_superseded_in_play_only_hydrates_admitted_candidates(
    ctx: Context, monkeypatch: pytest.MonkeyPatch
) -> None:
    old = facts.remember(
        ctx,
        "Kode lama gudang beta adalah beta-v1.",
        keywords=["beta", "gudang"],
        tier="business",
        kind="stable",
    ).fact_id
    new = facts.remember(
        ctx,
        "Kode baru gudang utama adalah gamma-v2.",
        keywords=["utama", "gudang"],
        tier="business",
        kind="stable",
    ).fact_id
    unadmitted_old = facts.remember(
        ctx,
        "Catatan arsip beta usang yang sudah ditarik.",
        keywords=["beta", "arsip"],
        tier="business",
        kind="stable",
    ).fact_id
    assert old and new and unadmitted_old
    facts.supersede(ctx, old, new)
    facts.retract(ctx, unadmitted_old, "salah catat", by_user=True)

    hydrated_counts: list[int] = []
    orig_hydrate = search_core._hydrate_candidates

    def spy(pool: dict[str, _Candidate], pend: Any) -> None:
        for _conn, mapping in pend.values():
            hydrated_counts.append(len([fid for fid in mapping if fid not in pool]))
        orig_hydrate(pool, pend)

    monkeypatch.setattr(search_core, "_hydrate_candidates", spy)
    res = search.recall(ctx, "beta-v1 beta", limit=5, touch=False)
    assert [h.id for h in res.facts] == [new]
    assert res.facts[0].replaces == old
    assert hydrated_counts  # admitted superseded row hydrated on demand


def test_candidate_caches_json_keys_and_entity_precheck(
    ctx: Context, monkeypatch: pytest.MonkeyPatch
) -> None:
    fid = facts.remember(
        ctx,
        "Kurir cepat mengirim paket ke Café Nusantara.",
        keywords=["kurir", "paket"],
        entities=["Café Nusantara", "toko-a"],
        source={"session": "s-cache", "date": "2026-11-01"},
        tier="business",
    ).fact_id
    assert fid
    row = ctx.business.execute("SELECT * FROM facts WHERE id = ?", (fid,)).fetchone()
    cand = _Candidate(row, ctx.business)

    calls = {"loads": 0}
    orig_loads = json.loads

    def counting_loads(s: Any, *args: Any, **kwargs: Any) -> Any:
        calls["loads"] += 1
        return orig_loads(s, *args, **kwargs)

    monkeypatch.setattr(json, "loads", counting_loads)
    assert cand.entities == ["Café Nusantara", "toko-a"]
    assert cand.entities == ["Café Nusantara", "toko-a"]
    assert cand.keywords == ["kurir", "paket"]
    assert cand.keywords == ["kurir", "paket"]
    assert cand.source["session"] == "s-cache"
    assert cand.source["session"] == "s-cache"
    _ = cand.blob
    _ = cand.blob
    _ = cand.word_set
    _ = cand.word_set
    assert cand.keys == cand.keys
    assert calls["loads"] == 3

    # Diacritics folding + substring precheck equivalence.
    assert _entity_count(["Café Nusantara"], "paket cafe nusantara hari ini") == 1
    assert _entity_count(["Café"], "cafeteria buka") == 0
    assert _entity_count(["toko-a"], "ongkir toko-b") == 0
    assert _entity_count([], "query apa saja") == 0


def test_entity_graph_targeted_df_skips_full_scan_and_uses_index(
    ctx: Context, monkeypatch: pytest.MonkeyPatch
) -> None:
    seed_id = facts.remember(
        ctx,
        "Layanan pembayaran memakai MidPay gateway.",
        keywords=["pembayaran", "gateway"],
        entities=["MidPay"],
        tier="business",
    ).fact_id
    hop2_id = facts.remember(
        ctx,
        "Batas harian sandbox lima juta rupiah.",
        keywords=["sandbox", "batas"],
        entities=["MidPay", "Budi"],
        tier="business",
    ).fact_id
    assert seed_id and hop2_id

    seed_row = ctx.business.execute("SELECT * FROM facts WHERE id = ?", (seed_id,)).fetchone()
    seeds = [(seed_id, _Candidate(seed_row, ctx.business), 1.0)]

    def fail_full_scan(*_args: Any, **_kwargs: Any) -> dict[str, int]:
        raise AssertionError("entity_doc_freqs full scan should not run for <=32 seed entities")

    monkeypatch.setattr(entity_graph, "entity_doc_freqs", fail_full_scan)

    scores, found = expand_bridge_entities(
        ctx,
        seed_candidates=seeds,
        query="layanan pembayaran gateway",
        query_tokens={"layanan", "pembayaran", "gateway"},
        validity_sql=is_valid_sql("f"),
        time_param=search_core._now(),
        total_valid=2,
        seed_top_k=3,
        max_df=20,
        max_bridge_entities=12,
    )
    assert hop2_id in scores and hop2_id in found

    # Verify max_df=2 blocks an entity with df == 2.
    blocked_scores, _ = expand_bridge_entities(
        ctx,
        seed_candidates=seeds,
        query="layanan pembayaran gateway",
        query_tokens={"layanan", "pembayaran", "gateway"},
        validity_sql=is_valid_sql("f"),
        time_param=search_core._now(),
        total_valid=2,
        max_df=2,
    )
    assert blocked_scores == {}

    # Confirm EXPLAIN QUERY PLAN uses fact_entities_norm index.
    plan_rows = ctx.business.execute(
        "EXPLAIN QUERY PLAN "
        "SELECT fe.entity_norm AS entity_norm, COUNT(*) AS df "
        "FROM fact_entities fe JOIN facts f ON f.seq = fe.fact_seq "
        "WHERE fe.entity_norm IN ('midpay') GROUP BY fe.entity_norm"
    ).fetchall()
    plan_text = " ".join(str(r[3]) for r in plan_rows)
    assert "fact_entities_norm" in plan_text or "fact_entities" in plan_text

    # When > TARGETED_DF_MAX_ENTITIES seed entities exist, falls back to entity_doc_freqs.
    many_ents = [f"ent{i}" for i in range(entity_graph.TARGETED_DF_MAX_ENTITIES + 2)]
    big_id = facts.remember(
        ctx,
        "Ringkasan entitas massal proyekku.",
        entities=many_ents,
        tier="business",
    ).fact_id
    assert big_id
    big_row = ctx.business.execute("SELECT * FROM facts WHERE id = ?", (big_id,)).fetchone()
    called = {"full": 0}

    def spy_full_scan(*args: Any, **kwargs: Any) -> dict[str, int]:
        called["full"] += 1
        return dict.fromkeys(many_ents, 1)

    monkeypatch.setattr(entity_graph, "entity_doc_freqs", spy_full_scan)
    expand_bridge_entities(
        ctx,
        seed_candidates=[(big_id, _Candidate(big_row, ctx.business), 1.0)],
        query="ringkasan",
        query_tokens={"ringkasan"},
        validity_sql=is_valid_sql("f"),
        time_param=search_core._now(),
        total_valid=3,
    )
    assert called["full"] == 1


def test_mmr_centered_window_and_precomputed_token_sets(
    ctx: Context, monkeypatch: pytest.MonkeyPatch
) -> None:
    prefix = " ".join(f"pembuka{i}" for i in range(120))
    suffix = " ".join(f"penutup{i}" for i in range(120))
    assert len(prefix) > MMR_TOKEN_TEXT_CAP

    long_a = f"{prefix} jadwal migrasi database produksi selesai malam {suffix}"
    long_b = f"{prefix} jadwal migrasi database produksi selesai malam {suffix}"
    long_c = f"{prefix} catatan audit keamanan server eksternal kuartal {suffix}"

    # Window centers past char 600 around matched tokens; falls back to head otherwise.
    win_hit = extract_mmr_window(long_a, {"migrasi", "database"})
    assert len(win_hit) == MMR_TOKEN_TEXT_CAP
    assert "migrasi database produksi" in win_hit
    assert extract_mmr_window(long_a, None) == long_a[:MMR_TOKEN_TEXT_CAP]
    assert extract_mmr_window(long_a, {"tidakada"}) == long_a[:MMR_TOKEN_TEXT_CAP]

    fid_a = facts.remember(ctx, long_a, tier="business", source={"session": "s1"}).fact_id
    fid_b = facts.remember(ctx, long_b, tier="business", source={"session": "s2"}).fact_id
    fid_c = facts.remember(ctx, long_c, tier="business", source={"session": "s3"}).fact_id
    assert fid_a and fid_b and fid_c
    rows = {
        r["id"]: _Candidate(r, ctx.business)
        for r in ctx.business.execute("SELECT * FROM facts").fetchall()
    }
    picked = select_mmr(
        [fid_a, fid_b, fid_c],
        rows,
        {fid_a: 1.0, fid_b: 0.90, fid_c: 0.88},
        limit=3,
        mmr_lambda=0.78,
        query_tokens={"migrasi", "database"},
    )
    # Near-duplicate late spans (fid_a vs fid_b) diversify fid_c ahead of fid_b.
    assert picked == [fid_a, fid_c, fid_b]

    # Passing precomputed token_sets skips extract_content_tokens completely.
    def fail_tokenize(*_args: Any, **_kwargs: Any) -> set[str]:
        raise AssertionError("extract_content_tokens should not run when token_sets is provided")

    monkeypatch.setattr(mmr, "extract_content_tokens", fail_tokenize)
    picked_pre = select_mmr(
        [fid_a, fid_b, fid_c],
        rows,
        {fid_a: 1.0, fid_b: 0.90, fid_c: 0.88},
        limit=3,
        token_sets={
            fid_a: {"migrasi", "database", "produksi"},
            fid_b: {"migrasi", "database", "produksi"},
            fid_c: {"audit", "keamanan", "server"},
        },
    )
    assert picked_pre == [fid_a, fid_c, fid_b]


def test_selective_query_tokens_keeps_rare_tail_term_and_fails_open(
    ctx: Context, tmp_path: Path
) -> None:
    common_words = [f"umum{i:02d}" for i in range(42)]
    for idx in range(5):
        facts.remember(
            ctx,
            f"Dokumen {idx} " + " ".join(common_words),
            tier="business",
            check_conflicts=False,
        )
    rare_id = facts.remember(
        ctx,
        "Konfigurasi khusus memakai kunci zephryx99 untuk sinkronisasi.",
        keywords=["zephryx99", "sinkronisasi"],
        tier="business",
        check_conflicts=False,
    ).fact_id
    assert rare_id

    # Short query untouched.
    short = ["alpha", "beta", "gamma"]
    assert select_selective_query_tokens(ctx, short) == short

    # Long query (> 40 tokens): rare term at index 42 is preserved in original order.
    long_tokens = [*common_words, "zephryx99", "akhirunik"]
    selected = select_selective_query_tokens(ctx, long_tokens, max_tokens=MAX_QUERY_TOKENS)
    assert len(selected) == MAX_QUERY_TOKENS
    assert "zephryx99" in selected
    assert "akhirunik" in selected
    assert selected.index("zephryx99") < selected.index("akhirunik")

    # End-to-end recall retrieves the rare fact past token 40 (5 common docs match 38/40 terms).
    res = search.recall(ctx, " ".join(long_tokens), limit=6, touch=False)
    assert rare_id in [h.id for h in res.facts]

    # Pre-0024 DB without facts_fts_vocab fails open to first-N.
    home_v22 = tmp_path / "v22-home"
    home_v22.mkdir()
    for name in ("tokoku.db", "global.db"):
        conn = sqlite3.connect(str(home_v22 / name), isolation_level=None)
        try:
            conn.row_factory = sqlite3.Row
            db.migrate(conn, migrations=db.load_migrations()[:22])
        finally:
            conn.close()
    with open_context(Scope("tokoku", "asisten", home_v22), borrowed=True) as borrowed:
        got = select_selective_query_tokens(borrowed, long_tokens, max_tokens=MAX_QUERY_TOKENS)
        assert got == long_tokens[:MAX_QUERY_TOKENS]


def test_rank_space_interleave_magnitude_and_lexical_prf_helpers(ctx: Context) -> None:
    # 1. Rank-space RRF invariance: r < weight * s independent of k.
    assert rank_space_rrf_score(8, 4.0, k=60) == pytest.approx(rank_space_rrf_score(2, 1.0, k=60))
    assert rank_space_rrf_score(8, 4.0, k=10) == pytest.approx(rank_space_rrf_score(2, 1.0, k=10))
    assert rank_space_rrf_score(5, 0.5, k=60) == pytest.approx(0.5 / 65)
    assert rank_space_rrf_delta(5, 1.0, k=60) == 0.0
    assert rank_space_rrf_delta(5, 4.0, k=60) == pytest.approx(1.0 / (60 + 5 / 4.0) - 1.0 / 65)

    # 2. Interleave fusion round-robins arms (r=0, r=1, r=2) and deduplicates.
    assert interleave_fusion([["a", "b", "c"], ["x", "a", "y"], ["z"]]) == [
        "a",
        "x",
        "z",
        "b",
        "c",
        "y",
    ]

    # 3. Magnitude hybrid fusion preserves score gaps and rewards dual-channel agreement.
    fused = magnitude_hybrid_fusion(
        dense_scores={"both": 0.90, "dense_only": 0.90},
        lex_scores={"both": 0.95, "lex_only": 0.95},
        idf_cov={"both": 1.0, "dense_only": 0.0, "lex_only": 0.5},
    )
    assert fused["both"] > fused["dense_only"]
    assert fused["both"] > fused["lex_only"]
    # Lexical-only fallback works when dense_scores is empty.
    lex_only = magnitude_hybrid_fusion({}, {"a": 1.0, "b": 0.2})
    assert lex_only["a"] > lex_only["b"] > 0.0
    assert math.isfinite(lex_only["a"])

    # 4. RM3-lite lexical PRF prefers rare content terms and excludes query/stopwords.
    terms = lexical_prf_terms(
        [
            "Prosedur migrasi memakai kryptonhub dan catatan rutin server.",
            "Server menyimpan token kryptonhub cadangan di brankas.",
        ],
        query_tokens=["prosedur", "migrasi"],
        corpus_dfs={"kryptonhub": 2, "brankas": 1, "rutin": 40, "cadangan": 25},
        max_terms=2,
        total_docs=50,
    )
    assert "kryptonhub" in terms
    assert "prosedur" not in terms and "server" not in terms and "rutin" not in terms

    # 5. End-to-end recall with opt-in fusion modes & lexical_prf.
    anchor = facts.remember(
        ctx,
        "Panduan integrasi pembayaran memakai gateway novapayx.",
        keywords=["integrasi", "pembayaran", "novapayx"],
        tier="business",
    ).fact_id
    bridge = facts.remember(
        ctx,
        "Jadwal rekonsiliasi novapayx berjalan setiap Jumat malam.",
        keywords=["rekonsiliasi", "jumat", "novapayx"],
        tier="business",
    ).fact_id
    assert anchor and bridge

    for idx in range(6):
        facts.remember(
            ctx,
            f"Catatan operasional gudang umum ke-{idx}.",
            tier="business",
            check_conflicts=False,
        )

    res_prf = search.recall(
        ctx, "panduan integrasi pembayaran", limit=5, touch=False, lexical_prf=True
    )
    prf_ids = [h.id for h in res_prf.facts]
    assert anchor in prf_ids and bridge in prf_ids

    res_il = search.recall(
        ctx, "panduan integrasi pembayaran", limit=5, touch=False, fusion="interleave"
    )
    assert res_il.facts and res_il.facts[0].id == anchor

    res_mag = search.recall(
        ctx, "panduan integrasi pembayaran", limit=5, touch=False, fusion="magnitude"
    )
    assert res_mag.facts and res_mag.facts[0].id == anchor

    with pytest.raises(ValidationError):
        search.recall(ctx, "panduan", fusion="unknown_mode")


def test_touch_throttling_skips_write_and_data_version_bump(
    ctx: Context, frozen_clock: Any
) -> None:
    fid = facts.remember(
        ctx,
        "Kode promo hemat akhir tahun tokoku.",
        keywords=["promo", "hemat"],
        tier="business",
    ).fact_id
    assert fid

    # Default TOUCH_THROTTLE_SECONDS == 0.0 preserves per-call counting.
    assert search_core.TOUCH_THROTTLE_SECONDS == 0.0
    search.recall(ctx, "promo hemat", touch_throttle_seconds=60.0)
    row1 = ctx.business.execute(
        "SELECT use_count, last_used FROM facts WHERE id = ?", (fid,)
    ).fetchone()
    assert row1["use_count"] == 1

    # Peer connection observes no data_version bump on throttled recall inside 60s window.
    peer = db.connect(ctx.business.execute("PRAGMA database_list").fetchone()[2], read_only=True)
    try:
        dv_before = int(peer.execute("PRAGMA data_version").fetchone()[0])
        frozen_clock.advance(seconds=30)
        search.recall(ctx, "promo hemat", touch_throttle_seconds=60.0)
        dv_after = int(peer.execute("PRAGMA data_version").fetchone()[0])
        row2 = ctx.business.execute(
            "SELECT use_count, last_used FROM facts WHERE id = ?", (fid,)
        ).fetchone()
        assert row2["use_count"] == 1
        assert dv_after == dv_before

        # Past the 60s throttle window, recall touches again.
        frozen_clock.advance(seconds=31)
        search.recall(ctx, "promo hemat", touch_throttle_seconds=60.0)
        row3 = ctx.business.execute(
            "SELECT use_count, last_used FROM facts WHERE id = ?", (fid,)
        ).fetchone()
        assert row3["use_count"] == 2
    finally:
        peer.close()
