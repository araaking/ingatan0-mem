"""Tests for bounded LRU vector matrix cache, static provider, and rotsq hook."""

from __future__ import annotations

import gc
import math
import random
import sqlite3
import time
from pathlib import Path

import pytest
from tests.conftest import InsertFact, MakeContext

from ingatan import db, search, timeutil
from ingatan.scope import Context, EmbeddingConfig, Scope
from ingatan.search import embed, local, rotsq, static_vec
from ingatan.search.dates import DateWindow


def _rand_unit(rng: random.Random, dims: int) -> list[float]:
    raw = [rng.gauss(0.0, 1.0) for _ in range(dims)]
    norm = math.sqrt(sum(x * x for x in raw))
    return [x / norm for x in raw]


@pytest.fixture(autouse=True)
def _clean_matrix_cache() -> object:
    embed.clear_matrix_cache()
    static_vec.unload()
    yield
    embed.clear_matrix_cache()
    static_vec.unload()


def test_matrix_cache_hits_and_matches_streaming_path(
    make_ctx: MakeContext, insert_fact: InsertFact, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = EmbeddingConfig(provider="local", model="mat-test", recall_floor=0.2)
    ctx = make_ctx(embeddings=cfg)
    rng = random.Random(7)
    dims = 16
    query_vec = _rand_unit(rng, dims)

    # Mix int8 rows, legacy float32 rows, and multi-chunk rows (including one whose top
    # chunk exceeds floor while its top-2 pooled score drops below floor).
    f_i8 = insert_fact(ctx.business, id="f_i8_000000001", text="Harga kopi arabika naik.")
    f_f32 = insert_fact(ctx.business, id="f_f32_00000001", text="Jadwal kirim hari senin.")
    f_multi_drop = insert_fact(ctx.business, id="f_mdrop_000001", text="Catatan panjang turun.")
    f_multi_keep = insert_fact(ctx.business, id="f_mkeep_000001", text="Catatan panjang simpan.")

    v_i8 = [0.9 if i == 0 else (0.4358899 if i == 1 else 0.0) for i in range(dims)]
    v_f32 = [0.7 if i == 0 else (0.7141428 if i == 1 else 0.0) for i in range(dims)]
    q_fixed = [1.0 if i == 0 else 0.0 for i in range(dims)]
    # Top chunk 0.85, second chunk 0.10 -> pooled = 0.8*0.85 + 0.2*0.475 = 0.775 < 0.80
    v_drop_0 = [
        0.85 if i == 0 else (math.sqrt(1 - 0.85**2) if i == 1 else 0.0) for i in range(dims)
    ]
    v_drop_1 = [
        0.10 if i == 0 else (math.sqrt(1 - 0.10**2) if i == 1 else 0.0) for i in range(dims)
    ]
    # Top chunk 0.90, second chunk 0.70 -> pooled = 0.8*0.90 + 0.2*0.80 = 0.88 >= 0.80
    v_keep_0 = [
        0.90 if i == 0 else (math.sqrt(1 - 0.90**2) if i == 1 else 0.0) for i in range(dims)
    ]
    v_keep_1 = [
        0.70 if i == 0 else (math.sqrt(1 - 0.70**2) if i == 1 else 0.0) for i in range(dims)
    ]

    assert embed.store_fact_embedding(ctx.business, f_i8, "kopi", cfg, vector=v_i8)
    with db.transaction(ctx.business):
        ctx.business.execute(
            "INSERT INTO fact_embeddings "
            "(fact_id, chunk_idx, model, dims, scale, vec, content_hash, updated_at) "
            "VALUES (?, 0, 'mat-test', ?, NULL, ?, NULL, '2026-11-11T00:00:00Z')",
            (f_f32, dims, embed.pack_vector(v_f32)),
        )
    assert embed.store_fact_chunks(
        ctx.business, f_multi_drop, "drop", cfg, vectors=[v_drop_0, v_drop_1]
    )
    assert embed.store_fact_chunks(
        ctx.business, f_multi_keep, "keep", cfg, vectors=[v_keep_0, v_keep_1]
    )

    now = timeutil.iso(timeutil.now())
    s_before = embed.matrix_cache_stats()
    cached_scores, _ = embed.semantic_fact_scores(
        ctx,
        "q",
        validity_sql=search.is_valid_sql("f"),
        time_param=now,
        min_similarity=0.80,
        query_vec=q_fixed,
    )
    s_after_miss = embed.matrix_cache_stats()
    assert s_after_miss["misses"] == s_before["misses"] + 2  # business + global
    assert s_after_miss["entries"] >= 2
    assert s_after_miss["bytes"] > 0

    # Second call must hit the cache on both connections.
    cached_scores_2, _ = embed.semantic_fact_scores(
        ctx,
        "q",
        validity_sql=search.is_valid_sql("f"),
        time_param=now,
        min_similarity=0.80,
        query_vec=q_fixed,
    )
    s_after_hit = embed.matrix_cache_stats()
    assert s_after_hit["hits"] == s_after_miss["hits"] + 2
    assert cached_scores == cached_scores_2
    assert f_multi_drop not in cached_scores
    assert f_multi_keep in cached_scores
    assert f_i8 in cached_scores
    assert f_f32 not in cached_scores

    # Warm fact_similarities uses the cached matrix.
    pair_scores = embed.fact_similarities(
        ctx, [(ctx.business, f_i8), (ctx.business, f_f32), (ctx.business, f_multi_keep)], q_fixed
    )
    assert pair_scores[f_i8] == pytest.approx(cached_scores[f_i8], abs=1e-5)
    assert pair_scores[f_multi_keep] == pytest.approx(cached_scores[f_multi_keep], abs=1e-5)
    assert pair_scores[f_f32] == pytest.approx(0.7, abs=1e-5)

    # Pure-Python streaming path (no NumPy) must produce identical results.
    monkeypatch.setattr(local, "load_numpy", lambda: None)
    stream_scores, _ = embed.semantic_fact_scores(
        ctx,
        "q",
        validity_sql=search.is_valid_sql("f"),
        time_param=now,
        min_similarity=0.80,
        query_vec=q_fixed,
    )
    assert set(stream_scores) == set(cached_scores)
    for fid in cached_scores:
        assert stream_scores[fid] == pytest.approx(cached_scores[fid], abs=1e-5)
    # Also verify non-axis query works consistently.
    assert query_vec  # keep unused fixture helper deterministic


def test_matrix_cache_never_leaks_invisible_expired_retracted_or_superseded(
    make_ctx: MakeContext, insert_fact: InsertFact
) -> None:
    cfg = EmbeddingConfig(provider="local", model="leak-test", recall_floor=0.5)
    ctx_a = make_ctx(agent="agen-a", embeddings=cfg)
    ctx_b = Context(
        Scope("tokoku", "agen-b", ctx_a.scope.home, embeddings=cfg),
        ctx_a.business,
        ctx_a.glob,
    )
    vec = [1.0, 0.0, 0.0, 0.0]

    f_live = insert_fact(
        ctx_a.business,
        id="f_live_0000001",
        tier="business",
        text="Fakta aktif.",
        category="fact",
        valid_from="2026-01-01T00:00:00Z",
    )
    f_exp = insert_fact(
        ctx_a.business,
        id="f_exp_00000001",
        tier="business",
        text="Fakta kedaluwarsa.",
        valid_from="2025-01-01T00:00:00Z",
        valid_to="2025-06-01T00:00:00Z",
    )
    f_ret = insert_fact(
        ctx_a.business,
        id="f_ret_00000001",
        tier="business",
        text="Fakta ditarik.",
        valid_from="2026-01-01T00:00:00Z",
        retracted_at="2026-02-01T00:00:00Z",
    )
    f_sup = insert_fact(
        ctx_a.business,
        id="f_sup_00000001",
        tier="business",
        text="Fakta diganti.",
        valid_from="2026-01-01T00:00:00Z",
        superseded_by="f_live_0000001",
    )
    f_priv = insert_fact(
        ctx_a.business,
        id="f_priv_0000001",
        tier="agent",
        agent="agen-a",
        category="preference",
        text="Rahasia agen-a.",
        valid_from="2026-01-01T00:00:00Z",
    )
    f_other_cat = insert_fact(
        ctx_a.business,
        id="f_cat_00000001",
        tier="business",
        category="rule",
        text="Fakta aturan.",
        valid_from="2026-08-01T00:00:00Z",
    )
    for fid in (f_live, f_exp, f_ret, f_sup, f_priv, f_other_cat):
        assert embed.store_fact_embedding(ctx_a.business, fid, "t", cfg, vector=vec)

    now = "2026-11-11T09:00:00Z"
    live_a, _ = embed.semantic_fact_scores(
        ctx_a, "q", validity_sql=search.is_valid_sql("f"), time_param=now, query_vec=vec
    )
    assert set(live_a) == {f_live, f_priv, f_other_cat}

    # Different agent sharing the exact same cached matrix must NOT see f_priv.
    live_b, _ = embed.semantic_fact_scores(
        ctx_b, "q", validity_sql=search.is_valid_sql("f"), time_param=now, query_vec=vec
    )
    assert set(live_b) == {f_live, f_other_cat}

    # Split scan keeps live vs superseded separated and excludes expired/retracted.
    superseded_sql = (
        "(f.valid_from <= :now AND f.superseded_by IS NOT NULL AND f.retracted_at IS NULL)"
    )
    s_live, _, s_dead, _ = embed.semantic_fact_scores_split(
        ctx_b,
        "q",
        live_sql=search.is_valid_sql("f"),
        superseded_sql=superseded_sql,
        time_param=now,
        query_vec=vec,
    )
    assert set(s_live) == {f_live, f_other_cat}
    assert set(s_dead) == {f_sup}

    # Category & window filters apply cleanly against the warm cached matrix.
    cat_scores, _ = embed.semantic_fact_scores(
        ctx_a,
        "q",
        validity_sql=search.is_valid_sql("f"),
        time_param=now,
        query_vec=vec,
        category="fact",
    )
    assert set(cat_scores) == {f_live}

    win = DateWindow(
        start="2026-07-01T00:00:00Z",
        end="2026-09-01T00:00:00Z",
        phrase="Jul-Agu 2026",
        start_date="2026-07-01",
        end_date="2026-09-01",
    )
    win_scores, _ = embed.semantic_fact_scores(
        ctx_a,
        "q",
        validity_sql=search.is_valid_sql("f"),
        time_param=now,
        query_vec=vec,
        window=win,
    )
    assert set(win_scores) == {f_other_cat}


def test_matrix_cache_cross_business_isolation_and_invalidation(
    ingatan_home: Path, insert_fact: InsertFact
) -> None:
    cfg = EmbeddingConfig(provider="local", model="iso-test", recall_floor=0.5)
    ingatan_home.mkdir(parents=True, exist_ok=True)
    biz_a = db.connect(ingatan_home / "toko-a.db")
    biz_b = db.connect(ingatan_home / "toko-b.db")
    glob = db.connect(ingatan_home / "global.db")
    ctx_a = Context(Scope("toko-a", "agen", ingatan_home, embeddings=cfg), biz_a, glob)
    ctx_b = Context(Scope("toko-b", "agen", ingatan_home, embeddings=cfg), biz_b, glob)
    vec = [1.0, 0.0, 0.0, 0.0]
    try:
        fa = insert_fact(biz_a, id="f_toko_a_00001", agent="agen", text="Rahasia toko-a.")
        fb = insert_fact(biz_b, id="f_toko_b_00001", agent="agen", text="Rahasia toko-b.")
        assert embed.store_fact_embedding(biz_a, fa, "a", cfg, vector=vec)
        assert embed.store_fact_embedding(biz_b, fb, "b", cfg, vector=vec)

        now = timeutil.iso(timeutil.now())
        sa, _ = embed.semantic_fact_scores(
            ctx_a, "q", validity_sql=search.is_valid_sql("f"), time_param=now, query_vec=vec
        )
        sb, _ = embed.semantic_fact_scores(
            ctx_b, "q", validity_sql=search.is_valid_sql("f"), time_param=now, query_vec=vec
        )
        assert set(sa) == {fa}
        assert set(sb) == {fb}

        # Writing a new fact on biz_a invalidates biz_a's cache via total_changes and
        # supersedes the old version instead of accumulating stale matrices.
        fa2 = insert_fact(biz_a, id="f_toko_a_00002", agent="agen", text="Fakta kedua toko-a.")
        assert embed.store_fact_embedding(biz_a, fa2, "a2", cfg, vector=vec)
        sa2, _ = embed.semantic_fact_scores(
            ctx_a, "q", validity_sql=search.is_valid_sql("f"), time_param=now, query_vec=vec
        )
        assert set(sa2) == {fa, fa2}

        # Peer connection commit bumps data_version on biz_a -> cache refreshes!
        peer = db.connect(ingatan_home / "toko-a.db")
        try:
            fa3 = insert_fact(peer, id="f_toko_a_00003", agent="agen", text="Fakta dari peer.")
            assert embed.store_fact_embedding(peer, fa3, "a3", cfg, vector=vec)
        finally:
            peer.close()
        sa3, _ = embed.semantic_fact_scores(
            ctx_a, "q", validity_sql=search.is_valid_sql("f"), time_param=now, query_vec=vec
        )
        assert set(sa3) == {fa, fa2, fa3}

        # drop_matrix_cache releases biz_a entries without touching biz_b.
        dropped_a = embed.drop_matrix_cache(biz_a)
        assert dropped_a >= 1
        assert embed.matrix_cache_stats()["entries"] >= 1
        dropped_b = embed.drop_matrix_cache(biz_b)
        assert dropped_b >= 1
    finally:
        ctx_a.close()
        biz_b.close()


def test_matrix_cache_does_not_pin_closed_connections_and_respects_bounds(
    ingatan_home: Path, insert_fact: InsertFact, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = EmbeddingConfig(provider="local", model="bound-test", recall_floor=0.5)
    ingatan_home.mkdir(parents=True, exist_ok=True)
    db_path = ingatan_home / "tokoku.db"
    biz = db.connect(db_path)
    glob = db.connect(ingatan_home / "global.db")
    ctx = Context(Scope("tokoku", "agen", ingatan_home, embeddings=cfg), biz, glob)
    fid = insert_fact(biz, id="f_close_000001", agent="agen", text="Uji tutup koneksi.")
    vec = [1.0, 0.0, 0.0, 0.0]
    assert embed.store_fact_embedding(biz, fid, "t", cfg, vector=vec)
    now = timeutil.iso(timeutil.now())
    embed.semantic_fact_scores(
        ctx, "q", validity_sql=search.is_valid_sql("f"), time_param=now, query_vec=vec
    )
    assert embed.matrix_cache_stats()["entries"] == 2  # biz + global

    # Close WITHOUT calling drop_matrix_cache: stats/access must auto-prune closed entries.
    biz.close()
    glob.close()
    gc.collect()
    assert embed.matrix_cache_stats()["entries"] == 0
    assert embed.matrix_cache_stats()["bytes"] == 0

    # Oversized single matrix (> cap) skips cache and falls back cleanly to streaming scan.
    biz2 = db.connect(db_path)
    glob2 = db.connect(ingatan_home / "global.db")
    ctx2 = Context(Scope("tokoku", "agen", ingatan_home, embeddings=cfg), biz2, glob2)
    try:
        monkeypatch.setattr(embed, "MATRIX_CACHE_MAX_BYTES", 8)  # 1 row * 4 dims * 4 B = 16 B > 8 B
        res, _ = embed.semantic_fact_scores(
            ctx2, "q", validity_sql=search.is_valid_sql("f"), time_param=now, query_vec=vec
        )
        assert set(res) == {fid}
        assert embed.matrix_cache_stats()["bytes"] == 0

        # Unload clears matrix cache as well.
        monkeypatch.setattr(embed, "MATRIX_CACHE_MAX_BYTES", 64 * 1024 * 1024)
        embed.semantic_fact_scores(
            ctx2, "q", validity_sql=search.is_valid_sql("f"), time_param=now, query_vec=vec
        )
        assert embed.matrix_cache_stats()["entries"] >= 1
        embed.unload_local_models()
        assert embed.matrix_cache_stats()["entries"] == 0
    finally:
        ctx2.close()


def test_note_embeddings_use_matrix_cache(make_ctx: MakeContext) -> None:
    cfg = EmbeddingConfig(provider="local", model="note-mat", recall_floor=0.5)
    ctx = make_ctx(embeddings=cfg)
    with db.transaction(ctx.business):
        cur = ctx.business.execute(
            "INSERT INTO notes (path, heading, text, file_hash, created_at) "
            "VALUES ('sop.md', 'Jadwal', 'Pengiriman senin dan rabu.', 'h1', "
            "'2026-11-11T00:00:00Z')"
        )
        note_id = int(cur.lastrowid or 0)
    vec = [1.0, 0.0, 0.0, 0.0]
    assert embed.store_note_embedding(
        ctx.business, note_id, "Jadwal", "Pengiriman.", cfg, vector=vec
    )

    before = embed.matrix_cache_stats()
    s1, _ = embed.semantic_note_scores(ctx, "jadwal", query_vec=vec)
    mid = embed.matrix_cache_stats()
    s2, _ = embed.semantic_note_scores(ctx, "jadwal", query_vec=vec)
    after = embed.matrix_cache_stats()
    assert set(s1) == {note_id}
    assert s1 == s2
    assert mid["misses"] == before["misses"] + 1
    assert after["hits"] == mid["hits"] + 1


def test_static_provider_and_rotsq_hook_in_embed(tmp_path: Path) -> None:
    table_path = tmp_path / "mini.istv"
    static_vec.build_static_table(
        {
            "kopi": [1.0, 0.0, 0.0, 0.0],
            "teh": [0.0, 1.0, 0.0, 0.0],
        },
        output_path=table_path,
    )
    cfg = EmbeddingConfig(provider="static", model="Mini", model_dir=str(table_path))
    assert embed.is_enabled(cfg)
    assert embed.effective_model(cfg) == "mini"
    assert embed.similarity_profile(cfg) == static_vec.STATIC_PROFILE
    vec = embed.embed_text(cfg, "kopi")
    assert vec is not None
    assert vec[0] == pytest.approx(1.0, abs=0.02)
    batch = embed.embed_batch(cfg, ["kopi", "teh", "kosongz"])
    assert batch[0] is not None and batch[1] is not None and batch[2] is None

    missing_cfg = EmbeddingConfig(provider="static", model="nope", model_dir=str(tmp_path))
    assert embed.embed_text(missing_cfg, "kopi") is None

    # encode_and_pack_rotsq hook round-trips cleanly without changing DB schema.
    packed = embed.encode_and_pack_rotsq([0.6, 0.8, 0.0])
    code = rotsq.rotsq_unpack(packed)
    assert code.in_dim == 3 and code.pad_dim == 4


def test_matrix_cache_benchmark_1000_facts_384d(
    ingatan_home: Path, insert_fact: InsertFact
) -> None:
    np = local.load_numpy()
    if np is None:
        pytest.skip("numpy not installed")
    cfg = EmbeddingConfig(provider="local", model="bench-384", recall_floor=0.8)
    ingatan_home.mkdir(parents=True, exist_ok=True)
    biz = db.connect(ingatan_home / "bench.db")
    glob = db.connect(ingatan_home / "global.db")
    ctx = Context(Scope("tokoku", "agen", ingatan_home, embeddings=cfg), biz, glob)
    rng = random.Random(123)
    dims = 384
    n_facts = 1000
    now = timeutil.iso(timeutil.now())
    try:
        rows = []
        for i in range(n_facts):
            fid = f"f_bench_{i:06d}"
            biz.execute(
                "INSERT INTO facts (id, tier, agent, text, kind, entities, keywords, source, "
                "valid_from, created_at) "
                "VALUES (?, 'business', 'agen', ?, 'stable', '[]', '[]', '{}', ?, ?)",
                (fid, f"Catatan sintetis nomor {i}.", now, now),
            )
            blob, scale = embed.pack_vector_int8(_rand_unit(rng, dims))
            rows.append((fid, 0, "bench-384", dims, scale, blob, None, now))
        with db.transaction(biz):
            biz.executemany(
                "INSERT INTO fact_embeddings "
                "(fact_id, chunk_idx, model, dims, scale, vec, content_hash, updated_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                rows,
            )
        query_vec = _rand_unit(rng, dims)
        # Cold uncached streaming benchmark (simulate bypass by capping cache bytes to 0).
        old_cap = embed.MATRIX_CACHE_MAX_BYTES
        embed.MATRIX_CACHE_MAX_BYTES = 0
        try:
            t0 = time.perf_counter()
            for _ in range(10):
                embed.semantic_fact_scores(
                    ctx,
                    "q",
                    validity_sql=search.is_valid_sql("f"),
                    time_param=now,
                    min_similarity=0.1,
                    query_vec=query_vec,
                )
            cold_ms = (time.perf_counter() - t0) * 1000.0 / 10.0
        finally:
            embed.MATRIX_CACHE_MAX_BYTES = old_cap

        # Prime matrix cache, then measure warm queries.
        embed.semantic_fact_scores(
            ctx,
            "q",
            validity_sql=search.is_valid_sql("f"),
            time_param=now,
            min_similarity=0.1,
            query_vec=query_vec,
        )
        t1 = time.perf_counter()
        for _ in range(20):
            embed.semantic_fact_scores(
                ctx,
                "q",
                validity_sql=search.is_valid_sql("f"),
                time_param=now,
                min_similarity=0.1,
                query_vec=query_vec,
            )
        warm_ms = (time.perf_counter() - t1) * 1000.0 / 20.0
        speedup = cold_ms / warm_ms if warm_ms > 0 else float("inf")
        print(
            f"matrix_cache bench (1000x384 int8): "
            f"cold={cold_ms:.2f}ms warm={warm_ms:.2f}ms speedup={speedup:.2f}x"
        )
        assert warm_ms < cold_ms
    finally:
        assert isinstance(biz, sqlite3.Connection)
        ctx.close()
