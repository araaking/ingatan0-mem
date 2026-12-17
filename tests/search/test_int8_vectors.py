"""Tests for symmetric int8 vector quantization and float32/int8 dual-reader compatibility."""

from __future__ import annotations

import math
import random
import sqlite3
from pathlib import Path

import pytest
from tests.conftest import InsertFact, MakeContext

from ingatan import db, facts, search, timeutil
from ingatan.scope import Context, EmbeddingConfig, Scope
from ingatan.search import embed, local


def _rand_unit(rng: random.Random, dims: int) -> list[float]:
    raw = [rng.gauss(0.0, 1.0) for _ in range(dims)]
    norm = math.sqrt(sum(x * x for x in raw))
    return [x / norm for x in raw]


def test_int8_quantization_accuracy_and_size(monkeypatch: pytest.MonkeyPatch) -> None:
    rng = random.Random(42)
    dims = 384
    query = _rand_unit(rng, dims)
    max_err = 0.0
    for _ in range(1000):
        vec = _rand_unit(rng, dims)
        f32_blob = embed.pack_vector(vec)
        i8_blob, scale = embed.pack_vector_int8(vec)
        assert len(f32_blob) == dims * 4
        assert len(i8_blob) == dims
        assert scale > 0.0
        cos_f32 = embed.cosine_similarity(query, f32_blob, dims)
        cos_i8 = embed.cosine_similarity_any(query, i8_blob, dims, scale)
        max_err = max(max_err, abs(cos_f32 - cos_i8))
    assert max_err < 0.0025

    # Pure-stdlib fallback (no NumPy) must agree within the same error bound.
    monkeypatch.setattr(local, "load_numpy", lambda: None)
    sample = _rand_unit(rng, dims)
    i8_blob_py, scale_py = embed.pack_vector_int8(sample)
    assert len(i8_blob_py) == dims
    cos_f32 = embed.cosine_similarity(query, embed.pack_vector(sample), dims)
    cos_i8_py = embed.cosine_similarity_any(query, i8_blob_py, dims, scale_py)
    assert abs(cos_f32 - cos_i8_py) < 0.0025
    unpacked = embed.unpack_vector_any(i8_blob_py, dims, scale_py)
    assert len(unpacked) == dims
    assert embed.cosine_similarity_any(
        query, embed.pack_vector(sample), dims, None
    ) == pytest.approx(cos_f32, abs=1e-6)


def test_dual_reader_reads_legacy_float32_and_int8_together(
    make_ctx: MakeContext, insert_fact: InsertFact, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = EmbeddingConfig(provider="local", model="dual-test", recall_floor=0.5)
    ctx = make_ctx(embeddings=cfg)
    f_legacy = insert_fact(ctx.business, id="f_legacy000001", text="Jadwal kirim toko senin.")
    f_int8 = insert_fact(ctx.business, id="f_int800000001", text="Jadwal kirim toko selasa.")

    v_legacy = [0.8, 0.6, 0.0]
    v_int8 = [0.6, 0.8, 0.0]
    f32_blob = embed.pack_vector(v_legacy)
    with db.transaction(ctx.business):
        ctx.business.execute(
            "INSERT INTO fact_embeddings "
            "(fact_id, chunk_idx, model, dims, scale, vec, content_hash, updated_at) "
            "VALUES (?, 0, 'dual-test', 3, NULL, ?, NULL, '2026-11-11T00:00:00Z')",
            (f_legacy, f32_blob),
        )
    assert embed.store_fact_embedding(
        ctx.business, f_int8, "Jadwal kirim toko selasa.", cfg, vector=v_int8
    )

    row_i8 = ctx.business.execute(
        "SELECT scale, vec FROM fact_embeddings WHERE fact_id = ?", (f_int8,)
    ).fetchone()
    assert row_i8 is not None
    assert row_i8["scale"] is not None
    assert len(bytes(row_i8["vec"])) == 3

    query_vec = [1.0, 0.0, 0.0]
    scores, _ = embed.semantic_fact_scores(
        ctx,
        "jadwal",
        validity_sql="1=1",
        time_param="2026-11-11T09:00:00Z",
        min_similarity=0.5,
        query_vec=query_vec,
    )
    assert scores[f_legacy] == pytest.approx(0.8, abs=1e-5)
    assert scores[f_int8] == pytest.approx(0.6, abs=0.01)

    pair_scores = embed.fact_similarities(
        ctx, [(ctx.business, f_legacy), (ctx.business, f_int8)], query_vec
    )
    assert pair_scores[f_legacy] == pytest.approx(0.8, abs=1e-5)
    assert pair_scores[f_int8] == pytest.approx(0.6, abs=0.01)

    # Also verify pure-Python score_blobs_any path without NumPy.
    monkeypatch.setattr(local, "load_numpy", lambda: None)
    scores_py, _ = embed.semantic_fact_scores(
        ctx,
        "jadwal",
        validity_sql="1=1",
        time_param="2026-11-11T09:00:00Z",
        min_similarity=0.5,
        query_vec=query_vec,
    )
    assert scores_py[f_legacy] == pytest.approx(0.8, abs=1e-5)
    assert scores_py[f_int8] == pytest.approx(0.6, abs=0.01)


def test_pre_0025_borrowed_db_reads_float32_gracefully(ingatan_home: Path) -> None:
    ingatan_home.mkdir(parents=True, exist_ok=True)
    biz_path = ingatan_home / "tokoku.db"
    raw = sqlite3.connect(str(biz_path))
    try:
        db.migrate(raw, migrations=db.load_migrations()[:24])
    finally:
        raw.close()

    borrowed_conn = db.connect(biz_path, borrowed=True)
    glob_conn = db.connect(ingatan_home / "global.db", borrowed=True)
    cfg = EmbeddingConfig(provider="local", model="pre25-test", recall_floor=0.5)
    ctx = Context(
        Scope("tokoku", "claude-code", ingatan_home, embeddings=cfg),
        borrowed_conn,
        glob_conn,
    )
    try:
        assert borrowed_conn.execute("PRAGMA user_version").fetchone()[0] == 24
        res = facts.remember(ctx, "Harga kopi Rp 18.000.", tier="business")
        assert res.fact_id is not None
        blob = embed.pack_vector([1.0, 0.0, 0.0])
        with db.transaction(borrowed_conn):
            borrowed_conn.execute(
                "INSERT INTO fact_embeddings (fact_id, model, dims, vec, updated_at) "
                "VALUES (?, 'pre25-test', 3, ?, '2026-11-11T00:00:00Z')",
                (res.fact_id, blob),
            )
        scores, _ = embed.semantic_fact_scores(
            ctx,
            "kopi",
            validity_sql=search.is_valid_sql("f"),
            time_param=timeutil.iso(timeutil.now()),
            min_similarity=0.5,
            query_vec=[1.0, 0.0, 0.0],
        )
        assert scores[res.fact_id] == pytest.approx(1.0, abs=1e-5)
    finally:
        ctx.close()
