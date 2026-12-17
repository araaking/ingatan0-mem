"""Tests for sliding-window chunking and top-2 chunk score pooling."""

from __future__ import annotations

import pytest
from tests.conftest import MakeContext

from ingatan import facts, search, timeutil
from ingatan.scope import EmbeddingConfig
from ingatan.search import embed


def test_pool_chunk_scores_formula() -> None:
    assert embed.pool_chunk_scores([]) == 0.0
    assert embed.pool_chunk_scores([0.90]) == 0.90
    assert embed.pool_chunk_scores([0.90, 0.70]) == pytest.approx(0.80 * 0.90 + 0.20 * 0.80)
    assert embed.pool_chunk_scores([0.40, 0.90, 0.70, 0.20]) == pytest.approx(
        0.80 * 0.90 + 0.20 * 0.80
    )


def test_split_embed_chunks_covers_tail_within_cap() -> None:
    short = "Fakta singkat tokoku."
    assert embed.split_embed_chunks(short) == [short]

    huge = " ".join(f"kata{i}" for i in range(4000)) + " PENANDA_EKOR_UNIK"
    chunks = embed.split_embed_chunks(huge)
    assert len(chunks) == embed.MAX_EMBED_CHUNKS
    assert "PENANDA_EKOR_UNIK" in chunks[-1]


def test_long_fact_splits_chunks_and_late_signal_passes_recall_floor(
    make_ctx: MakeContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    signal = "TOKEN_KUNCI_RAHASIA_3200"
    filler_unit = "Catatan operasional gudang tokoku berjalan normal setiap hari. "
    prefix = (filler_unit * 60)[:3150]
    suffix = (filler_unit * 20)[:800]
    long_text = f"{prefix} {signal} {suffix}"
    assert len(long_text) >= 3950

    def fake_embed(cfg: EmbeddingConfig, text: str, *, is_query: bool) -> list[float]:
        if is_query:
            return [1.0, 0.0, 0.0] if signal in text else [0.0, 1.0, 0.0]
        if signal in text:
            return [0.95, 0.31225, 0.0]  # cosine ~0.95 against [1, 0, 0]
        if "gudang" in text:
            return [0.80, 0.60, 0.0]  # cosine ~0.80 against [1, 0, 0]
        return [0.0, 1.0, 0.0]

    monkeypatch.setattr(embed, "_embed_raw", fake_embed)

    cfg = EmbeddingConfig(provider="local", model="chunk-test", recall_floor=0.83)
    ctx = make_ctx(embeddings=cfg)
    saved = facts.remember(ctx, long_text, tier="business")
    assert saved.fact_id is not None

    rows = ctx.business.execute(
        "SELECT chunk_idx, scale FROM fact_embeddings WHERE fact_id = ? ORDER BY chunk_idx",
        (saved.fact_id,),
    ).fetchall()
    chunk_indices = [int(r["chunk_idx"]) for r in rows]
    assert len(chunk_indices) >= 3
    assert chunk_indices == list(range(len(chunk_indices)))
    assert all(r["scale"] is not None for r in rows)

    res = search.recall(ctx, signal)
    assert [h.id for h in res.facts] == [saved.fact_id]
    # Pooled score: 0.80 * 0.95 + 0.20 * ((0.95 + 0.80) / 2) = 0.935 >= 0.83
    scores, _ = embed.semantic_fact_scores(
        ctx,
        signal,
        validity_sql=search.is_valid_sql("f"),
        time_param=timeutil.iso(timeutil.now()),
    )
    assert scores[saved.fact_id] == pytest.approx(0.935, abs=0.015)
