"""A fact saved while the model did not answer is queued, not forgotten about.

With embeddings on and `defer` off, a transient failure used to leave the fact with no vector
and no queue row: the meaning-based check was skipped and only `ingatan reindex` could repair it.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest

from ingatan import facts
from ingatan.facts import backfill
from ingatan.scope import Context, EmbeddingConfig, Scope, open_context
from ingatan.search import embed


@pytest.fixture
def ctx(ingatan_home: Path) -> Iterator[Context]:
    scope = Scope(
        business="tokoku",
        agent="asisten",
        home=ingatan_home,
        embeddings=EmbeddingConfig(provider="local", defer=False),
    )
    with open_context(scope) as opened:
        yield opened


def _queue(ctx: Context) -> list[tuple[str, int]]:
    return [
        (str(r["fact_id"]), int(r["check_conflicts"]))
        for r in ctx.business.execute("SELECT fact_id, check_conflicts FROM embed_queue")
    ]


def test_a_failed_embedding_queues_the_fact_and_the_worker_fills_it_later(
    ctx: Context, monkeypatch: pytest.MonkeyPatch
) -> None:
    def down(cfg: EmbeddingConfig, text: str, *, is_query: bool) -> list[float]:
        raise RuntimeError("model unavailable")

    monkeypatch.setattr(embed, "_embed_raw", down)
    notified: list[Scope] = []
    monkeypatch.setattr(backfill, "notify", notified.append)
    saved = facts.remember(ctx, "Stok gula tinggal 20 karung.", entities=["gula"])
    assert saved.fact_id is not None
    assert "did not answer" in saved.message
    assert _queue(ctx) == [(saved.fact_id, 1)]
    assert notified == [ctx.scope]
    assert ctx.business.execute("SELECT count(*) FROM fact_embeddings").fetchone()[0] == 0

    # The model is back: the next pass gives the fact its vector and clears the queue row.
    monkeypatch.setattr(embed, "_embed_raw", lambda cfg, text, *, is_query: [1.0, 0.0, 0.0])
    report = backfill.fill_pending(ctx)
    assert report.embedded == 1
    stored = ctx.business.execute("SELECT fact_id FROM fact_embeddings").fetchall()
    assert [r["fact_id"] for r in stored] == [saved.fact_id]
    assert _queue(ctx) == []


def test_a_working_model_leaves_no_queue_row_and_no_wake_up(
    ctx: Context, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(embed, "_embed_raw", lambda cfg, text, *, is_query: [1.0, 0.0, 0.0])
    notified: list[Scope] = []
    monkeypatch.setattr(backfill, "notify", notified.append)
    saved = facts.remember(ctx, "Stok gula tinggal 20 karung.", entities=["gula"])
    assert saved.fact_id is not None
    assert _queue(ctx) == []
    assert notified == []


def test_embeddings_off_queue_nothing(ingatan_home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    notified: list[Scope] = []
    monkeypatch.setattr(backfill, "notify", notified.append)
    scope = Scope(business="tokoku", agent="asisten", home=ingatan_home)
    with open_context(scope) as plain:
        facts.remember(plain, "Stok gula tinggal 20 karung.", entities=["gula"])
        assert _queue(plain) == []
    assert notified == []
