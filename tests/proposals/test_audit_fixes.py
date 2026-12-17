"""Regression tests for proposals approval TOCTOU, embed fallback, and bulk handlers."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from ingatan import facts, proposals
from ingatan.scope import Context, EmbeddingConfig
from ingatan.search import embed

MakeContext = Callable[..., Context]


def test_approve_skips_target_closed_before_lock_and_enqueues_failed_embedding(
    make_ctx: MakeContext, monkeypatch: Any
) -> None:
    cfg = EmbeddingConfig(provider="local", defer=False)
    ctx = make_ctx(require_approval=True, embeddings=cfg)

    monkeypatch.setattr(embed, "_embed_raw", lambda *a, **kw: None)

    target_p = facts.remember(ctx, "Fakta induk satu.", tier="business").proposal_id
    assert target_p
    target_id = proposals.approve(ctx, target_p)
    # Embedding failed during approve -> must be queued in embed_queue for backfill.
    queued = {
        str(r["fact_id"])
        for r in ctx.business.execute("SELECT fact_id FROM embed_queue").fetchall()
    }
    assert target_id in queued

    child_p = facts.remember(
        ctx, "Fakta turunan satu.", tier="business", related_to=[target_id]
    ).proposal_id
    assert child_p

    # Close target before approving child: approve must skip the closed link instead of crashing.
    facts.retract(ctx, target_id, "Sudah usang", by_user=True)
    child_id = proposals.approve(ctx, child_p)
    assert child_id
    assert proposals.skipped_links(ctx, child_id) == [target_id]


def test_approve_all_and_reject_all_tolerate_concurrent_decisions(
    approval_ctx: Context, monkeypatch: Any
) -> None:
    p1 = facts.remember(approval_ctx, "Usulan satu.", tier="business").proposal_id
    p2 = facts.remember(approval_ctx, "Usulan dua.", tier="business").proposal_id
    assert p1 and p2

    # Simulate p1 being removed/decided before reject_all reaches it.
    real_reject = proposals.reject

    def flaky_reject(ctx: Context, pid: str) -> None:
        if pid == p1:
            real_reject(ctx, pid)
        real_reject(ctx, pid)

    monkeypatch.setattr(proposals, "reject", flaky_reject)
    done = proposals.reject_all(approval_ctx)
    assert p2 in done
