"""Approval mode: the same statement is queued once."""

from __future__ import annotations

from collections.abc import Callable

from ingatan import facts
from ingatan.scope import Context

MakeContext = Callable[..., Context]


def test_the_same_text_is_not_queued_twice(approval_ctx: Context) -> None:
    ctx = approval_ctx
    first = facts.remember(ctx, "Toko buka jam 9 pagi", keywords=["jam"], tier="business")
    again = facts.remember(ctx, "toko buka jam 9 pagi.", keywords=["jam"], tier="business")

    assert first.proposal_id is not None
    assert again.proposal_id == first.proposal_id
    assert f"already waiting for approval as {first.proposal_id}" in again.message
    count = ctx.business.execute("SELECT count(*) FROM proposals").fetchone()[0]
    assert count == 1
    log = ctx.business.execute("SELECT count(*) FROM log WHERE op = 'propose'").fetchone()[0]
    assert log == 1


def test_other_tier_or_category_is_queued_separately(approval_ctx: Context) -> None:
    ctx = approval_ctx
    a = facts.remember(ctx, "Toko buka jam 9 pagi", keywords=["jam"], tier="business")
    b = facts.remember(ctx, "Toko buka jam 9 pagi", keywords=["jam"], tier="global")
    c = facts.remember(
        ctx, "Toko buka jam 9 pagi", keywords=["jam"], tier="business", category="preference"
    )
    assert len({a.proposal_id, b.proposal_id, c.proposal_id}) == 3


def test_a_redacted_proposal_says_so(approval_ctx: Context) -> None:
    secret = "sk-ant-api03-" + "a1B2c3D4" * 5
    result = facts.remember(approval_ctx, f"Kunci API: {secret}", tier="business")
    assert result.proposal_id and "stored as [redacted]" in result.message


def test_another_agents_pending_proposal_is_not_revealed(
    make_ctx: MakeContext,
) -> None:
    mine = make_ctx(agent="agen-a", require_approval=True)
    theirs = make_ctx(agent="agen-b", require_approval=True)
    a = facts.remember(mine, "Toko buka jam 9 pagi", keywords=["jam"], tier="business")
    b = facts.remember(theirs, "Toko buka jam 9 pagi", keywords=["jam"], tier="business")
    assert a.proposal_id and b.proposal_id and a.proposal_id != b.proposal_id
