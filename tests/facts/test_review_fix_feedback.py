"""One session is one misleading vote: repeating it within a session (or with no session
name) never reaches 'check first' alone; two sessions still do, by design."""

from __future__ import annotations

from collections.abc import Callable

from ingatan import audit, facts
from ingatan.scope import Context
from ingatan.search.feedback import feedback_for_fact

MakeContext = Callable[..., Context]


def _fact(ctx: Context) -> str:
    res = facts.remember(ctx, "Jam buka gudang 24 jam.", tier="business", kind="stable")
    assert res.fact_id
    return res.fact_id


def _rows(ctx: Context, fact_id: str) -> int:
    return int(
        ctx.business.execute(
            "SELECT count(*) FROM fact_feedback WHERE fact_id = ?", (fact_id,)
        ).fetchone()[0]
    )


def test_a_repeat_in_the_same_session_is_not_counted(ctx: Context) -> None:
    fid = _fact(ctx)
    facts.rate(ctx, fid, "misleading", session="s1")
    again = facts.rate(ctx, fid, "misleading", session="s1")
    assert "not counted" in again.message
    assert _rows(ctx, fid) == 1
    assert not feedback_for_fact(ctx, fid).needs_check
    assert len([e for e in audit.entries(ctx) if e.op == "rate"]) == 1


def test_a_repeat_without_a_session_is_not_counted(ctx: Context) -> None:
    fid = _fact(ctx)
    facts.rate(ctx, fid, "misleading")
    again = facts.rate(ctx, fid, "misleading")
    assert "not counted" in again.message
    assert not feedback_for_fact(ctx, fid).needs_check


def test_two_sessions_of_one_agent_still_reach_check_first(ctx: Context) -> None:
    fid = _fact(ctx)
    facts.rate(ctx, fid, "misleading", session="s1")
    facts.rate(ctx, fid, "misleading", session="s2")
    assert _rows(ctx, fid) == 2
    assert feedback_for_fact(ctx, fid).needs_check


def test_two_different_agents_still_reach_check_first(ctx: Context, make_ctx: MakeContext) -> None:
    fid = _fact(ctx)
    facts.rate(ctx, fid, "misleading")
    facts.rate(make_ctx(agent="agent-2"), fid, "misleading")
    assert feedback_for_fact(ctx, fid).needs_check


def test_a_helpful_rating_is_not_affected(ctx: Context) -> None:
    fid = _fact(ctx)
    facts.rate(ctx, fid, "helpful", session="s1")
    facts.rate(ctx, fid, "helpful", session="s2")
    assert _rows(ctx, fid) == 2
