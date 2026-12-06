"""F12: the 'check first' threshold works with ratings that carry different timestamps."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from ingatan import facts, timeutil
from ingatan.scope import Context
from ingatan.search.feedback import feedback_for_fact

T0 = datetime(2026, 11, 1, 9, 0, 0, tzinfo=timezone.utc)


def _fact(ctx: Context) -> str:
    timeutil.set_now(T0)
    r = facts.remember(ctx, "Jam operasional gudang buka 24 jam.", tier="business", kind="stable")
    assert r.fact_id
    return r.fact_id


def _rate_at(ctx: Context, fact_id: str, outcome: str, at: datetime, session: str) -> None:
    ctx.business.execute(
        "INSERT INTO fact_feedback (fact_id, outcome, reason, agent, session, ts) "
        "VALUES (?, ?, NULL, ?, ?, ?)",
        (fact_id, outcome, ctx.scope.agent, session, timeutil.iso(at)),
    )
    ctx.business.commit()


@pytest.mark.parametrize("gap", [timedelta(minutes=1), timedelta(days=1)])
def test_two_misleading_ratings_apart_mark_check_first(ctx: Context, gap: timedelta) -> None:
    fid = _fact(ctx)
    _rate_at(ctx, fid, "misleading", T0, "s1")
    _rate_at(ctx, fid, "misleading", T0 + gap, "s2")
    timeutil.set_now(T0 + gap)
    summary = feedback_for_fact(ctx, fid)
    assert summary.score > -2.0  # the first rating has already decayed a little
    assert summary.needs_check


def test_one_misleading_rating_never_marks_check_first(ctx: Context) -> None:
    fid = _fact(ctx)
    _rate_at(ctx, fid, "misleading", T0, "s1")
    assert not feedback_for_fact(ctx, fid).needs_check


def test_two_misleading_against_one_helpful_is_not_check_first(ctx: Context) -> None:
    fid = _fact(ctx)
    _rate_at(ctx, fid, "misleading", T0, "s1")
    _rate_at(ctx, fid, "misleading", T0 + timedelta(minutes=1), "s2")
    _rate_at(ctx, fid, "helpful", T0 + timedelta(minutes=2), "s3")
    timeutil.set_now(T0 + timedelta(minutes=2))
    assert not feedback_for_fact(ctx, fid).needs_check
