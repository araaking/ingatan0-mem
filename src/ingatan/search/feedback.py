"""Read-only aggregation of helpful/misleading fact feedback (F12).

Placed in `ingatan.search` so both `search.core` (ranking & `status_of`) and `facts`
(`facts.feedback`, `facts.overdue`) can query feedback scores while preserving the strict
module layering.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime

from ingatan import timeutil
from ingatan.errors import ValidationError
from ingatan.scope import Context

__all__ = [
    "FEEDBACK_BOOST",
    "FEEDBACK_CHECK_FIRST",
    "FEEDBACK_CLAMP",
    "FEEDBACK_HALF_LIFE_DAYS",
    "FEEDBACK_MIN_POSITIVE_SESSIONS",
    "FeedbackSummary",
    "feedback_factor",
    "feedback_for_fact",
    "feedback_for_facts",
    "misleading_fact_ids",
]

FEEDBACK_HALF_LIFE_DAYS = 30.0
FEEDBACK_CLAMP = 3.0
FEEDBACK_MIN_POSITIVE_SESSIONS = 2
# A helpful rating decayed below this weight (~100 days / ~3.3 half-lives) no longer
# counts as an active positive session toward the multi-session promotion threshold.
FEEDBACK_MIN_SESSION_WEIGHT = 0.1
# Two misleading ratings given close together reach it even though the older one has decayed a
# little; one never does, and two misleading against one helpful do not.
FEEDBACK_CHECK_FIRST = -1.5
# Bounded identically to `USAGE_BOOST` (1%): feedback breaks ties without overriding rank.
FEEDBACK_BOOST = 0.01


@dataclass(frozen=True)
class FeedbackSummary:
    score: float
    positive_sessions: int
    total_ratings: int

    @property
    def needs_check(self) -> bool:
        return self.score <= FEEDBACK_CHECK_FIRST


def _compute_summary(rows: Sequence[sqlite3.Row], reference: datetime) -> FeedbackSummary:
    if not rows:
        return FeedbackSummary(0.0, 0, 0)
    raw = 0.0
    pos_sessions: set[str] = set()
    valid_count = 0
    for row in rows:
        try:
            ts = timeutil.parse(str(row["ts"]))
        except ValidationError:
            continue
        valid_count += 1
        age_days = max(0.0, (reference - ts).total_seconds() / 86400.0)
        weight = 0.5 ** (age_days / FEEDBACK_HALF_LIFE_DAYS)
        outcome = str(row["outcome"])
        if outcome == "helpful":
            raw += weight
            if weight >= FEEDBACK_MIN_SESSION_WEIGHT:
                sess = str(row["session"] or "").strip()
                # Ratings without an explicit session collapse to one per agent so one agent
                # cannot promote a fact by rating it repeatedly without separate sessions.
                key = f"s:{sess}" if sess else f"a:{row['agent']}"
                pos_sessions.add(key)
        elif outcome == "misleading":
            raw -= weight
    clamped = max(-FEEDBACK_CLAMP, min(FEEDBACK_CLAMP, raw))
    return FeedbackSummary(clamped, len(pos_sessions), valid_count)


def feedback_for_facts(
    ctx: Context,
    fact_ids: Sequence[str],
    *,
    reference: datetime | None = None,
) -> dict[str, FeedbackSummary]:
    """Return `{fact_id: FeedbackSummary}` for all `fact_ids` that have ratings."""
    ids = list(dict.fromkeys(fact_ids))
    if not ids:
        return {}
    ref = reference if reference is not None else timeutil.now()
    grouped: dict[str, list[sqlite3.Row]] = {}
    payload = json.dumps(ids)
    for conn in ctx.connections():
        rows = conn.execute(
            "SELECT fact_id, outcome, agent, session, ts FROM fact_feedback "
            "WHERE fact_id IN (SELECT value FROM json_each(?))",
            (payload,),
        ).fetchall()
        for r in rows:
            grouped.setdefault(str(r["fact_id"]), []).append(r)
    return {fid: _compute_summary(rows, ref) for fid, rows in grouped.items()}


def feedback_for_fact(
    ctx: Context,
    fact_id: str,
    *,
    reference: datetime | None = None,
) -> FeedbackSummary:
    """Return the `FeedbackSummary` for one fact (zeros when unrated)."""
    return feedback_for_facts(ctx, [fact_id], reference=reference).get(
        fact_id, FeedbackSummary(0.0, 0, 0)
    )


def feedback_factor(summary: FeedbackSummary, *, doubted: bool = False) -> float:
    """Bounded multiplicative ranking factor for one fact's feedback summary.

    Positive score applies only after `FEEDBACK_MIN_POSITIVE_SESSIONS` distinct positive
    sessions and only when the fact is not in an open conflict (`doubted`). Negative
    score applies immediately, bounded to `-FEEDBACK_BOOST`.
    """
    if summary.total_ratings == 0 or summary.score == 0.0:
        return 1.0
    if summary.score > 0.0:
        if doubted or summary.positive_sessions < FEEDBACK_MIN_POSITIVE_SESSIONS:
            return 1.0
        return 1.0 + FEEDBACK_BOOST * (summary.score / FEEDBACK_CLAMP)
    return 1.0 + FEEDBACK_BOOST * (summary.score / FEEDBACK_CLAMP)


def misleading_fact_ids(ctx: Context, *, reference: datetime | None = None) -> set[str]:
    """Ids of facts currently at `score <= FEEDBACK_CHECK_FIRST` (`-1.5`)."""
    ref = reference if reference is not None else timeutil.now()
    grouped: dict[str, list[sqlite3.Row]] = {}
    for conn in ctx.connections():
        for r in conn.execute(
            "SELECT fact_id, outcome, agent, session, ts FROM fact_feedback"
        ).fetchall():
            grouped.setdefault(str(r["fact_id"]), []).append(r)
    return {fid for fid, rows in grouped.items() if _compute_summary(rows, ref).needs_check}
