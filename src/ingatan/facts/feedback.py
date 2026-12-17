"""Recording helpful/misleading feedback on recalled facts (F12, D6)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ingatan import audit, timeutil
from ingatan.db import transaction
from ingatan.errors import NotFoundError, ValidationError
from ingatan.facts._util import clean_text, now_iso
from ingatan.scope import Context, find_fact
from ingatan.search.feedback import FEEDBACK_CHECK_FIRST, FeedbackSummary, feedback_for_fact
from ingatan.search.trust import snapshot_and_apply_trust

__all__ = ["OUTCOMES", "RateResult", "rate"]

OUTCOMES = ("helpful", "misleading")
MAX_REASON_CHARS = 1000
MAX_SESSION_CHARS = 200


@dataclass(frozen=True)
class RateResult:
    fact_id: str
    feedback_id: int
    outcome: str
    summary: FeedbackSummary
    message: str


def rate(
    ctx: Context,
    fact_id: str,
    outcome: str,
    *,
    reason: str = "",
    session: str | None = None,
) -> RateResult:
    """Record a `'helpful'` or `'misleading'` rating for a visible fact, with an audit entry."""
    norm_outcome = (outcome or "").strip().casefold()
    if norm_outcome not in OUTCOMES:
        raise ValidationError(f"Unknown outcome '{outcome}'. Use 'helpful' or 'misleading'.")
    found = find_fact(ctx, fact_id)
    if found is None:
        raise NotFoundError(f"No fact {fact_id}.")
    conn, row = found
    clean_reason = clean_text(reason or "")[:MAX_REASON_CHARS]
    clean_session = (
        clean_text(session)[:MAX_SESSION_CHARS] if session is not None and session.strip() else None
    )
    ts = now_iso()
    with transaction(conn):
        # Re-verify under the write lock so a concurrently forgotten fact cannot receive
        # orphan `fact_feedback` rows or an audit entry after `forget` already ran.
        live = conn.execute(
            f"SELECT tier, agent, category FROM facts WHERE id = :id AND {ctx.visible_sql(conn)}",
            {"id": fact_id, **ctx.params},
        ).fetchone()
        if live is None:
            raise NotFoundError(f"No fact {fact_id}.")
        row = live
        ref_dt = timeutil.parse(ts)
        prev_needs_check = False
        if norm_outcome == "misleading":
            # One session is one vote: "check first" needs misleading ratings from two
            # sessions, so an agent repeating it within one session (or, without a session
            # name, at all) must not reach it alone. The earlier rating counts; nothing is
            # written for the repeat.
            earlier = conn.execute(
                "SELECT id FROM fact_feedback WHERE fact_id = ? AND agent = ? "
                "AND COALESCE(session, '') = ? AND outcome = 'misleading' ORDER BY id LIMIT 1",
                (fact_id, ctx.scope.agent, clean_session or ""),
            ).fetchone()
            if earlier is not None:
                summary = feedback_for_fact(ctx, fact_id, reference=ref_dt)
                return RateResult(
                    fact_id,
                    int(earlier["id"]),
                    norm_outcome,
                    summary,
                    f"{fact_id} was already rated misleading by you in this session; "
                    f"the repeat is not counted (score: {summary.score:+.2f}).",
                )
            prev_needs_check = feedback_for_fact(ctx, fact_id, reference=ref_dt).needs_check
        cur = conn.execute(
            "INSERT INTO fact_feedback (fact_id, outcome, reason, agent, session, ts) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (fact_id, norm_outcome, clean_reason or None, ctx.scope.agent, clean_session, ts),
        )
        assert cur.lastrowid is not None
        fb_id = int(cur.lastrowid)
        summary = feedback_for_fact(ctx, fact_id, reference=ref_dt)
        before_entry: dict[str, Any] | None = None
        if norm_outcome == "misleading" and not prev_needs_check and summary.needs_check:
            category = str(row["category"]) if row["category"] else "fact"
            trust_before = snapshot_and_apply_trust(
                conn, str(row["agent"]), category, positive=False
            )
            if trust_before is not None:
                before_entry = {"agent_trust": trust_before}
        audit.write(
            conn,
            agent=ctx.scope.agent,
            **audit.pass_kwargs(ctx),
            op="rate",
            fact_id=fact_id,
            tier=str(row["tier"]),
            owner=str(row["agent"]),
            before=before_entry,
            after={
                "feedback_id": fb_id,
                "outcome": norm_outcome,
                "reason": clean_reason,
                "session": clean_session,
                "ts": ts,
            },
        )
    extra = (
        " Fact is now marked 'check first' due to negative feedback."
        if summary.score <= FEEDBACK_CHECK_FIRST
        else ""
    )
    msg = f"Rated {fact_id} as {norm_outcome} (score: {summary.score:+.2f}).{extra}"
    return RateResult(fact_id, fb_id, norm_outcome, summary, msg)
