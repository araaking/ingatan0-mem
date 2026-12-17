"""Per-(agent, category) trust + deterministic CRT (G7, from eling).

Trust is a plain number per (agent, category) in `agent_trust`, decayed
toward 0.50 with a 30-day half-life and clamped to [0.05, 0.98]. It never
stores fact text, so `forget` has nothing to scrub here. The CRT score
`0.30*recency + 0.45*evidence + 0.25*trust` is used to *order and flag*
conflicts; a near-tie (`|delta| < CRT_TAU`) stays `possible conflict`
until an agent or user resolves it — nothing auto-merges, ever.
"""

from __future__ import annotations

import sqlite3
from typing import Any

from ingatan import timeutil
from ingatan.db import transaction

__all__ = [
    "CRT_TAU",
    "TRUST_BASELINE",
    "apply_outcome",
    "crt_score",
    "effective_trust",
    "load_trust",
    "snapshot_and_apply_trust",
]

TRUST_BASELINE = 0.50
TRUST_MIN = 0.05
TRUST_MAX = 0.98
TRUST_HALF_LIFE_DAYS = 30.0
CRT_TAU = 0.12

EVIDENCE_WEIGHT: dict[str, float] = {
    "user_confirmed": 1.00,
    "tool_verified": 0.85,
    "unverified": 0.30,
}


def _clamp(value: float) -> float:
    return max(TRUST_MIN, min(TRUST_MAX, value))


def effective_trust(raw: float, age_days: float) -> float:
    """Decay a raw trust score toward the baseline with a 30-day half-life."""
    decay = 0.5 ** (max(age_days, 0.0) / TRUST_HALF_LIFE_DAYS)
    return _clamp(TRUST_BASELINE + (raw - TRUST_BASELINE) * decay)


def crt_score(*, evidence: str, trust: float, age_days: float) -> float:
    """Deterministic conflict-resolution score (higher wins)."""
    recency = 0.5 ** (max(age_days, 0.0) / TRUST_HALF_LIFE_DAYS)
    return 0.30 * recency + 0.45 * EVIDENCE_WEIGHT.get(evidence, 0.30) + 0.25 * trust


def load_trust(conn: sqlite3.Connection, agent: str, category: str) -> float:
    """Effective trust for (agent, category), baseline when no row exists."""
    try:
        row = conn.execute(
            "SELECT score, updated_at FROM agent_trust WHERE agent = ? AND category = ?",
            (agent, category),
        ).fetchone()
    except sqlite3.OperationalError:
        return TRUST_BASELINE
    if row is None:
        return TRUST_BASELINE
    raw = float(row["score"])
    try:
        updated = timeutil.parse(str(row["updated_at"]))
        age = max(0.0, (timeutil.now() - updated).total_seconds() / 86400.0)
    except Exception:
        return TRUST_BASELINE
    return effective_trust(raw, age)


def snapshot_and_apply_trust(
    conn: sqlite3.Connection, agent: str, category: str, *, positive: bool
) -> dict[str, Any] | None:
    """Snapshot `agent_trust` before updating it, returning the snapshot for undo.

    Uses the caller's active transaction when `conn.in_transaction` is True, otherwise opens
    one. Returns `None` when `agent_trust` is absent (pre-0019 database).
    """
    now_dt = timeutil.now()
    now = timeutil.iso(now_dt)
    try:
        with transaction(conn):
            row = conn.execute(
                "SELECT score, verified, failures, updated_at "
                "FROM agent_trust WHERE agent = ? AND category = ?",
                (agent, category),
            ).fetchone()
            if row is not None:
                raw = float(row["score"])
                before: dict[str, Any] = {
                    "existed": True,
                    "agent": agent,
                    "category": category,
                    "score": raw,
                    "verified": int(row["verified"]),
                    "failures": int(row["failures"]),
                    "updated_at": str(row["updated_at"]),
                }
                try:
                    updated = timeutil.parse(str(row["updated_at"]))
                    age = max(0.0, (now_dt - updated).total_seconds() / 86400.0)
                    cur = effective_trust(raw, age)
                except Exception:
                    cur = TRUST_BASELINE
            else:
                before = {"existed": False, "agent": agent, "category": category}
                cur = TRUST_BASELINE
            if positive:
                nxt = _clamp(cur + 0.12 * (1.0 - cur))
                conn.execute(
                    "INSERT INTO agent_trust "
                    "(agent, category, score, verified, failures, updated_at) "
                    "VALUES (?, ?, ?, 1, 0, ?) ON CONFLICT(agent, category) DO UPDATE SET "
                    "score = excluded.score, verified = verified + 1, "
                    "updated_at = excluded.updated_at",
                    (agent, category, nxt, now),
                )
            else:
                nxt = _clamp(cur - 0.20 * cur)
                conn.execute(
                    "INSERT INTO agent_trust "
                    "(agent, category, score, verified, failures, updated_at) "
                    "VALUES (?, ?, ?, 0, 1, ?) ON CONFLICT(agent, category) DO UPDATE SET "
                    "score = excluded.score, failures = failures + 1, "
                    "updated_at = excluded.updated_at",
                    (agent, category, nxt, now),
                )
            return before
    except sqlite3.OperationalError:
        return None


def apply_outcome(conn: sqlite3.Connection, agent: str, category: str, *, positive: bool) -> None:
    """Record a verified success / poisoning or failure in `agent_trust`.

    Decays any existing stored score to `now` before applying the update so inactivity
    never causes a positive outcome to lower effective trust or a failure to raise it.
    Success: `next = clamp(cur + 0.12*(1-cur))`; failure:
    `next = clamp(cur - 0.20*cur)`. No-op when the table is absent
    (pre-0019 database during a rolling upgrade).
    """
    snapshot_and_apply_trust(conn, agent, category, positive=positive)
