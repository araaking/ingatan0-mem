"""Facts past their review date, and a one-screen count of what memory holds.

`overdue_facts` lists the open volatile facts whose `review_after` has passed: the ones
`recall` and `brief` mark "check first". `ingatan review` walks them with the user, one
answer per fact, each through the function an agent would use (`confirm`, `supersede`,
`retract`), so every answer is in the log and can be undone.

`memory_status` counts what the caller can see in this business and the global tier.
Both only read, and only this business's file plus `global.db`.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

from ingatan import timeutil
from ingatan.facts.review import open_pairs
from ingatan.scope import Context
from ingatan.search import is_valid_sql
from ingatan.search.feedback import misleading_fact_ids

__all__ = ["MemoryStatus", "OverdueFact", "memory_status", "overdue_facts"]


@dataclass(frozen=True)
class OverdueFact:
    id: str
    text: str
    tier: str
    category: str
    review_after: str
    valid_from: str


@dataclass(frozen=True)
class MemoryStatus:
    """Counts of what the caller can see. `facts` is per tier, open facts only."""

    business: str
    agent: str
    facts: dict[str, int]
    overdue: int
    open_conflicts: int
    pending_proposals: int
    pending_episodes: int
    notes: int
    note_files: int
    retracted: int
    closed: int


_OVERDUE = "kind = 'volatile' AND review_after IS NOT NULL AND review_after < :now"


def overdue_facts(ctx: Context, *, limit: int | None = None) -> list[OverdueFact]:
    """Open volatile facts past `review_after`, most overdue first.

    A fact that waits on a proposal is left out: its "check first" is answered in
    `ingatan proposals`, not here.
    """
    now = timeutil.iso(timeutil.now())
    misleading = misleading_fact_ids(ctx, reference=timeutil.parse(now))
    found: list[OverdueFact] = []
    seen: set[str] = set()
    for conn in ctx.connections():
        rows = conn.execute(
            f"SELECT id, text, tier, category, review_after, valid_from FROM facts "
            f"WHERE {is_valid_sql()} AND {_OVERDUE} AND pending_proposal IS NULL "
            f"AND {ctx.visible_sql(conn)}",
            {"now": now, **ctx.params},
        ).fetchall()
        for row in rows:
            fid = str(row["id"])
            seen.add(fid)
            found.append(
                OverdueFact(
                    id=fid,
                    text=str(row["text"]),
                    tier=str(row["tier"]),
                    category=str(row["category"]),
                    review_after=str(row["review_after"]),
                    valid_from=str(row["valid_from"]),
                )
            )
        remaining = sorted(misleading - seen)
        if remaining:
            m_rows = conn.execute(
                f"SELECT id, text, tier, category, review_after, valid_from FROM facts "
                f"WHERE id IN (SELECT value FROM json_each(:ids)) "
                f"AND {is_valid_sql()} AND pending_proposal IS NULL "
                f"AND {ctx.visible_sql(conn)}",
                {"ids": json.dumps(remaining), "now": now, **ctx.params},
            ).fetchall()
            for row in m_rows:
                fid = str(row["id"])
                seen.add(fid)
                found.append(
                    OverdueFact(
                        id=fid,
                        text=str(row["text"]),
                        tier=str(row["tier"]),
                        category=str(row["category"]),
                        review_after=str(row["review_after"] or row["valid_from"]),
                        valid_from=str(row["valid_from"]),
                    )
                )
    found.sort(key=lambda fact: (fact.review_after, fact.id))
    return found if limit is None else found[:limit]


def memory_status(ctx: Context) -> MemoryStatus:
    """What memory holds for this business and agent, counted (read only)."""
    now = timeutil.iso(timeutil.now())
    params = {"now": now, **ctx.params}
    per_tier = {"agent": 0, "business": 0, "global": 0}
    overdue = retracted = closed = pending = 0
    for conn in ctx.connections():
        visible = ctx.visible_sql(conn)
        for row in conn.execute(
            f"SELECT tier, count(*) AS n FROM facts WHERE {is_valid_sql()} AND {visible} "
            "GROUP BY tier",
            params,
        ):
            per_tier[str(row["tier"])] = per_tier.get(str(row["tier"]), 0) + int(row["n"])
        overdue += int(
            conn.execute(
                f"SELECT count(*) FROM facts WHERE {is_valid_sql()} AND {_OVERDUE} AND {visible}",
                params,
            ).fetchone()[0]
        )
        retracted += int(
            conn.execute(
                f"SELECT count(*) FROM facts WHERE retracted_at IS NOT NULL AND {visible}",
                params,
            ).fetchone()[0]
        )
        closed += int(
            conn.execute(
                f"SELECT count(*) FROM facts WHERE retracted_at IS NULL AND NOT {is_valid_sql()} "
                f"AND valid_from <= :now AND {visible}",
                params,
            ).fetchone()[0]
        )
        pending += int(
            conn.execute("SELECT count(*) FROM proposals WHERE status = 'pending'").fetchone()[0]
        )
    business = ctx.business
    # Through `open_pairs`, so a pair with another agent's private fact is not counted.
    open_conflicts = len(open_pairs(ctx))
    pending_episodes = int(
        business.execute(
            "SELECT count(*) FROM episodes WHERE agent = ? AND status = 'pending' "
            "AND actor_role NOT IN ('tool', 'tool_error')",
            (ctx.scope.agent,),
        ).fetchone()[0]
    )
    notes, note_files = business.execute(
        "SELECT count(*), count(DISTINCT path) FROM notes"
    ).fetchone()
    return MemoryStatus(
        business=ctx.scope.business,
        agent=ctx.scope.agent,
        facts=per_tier,
        overdue=overdue,
        open_conflicts=open_conflicts,
        pending_proposals=pending,
        pending_episodes=pending_episodes,
        notes=int(notes),
        note_files=int(note_files),
        retracted=retracted,
        closed=closed,
    )
