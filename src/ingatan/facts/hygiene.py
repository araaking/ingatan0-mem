"""Memory hygiene: orphan metadata, overdue facts, and tombstones (`doctor --deep`, `gc`).

Only this business's file plus `global.db` are ever inspected — never another business.
Orphan `edges`/`conflicts` id references can be left behind when a `global` fact is
forgotten from a different business than the one that linked or paired it (see
`facts.forget`); they carry only `f_...` ids, never content.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import timedelta

from ingatan import timeutil
from ingatan.db import transaction
from ingatan.facts._util import is_closed
from ingatan.facts.forget import purge_freed_bytes
from ingatan.facts.overdue import OverdueFact
from ingatan.redact import MARKER, redact
from ingatan.scope import Context
from ingatan.search import is_valid_sql
from ingatan.search.core import RECALL_MISS_RETENTION_DAYS

__all__ = [
    "COLD_DAYS",
    "HOT_DAYS",
    "HOT_MIN_USES",
    "GcReport",
    "HygieneReport",
    "RecallGap",
    "UsageBands",
    "clear_gaps",
    "cold_facts",
    "collect_garbage",
    "inspect_hygiene",
    "list_gaps",
    "usage_bands",
]

HOT_MIN_USES = 3
HOT_DAYS = 14
COLD_DAYS = 60

# `extract.MAX_READ_FAILURES`; this module must not import `extract` (layering order), so
# the threshold is kept here as a literal.
_LEFT_OUT_THRESHOLD = 3


@dataclass(frozen=True)
class HygieneReport:
    """One read-only diagnostic view of the caller's business + `global.db`."""

    orphan_edges: int = 0
    orphan_conflicts: int = 0
    stale_open_conflicts: int = 0
    overdue_facts: int = 0
    retracted_tombstones: int = 0
    left_out_episodes: int = 0
    left_out_notes: int = 0
    tiers_over_pin_cap: dict[str, int] = field(default_factory=lambda: {})
    # Facts saved before `redact` knew the secret they hold. Ids only, never the text.
    facts_with_secrets: tuple[str, ...] = ()


@dataclass(frozen=True)
class GcReport:
    """What `collect_garbage` removed (or would remove, with `dry_run`)."""

    dry_run: bool = False
    removed_edges: int = 0
    removed_conflicts: int = 0


def _orphan_counts(ctx: Context) -> tuple[int, int]:
    """`(orphan_edges, orphan_conflicts)` whose endpoints are gone from both files."""
    edge_ids = set()
    for conn in ctx.connections():
        edge_ids.update(str(row["id"]) for row in conn.execute("SELECT id FROM facts").fetchall())
    edges = 0
    conflicts = 0
    for row in ctx.business.execute("SELECT src_id, dst_id FROM edges").fetchall():
        if str(row["src_id"]) not in edge_ids or str(row["dst_id"]) not in edge_ids:
            edges += 1
    for row in ctx.business.execute("SELECT fact_a, fact_b FROM conflicts").fetchall():
        if str(row["fact_a"]) not in edge_ids or str(row["fact_b"]) not in edge_ids:
            conflicts += 1
    return edges, conflicts


def _is_closed(ctx: Context, fid: str) -> bool:
    """Whether an existing fact is closed (superseded, expired, or retracted).

    A scheduled fact (`valid_from` in the future) is not closed: it is the same rule
    `is_closed` applies everywhere else.
    """
    for conn in ctx.connections():
        row = conn.execute("SELECT * FROM facts WHERE id = ?", (fid,)).fetchone()
        if row is not None:
            return is_closed(row)
    return False


def _closed_map(ctx: Context, ids: set[str]) -> dict[str, bool]:
    """Map each existing fact id in `ids` to whether it is closed, in one query per file."""
    if not ids:
        return {}
    wanted = json.dumps(sorted(ids))
    closed_by_id: dict[str, bool] = {}
    for conn in ctx.connections():
        rows = conn.execute(
            "SELECT id, valid_to, superseded_by, retracted_at FROM facts "
            "WHERE id IN (SELECT value FROM json_each(:ids))",
            {"ids": wanted},
        ).fetchall()
        for row in rows:
            closed_by_id[str(row["id"])] = is_closed(row)
    return closed_by_id


def _facts_with_secrets(ctx: Context) -> tuple[str, ...]:
    """Visible facts, closed ones too, in which `redact` now finds something it once missed."""
    found: list[str] = []
    for conn in ctx.connections():
        for row in conn.execute(
            f"SELECT id, text, entities, keywords FROM facts WHERE {ctx.visible_sql(conn)} "
            "ORDER BY id",
            ctx.params,
        ):
            parts = (str(row["text"]), str(row["entities"]), str(row["keywords"]))
            if any(redact(part).count(MARKER) > part.count(MARKER) for part in parts):
                found.append(str(row["id"]))
    return tuple(found)


def inspect_hygiene(ctx: Context) -> HygieneReport:
    """Read-only hygiene counts for the caller's business + `global.db`."""
    orphan_edges, orphan_conflicts = _orphan_counts(ctx)
    open_conflicts = ctx.business.execute(
        "SELECT fact_a, fact_b FROM conflicts WHERE resolved_at IS NULL"
    ).fetchall()
    conflict_ids = {str(fid) for row in open_conflicts for fid in (row["fact_a"], row["fact_b"])}
    closed_by_id = _closed_map(ctx, conflict_ids)
    stale = 0
    for row in open_conflicts:
        a, b = str(row["fact_a"]), str(row["fact_b"])
        if a not in closed_by_id or b not in closed_by_id:
            continue
        if closed_by_id[a] or closed_by_id[b]:
            stale += 1
    now = timeutil.iso(timeutil.now())
    overdue = 0
    tombstones = 0
    for conn in ctx.connections():
        overdue += conn.execute(
            f"SELECT count(*) FROM facts WHERE {is_valid_sql()} "
            "AND kind = 'volatile' AND review_after IS NOT NULL AND review_after < :now "
            f"AND {ctx.visible_sql(conn)}",
            {"now": now, **ctx.params},
        ).fetchone()[0]
        tombstones += conn.execute(
            "SELECT count(*) FROM facts WHERE retracted_at IS NOT NULL "
            f"AND {ctx.visible_sql(conn)}",
            ctx.params,
        ).fetchone()[0]
    left_out_episodes = ctx.business.execute(
        "SELECT count(*) FROM episodes WHERE agent = ? AND status = 'pending' "
        "AND extract_failures >= ?",
        (ctx.scope.agent, _LEFT_OUT_THRESHOLD),
    ).fetchone()[0]
    left_out_notes = ctx.business.execute(
        "SELECT count(*) FROM notes WHERE extracted_at IS NULL AND extract_failures >= ?",
        (_LEFT_OUT_THRESHOLD,),
    ).fetchone()[0]
    cap = ctx.scope.max_pinned
    tiers_over_pin_cap: dict[str, int] = {}
    for tier_name in ("agent", "business", "global"):
        conn = ctx.conn_for_tier(tier_name)
        where = f"{is_valid_sql()} AND pinned = 1 AND tier = :tier AND {ctx.visible_sql(conn)}"
        if tier_name == "agent":
            where += " AND agent = :agent"
        count = int(
            conn.execute(
                f"SELECT count(*) FROM facts WHERE {where}",
                {"now": now, "tier": tier_name, **ctx.params},
            ).fetchone()[0]
        )
        if count > cap:
            tiers_over_pin_cap[tier_name] = count
    return HygieneReport(
        orphan_edges=orphan_edges,
        orphan_conflicts=orphan_conflicts,
        stale_open_conflicts=stale,
        overdue_facts=int(overdue),
        retracted_tombstones=int(tombstones),
        left_out_episodes=int(left_out_episodes),
        left_out_notes=int(left_out_notes),
        tiers_over_pin_cap=tiers_over_pin_cap,
        facts_with_secrets=_facts_with_secrets(ctx),
    )


def collect_garbage(ctx: Context, *, dry_run: bool = True) -> GcReport:
    """Delete dangling `edges`/`conflicts` (endpoints gone from both files).

    Never touches `facts`, `log` or `proposals`, and never touches a conflict whose
    facts still exist, so `undo` stays lossless. With `dry_run`, only counts.
    """
    if dry_run:
        orphan_edges, orphan_conflicts = _orphan_counts(ctx)
        return GcReport(
            dry_run=True, removed_edges=orphan_edges, removed_conflicts=orphan_conflicts
        )
    removed_edges = 0
    removed_conflicts = 0
    with transaction(ctx.business), transaction(ctx.glob):
        fact_ids = {
            str(row["id"])
            for conn in ctx.connections()
            for row in conn.execute("SELECT id FROM facts").fetchall()
        }
        dead_edges = [
            int(row["id"])
            for row in ctx.business.execute("SELECT id, src_id, dst_id FROM edges").fetchall()
            if str(row["src_id"]) not in fact_ids or str(row["dst_id"]) not in fact_ids
        ]
        if dead_edges:
            cur = ctx.business.execute(
                "DELETE FROM edges WHERE id IN (SELECT value FROM json_each(?))",
                (json.dumps(dead_edges),),
            )
            removed_edges = cur.rowcount or len(dead_edges)
        dead_conflicts = [
            int(row["id"])
            for row in ctx.business.execute("SELECT id, fact_a, fact_b FROM conflicts").fetchall()
            if str(row["fact_a"]) not in fact_ids or str(row["fact_b"]) not in fact_ids
        ]
        if dead_conflicts:
            cur = ctx.business.execute(
                "DELETE FROM conflicts WHERE id IN (SELECT value FROM json_each(?))",
                (json.dumps(dead_conflicts),),
            )
            removed_conflicts = cur.rowcount or len(dead_conflicts)
    if removed_edges or removed_conflicts:
        purge_freed_bytes(ctx.business, what="Orphan metadata")
    return GcReport(dry_run=False, removed_edges=removed_edges, removed_conflicts=removed_conflicts)


@dataclass(frozen=True)
class UsageBands:
    """Open visible facts grouped by recall usage (F14)."""

    hot: int
    warm: int
    cold: int


@dataclass(frozen=True)
class RecallGap:
    """One recorded zero-result recall query (F14, opt-in)."""

    words: str
    count: int
    first_at: str
    last_at: str


# A fact never recalled is cold once it is older than COLD_DAYS (a fact saved a minute ago is
# not); a recalled fact is cold when its last recall is older than COLD_DAYS.
_COLD_SQL = (
    "CASE WHEN use_count = 0 OR last_used IS NULL THEN valid_from < :cold_cut "
    "ELSE last_used < :cold_cut END"
)


def usage_bands(ctx: Context) -> UsageBands:
    """Count open visible facts in hot, warm, and cold usage bands using SQL."""
    now_dt = timeutil.now()
    now = timeutil.iso(now_dt)
    hot_cutoff = timeutil.iso(now_dt - timedelta(days=HOT_DAYS))
    cold_cutoff = timeutil.iso(now_dt - timedelta(days=COLD_DAYS))
    hot = warm = cold = 0
    for conn in ctx.connections():
        row = conn.execute(
            "SELECT "
            "  coalesce(sum(CASE WHEN use_count >= :hot_n AND last_used IS NOT NULL "
            "    AND last_used >= :hot_cut THEN 1 ELSE 0 END), 0) AS hot_c, "
            f"  coalesce(sum(CASE WHEN {_COLD_SQL} THEN 1 ELSE 0 END), 0) AS cold_c, "
            "  count(*) AS total_c "
            f"FROM facts WHERE {is_valid_sql()} AND {ctx.visible_sql(conn)}",
            {
                "now": now,
                "hot_n": HOT_MIN_USES,
                "hot_cut": hot_cutoff,
                "cold_cut": cold_cutoff,
                **ctx.params,
            },
        ).fetchone()
        h = int(row["hot_c"])
        c = int(row["cold_c"])
        t = int(row["total_c"])
        hot += h
        cold += c
        warm += max(0, t - h - c)
    return UsageBands(hot=hot, warm=warm, cold=cold)


def cold_facts(ctx: Context, *, limit: int | None = None) -> list[OverdueFact]:
    """Open visible facts never recalled or not recalled in `COLD_DAYS` (never auto-deleted)."""
    now_dt = timeutil.now()
    now = timeutil.iso(now_dt)
    cold_cutoff = timeutil.iso(now_dt - timedelta(days=COLD_DAYS))
    found: list[OverdueFact] = []
    for conn in ctx.connections():
        rows = conn.execute(
            "SELECT id, text, tier, category, review_after, valid_from, last_used "
            f"FROM facts WHERE {is_valid_sql()} AND {ctx.visible_sql(conn)} "
            f"AND ({_COLD_SQL}) "
            "ORDER BY coalesce(last_used, '') ASC, valid_from ASC, id ASC",
            {"now": now, "cold_cut": cold_cutoff, **ctx.params},
        ).fetchall()
        for row in rows:
            found.append(
                OverdueFact(
                    id=str(row["id"]),
                    text=str(row["text"]),
                    tier=str(row["tier"]),
                    category=str(row["category"]),
                    review_after=str(row["last_used"] or row["valid_from"]),
                    valid_from=str(row["valid_from"]),
                )
            )
    found.sort(key=lambda f: (f.review_after, f.id))
    return found if limit is None else found[:limit]


def list_gaps(ctx: Context, *, limit: int = 50) -> list[RecallGap]:
    """Return recorded zero-result queries ordered by frequency (excluding expired rows)."""
    cutoff = timeutil.iso(timeutil.now() - timedelta(days=RECALL_MISS_RETENTION_DAYS))
    rows = ctx.business.execute(
        "SELECT words, n, first_at, last_at FROM recall_misses "
        "WHERE last_at >= ? ORDER BY n DESC, last_at DESC LIMIT ?",
        (cutoff, max(1, limit)),
    ).fetchall()
    return [
        RecallGap(
            words=str(r["words"]),
            count=int(r["n"]),
            first_at=str(r["first_at"]),
            last_at=str(r["last_at"]),
        )
        for r in rows
    ]


def clear_gaps(ctx: Context) -> int:
    """Empty the `recall_misses` table and scrub freed pages. Returns number of deleted rows."""
    with transaction(ctx.business):
        cur = ctx.business.execute("DELETE FROM recall_misses")
        removed = int(cur.rowcount or 0)
    if removed:
        purge_freed_bytes(ctx.business, what="Recall misses")
    return removed
