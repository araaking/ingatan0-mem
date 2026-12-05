"""Memory hygiene: orphan metadata, overdue facts, and tombstones (`doctor --deep`, `gc`).

Only this business's file plus `global.db` are ever inspected — never another business.
Orphan `edges`/`conflicts` id references can be left behind when a `global` fact is
forgotten from a different business than the one that linked or paired it (see
`facts.forget`); they carry only `f_...` ids, never content.
"""

from __future__ import annotations

from dataclasses import dataclass

from ingatan import timeutil
from ingatan.db import transaction
from ingatan.facts.forget import purge_freed_bytes
from ingatan.scope import Context
from ingatan.search import is_valid_sql

__all__ = ["GcReport", "HygieneReport", "collect_garbage", "inspect_hygiene"]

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


@dataclass(frozen=True)
class GcReport:
    """What `collect_garbage` removed (or would remove, with `dry_run`)."""

    dry_run: bool = False
    removed_edges: int = 0
    removed_conflicts: int = 0


def _fact_exists(ctx: Context, fid: str) -> bool:
    return any(
        conn.execute("SELECT 1 FROM facts WHERE id = ?", (fid,)).fetchone() is not None
        for conn in ctx.connections()
    )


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
    """Whether an existing fact is closed (superseded, expired, or retracted)."""
    now = timeutil.iso(timeutil.now())
    for conn in ctx.connections():
        row = conn.execute("SELECT * FROM facts WHERE id = ?", (fid,)).fetchone()
        if row is not None:
            valid = str(row["valid_from"] or "") <= now and (
                row["valid_to"] is None or str(row["valid_to"] or "") > now
            )
            closed = (
                row["superseded_by"] is not None or row["retracted_at"] is not None or not valid
            )
            return closed
    return False


def inspect_hygiene(ctx: Context) -> HygieneReport:
    """Read-only hygiene counts for the caller's business + `global.db`."""
    orphan_edges, orphan_conflicts = _orphan_counts(ctx)
    stale = 0
    for row in ctx.business.execute(
        "SELECT fact_a, fact_b FROM conflicts WHERE resolved_at IS NULL"
    ).fetchall():
        a, b = str(row["fact_a"]), str(row["fact_b"])
        if not (_fact_exists(ctx, a) or _fact_exists(ctx, b)):
            continue
        if _is_closed(ctx, a) or _is_closed(ctx, b):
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
        "SELECT count(*) FROM episodes WHERE extract_failures >= ?",
        (_LEFT_OUT_THRESHOLD,),
    ).fetchone()[0]
    left_out_notes = ctx.business.execute(
        "SELECT count(*) FROM notes WHERE extract_failures >= ?",
        (_LEFT_OUT_THRESHOLD,),
    ).fetchone()[0]
    return HygieneReport(
        orphan_edges=orphan_edges,
        orphan_conflicts=orphan_conflicts,
        stale_open_conflicts=stale,
        overdue_facts=int(overdue),
        retracted_tombstones=int(tombstones),
        left_out_episodes=int(left_out_episodes),
        left_out_notes=int(left_out_notes),
    )


def collect_garbage(ctx: Context, *, dry_run: bool = True) -> GcReport:
    """Delete dangling `edges`/`conflicts` (endpoints gone from both files).

    Never touches `facts`, `log` or `proposals`, and never touches a conflict whose
    facts still exist, so `undo` stays lossless. With `dry_run`, only counts.
    """
    orphan_edges, orphan_conflicts = _orphan_counts(ctx)
    if dry_run:
        return GcReport(
            dry_run=True, removed_edges=orphan_edges, removed_conflicts=orphan_conflicts
        )
    fact_ids = set()
    for conn in ctx.connections():
        fact_ids.update(str(row["id"]) for row in conn.execute("SELECT id FROM facts").fetchall())
    removed_edges = 0
    removed_conflicts = 0
    with transaction(ctx.business):
        for row in ctx.business.execute("SELECT src_id, dst_id FROM edges").fetchall():
            if str(row["src_id"]) not in fact_ids or str(row["dst_id"]) not in fact_ids:
                ctx.business.execute(
                    "DELETE FROM edges WHERE src_id = ? AND dst_id = ?",
                    (row["src_id"], row["dst_id"]),
                )
                removed_edges += 1
        for row in ctx.business.execute("SELECT fact_a, fact_b FROM conflicts").fetchall():
            if str(row["fact_a"]) not in fact_ids or str(row["fact_b"]) not in fact_ids:
                ctx.business.execute(
                    "DELETE FROM conflicts WHERE fact_a = ? AND fact_b = ?",
                    (row["fact_a"], row["fact_b"]),
                )
                removed_conflicts += 1
    if removed_edges or removed_conflicts:
        purge_freed_bytes(ctx.business, what="Orphan metadata")
    return GcReport(dry_run=False, removed_edges=removed_edges, removed_conflicts=removed_conflicts)
