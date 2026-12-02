"""Lightweight relation edges between facts (`related_to`, `part_of`) and `pin` curation."""

from __future__ import annotations

import sqlite3
from typing import Any

from ingatan import audit
from ingatan.db import transaction
from ingatan.errors import NotFoundError, ValidationError
from ingatan.facts._util import is_closed, now_iso, reload_open, resolve_conflicts
from ingatan.scope import Context, find_fact

__all__ = ["RELATIONS", "link_facts", "related_ids", "set_pinned", "unlink_facts"]

RELATIONS = ("related_to", "part_of")


def _edge_log_scope(ctx: Context, src_row: sqlite3.Row, dst_row: sqlite3.Row) -> tuple[str, str]:
    """Tier and owner recorded in `business.db` for an edge log entry.

    `business.db`'s visibility filter only exposes `business` and owner-matched
    `agent` rows (never `global`), so any link touching an `agent` fact must be
    logged as private `agent` tier, and shared links as `business`.
    """
    if src_row["tier"] == "agent":
        return "agent", str(src_row["agent"])
    if dst_row["tier"] == "agent":
        return "agent", str(dst_row["agent"])
    return "business", ctx.scope.agent


def link_facts(
    ctx: Context,
    src_id: str,
    dst_id: str,
    *,
    relation: str = "related_to",
    _audit: bool = True,
) -> bool:
    """Link two open, visible facts in `edges` (stored in `business.db`).

    Also resolves any open conflict pair between the two facts since they are explicitly
    complementary. Returns True if a new edge was inserted, False if it already existed.
    """
    if relation not in RELATIONS:
        raise ValidationError(f"Unknown relation '{relation}'. Use one of: {', '.join(RELATIONS)}.")
    if src_id == dst_id:
        raise ValidationError("A fact cannot be linked to itself.")
    src = find_fact(ctx, src_id)
    if src is None:
        raise NotFoundError(f"No fact {src_id}.")
    dst = find_fact(ctx, dst_id)
    if dst is None:
        raise NotFoundError(f"No fact {dst_id}.")
    if is_closed(src[1]):
        raise ValidationError(f"Fact {src_id} is closed and cannot be linked.")
    if is_closed(dst[1]):
        raise ValidationError(f"Fact {dst_id} is closed and cannot be linked.")

    now = now_iso()
    with transaction(ctx.business):
        cur = ctx.business.execute(
            "INSERT OR IGNORE INTO edges (src_id, dst_id, relation, created_at) "
            "VALUES (?, ?, ?, ?)",
            (src_id, dst_id, relation, now),
        )
        created = cur.rowcount > 0
        resolved = resolve_conflicts(ctx, src_id, "link", only_with=[dst_id])
        if _audit and (created or resolved):
            log_tier, log_owner = _edge_log_scope(ctx, src[1], dst[1])
            before_edge: dict[str, Any] | None = (
                None if created else {"src_id": src_id, "dst_id": dst_id, "relation": relation}
            )
            audit.write(
                ctx.business,
                agent=ctx.scope.agent,
                op="link",
                fact_id=src_id,
                tier=log_tier,
                owner=log_owner,
                before={"edge": before_edge},
                after={
                    "src_id": src_id,
                    "dst_id": dst_id,
                    "relation": relation,
                    "created_at": now,
                    "resolved_conflicts": resolved,
                },
            )
    return created


def unlink_facts(
    ctx: Context,
    src_id: str,
    dst_id: str,
    *,
    relation: str | None = None,
    _audit: bool = True,
) -> int:
    """Remove edges between `src_id` and `dst_id` (in either direction). Returns count removed.

    Both facts must be visible to the caller: an invisible fact behaves like a
    missing one, so the CLI (which acts as the user) cannot use raw ids to
    probe edges of another agent's private facts.
    """
    if relation is not None and relation not in RELATIONS:
        raise ValidationError(f"Unknown relation '{relation}'. Use one of: {', '.join(RELATIONS)}.")
    src = find_fact(ctx, src_id)
    if src is None:
        raise NotFoundError(f"No fact {src_id}.")
    dst = find_fact(ctx, dst_id)
    if dst is None:
        raise NotFoundError(f"No fact {dst_id}.")
    with transaction(ctx.business):
        if relation is not None:
            existing = ctx.business.execute(
                "SELECT src_id, dst_id, relation, created_at FROM edges "
                "WHERE relation = ? AND "
                "((src_id = ? AND dst_id = ?) OR (src_id = ? AND dst_id = ?)) "
                "ORDER BY id ASC",
                (relation, src_id, dst_id, dst_id, src_id),
            ).fetchall()
            cur = ctx.business.execute(
                "DELETE FROM edges WHERE relation = ? AND "
                "((src_id = ? AND dst_id = ?) OR (src_id = ? AND dst_id = ?))",
                (relation, src_id, dst_id, dst_id, src_id),
            )
        else:
            existing = ctx.business.execute(
                "SELECT src_id, dst_id, relation, created_at FROM edges "
                "WHERE (src_id = ? AND dst_id = ?) OR (src_id = ? AND dst_id = ?) "
                "ORDER BY id ASC",
                (src_id, dst_id, dst_id, src_id),
            ).fetchall()
            cur = ctx.business.execute(
                "DELETE FROM edges WHERE "
                "(src_id = ? AND dst_id = ?) OR (src_id = ? AND dst_id = ?)",
                (src_id, dst_id, dst_id, src_id),
            )
        if _audit and cur.rowcount > 0:
            log_tier, log_owner = _edge_log_scope(ctx, src[1], dst[1])
            removed_edges = [
                {
                    "src_id": str(r["src_id"]),
                    "dst_id": str(r["dst_id"]),
                    "relation": str(r["relation"]),
                    "created_at": str(r["created_at"]),
                }
                for r in existing
            ]
            audit.write(
                ctx.business,
                agent=ctx.scope.agent,
                op="unlink",
                fact_id=src_id,
                tier=log_tier,
                owner=log_owner,
                before={"edges": removed_edges},
                after={
                    "dst_id": dst_id,
                    "relation": relation,
                    "removed": cur.rowcount,
                },
            )
    return cur.rowcount


def related_ids(ctx: Context, fact_id: str) -> list[tuple[str, str]]:
    """Return `(other_fact_id, relation)` pairs linked to `fact_id`."""
    rows = ctx.business.execute(
        "SELECT CASE WHEN src_id = :id THEN dst_id ELSE src_id END AS other, relation "
        "FROM edges WHERE src_id = :id OR dst_id = :id ORDER BY id ASC",
        {"id": fact_id},
    ).fetchall()
    return [(str(r["other"]), str(r["relation"])) for r in rows]


def set_pinned(ctx: Context, fact_id: str, pinned: bool, *, _audit: bool = True) -> None:
    """Pin or unpin an open visible fact so it stays prioritized in `brief` and `recall`."""
    found = find_fact(ctx, fact_id)
    if found is None:
        raise NotFoundError(f"No fact {fact_id}.")
    conn, row = found
    if is_closed(row):
        raise ValidationError(f"Fact {fact_id} is closed.")
    nxt = bool(pinned)
    if bool(row["pinned"]) == nxt:
        return
    with transaction(conn):
        # Read again under the write lock: the log entry holds the value replaced now.
        row = reload_open(conn, fact_id)
        prev = bool(row["pinned"])
        if prev == nxt:
            return
        conn.execute("UPDATE facts SET pinned = ? WHERE id = ?", (1 if nxt else 0, fact_id))
        if _audit:
            audit.write(
                conn,
                agent=ctx.scope.agent,
                op="pin",
                fact_id=fact_id,
                tier=str(row["tier"]),
                owner=str(row["agent"]),
                before={"pinned": prev},
                after={"pinned": nxt},
            )
