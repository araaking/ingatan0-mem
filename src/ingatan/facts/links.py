"""Lightweight relation edges between facts (`related_to`, `part_of`) and `pin` curation."""

from __future__ import annotations

import sqlite3
from contextlib import nullcontext
from typing import Any

from ingatan import audit
from ingatan.db import transaction
from ingatan.errors import NotFoundError, ValidationError
from ingatan.facts._util import is_closed, now_iso, reload_open, resolve_conflicts
from ingatan.scope import Context, find_fact

__all__ = [
    "RELATIONS",
    "link_facts",
    "pin_cap_message",
    "pinned_in_tier",
    "related_ids",
    "set_pinned",
    "unlink_facts",
]

RELATIONS = ("related_to", "part_of", "derived_from")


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


_ACYCLIC_RELATIONS = frozenset({"derived_from", "part_of"})


def _creates_cycle(ctx: Context, src_id: str, dst_id: str, relation: str) -> bool:
    """True if adding `src_id --relation--> dst_id` would create a directed cycle."""
    if relation not in _ACYCLIC_RELATIONS:
        return False
    seen: set[str] = set()
    stack: list[str] = [dst_id]
    while stack:
        current = stack.pop()
        if current == src_id:
            return True
        if current in seen:
            continue
        seen.add(current)
        rows = ctx.business.execute(
            "SELECT dst_id FROM edges WHERE src_id = ? AND relation = ?",
            (current, relation),
        ).fetchall()
        for r in rows:
            nxt = str(r["dst_id"])
            if nxt not in seen:
                stack.append(nxt)
    return False


def link_facts(
    ctx: Context,
    src_id: str,
    dst_id: str,
    *,
    relation: str = "related_to",
    _audit: bool = True,
    _resolved_out: list[int] | None = None,
) -> bool:
    """Link two open, visible facts in `edges` (stored in `business.db`).

    Also resolves any open conflict pair between the two facts since they are explicitly
    complementary. Returns True if a new edge was inserted, False if it already existed.
    Rejects cycles on `derived_from` and `part_of`.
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

    needs_glob = src[0] is ctx.glob or dst[0] is ctx.glob
    now = now_iso()
    with transaction(ctx.business), transaction(ctx.glob) if needs_glob else nullcontext():
        # Re-validate existence, visibility, openness, and acyclicity under the write lock.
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
        if _creates_cycle(ctx, src_id, dst_id, relation):
            raise ValidationError(
                f"Cannot link {src_id} -> {dst_id} ({relation}): it would create a cycle."
            )
        cur = ctx.business.execute(
            "INSERT OR IGNORE INTO edges (src_id, dst_id, relation, created_at) "
            "VALUES (?, ?, ?, ?)",
            (src_id, dst_id, relation, now),
        )
        created = cur.rowcount > 0
        resolved = resolve_conflicts(ctx, src_id, "link", only_with=[dst_id])
        if _resolved_out is not None and resolved:
            _resolved_out.extend(resolved)
        if _audit and (created or resolved):
            log_tier, log_owner = _edge_log_scope(ctx, src[1], dst[1])
            before_edge: dict[str, Any] | None = (
                None if created else {"src_id": src_id, "dst_id": dst_id, "relation": relation}
            )
            audit.write(
                ctx.business,
                agent=ctx.scope.agent,
                **audit.pass_kwargs(ctx),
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
    needs_glob = src[0] is ctx.glob or dst[0] is ctx.glob
    with transaction(ctx.business), transaction(ctx.glob) if needs_glob else nullcontext():
        src = find_fact(ctx, src_id)
        if src is None:
            raise NotFoundError(f"No fact {src_id}.")
        dst = find_fact(ctx, dst_id)
        if dst is None:
            raise NotFoundError(f"No fact {dst_id}.")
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
                **audit.pass_kwargs(ctx),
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


def pinned_in_tier(ctx: Context, tier: str) -> list[sqlite3.Row]:
    """Open (including future-scheduled) pinned facts in `tier` visible to `ctx`, least used first.

    Counting future-scheduled pinned facts prevents bypassing `max_pinned` by scheduling
    facts with `valid_from` in the future.
    """
    conn = ctx.conn_for_tier(tier)
    open_sql = (
        "((valid_to IS NULL OR valid_to > :now) AND superseded_by IS NULL AND retracted_at IS NULL)"
    )
    where = f"{open_sql} AND pinned = 1 AND tier = :tier AND {ctx.visible_sql(conn)}"
    if tier == "agent":
        where += " AND agent = :agent"
    return list(
        conn.execute(
            f"SELECT id, text, use_count, last_used, seq FROM facts WHERE {where} "
            "ORDER BY use_count ASC, coalesce(last_used, '') ASC, seq ASC",
            {"now": now_iso(), "tier": tier, **ctx.params},
        ).fetchall()
    )


def pin_cap_message(
    tier: str, rows: list[sqlite3.Row], cap: int, *, saved_unpinned: bool = False
) -> str:
    """Explain that `tier` reached `max_pinned`, listing the least-used pinned fact ids."""
    examples = ", ".join(f"{r['id']} ({' '.join(str(r['text']).split())[:50]})" for r in rows[:5])
    if saved_unpinned:
        base = (
            f" Saved unpinned because the {tier} tier already has {len(rows)} pinned fact(s) "
            f"(limit {cap}). Ask the user to unpin one with `ingatan unpin <id>` rather than "
            "retrying."
        )
    else:
        base = (
            f"Tier '{tier}' already has {len(rows)} pinned fact(s) (limit {cap}). "
            "Unpin one first with `ingatan unpin <id>`."
        )
    if examples:
        base += f" Least used pinned: {examples}."
    return base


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
        if nxt:
            tier = str(row["tier"])
            cap = ctx.scope.max_pinned
            current = pinned_in_tier(ctx, tier)
            if len(current) >= cap:
                raise ValidationError(pin_cap_message(tier, current, cap, saved_unpinned=False))
        conn.execute("UPDATE facts SET pinned = ? WHERE id = ?", (1 if nxt else 0, fact_id))
        if _audit:
            audit.write(
                conn,
                agent=ctx.scope.agent,
                **audit.pass_kwargs(ctx),
                op="pin",
                fact_id=fact_id,
                tier=str(row["tier"]),
                owner=str(row["agent"]),
                before={"pinned": prev},
                after={"pinned": nxt},
            )
