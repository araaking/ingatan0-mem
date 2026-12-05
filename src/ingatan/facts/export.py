"""Portable filtered export: a snapshot of the facts the caller may see.

One JSON record per visible fact (across `global.db` and the caller's business file),
in the shape `ingatan import` accepts, plus `status` (`open`/`retracted`/`superseded`/
`expired`), `retracted_at`, `retract_reason` and the visible `related_to`/`part_of` edges.
`seq` and `text_key` are internal and never exported. Forgotten facts are gone from
`facts`, so they never appear either.
"""

from __future__ import annotations

import sqlite3
from typing import Any

from ingatan.facts._util import loads_list
from ingatan.scope import Context

__all__ = ["export_facts"]


def _status(conn: sqlite3.Connection, row: sqlite3.Row, *, now: str) -> str:
    if row["retracted_at"] is not None:
        return "retracted"
    if row["superseded_by"] is not None:
        return "superseded"
    if row["valid_to"] is not None and str(row["valid_to"] or "") <= now:
        return "expired"
    if row["valid_from"] is not None and str(row["valid_from"] or "") > now:
        return "expired"
    return "open"


def export_facts(
    ctx: Context,
    *,
    tiers: list[str] | None = None,
    categories: list[str] | None = None,
    entities: list[str] | None = None,
    include_retracted: bool = True,
    include_closed: bool = False,
) -> list[dict[str, Any]]:
    """Export visible facts (agent + business + global) matching the optional filters."""
    from ingatan import timeutil

    now = timeutil.iso(timeutil.now())
    wanted_tiers = set(tiers) if tiers else None
    wanted_categories = set(categories) if categories else None
    wanted_ents = {e.casefold().strip() for e in (entities or []) if e.strip()}
    out: list[dict[str, Any]] = []
    for conn in ctx.connections():
        rows = conn.execute(
            f"SELECT * FROM facts WHERE {ctx.visible_sql(conn)}", ctx.params
        ).fetchall()
        for row in rows:
            tier = str(row["tier"])
            if wanted_tiers is not None and tier not in wanted_tiers:
                continue
            category = str(row["category"] or "fact")
            if wanted_categories is not None and category not in wanted_categories:
                continue
            row_ents = {e.casefold().strip() for e in loads_list(str(row["entities"]))}
            if wanted_ents and not (wanted_ents & row_ents):
                continue
            status = _status(conn, row, now=now)
            if status == "retracted":
                if not include_retracted:
                    continue
            elif status != "open" and not include_closed:
                continue
            links: dict[str, list[str]] = {"related_to": [], "part_of": []}
            for edge in conn.execute(
                "SELECT dst_id, relation FROM edges "
                "WHERE src_id = ? AND relation IN ('related_to', 'part_of')",
                (str(row["id"]),),
            ).fetchall():
                links[str(edge["relation"])].append(str(edge["dst_id"]))
            out.append(
                {
                    "id": str(row["id"]),
                    "text": str(row["text"]),
                    "entities": loads_list(str(row["entities"])),
                    "keywords": loads_list(str(row["keywords"])),
                    "tier": tier,
                    "kind": str(row["kind"]),
                    "category": category,
                    "pinned": bool(row["pinned"]),
                    "valid_from": str(row["valid_from"] or ""),
                    "review_after": str(row["review_after"] or ""),
                    "status": status,
                    "retracted_at": (
                        str(row["retracted_at"] or "") or None if status == "retracted" else None
                    ),
                    "retract_reason": (
                        str(row["retract_reason"] or "") or None if status == "retracted" else None
                    ),
                    **links,
                }
            )
    return out
