"""Portable filtered export: a snapshot of the facts the caller may see.

One JSON record per visible fact (across `global.db` and the caller's business file),
in the shape `ingatan import` accepts, plus `status` (`open`/`scheduled`/`retracted`/
`superseded`/`expired`), `retracted_at`, `retract_reason` and the visible
`related_to`/`part_of` edges. `seq` and `text_key` are internal and never exported.
Forgotten facts are gone from `facts`, so they never appear either.
"""

from __future__ import annotations

import sqlite3
from typing import Any

from ingatan import timeutil
from ingatan.facts._util import loads_dict, loads_list
from ingatan.scope import Context

__all__ = ["export_facts"]


def _status(row: sqlite3.Row, *, now: str) -> str:
    if row["retracted_at"] is not None:
        return "retracted"
    if row["superseded_by"] is not None:
        return "superseded"
    if row["valid_to"] is not None and str(row["valid_to"] or "") <= now:
        return "expired"
    if row["valid_from"] is not None and str(row["valid_from"] or "") > now:
        return "scheduled"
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
    now = timeutil.iso(timeutil.now())
    wanted_tiers = set(tiers) if tiers else None
    wanted_categories = set(categories) if categories else None
    wanted_ents = {e.casefold().strip() for e in (entities or []) if e.strip()}

    visible_rows: list[sqlite3.Row] = []
    visible_ids: set[str] = set()
    for conn in ctx.connections():
        rows = conn.execute(
            f"SELECT * FROM facts WHERE {ctx.visible_sql(conn)}", ctx.params
        ).fetchall()
        for row in rows:
            visible_ids.add(str(row["id"]))
        visible_rows.extend(rows)

    out: list[dict[str, Any]] = []
    for row in visible_rows:
        tier = str(row["tier"])
        if wanted_tiers is not None and tier not in wanted_tiers:
            continue
        category = str(row["category"] or "fact")
        if wanted_categories is not None and category not in wanted_categories:
            continue
        row_ents = {e.casefold().strip() for e in loads_list(str(row["entities"]))}
        if wanted_ents and not (wanted_ents & row_ents):
            continue
        status = _status(row, now=now)
        if status == "retracted":
            if not include_retracted:
                continue
        elif status not in ("open", "scheduled") and not include_closed:
            continue
        links: dict[str, list[str]] = {"related_to": [], "part_of": [], "derived_from": []}
        # `edges` always live in the business file (global-to-global too); querying
        # the fact's own file would miss them for global facts. Only visible targets
        # are exported so another agent's private fact ids are never leaked.
        for edge in ctx.business.execute(
            "SELECT dst_id, relation FROM edges "
            "WHERE src_id = ? AND relation IN ('related_to', 'part_of', 'derived_from') "
            "ORDER BY id ASC",
            (str(row["id"]),),
        ).fetchall():
            dst_id = str(edge["dst_id"])
            if dst_id in visible_ids:
                links[str(edge["relation"])].append(dst_id)
        basis = str(row["basis"]) if "basis" in tuple(row.keys()) and row["basis"] else "stated"
        slot = str(row["slot"]) if "slot" in tuple(row.keys()) and row["slot"] else None
        record: dict[str, Any] = {
            "id": str(row["id"]),
            "text": str(row["text"]),
            "entities": loads_list(str(row["entities"])),
            "keywords": loads_list(str(row["keywords"])),
            "tier": tier,
            "kind": str(row["kind"]),
            "category": category,
            "pinned": bool(row["pinned"]),
            "basis": basis,
            **({"slot": slot} if slot is not None else {}),
            "valid_from": str(row["valid_from"] or ""),
            "review_after": str(row["review_after"] or ""),
            "review_interval_days": (
                int(row["review_interval_days"]) if row["review_interval_days"] else None
            ),
            "source": loads_dict(str(row["source"])),
            "status": status,
            "retracted_at": (
                str(row["retracted_at"] or "") or None if status == "retracted" else None
            ),
            "retract_reason": (
                str(row["retract_reason"] or "") or None if status == "retracted" else None
            ),
            **links,
        }
        if include_closed and status in ("superseded", "expired"):
            record["valid_to"] = str(row["valid_to"] or "") or None
            record["superseded_by"] = str(row["superseded_by"] or "") or None
        out.append(record)
    return out
