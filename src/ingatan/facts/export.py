"""Portable filtered export: a snapshot of the facts the caller may see.

One JSON record per visible fact (across `global.db` and the caller's business file),
in the shape `ingatan import` accepts, plus `status` (`open`/`scheduled`/`retracted`/
`superseded`/`expired`), `retracted_at`, `retract_reason` and the visible
`related_to`/`part_of` edges. `seq` and `text_key` are internal and never exported.
Forgotten facts are gone from `facts`, so they never appear either.
"""

from __future__ import annotations

import json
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
        visible_sql = ctx.visible_sql(conn)
        for id_row in conn.execute(
            f"SELECT id FROM facts WHERE {visible_sql}", ctx.params
        ).fetchall():
            visible_ids.add(str(id_row["id"]))
        clauses = [visible_sql]
        params: dict[str, Any] = dict(ctx.params)
        if wanted_tiers is not None:
            clauses.append("tier IN (SELECT value FROM json_each(:tiers))")
            params["tiers"] = json.dumps(sorted(wanted_tiers))
        if wanted_categories is not None:
            clauses.append("coalesce(category, 'fact') IN (SELECT value FROM json_each(:cats))")
            params["cats"] = json.dumps(sorted(wanted_categories))
        rows = conn.execute(
            f"SELECT * FROM facts WHERE {' AND '.join(clauses)}", params
        ).fetchall()
        visible_rows.extend(rows)

    # Preload edges in one query (`edges` always live in the business file, including for
    # global facts). Only visible targets are kept so another agent's private ids never leak.
    edges_by_src: dict[str, dict[str, list[str]]] = {}
    for edge in ctx.business.execute(
        "SELECT src_id, dst_id, relation FROM edges "
        "WHERE relation IN ('related_to', 'part_of', 'derived_from') "
        "ORDER BY id ASC"
    ).fetchall():
        src_id = str(edge["src_id"])
        dst_id = str(edge["dst_id"])
        if src_id in visible_ids and dst_id in visible_ids:
            bucket = edges_by_src.setdefault(
                src_id, {"related_to": [], "part_of": [], "derived_from": []}
            )
            bucket[str(edge["relation"])].append(dst_id)

    out: list[dict[str, Any]] = []
    for row in visible_rows:
        tier = str(row["tier"])
        category = str(row["category"] or "fact")
        row_ents = {e.casefold().strip() for e in loads_list(str(row["entities"]))}
        if wanted_ents and not (wanted_ents & row_ents):
            continue
        status = _status(row, now=now)
        if status == "retracted":
            if not include_retracted:
                continue
        elif status not in ("open", "scheduled") and not include_closed:
            continue
        fid = str(row["id"])
        links = edges_by_src.get(fid) or {"related_to": [], "part_of": [], "derived_from": []}
        row_keys = tuple(row.keys())
        basis = str(row["basis"]) if "basis" in row_keys and row["basis"] else "stated"
        slot = str(row["slot"]) if "slot" in row_keys and row["slot"] else None
        record: dict[str, Any] = {
            "id": fid,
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
            "related_to": list(links["related_to"]),
            "part_of": list(links["part_of"]),
            "derived_from": list(links["derived_from"]),
        }
        if status in ("open", "scheduled") and row["valid_to"]:
            record["valid_to"] = str(row["valid_to"])
        if include_closed and status in ("superseded", "expired"):
            record["valid_to"] = str(row["valid_to"] or "") or None
            record["superseded_by"] = str(row["superseded_by"] or "") or None
        out.append(record)
    return out
