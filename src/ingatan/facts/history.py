"""`history`: log entries for one fact id or for every fact linked to an entity."""

from __future__ import annotations

import json
import re

from ingatan import audit
from ingatan.errors import NotFoundError
from ingatan.facts._util import loads_list
from ingatan.scope import Context

__all__ = ["history"]


def history(ctx: Context, id_or_entity: str) -> list[audit.LogEntry]:
    """Oldest first, scope filtered. An id the caller cannot see is `NotFoundError`."""
    key = id_or_entity.strip()
    if key.startswith(("f_", "p_")):
        return _by_id(ctx, key)
    return _by_entity(ctx, key)


def _by_id(ctx: Context, key: str) -> list[audit.LogEntry]:
    if key.startswith("p_") and not _own_proposal(ctx, key):
        raise NotFoundError(f"No history for {key}.")
    return _entries_by_fact_ids(ctx, [key], require_some=True)


def _own_proposal(ctx: Context, proposal_id: str) -> bool:
    return any(
        conn.execute(
            "SELECT 1 FROM proposals WHERE id = ? AND agent = ?", (proposal_id, ctx.scope.agent)
        ).fetchone()
        for conn in ctx.connections()
    )


def _entries_by_fact_ids(
    ctx: Context, ids: list[str], *, require_some: bool = False
) -> list[audit.LogEntry]:
    """Log entries of `ids`, plus the ones that name any of them in `affects`.

    Approval and rejection entries belong to the proposal or the new fact, but they also
    changed this fact (closed it, cleared its pending mark): they include it in `affects`.
    """
    if not ids:
        if require_some:
            raise NotFoundError(f"No history for {ids[0] if ids else ''}.")
        return []
    found = {e.id: e for e in audit.entries(ctx, fact_ids=ids)}
    for conn in ctx.connections():
        rows = conn.execute(
            f"SELECT id FROM log WHERE {ctx.visible_sql(conn, owner_column='owner')} "
            "AND EXISTS (SELECT 1 FROM json_each(json_extract(change, '$.after.affects')) "
            "WHERE value IN (SELECT value FROM json_each(:ids)))",
            {"ids": json.dumps(ids), **ctx.params},
        ).fetchall()
        for r in rows:
            if r["id"] not in found:  # an entry already found is not read a second time
                found[r["id"]] = audit.get(ctx, r["id"])
    if require_some and not found:
        raise NotFoundError(f"No history for {ids[0]}.")
    return sorted(found.values(), key=lambda e: (e.ts, e.id))


def _quoted(text: str) -> str:
    """`text` as one FTS5 string (mirrors `search.core._quoted`).

    Quotes are doubled and control characters become spaces, so no text can make the
    query a syntax error."""
    cleaned = re.sub(r"[\x00-\x1f\x7f-\x9f]", " ", text)
    return '"' + cleaned.replace('"', '""') + '"'


def _fact_ids_for_entity(ctx: Context, name: str) -> list[str]:
    """Fact ids of `ctx` whose `entities` list contains exactly `name` (casefolded).

    The word index answers the lookup; a JSON column scan exists only for symbolic names
    the word index cannot tokenize."""
    wanted = name.casefold().strip()
    ids: list[str] = []
    if re.search(r"[^\W_]+", name, re.UNICODE):
        query = f"entities : {_quoted(name)}"
        for conn in ctx.connections():
            rows = conn.execute(
                "SELECT f.id, f.entities FROM facts_fts JOIN facts f "
                "ON f.seq = facts_fts.rowid "
                "WHERE facts_fts MATCH :q "
                f"AND {ctx.visible_sql(conn, alias='f')}",
                {"q": query, **ctx.params},
            ).fetchall()
            ids.extend(
                str(r["id"])
                for r in rows
                if wanted in {e.casefold().strip() for e in loads_list(str(r["entities"]))}
            )
    else:
        for conn in ctx.connections():
            rows = conn.execute(
                "SELECT f.id, f.entities FROM facts f "
                f"WHERE {ctx.visible_sql(conn, alias='f')} "
                "AND EXISTS (SELECT 1 FROM json_each(f.entities) j WHERE trim(j.value) = :name)",
                {"name": name, **ctx.params},
            ).fetchall()
            ids.extend(
                str(r["id"])
                for r in rows
                if wanted in {e.casefold().strip() for e in loads_list(str(r["entities"]))}
            )
    return ids


def _by_entity(ctx: Context, name: str) -> list[audit.LogEntry]:
    if not name.casefold():
        return []
    return _entries_by_fact_ids(ctx, _fact_ids_for_entity(ctx, name))
