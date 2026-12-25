"""Append-only log of every change: write, read, scrub, diff and undo."""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import threading
import time
from dataclasses import dataclass
from typing import Any

from ingatan import timeutil
from ingatan.errors import IngatanError, NotFoundError, ValidationError
from ingatan.scope import Context

__all__ = [
    "OPS",
    "PASS_OPEN_TTL_SECONDS",
    "Diff",
    "LogEntry",
    "PassUndo",
    "active_pass_id",
    "diff",
    "digest_id",
    "entries",
    "get",
    "pass_kwargs",
    "scrub",
    "undo",
    "undo_pass",
    "write",
]

# `conflict` records pairs opened after the fact was saved (see `facts.backfill`).
OPS = frozenset(
    {
        "create",
        "supersede",
        "confirm",
        "forget",
        "propose",
        "approve",
        "reject",
        "ingest",
        "link",
        "unlink",
        "pin",
        "undo",
        "conflict",
        "retract",
        "rate",
        "decay",
    }
)

# An open consolidation pass that is older than this is treated as closed: a session that
# ended without `consolidate_done` must not keep `remember` locked for the agent.
PASS_OPEN_TTL_SECONDS = 3600


@dataclass(frozen=True)
class LogEntry:
    id: int
    ts: str
    agent: str
    op: str
    fact_id: str | None
    tier: str | None
    owner: str | None
    # {"before": {...} | None, "after": {...} | None}, or None for a content-free entry
    change: dict[str, Any] | None


@dataclass(frozen=True)
class PassUndo:
    """What `undo_pass` did: the new undo entries, and the entries that can never be undone."""

    undone: list[int]
    skipped: dict[str, int]  # op -> count, e.g. {"propose": 2}


@dataclass(frozen=True)
class Diff:
    log_id: int
    op: str
    fact_id: str | None
    before: dict[str, Any] | None
    after: dict[str, Any] | None


def digest_id(fact_id: str) -> str:
    """A short digest of a fact id: it recognises the id in a log entry without naming it.

    Entries are readable by every agent of the business, so an id the writer could not see
    (another agent's private fact) is stored as its digest, which `undo` matches against the
    ids it finds again from the edges.
    """
    return hashlib.sha256(fact_id.encode("utf-8")).hexdigest()[:16]


_ord_lock = threading.Lock()
_last_ord = 0


def _next_ord() -> int:
    """The `log.ord` of a new entry: wall-clock nanoseconds, strictly increasing in this process.

    `ts` counts whole seconds and ids order entries inside one file only, so this is what
    tells which of two entries of the two files came first. `max(..., last + 1)` keeps the
    values distinct on a clock that steps coarsely (milliseconds on older Windows Pythons)
    or goes back a little. It uses the real clock on purpose: `timeutil.now()` is frozen in
    tests, and the order of two writes inside one frozen second is what this value records.
    It is a time and never content, so `scrub` leaves it alone.
    """
    global _last_ord
    with _ord_lock:
        _last_ord = max(time.time_ns(), _last_ord + 1)
        return _last_ord


def _open_pass_id(conn: sqlite3.Connection, agent: str) -> int | None:
    """Id of `agent`'s open pass, if this process is the one running it.

    A pass is keyed by the agent name only, but the name is shared: the user's own CLI
    commands (`remember`, `import`, approvals, `link`) run under the same agent name as the
    MCP session that opened the pass. `start_pass` records the process id in the pass, and a
    pass opened by another process is not this caller's: its writes are neither refused nor
    tagged into the pass, so `undo --pass` never reverses a user's action. A pass without a
    recorded process (opened before this was added) counts for every caller, as it did.
    """
    try:
        row = conn.execute(
            "SELECT id, started_at, counts FROM passes WHERE agent = ? AND status = 'open' "
            "ORDER BY id DESC LIMIT 1",
            (agent,),
        ).fetchone()
    except sqlite3.OperationalError:
        return None
    if row is None:
        return None
    try:
        owner = json.loads(str(row["counts"] or "{}")).get("pid")
    except (ValueError, AttributeError):
        owner = None
    if isinstance(owner, int) and owner != os.getpid():
        return None
    age = (timeutil.now() - timeutil.parse(str(row["started_at"]))).total_seconds()
    return int(row["id"]) if age <= PASS_OPEN_TTL_SECONDS else None


def active_pass_id(ctx: Context) -> int | None:
    """Id of the calling agent's currently open consolidation pass, or None."""
    return _open_pass_id(ctx.business, ctx.scope.agent)


def pass_kwargs(ctx: Context) -> dict[str, Any]:
    """`write` keywords that tag an entry with the caller's open pass (any file), or `{}`.

    A pass id counts one business file, so the tag carries the business name too.
    """
    pass_id = active_pass_id(ctx)
    if pass_id is None:
        return {}
    return {"pass_id": pass_id, "pass_business": ctx.scope.business}


def _pass_sql(is_global: bool) -> str:
    """SQL that keeps the entries of pass `:pass_id` written by business `:pass_business`.

    In a business file an entry without a business name is that business's own (the lookup
    on the connection tags no name); `global.db` is shared, so there the name must match.
    """
    match = "json_extract(change, '$.pass_business')"
    own = (
        f"{match} = :pass_business"
        if is_global
        else (f"({match} IS NULL OR {match} = :pass_business)")
    )
    return f"json_extract(change, '$.pass_id') = :pass_id AND {own}"


def write(
    conn: sqlite3.Connection,
    *,
    agent: str,
    op: str,
    fact_id: str | None,
    tier: str | None,
    owner: str | None,
    before: dict[str, Any] | None,
    after: dict[str, Any] | None,
    pass_id: int | None = None,
    pass_business: str | None = None,
) -> int:
    """Append one entry and return its id. Must run inside `db.transaction`.

    `before` and `after` both None gives a content-free entry (`change` is NULL).
    When an agent has an open consolidation pass (or `pass_id` is passed), `pass_id` is
    recorded inside the `change` JSON, with `pass_business` (the business that numbers the
    pass) when given, so `ingatan log --pass N` and `undo --pass N` can inspect and reverse
    the whole pass. Pass ids restart at 1 in every business, so a write into the shared
    `global.db` must name the business (`pass_kwargs`).
    """
    if not conn.in_transaction:
        raise RuntimeError("audit.write must be called inside db.transaction(conn)")
    if op not in OPS:
        raise ValueError(f"Unknown log op '{op}'. Known ops: {', '.join(sorted(OPS))}")
    if before is None and after is None:
        change = None
    else:
        resolved_pass = (
            pass_id
            if pass_id is not None
            else (_open_pass_id(conn, agent) if op != "undo" else None)
        )
        payload: dict[str, Any] = {"before": before, "after": after}
        if resolved_pass is not None:
            payload["pass_id"] = int(resolved_pass)
            if pass_business is not None:
                payload["pass_business"] = pass_business
        change = json.dumps(payload, ensure_ascii=False)
    cursor = conn.execute(
        "INSERT INTO log (ts, agent, op, fact_id, tier, owner, change, ord) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        (timeutil.iso(timeutil.now()), agent, op, fact_id, tier, owner, change, _next_ord()),
    )
    assert cursor.lastrowid is not None
    return cursor.lastrowid


def _entry(row: sqlite3.Row) -> LogEntry:
    raw = row["change"]
    return LogEntry(
        id=row["id"],
        ts=row["ts"],
        agent=row["agent"],
        op=row["op"],
        fact_id=row["fact_id"],
        tier=row["tier"],
        owner=row["owner"],
        change=None if raw is None else json.loads(raw),
    )


def entries(
    ctx: Context,
    *,
    fact_id: str | None = None,
    fact_ids: list[str] | None = None,
    affecting: bool = False,
    pass_id: int | None = None,
    limit: int | None = None,
    newest_first: bool = False,
) -> list[LogEntry]:
    """Log entries the caller may see, from both files, in the order they were written.

    With `affecting`, the entries that name one of the facts in `affects` belong to it too: an
    approval is logged for the new fact, but it also closed the old one.
    """
    wanted: list[str] | None = None
    if fact_id is not None or fact_ids is not None:
        wanted = ([fact_id] if fact_id is not None else []) + list(fact_ids or [])
    direction = "DESC" if newest_first else "ASC"
    found: list[tuple[tuple[str, int, int], LogEntry]] = []
    for conn in ctx.connections():
        where = ctx.visible_sql(conn, owner_column="owner")
        params: dict[str, Any] = dict(ctx.params)
        sql = f"SELECT * FROM log WHERE {where}"
        if wanted is not None:
            mine = "fact_id IN (SELECT value FROM json_each(:ids))"
            if affecting:
                mine = (
                    f"({mine} OR (change IS NOT NULL AND instr(change, '\"affects\"') > 0 "
                    "AND EXISTS (SELECT 1 FROM json_each(json_extract(change, '$.after.affects')) "
                    "WHERE value IN (SELECT value FROM json_each(:ids)))))"
                )
            sql += f" AND {mine}"
            params["ids"] = json.dumps(wanted)
        if pass_id is not None:
            sql += f" AND {_pass_sql(conn is ctx.glob)}"
            params["pass_id"] = int(pass_id)
            params["pass_business"] = ctx.scope.business
        sql += f" ORDER BY ts {direction}, ord {direction}, id {direction}"
        if limit is not None:
            sql += " LIMIT :limit"
            params["limit"] = limit
        # Ids count one file only (global ones are offset), so across the two files the order
        # is `ord`, the same key the per-file query uses. Rows from before `ord` existed
        # (NULL) are older than any that has one.
        found.extend(
            ((row["ts"], row["ord"] or 0, row["id"]), _entry(row))
            for row in conn.execute(sql, params)
        )
    found.sort(key=lambda item: item[0], reverse=newest_first)
    merged = [entry for _, entry in found]
    return merged[:limit] if limit is not None else merged


def scrub(conn: sqlite3.Connection, fact_id: str) -> None:
    """Clear `change` on every entry of this fact. Used only by `forget`."""
    conn.execute("UPDATE log SET change = NULL WHERE fact_id = ?", (fact_id,))


def get(ctx: Context, log_id: int) -> LogEntry:
    """One entry by id. Missing and invisible entries both raise `NotFoundError`."""
    for conn in ctx.connections():
        where = ctx.visible_sql(conn, owner_column="owner")
        row = conn.execute(
            f"SELECT * FROM log WHERE id = :id AND {where}", {"id": log_id, **ctx.params}
        ).fetchone()
        if row is not None:
            return _entry(row)
    raise NotFoundError(f"No log entry {log_id}.")


def diff(ctx: Context, log_id: int) -> Diff:
    """Before and after of one entry. Both are None for a scrubbed or content-free entry."""
    entry = get(ctx, log_id)
    change = entry.change or {}
    return Diff(
        log_id=entry.id,
        op=entry.op,
        fact_id=entry.fact_id,
        before=change.get("before"),
        after=change.get("after"),
    )


def undo(ctx: Context, log_id: int) -> int:
    """Reverse one entry and return the id of the new `undo` entry (OQ-16).

    Handles create, supersede, confirm, approve, retract, link, unlink, pin and conflict.
    Refuses a forget ("a forget cannot be undone"), an entry with later changes to the same
    fact, and every other op.
    """
    from ingatan.audit._undo import undo_entry  # lazy: _undo imports this package

    return undo_entry(ctx, log_id)


def undo_pass(ctx: Context, pass_id: int) -> PassUndo:
    """Reverse every undoable entry written during consolidation `pass_id`, newest first.

    Entries that were already undone are skipped, so a run that stopped can be repeated.
    Entries of an op that has no undo (a proposal) are skipped and counted in `skipped`. When
    an entry that should be undoable fails, the error names what was undone before it.
    """
    # lazy: _undo imports this package
    from ingatan.audit._undo import can_undo_op, undone_by

    # Fetch newest-first ordered by `ord DESC, id DESC` across both files so dependent
    # writes (e.g. create then supersede) unwind cleanly in reverse execution order.
    rows: list[tuple[int, int, str]] = []
    for conn in ctx.connections():
        where = ctx.visible_sql(conn, owner_column="owner")
        for r in conn.execute(
            f"SELECT id, ord, op FROM log WHERE {where} "
            f"AND op != 'undo' AND {_pass_sql(conn is ctx.glob)} "
            "ORDER BY ord DESC, id DESC",
            {"pass_id": int(pass_id), "pass_business": ctx.scope.business, **ctx.params},
        ).fetchall():
            rows.append((int(r["ord"] or 0), int(r["id"]), str(r["op"])))
    if not rows:
        raise NotFoundError(f"No log entries found for consolidation pass {pass_id}.")
    rows.sort(key=lambda row: (row[0], row[1]), reverse=True)
    undone_ids: list[int] = []
    skipped: dict[str, int] = {}
    for _, log_id, op in rows:
        if not can_undo_op(op):
            skipped[op] = skipped.get(op, 0) + 1
            continue
        if undone_by(ctx, log_id) is not None:
            continue
        try:
            undone_ids.append(undo(ctx, log_id))
        except IngatanError as exc:
            if not undone_ids:
                raise
            done = ", ".join(str(i) for i in undone_ids)
            raise ValidationError(
                f"Undid {len(undone_ids)} entry/entries of consolidation pass {pass_id} "
                f"(undo entries {done}), then stopped: {exc} "
                f"Fix that and run `ingatan undo --pass {pass_id}` again to continue."
            ) from exc
    return PassUndo(undone_ids, skipped)
