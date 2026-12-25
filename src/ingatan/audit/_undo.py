"""`audit.undo`: reverse one log entry (OQ-16, FR-39, FR-40).

The code works on plain connections and SQL because `audit` sits below `facts` in the
module order. It reverses exactly what `facts.create`, `facts.change` and `proposals`
put into the log entry's `change` JSON, so it reads those keys by name.

Decisions:

- Undoing a `create` (or an `approve`) *closes* the fact (`valid_to = now`) and does not
  delete the row. A closed fact is never recalled, its id still resolves, `history` by id
  and by entity still shows the whole story (create, undo) and nothing in the database
  disappears except through `forget`. The conflict pairs of the closed fact are resolved
  with resolution `undo`. Such a fact is not retracted: it carries no reason, and a later
  `remember` of the same text is saved ("I did not mean to write that" is not "that is
  false").
- Undoing a `retract` reopens the fact and the pairs the retraction resolved, so the
  statement can be remembered again. It is how the user brings a statement back.
- An entry can only be undone while nothing built on it: no later entry may mention the
  same fact or a fact/proposal the entry touched. Later entries that were themselves
  undone do not count, so changes can be unwound newest first. Across the two files only
  the timestamp orders entries, and it counts whole seconds, so in the same second the
  write time `ord` decides (a fixed rule when an entry has none; see `_later_entries`).
- Every check is made under the write lock of the undo itself, so the same entry cannot
  be undone twice by two processes.
- One new `undo` entry is written, in the file of the entry it reverses. The old entry is
  never edited.
"""

from __future__ import annotations

import json
import math
import sqlite3
from typing import Any

from ingatan import audit, timeutil
from ingatan.db import transaction_group
from ingatan.errors import NotFoundError, ValidationError
from ingatan.scope import Context

FORGET_MESSAGE = "a forget cannot be undone"

_REFUSED = {
    "undo": "an undo cannot be undone. Repeat the original change if you want it back.",
    "propose": (
        "a proposal cannot be undone here. Reject it with `ingatan proposals reject <id>` instead."
    ),
    "reject": ("a rejected proposal cannot be reopened. Ask the agent to propose the fact again."),
    "ingest": "an ingest cannot be undone. Change the file and run `ingatan ingest` again.",
}


def undo_entry(ctx: Context, log_id: int) -> int:
    conn, entry = _locate(ctx, log_id)
    if entry.op == "forget":
        raise ValidationError(FORGET_MESSAGE)
    if entry.op in _REFUSED:
        raise ValidationError(f"Log entry {log_id} is a {entry.op}: {_REFUSED[entry.op]}")
    if entry.op not in _HANDLERS:
        raise ValidationError(f"Log entry {log_id} ({entry.op}) cannot be undone.")
    if entry.change is None or entry.fact_id is None:
        raise ValidationError(
            f"Log entry {log_id} has no content (the fact was forgotten), so it cannot be undone."
        )
    change = entry.change
    before: dict[str, Any] = change.get("before") or {}
    after: dict[str, Any] = change.get("after") or {}

    # Conflict pairs live in the business file, even for a global fact.
    # The file of the entry commits last: it gets the `undo` entry, so a process that dies
    # between the two commits can run the same undo again.
    with transaction_group((ctx.business, conn), last=conn):
        already = _undone_by(ctx, log_id)
        if already is not None:
            raise ValidationError(f"Log entry {log_id} was already undone by entry {already}.")
        related = _related_ids(entry.op, entry.fact_id, before, after)
        blocking = _later_entries(ctx, conn, entry.id, entry.ts, related)
        if blocking:
            listed = ", ".join(f"{e_id} ({op})" for e_id, op in blocking)
            raise ValidationError(
                f"Log entry {log_id} cannot be undone: later entries changed the same fact: "
                f"{listed}. Undo those first, newest first."
            )
        undo_before, undo_after = _HANDLERS[entry.op](ctx, conn, entry, before, after)
        undo_after = {**undo_after, "undoes": entry.id, "undone_op": entry.op}
        return audit.write(
            conn,
            agent=ctx.scope.agent,
            op="undo",
            fact_id=entry.fact_id,
            tier=entry.tier,
            owner=entry.owner,
            before=undo_before,
            after=undo_after,
        )


# ---- finding the entry and what depends on it ------------------------------------------


def _locate(ctx: Context, log_id: int) -> tuple[sqlite3.Connection, audit.LogEntry]:
    """The entry and the file it lives in. Invisible entries behave as missing."""
    for conn in ctx.connections():
        where = ctx.visible_sql(conn, owner_column="owner")
        row = conn.execute(
            f"SELECT * FROM log WHERE id = :id AND {where}", {"id": log_id, **ctx.params}
        ).fetchone()
        if row is not None:
            return conn, audit._entry(row)  # pyright: ignore[reportPrivateUsage]
    raise NotFoundError(f"No log entry {log_id}.")


def can_undo_op(op: str) -> bool:
    """Whether entries of this op have an undo handler (a propose or forget never do)."""
    return op in _HANDLERS


def undone_by(ctx: Context, log_id: int) -> int | None:
    """Id of the `undo` entry that reversed `log_id`, or None."""
    return _undone_by(ctx, log_id)


def _undone_by(ctx: Context, log_id: int) -> int | None:
    for conn in ctx.connections():
        row = conn.execute(
            "SELECT id FROM log WHERE op = 'undo' "
            "AND json_extract(change, '$.after.undoes') = ? LIMIT 1",
            (log_id,),
        ).fetchone()
        if row is not None:
            return int(row["id"])
    return None


def _related_ids(op: str, fact_id: str, before: dict[str, Any], after: dict[str, Any]) -> set[str]:
    """Fact and proposal ids whose later changes would make this undo unsafe."""
    ids = {fact_id}
    if op == "approve":
        ids.add(str(after.get("proposal_id")))
        closed = after.get("closed")
        if isinstance(closed, dict):
            ids.add(str(closed.get("fact_id")))  # pyright: ignore[reportUnknownArgumentType]
    elif op == "supersede":
        if "pending_proposal" in after:
            ids.add(str(after["pending_proposal"]))
        if after.get("promoted_from") and after.get("superseded_by"):
            ids.add(str(after["superseded_by"]))
    elif op == "confirm" and before.get("pending_proposal"):
        ids.add(str(before["pending_proposal"]))
    elif op == "retract" and after.get("proposal_id"):
        ids.add(str(after["proposal_id"]))
    elif op in ("link", "unlink") and after.get("dst_id"):
        ids.add(str(after["dst_id"]))
    ids.discard("None")
    return ids


def _later_entries(
    ctx: Context, conn: sqlite3.Connection, log_id: int, ts: str, related: set[str]
) -> list[tuple[int, str]]:
    """Later entries that mention a related id and were not themselves undone."""
    ids = json.dumps(sorted(related))
    mentions = (
        "fact_id IN (SELECT value FROM json_each(:ids)) "
        "OR json_extract(change, '$.after.superseded_by') IN (SELECT value FROM json_each(:ids)) "
        "OR json_extract(change, '$.after.dst_id') IN (SELECT value FROM json_each(:ids)) "
        "OR json_extract(change, '$.after.proposal_from_fact') "
        "IN (SELECT value FROM json_each(:ids)) "
        "OR json_extract(change, '$.after.proposal_id') IN (SELECT value FROM json_each(:ids)) "
        "OR json_extract(change, '$.after.closed.fact_id') IN (SELECT value FROM json_each(:ids)) "
        "OR EXISTS (SELECT 1 FROM json_each(change, '$.after.affects') "
        "WHERE value IN (SELECT value FROM json_each(:ids))) "
        "OR EXISTS (SELECT 1 FROM json_each(change, '$.after.links.created') "
        "WHERE json_extract(value, '$[0]') IN (SELECT value FROM json_each(:ids)))"
    )
    found: list[tuple[int, str]] = []
    mine = conn.execute("SELECT ord FROM log WHERE id = ?", (log_id,)).fetchone()
    my_ord = None if mine is None else mine["ord"]
    for other in ctx.connections():
        # Ids order entries inside one file. Across files `ts` orders them, but it counts
        # whole seconds. Inside one second `ord` (the write time in nanoseconds) decides when
        # both entries have it. Entries from before schema version 9 have none, and two equal
        # values cannot be told apart, so then a fixed rule decides: a call that writes to
        # both files writes global.db first and the business file after (`remember` of an
        # open global text writes its `confirm` to global.db, then the `link`s to the
        # business file), so in a tie the business entry is the later one. Exactly one of
        # the two counts as later, so each can be undone in turn, newest first.
        if other is conn:
            later = "id > :id"
        elif conn is ctx.glob:
            # `other` is the business file: it wins an undecided tie.
            later = "ts > :ts OR (ts = :ts AND (ord IS NULL OR :ord IS NULL OR ord >= :ord))"
        else:
            # `other` is global.db: it loses an undecided tie.
            later = "ts > :ts OR (ts = :ts AND ord IS NOT NULL AND :ord IS NOT NULL AND ord > :ord)"
        for row in other.execute(
            f"SELECT id, op FROM log WHERE ({later}) AND ({mentions})",
            {"id": log_id, "ts": ts, "ord": my_ord, "ids": ids},
        ):
            found.append((row["id"], row["op"]))
    # A `conflict` entry changes no fact: it only opened pairs, and undoing the entry it
    # follows resolves those pairs anyway. So it never stands in the way. Whether a later
    # entry was undone is looked up for that entry itself: the undo of a supersede names
    # only the fact it reopened, so the scan above does not necessarily select it.
    return sorted(
        (e_id, op)
        for e_id, op in found
        if op not in ("undo", "conflict") and _undone_by(ctx, e_id) is None
    )


# ---- one handler per operation ---------------------------------------------------------

Handler = Any


def _fact(conn: sqlite3.Connection, fact_id: str) -> sqlite3.Row:
    row = conn.execute("SELECT * FROM facts WHERE id = ?", (fact_id,)).fetchone()
    if row is None:
        raise ValidationError(f"Fact {fact_id} no longer exists, so there is nothing to undo.")
    return row


def _resolve_pairs(ctx: Context, fact_id: str, now: str) -> list[int]:
    rows = ctx.business.execute(
        "SELECT id FROM conflicts WHERE resolved_at IS NULL AND (fact_a = :id OR fact_b = :id)",
        {"id": fact_id},
    ).fetchall()
    ids = [int(r["id"]) for r in rows]
    for pair_id in ids:
        ctx.business.execute(
            "UPDATE conflicts SET resolved_at = ?, resolution = 'undo' WHERE id = ?",
            (now, pair_id),
        )
    return ids


def _hidden_dependants(ctx: Context, source_id: str, digests: Any) -> list[str]:
    """The direct dependants of `source_id` whose `audit.digest_id` is in `digests`."""
    if not isinstance(digests, list) or not digests:
        return []
    wanted = {str(d) for d in digests}  # pyright: ignore[reportUnknownVariableType, reportUnknownArgumentType]
    rows = ctx.business.execute(
        "SELECT DISTINCT src_id FROM edges WHERE dst_id = ? AND relation = 'derived_from'",
        (source_id,),
    ).fetchall()
    return [str(r["src_id"]) for r in rows if audit.digest_id(str(r["src_id"])) in wanted]


def _clear_derived_marks(ctx: Context, source_id: str, after: Any, stamp: Any) -> list[str]:
    """Clear `sources_changed_at` on derived dependants stamped by the entry being undone.

    `after` is the entry's `after` (or the part of it that names the marks): ids in
    `marked_derived` are the ones the writer could see, and `marked_derived_hidden` holds
    digests of the others, which are found again from the fact's `derived_from` edges.
    """
    if not isinstance(after, dict) or not stamp:
        return []
    listed: Any = after.get("marked_derived")  # pyright: ignore[reportUnknownMemberType]
    marked_ids = [str(i) for i in listed] if isinstance(listed, list) else []  # pyright: ignore[reportUnknownVariableType]
    hidden = _hidden_dependants(ctx, source_id, after.get("marked_derived_hidden"))  # pyright: ignore[reportUnknownMemberType]
    cleared: list[str] = []
    for dep_id in dict.fromkeys(marked_ids + hidden):
        for conn in ctx.connections():
            cur = conn.execute(
                "UPDATE facts SET sources_changed_at = NULL "
                "WHERE id = ? AND sources_changed_at = ?",
                (dep_id, str(stamp)),
            )
            if cur.rowcount:
                # Only an id the original entry already showed goes into the new entry.
                if dep_id not in hidden:
                    cleared.append(dep_id)
                break
    return cleared


def _reopen_pairs(ctx: Context, pair_ids: Any, resolution: str) -> list[int]:
    reopened: list[int] = []
    for pair_id in pair_ids if isinstance(pair_ids, list) else []:
        cursor = ctx.business.execute(
            "UPDATE conflicts SET resolved_at = NULL, resolution = NULL "
            "WHERE id = ? AND resolved_at IS NOT NULL AND resolution = ?",
            (pair_id, resolution),
        )
        if cursor.rowcount:
            reopened.append(int(pair_id))
    return reopened


def _remove_created_links(ctx: Context, fact_id: str, after: dict[str, Any]) -> list[list[str]]:
    """Delete the edges a create or an approval made (`after.links.created`). Returns them."""
    links: Any = after.get("links")
    created: Any = links.get("created") if isinstance(links, dict) else None  # pyright: ignore[reportUnknownMemberType]
    removed: list[list[str]] = []
    for item in created if isinstance(created, list) else []:  # pyright: ignore[reportUnknownVariableType]
        if not isinstance(item, list) or len(item) != 2:  # pyright: ignore[reportUnknownArgumentType]
            continue
        dst_id, relation = str(item[0]), str(item[1])  # pyright: ignore[reportUnknownArgumentType]
        cursor = ctx.business.execute(
            "DELETE FROM edges WHERE src_id = ? AND dst_id = ? AND relation = ?",
            (fact_id, dst_id, relation),
        )
        if cursor.rowcount:
            removed.append([dst_id, relation])
    return removed


def _close(conn: sqlite3.Connection, row: sqlite3.Row, what: str, now: str) -> None:
    if row["superseded_by"] is not None or (row["valid_to"] is not None and row["valid_to"] <= now):
        raise ValidationError(
            f"Fact {row['id']} is already closed, so the {what} cannot be undone."
        )
    conn.execute("UPDATE facts SET valid_to = ? WHERE id = ?", (now, row["id"]))


def _undo_create(
    ctx: Context, conn: sqlite3.Connection, entry: audit.LogEntry, before: Any, after: Any
) -> tuple[dict[str, Any], dict[str, Any]]:
    assert entry.fact_id is not None
    now = timeutil.iso(timeutil.now())
    row = _fact(conn, entry.fact_id)
    _close(conn, row, "create", now)
    resolved = _resolve_pairs(ctx, entry.fact_id, now)
    undo_after: dict[str, Any] = {"valid_to": now, "resolved_conflicts": resolved}
    unlinked = _remove_created_links(ctx, entry.fact_id, after)
    if unlinked:
        undo_after["removed_links"] = unlinked
    return ({"valid_to": row["valid_to"]}, undo_after)


def _closed_row(after: dict[str, Any]) -> dict[str, Any]:
    """What a closed fact's row holds, from the `after` that closed it. A fact that ends when
    its replacement starts (`scheduled`) has the end date and no `superseded_by` yet."""
    by = None if after.get("scheduled") else after.get("superseded_by")
    return {"valid_to": after.get("valid_to"), "superseded_by": by}


def _undo_approve(
    ctx: Context, conn: sqlite3.Connection, entry: audit.LogEntry, before: Any, after: Any
) -> tuple[dict[str, Any], dict[str, Any]]:
    assert entry.fact_id is not None
    now = timeutil.iso(timeutil.now())
    proposal_id = after.get("proposal_id")
    proposal = conn.execute("SELECT * FROM proposals WHERE id = ?", (proposal_id,)).fetchone()
    if proposal is None or proposal["status"] != "approved":
        raise ValidationError(f"Proposal {proposal_id} is no longer in the approved state.")
    row = _fact(conn, entry.fact_id)

    reopened: dict[str, Any] | None = None
    reopened_conflicts: list[int] = []
    cleared_derived: list[str] = []
    closed = after.get("closed")
    if isinstance(closed, dict):
        target_id = str(closed["fact_id"])  # pyright: ignore[reportUnknownArgumentType]
        target = conn.execute("SELECT * FROM facts WHERE id = ?", (target_id,)).fetchone()
        if target is not None:
            expected: dict[str, Any] = closed.get("after") or {}  # pyright: ignore[reportUnknownMemberType]
            for key, value in _closed_row(expected).items():
                if target[key] != value:
                    raise ValidationError(
                        f"Fact {target_id} changed since the approval, so it cannot be reopened."
                    )
            old: dict[str, Any] = closed.get("before") or {}  # pyright: ignore[reportUnknownMemberType]
            conn.execute(
                "UPDATE facts SET valid_to = ?, superseded_by = ?, pending_proposal = ? "
                "WHERE id = ?",
                (
                    old.get("valid_to"),
                    old.get("superseded_by"),
                    old.get("pending_proposal"),
                    target_id,
                ),
            )
            reopened = {"fact_id": target_id, **old}
            reopened_conflicts = _reopen_pairs(ctx, expected.get("resolved_conflicts"), "supersede")
            cleared_derived = _clear_derived_marks(ctx, target_id, expected, expected["valid_to"])

    retire_only = bool(after.get("retire_only"))
    if not retire_only:
        _close(conn, row, "approval", now)
    # The proposal is pending again. It keeps its fact_id on purpose: a later forget of
    # the (closed) fact then still finds the proposal that holds a copy of its text.
    conn.execute(
        "UPDATE proposals SET status = 'pending', decided_at = NULL WHERE id = ?", (proposal_id,)
    )
    if after.get("unmarked"):
        # The fact it was to replace had been closed before; it only lost its mark.
        conn.execute(
            "UPDATE facts SET pending_proposal = ? WHERE id = ? AND pending_proposal IS NULL",
            (proposal_id, str(after["unmarked"])),
        )
    resolved = [] if retire_only else _resolve_pairs(ctx, entry.fact_id, now)
    undo_after: dict[str, Any] = {
        "proposal_id": proposal_id,
        "proposal_status": "pending",
        "resolved_conflicts": resolved,
    }
    unlinked = [] if retire_only else _remove_created_links(ctx, entry.fact_id, after)
    if unlinked:
        undo_after["removed_links"] = unlinked
    if not retire_only:
        undo_after["valid_to"] = now
    if reopened_conflicts:
        undo_after["reopened_conflicts"] = reopened_conflicts
    if cleared_derived:
        undo_after["cleared_derived"] = cleared_derived
    if reopened is not None:
        undo_after["reopened"] = reopened
        undo_after["affects"] = [reopened["fact_id"]]
    undo_before: dict[str, Any] = {"proposal_status": "approved"}
    if not retire_only:
        undo_before["valid_to"] = row["valid_to"]
    return undo_before, undo_after


def _undo_supersede(
    ctx: Context, conn: sqlite3.Connection, entry: audit.LogEntry, before: Any, after: Any
) -> tuple[dict[str, Any], dict[str, Any]]:
    assert entry.fact_id is not None
    row = _fact(conn, entry.fact_id)
    if "pending_proposal" in after:
        return _undo_queued_supersede(conn, row, before, after)
    if any(row[key] != value for key, value in _closed_row(after).items()):
        raise ValidationError(
            f"Fact {row['id']} changed since the supersede, so it cannot be undone."
        )
    now = timeutil.iso(timeutil.now())
    promoted_before_valid_to: Any = None
    promoted_resolved: list[int] = []
    promoted_id: str | None = None
    if after.get("promoted_from") and after.get("superseded_by"):
        promoted_id = str(after["superseded_by"])
        promoted_row = _fact(conn, promoted_id)
        promoted_before_valid_to = promoted_row["valid_to"]
        _close(conn, promoted_row, "supersede", now)
        promoted_resolved = _resolve_pairs(ctx, promoted_id, now)
        # The sources the promotion gave the copy, as undoing a create removes its links. Any
        # later link of the copy would have stopped this undo.
        ctx.business.execute("DELETE FROM edges WHERE src_id = ?", (promoted_id,))
    # The supersede also cleared the fact's `check first` mark. It comes back only while
    # the proposal it named still waits: a decided proposal has nothing left to mark.
    pending_mark = row["pending_proposal"]
    if before.get("pending_proposal"):
        waiting = conn.execute(
            "SELECT 1 FROM proposals WHERE id = ? AND status = 'pending'",
            (before["pending_proposal"],),
        ).fetchone()
        if waiting is not None:
            pending_mark = before["pending_proposal"]
    conn.execute(
        "UPDATE facts SET valid_to = ?, superseded_by = ?, pending_proposal = ? WHERE id = ?",
        (before.get("valid_to"), before.get("superseded_by"), pending_mark, row["id"]),
    )
    reopened = _reopen_pairs(ctx, after.get("resolved_conflicts"), "supersede")
    cleared_derived = _clear_derived_marks(ctx, str(row["id"]), after, after.get("valid_to"))
    undo_before: dict[str, Any] = {
        "valid_to": row["valid_to"],
        "superseded_by": row["superseded_by"],
    }
    undo_after: dict[str, Any] = {
        "valid_to": before.get("valid_to"),
        "superseded_by": before.get("superseded_by"),
        "reopened_conflicts": reopened,
    }
    if cleared_derived:
        undo_after["cleared_derived"] = cleared_derived
    if pending_mark != row["pending_proposal"]:
        undo_before["pending_proposal"] = row["pending_proposal"]
        undo_after["pending_proposal"] = pending_mark
    if promoted_id is not None:
        undo_before["promoted_valid_to"] = promoted_before_valid_to
        undo_after["closed_promoted"] = promoted_id
        undo_after["promoted_valid_to"] = now
        undo_after["affects"] = [promoted_id]
        if promoted_resolved:
            undo_after["promoted_resolved_conflicts"] = promoted_resolved
    return undo_before, undo_after


def _undo_queued_supersede(
    conn: sqlite3.Connection, row: sqlite3.Row, before: Any, after: Any
) -> tuple[dict[str, Any], dict[str, Any]]:
    """FR-59 flow: nothing was closed. A proposal was linked, or created, and the fact
    was marked `check first`."""
    proposal_id = after.get("pending_proposal")
    if row["pending_proposal"] != proposal_id:
        raise ValidationError(
            f"Fact {row['id']} changed since the supersede, so it cannot be undone."
        )
    proposal = conn.execute("SELECT * FROM proposals WHERE id = ?", (proposal_id,)).fetchone()
    if proposal is not None:
        if proposal["status"] != "pending":
            raise ValidationError(f"Proposal {proposal_id} is already {proposal['status']}.")
        if after.get("proposal_from_fact"):
            # This supersede created the proposal itself (no other log entry mentions it).
            conn.execute("DELETE FROM proposals WHERE id = ?", (proposal_id,))
        else:
            conn.execute("UPDATE proposals SET supersedes = NULL WHERE id = ?", (proposal_id,))
    conn.execute(
        "UPDATE facts SET pending_proposal = ? WHERE id = ?",
        (before.get("pending_proposal"), row["id"]),
    )
    return (
        {"pending_proposal": proposal_id},
        {
            "pending_proposal": before.get("pending_proposal"),
            "proposal_removed": bool(after.get("proposal_from_fact")),
        },
    )


def _trust_half_lives(start: str, end: str) -> float:
    """What is left of a trust score's distance from 0.5 after the time between two stamps."""
    days = (timeutil.parse(end) - timeutil.parse(start)).total_seconds() / 86400
    return 0.5 ** (max(days, 0.0) / 30)


def _restore_agent_trust(
    conn: sqlite3.Connection, trust_before: Any, *, positive: bool, ts: str
) -> bool:
    """Take one outcome out of `agent_trust` (plain SQL, fail-open on pre-0019).

    `trust_before` is the row before the entry being undone, `positive` and `ts` what that
    entry did and when. While nothing was recorded since, the row goes back to it exactly.
    Otherwise the later outcomes stay. Every step of `search.trust` is linear in the score
    (0.12 of the way to 1, 0.20 of the way to 0, a 30-day half-life towards 0.5), so what this
    outcome still adds to the score is its own step times the slopes of what came after.
    """
    if not isinstance(trust_before, dict):
        return False
    agent = trust_before.get("agent")
    category = trust_before.get("category")
    if not agent or not category:
        return False
    key = (str(agent), str(category))
    existed = bool(trust_before.get("existed"))
    verified = int(trust_before["verified"]) if existed else 0
    failures = int(trust_before["failures"]) if existed else 0
    try:
        row = conn.execute(
            "SELECT * FROM agent_trust WHERE agent = ? AND category = ?", key
        ).fetchone()
        if row is None:
            return False  # every outcome it held was taken out already
        ups = int(row["verified"]) - verified - int(positive)
        downs = int(row["failures"]) - failures - int(not positive)
        if ups or downs:
            old = 0.5
            if existed:
                old += (float(trust_before["score"]) - 0.5) * _trust_half_lives(
                    str(trust_before["updated_at"]), ts
                )
            step = 0.12 * (1 - old) if positive else -0.20 * old
            slope = 0.88 ** max(ups, 0) * 0.80 ** max(downs, 0)
            slope *= _trust_half_lives(ts, str(row["updated_at"]))
            left = (int(row["verified"]) - int(positive), int(row["failures"]) - int(not positive))
            conn.execute(
                "UPDATE agent_trust SET score = ?, verified = ?, failures = ? "
                "WHERE agent = ? AND category = ?",
                (
                    min(max(float(row["score"]) - step * slope, 0.05), 0.98),
                    max(left[0], 0),
                    max(left[1], 0),
                    *key,
                ),
            )
        elif existed:
            conn.execute(
                "INSERT OR REPLACE INTO agent_trust "
                "(agent, category, score, verified, failures, updated_at) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (
                    *key,
                    float(trust_before["score"]),
                    verified,
                    failures,
                    str(trust_before["updated_at"]),
                ),
            )
        conn.execute(
            "DELETE FROM agent_trust WHERE agent = ? AND category = ? "
            "AND ((verified = 0 AND failures = 0) OR ?)",
            (*key, not existed and not ups and not downs),
        )
    except sqlite3.OperationalError:
        return False
    return True


def _source_came_back(ctx: Context, fact_id: str, stamp: Any) -> bool:
    """Whether the change that set `sources_changed_at = stamp` on `fact_id` was undone since.

    The undo clears the mark it finds; one that a `confirm` had cleared before is only in the
    log entry of that confirm, which must not bring it back.
    """
    for conn in ctx.connections():
        rows = conn.execute(
            "SELECT id, json_extract(change, '$.after') AS after FROM log "
            "WHERE op IN ('supersede', 'retract', 'approve') AND change IS NOT NULL "
            "AND instr(change, '\"marked_derived') > 0",
        ).fetchall()
        for row in rows:
            after: dict[str, Any] = json.loads(row["after"] or "{}")
            closed = after.get("closed")
            marks: dict[str, Any] = closed.get("after") or {} if isinstance(closed, dict) else after  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]
            named = fact_id in (marks.get("marked_derived") or []) or audit.digest_id(fact_id) in (
                marks.get("marked_derived_hidden") or []
            )
            if named and marks.get("valid_to") == stamp and _undone_by(ctx, row["id"]) is not None:
                return True
    return False


def _undo_confirm(
    ctx: Context, conn: sqlite3.Connection, entry: audit.LogEntry, before: Any, after: Any
) -> tuple[dict[str, Any], dict[str, Any]]:
    assert entry.fact_id is not None
    row = _fact(conn, entry.fact_id)
    changed = row["review_after"] != after.get("review_after")
    # A repeated `remember` also merged keywords and entities and may have pinned the fact,
    # given it a slot or another review interval (its entry holds what it changed);
    # `apply_decay` logs `confidence` and `confirm` logs `evidence`.
    plain = ("slot", "review_interval_days", "valid_to")
    restore = [
        key
        for key in ("keywords", "entities", "pinned", "confidence", "evidence", *plain)
        if key in before
    ]
    for key in restore:
        if key == "pinned":
            changed = changed or bool(row[key]) != after.get(key)
        elif key == "confidence":
            expected_conf = after.get(key)
            if (
                isinstance(expected_conf, bool)
                or not isinstance(expected_conf, (int, float))
                or not math.isclose(
                    float(row[key]), float(expected_conf), rel_tol=1e-9, abs_tol=1e-12
                )
            ):
                changed = True
        elif key == "evidence":
            changed = changed or str(row[key]) != after.get(key)
        elif key in plain:
            changed = changed or row[key] != after.get(key)
        else:
            changed = changed or json.loads(row[key]) != after.get(key)
    if changed:
        raise ValidationError(
            f"Fact {row['id']} changed since the confirm, so it cannot be undone."
        )
    # The confirm cleared a "check first" mark. Put it back only while its proposal is still
    # pending: one decided or rejected since (a forget rejects it) would leave the fact
    # marked "check first" with nothing left to approve.
    pending_mark = row["pending_proposal"]
    if before.get("pending_proposal"):
        still = conn.execute(
            "SELECT 1 FROM proposals WHERE id = ? AND status = 'pending'",
            (before["pending_proposal"],),
        ).fetchone()
        if still is not None:
            pending_mark = before["pending_proposal"]
    conn.execute(
        "UPDATE facts SET review_after = ?, pending_proposal = ? WHERE id = ?",
        (before.get("review_after"), pending_mark, row["id"]),
    )
    if before.get("sources_changed_at") and not _source_came_back(
        ctx, str(row["id"]), before["sources_changed_at"]
    ):
        conn.execute(
            "UPDATE facts SET sources_changed_at = ? WHERE id = ?",
            (before["sources_changed_at"], row["id"]),
        )
    if "file_stamps" in before and "file_stamps" in set(row.keys()):
        conn.execute(
            "UPDATE facts SET file_stamps = ? WHERE id = ?", (before["file_stamps"], row["id"])
        )
    if "last_accessed_at" in before:
        conn.execute(
            "UPDATE facts SET last_accessed_at = ? WHERE id = ?",
            (before["last_accessed_at"], row["id"]),
        )
    undo_before: dict[str, Any] = {
        "review_after": row["review_after"],
        "pending_proposal": row["pending_proposal"],
    }
    undo_after: dict[str, Any] = {
        "review_after": before.get("review_after"),
        "pending_proposal": pending_mark,
    }
    if "file_stamps" in before and "file_stamps" in set(row.keys()):
        undo_before["file_stamps"] = row["file_stamps"]
        undo_after["file_stamps"] = before["file_stamps"]
    if "last_accessed_at" in before:
        undo_before["last_accessed_at"] = (
            row["last_accessed_at"] if "last_accessed_at" in set(row.keys()) else None
        )
        undo_after["last_accessed_at"] = before["last_accessed_at"]
    for key in restore:
        value: Any = before[key]
        if key == "pinned":
            stored: Any = 1 if value else 0
        elif key == "confidence":
            stored = float(value)
        elif key == "evidence":
            stored = str(value)
        elif key in plain:
            stored = value
        else:
            stored = json.dumps(value, ensure_ascii=False)
        conn.execute(f"UPDATE facts SET {key} = ? WHERE id = ?", (stored, row["id"]))
        undo_before[key] = after.get(key)
        undo_after[key] = value
    if _restore_agent_trust(conn, before.get("agent_trust"), positive=True, ts=entry.ts):
        undo_after["agent_trust_restored"] = True
    undo_after["reopened_conflicts"] = _reopen_pairs(
        ctx, after.get("resolved_conflicts"), "confirm"
    )
    if after.get("conflicts_with"):  # opened because the fact got a slot
        undo_after["resolved_conflicts"] = _resolve_opened(ctx, entry.fact_id, after)
    return undo_before, undo_after


def _find_raw_fact(ctx: Context, fact_id: str) -> sqlite3.Row | None:
    for conn in ctx.connections():
        row = conn.execute("SELECT id FROM facts WHERE id = ?", (fact_id,)).fetchone()
        if row is not None:
            return row
    return None


def _undo_link(
    ctx: Context, conn: sqlite3.Connection, entry: audit.LogEntry, before: Any, after: Any
) -> tuple[dict[str, Any], dict[str, Any]]:
    del conn
    assert entry.fact_id is not None
    dst_id = after.get("dst_id")
    relation = after.get("relation")
    if not dst_id or not relation:
        raise ValidationError(f"Log entry {entry.id} has incomplete link details.")
    if before.get("edge") is None:
        cur = ctx.business.execute(
            "DELETE FROM edges WHERE src_id = ? AND dst_id = ? AND relation = ?",
            (entry.fact_id, str(dst_id), str(relation)),
        )
        if cur.rowcount == 0:
            raise ValidationError(
                f"Edge {entry.fact_id} -> {dst_id} ({relation}) no longer exists, "
                "so the link cannot be undone."
            )
    reopened = _reopen_pairs(ctx, after.get("resolved_conflicts"), "link")
    return (
        {"edge": {"src_id": entry.fact_id, "dst_id": str(dst_id), "relation": str(relation)}},
        {"edge": None, "dst_id": str(dst_id), "reopened_conflicts": reopened},
    )


def _undo_unlink(
    ctx: Context, conn: sqlite3.Connection, entry: audit.LogEntry, before: Any, after: Any
) -> tuple[dict[str, Any], dict[str, Any]]:
    del conn
    assert entry.fact_id is not None
    raw_edges = before.get("edges")
    if not isinstance(raw_edges, list) or not raw_edges:
        raise ValidationError(f"Log entry {entry.id} has no removed edges to restore.")
    restored: list[dict[str, Any]] = []
    for edge in raw_edges:
        if not isinstance(edge, dict):
            continue
        edge_map: dict[str, Any] = edge  # pyright: ignore[reportUnknownVariableType]
        s_id = str(edge_map.get("src_id") or "")
        d_id = str(edge_map.get("dst_id") or "")
        rel = str(edge_map.get("relation") or "")
        created_at = str(edge_map.get("created_at") or timeutil.iso(timeutil.now()))
        for fid in (s_id, d_id):
            if _find_raw_fact(ctx, fid) is None:
                raise ValidationError(
                    f"Fact {fid} no longer exists, so the unlink cannot be undone."
                )
        ctx.business.execute(
            "INSERT OR IGNORE INTO edges (src_id, dst_id, relation, created_at) "
            "VALUES (?, ?, ?, ?)",
            (s_id, d_id, rel, created_at),
        )
        restored.append({"src_id": s_id, "dst_id": d_id, "relation": rel})
    return ({"edges": []}, {"edges": restored, "dst_id": after.get("dst_id")})


def _undo_pin(
    ctx: Context, conn: sqlite3.Connection, entry: audit.LogEntry, before: Any, after: Any
) -> tuple[dict[str, Any], dict[str, Any]]:
    del ctx
    assert entry.fact_id is not None
    row = _fact(conn, entry.fact_id)
    prev = bool(before.get("pinned"))
    expected = bool(after.get("pinned"))
    if bool(row["pinned"]) != expected:
        raise ValidationError(
            f"Fact {row['id']} changed since entry {entry.id}, so the pin change cannot be undone."
        )
    conn.execute("UPDATE facts SET pinned = ? WHERE id = ?", (1 if prev else 0, row["id"]))
    return ({"pinned": expected}, {"pinned": prev})


def _undo_conflict(
    ctx: Context, conn: sqlite3.Connection, entry: audit.LogEntry, before: Any, after: Any
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Resolve the pairs this entry opened (and no other pair of the fact)."""
    assert entry.fact_id is not None
    return (
        {"resolved_conflicts": []},
        {"resolved_conflicts": _resolve_opened(ctx, entry.fact_id, after)},
    )


def _resolve_opened(ctx: Context, fact_id: str, after: Any) -> list[int]:
    """Resolve the still open pairs of `fact_id` that an entry names in `conflicts_with`."""
    now = timeutil.iso(timeutil.now())
    others = after.get("conflicts_with")
    resolved: list[int] = []
    for other in others if isinstance(others, list) else []:
        rows = ctx.business.execute(
            "SELECT id FROM conflicts WHERE resolved_at IS NULL AND "
            "((fact_a = :id AND fact_b = :other) OR (fact_a = :other AND fact_b = :id))",
            {"id": fact_id, "other": str(other)},
        ).fetchall()
        for row in rows:
            ctx.business.execute(
                "UPDATE conflicts SET resolved_at = ?, resolution = 'undo' WHERE id = ?",
                (now, row["id"]),
            )
            resolved.append(int(row["id"]))
    return resolved


def _undo_retract(
    ctx: Context, conn: sqlite3.Connection, entry: audit.LogEntry, before: Any, after: Any
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Bring a retracted statement back: the fact is open again and its pairs reopen.

    A retraction applied by approving a proposal puts that proposal back in the queue, and
    the fact is marked `check first` by it again, as undoing any approval does.
    """
    assert entry.fact_id is not None
    row = _fact(conn, entry.fact_id)
    if row["retracted_at"] != after.get("retracted_at") or row["valid_to"] != after.get("valid_to"):
        raise ValidationError(
            f"Fact {row['id']} changed since the retraction, so it cannot be undone."
        )
    mark = row["pending_proposal"]
    proposal_id = after.get("proposal_id")
    if proposal_id:
        proposal = conn.execute(
            "SELECT status FROM proposals WHERE id = ?", (proposal_id,)
        ).fetchone()
        if proposal is None or proposal["status"] != "approved":
            raise ValidationError(f"Proposal {proposal_id} is no longer in the approved state.")
        conn.execute(
            "UPDATE proposals SET status = 'pending', decided_at = NULL WHERE id = ?",
            (proposal_id,),
        )
        mark = before.get("pending_proposal", proposal_id)  # None once a confirm had cleared it
    conn.execute(
        "UPDATE facts SET valid_to = ?, retracted_at = NULL, retract_reason = NULL, "
        "pending_proposal = ? WHERE id = ?",
        (before.get("valid_to"), mark, row["id"]),
    )
    reopened = _reopen_pairs(ctx, after.get("resolved_conflicts"), "retract")
    cleared_derived = _clear_derived_marks(ctx, str(row["id"]), after, after.get("retracted_at"))
    trust_restored = _restore_agent_trust(
        conn, before.get("agent_trust"), positive=False, ts=entry.ts
    )
    undo_before: dict[str, Any] = {
        "valid_to": row["valid_to"],
        "retracted_at": row["retracted_at"],
        "retract_reason": row["retract_reason"],
    }
    undo_after: dict[str, Any] = {
        "valid_to": before.get("valid_to"),
        "retracted_at": None,
        "retract_reason": None,
        "reopened_conflicts": reopened,
    }
    if trust_restored:
        undo_after["agent_trust_restored"] = True
    if cleared_derived:
        undo_after["cleared_derived"] = cleared_derived
    if proposal_id:
        undo_before["proposal_status"] = "approved"
        undo_after["proposal_id"] = proposal_id
        undo_after["proposal_status"] = "pending"
        undo_after["pending_proposal"] = mark
    return undo_before, undo_after


def _undo_rate(
    ctx: Context, conn: sqlite3.Connection, entry: audit.LogEntry, before: Any, after: Any
) -> tuple[dict[str, Any], dict[str, Any]]:
    del ctx
    fb_id = after.get("feedback_id")
    if fb_id is None:
        raise ValidationError(f"Log entry {entry.id} has no feedback_id to remove.")
    cur = conn.execute("DELETE FROM fact_feedback WHERE id = ?", (int(fb_id),))
    if cur.rowcount == 0:
        raise ValidationError(f"Feedback #{fb_id} is already gone, so it cannot be undone.")
    undo_after: dict[str, Any] = {"removed_feedback_id": int(fb_id)}
    if _restore_agent_trust(conn, before.get("agent_trust"), positive=False, ts=entry.ts):
        undo_after["agent_trust_restored"] = True
    return (
        {"feedback_id": int(fb_id), "outcome": after.get("outcome")},
        undo_after,
    )


def _undo_decay(
    ctx: Context, conn: sqlite3.Connection, entry: audit.LogEntry, before: Any, after: Any
) -> tuple[dict[str, Any], dict[str, Any]]:
    del ctx
    assert entry.fact_id is not None
    row = _fact(conn, entry.fact_id)
    now = timeutil.iso(timeutil.now())
    if (
        row["retracted_at"] is not None
        or row["superseded_by"] is not None
        or (row["valid_to"] is not None and row["valid_to"] <= now)
    ):
        raise ValidationError(f"Fact {row['id']} is already closed, so the decay cannot be undone.")
    old_conf = before.get("confidence")
    expected_conf = after.get("confidence")
    if (
        isinstance(old_conf, bool)
        or not isinstance(old_conf, (int, float))
        or isinstance(expected_conf, bool)
        or not isinstance(expected_conf, (int, float))
    ):
        raise ValidationError(f"Log entry {entry.id} has incomplete decay details.")
    cur_conf = float(row["confidence"])
    if not math.isclose(cur_conf, float(expected_conf), rel_tol=1e-9, abs_tol=1e-12):
        raise ValidationError(
            f"Fact {row['id']} changed since entry {entry.id}, so the decay cannot be undone."
        )
    conn.execute("UPDATE facts SET confidence = ? WHERE id = ?", (float(old_conf), row["id"]))
    return ({"confidence": cur_conf}, {"confidence": float(old_conf)})


_HANDLERS: dict[str, Handler] = {
    "conflict": _undo_conflict,
    "create": _undo_create,
    "approve": _undo_approve,
    "supersede": _undo_supersede,
    "confirm": _undo_confirm,
    "link": _undo_link,
    "unlink": _undo_unlink,
    "pin": _undo_pin,
    "retract": _undo_retract,
    "rate": _undo_rate,
    "decay": _undo_decay,
}
