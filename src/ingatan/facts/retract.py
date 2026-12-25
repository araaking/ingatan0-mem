"""`retract`: "this was recorded, and it was never true" (docs/RETRACTION.md).

A retracted fact is closed (`valid_to`) and stays in the file as a tombstone: `retracted_at`
says when it was withdrawn and `retract_reason` why. `remember` of the same statement is
then answered and not saved. It is not a softer `forget` and shares no code with it: the
tombstone is the fact row, so `forget` deletes it with the row and nothing remembers a
forgotten fact.

Who may retract follows `supersede`: an agent retracts its own agent facts; a business or
global fact is retracted at once in the default write-then-undo mode, and queued as a
proposal when `require_approval` is on (approving the proposal applies the retraction,
rejecting it leaves the fact open). The user retracts any fact from the CLI (`by_user`).
`ingatan undo` of the `retract` entry brings the statement back.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from typing import Any

from ingatan import audit, timeutil
from ingatan.db import transaction
from ingatan.errors import NotFoundError, ValidationError
from ingatan.facts._util import (
    clean_text,
    is_closed,
    mark_derived_sources_changed,
    now_iso,
    reload_open,
    resolve_conflicts,
)
from ingatan.facts.change import MAX_REASON_CHARS
from ingatan.facts.create import insert_proposal, same_text_rows
from ingatan.scope import Context, find_fact
from ingatan.search.trust import snapshot_and_apply_trust

__all__ = ["RetractResult", "apply_retraction", "retract"]


@dataclass(frozen=True)
class RetractResult:
    fact_id: str
    retracted: bool  # False when the retraction waits in the proposal queue
    proposal_id: str | None
    message: str


def _clean_reason(reason: str) -> str:
    raw = reason or ""
    if len(raw) > MAX_REASON_CHARS:
        raise ValidationError(
            f"The reason is too long ({len(raw)} characters). Maximum is {MAX_REASON_CHARS}."
        )
    cleaned = clean_text(raw)
    if not cleaned:
        raise ValidationError(
            "retract needs a reason: say why the fact was never true (who said so, which "
            "source was wrong)."
        )
    return cleaned


def _resolve_retracted_at(retracted_at: str | None, *, now: str | None = None) -> str:
    current = now or now_iso()
    if retracted_at is None:
        return current
    ts = timeutil.normalize(retracted_at)
    if ts > current:
        raise ValidationError("retracted_at cannot be in the future.")
    return ts


def retract(
    ctx: Context,
    fact_id: str,
    reason: str,
    *,
    by_user: bool = False,
    retracted_at: str | None = None,
) -> RetractResult:
    """Withdraw a fact that was never true. See the module docstring for who may do it.

    The cheap checks come first: the fact must exist and be visible, and the reason must be
    at most `MAX_REASON_CHARS` long before any work is done on its text. A closed fact
    (superseded, expired or already retracted) cannot be retracted.
    """
    found = find_fact(ctx, fact_id)
    if found is None:
        raise NotFoundError(f"No fact {fact_id}.")
    clean_reason = _clean_reason(reason)
    resolved_at = _resolve_retracted_at(retracted_at) if retracted_at is not None else None
    conn, row = found
    if is_closed(row):
        raise ValidationError(
            f"Fact {fact_id} is already closed (superseded, expired or retracted)."
        )
    if row["tier"] != "agent" and ctx.scope.require_approval and not by_user:
        return _queue_retraction(ctx, conn, fact_id, clean_reason)
    visible_derived: list[str] = []
    with transaction(ctx.business), transaction(conn), transaction(ctx.glob):
        apply_retraction(
            ctx, conn, fact_id, clean_reason, retracted_at=resolved_at, _derived_out=visible_derived
        )
        # Same words under other entity tags are other rows: they stay open, but the caller
        # is told, since the statement is now refused by `remember` while they still read
        # as valid.
        siblings = [
            str(r["id"])
            for r in same_text_rows(
                ctx,
                conn,
                tier=str(row["tier"]),
                category=str(row["category"]),
                clean_text=str(row["text"]),
            )
        ]
    message = (
        f"Retracted {fact_id}. It is closed, and remembering the same statement again is "
        "refused. The user can take this back with `ingatan undo`."
    )
    if visible_derived:
        message += f" Derived fact(s) marked 'check first': {', '.join(visible_derived)}."
    if siblings:
        message += (
            f" {len(siblings)} other open fact(s) state the same: {', '.join(siblings)}. "
            "Retract them too if they are wrong."
        )
    for ending in _waiting_for(ctx, conn, fact_id):
        message += (
            f" {ending['id']} was to be replaced by it and still ends on "
            f"{str(ending['valid_to'])[:10]}: if it stays true, the user keeps it with "
            f"`ingatan undo {ending['entry']}`."
        )
    return RetractResult(fact_id, True, None, message)


def _waiting_for(ctx: Context, conn: sqlite3.Connection, fact_id: str) -> list[sqlite3.Row]:
    """The visible facts that end when `fact_id`, their scheduled replacement, would start."""
    return conn.execute(
        "SELECT f.id, f.valid_to, l.id AS entry FROM facts f "
        "JOIN log l ON l.fact_id = f.id AND l.op = 'supersede' "
        "WHERE f.valid_to > :now AND f.superseded_by IS NULL AND f.retracted_at IS NULL "
        f"AND {ctx.visible_sql(conn, alias='f')} "
        "AND json_extract(l.change, '$.after.scheduled') "
        "AND json_extract(l.change, '$.after.superseded_by') = :id ORDER BY l.id",
        {"now": now_iso(), "id": fact_id, **ctx.params},
    ).fetchall()


def apply_retraction(
    ctx: Context,
    conn: sqlite3.Connection,
    fact_id: str,
    reason: str,
    *,
    proposal_id: str | None = None,
    retracted_at: str | None = None,
    _derived_out: list[str] | None = None,
) -> int:
    """Close the fact as retracted, resolve its open pairs and write the `retract` entry.

    Runs inside `transaction(ctx.business)`, `transaction(conn)` and `transaction(ctx.glob)`;
    the fact is read again under that lock. `proposal_id` names the approved proposal that
    asked for it: the entry carries it, and undoing the entry puts the proposal back in the
    queue. Returns the id of the log entry.
    """
    row = reload_open(conn, fact_id)
    now = now_iso()
    ts = _resolve_retracted_at(retracted_at, now=now)
    # The mark of the retraction's own proposal goes; any other mark stays as it is.
    mark = row["pending_proposal"]
    new_mark = None if proposal_id is not None and mark == proposal_id else mark
    conn.execute(
        "UPDATE facts SET valid_to = ?, retracted_at = ?, retract_reason = ?, "
        "pending_proposal = ? WHERE id = ?",
        (ts, ts, reason, new_mark, fact_id),
    )
    resolved = resolve_conflicts(ctx, fact_id, "retract")
    derived = mark_derived_sources_changed(ctx, fact_id, ts)
    if _derived_out is not None:
        _derived_out.extend(derived.visible)
    after: dict[str, Any] = {
        "valid_to": ts,
        "retracted_at": ts,
        "retract_reason": reason,
        "pending_proposal": new_mark,
        "resolved_conflicts": resolved,
    }
    after.update(derived.fields)
    if proposal_id is not None:
        after["proposal_id"] = proposal_id
    row_keys = set(row.keys())
    category = str(row["category"]) if "category" in row_keys and row["category"] else "fact"
    trust_before = snapshot_and_apply_trust(conn, str(row["agent"]), category, positive=False)
    before: dict[str, Any] = {
        "valid_to": row["valid_to"],
        "retracted_at": None,
        "retract_reason": None,
        "pending_proposal": mark,
    }
    if trust_before is not None:
        before["agent_trust"] = trust_before
    return audit.write(
        conn,
        agent=ctx.scope.agent,
        **audit.pass_kwargs(ctx),
        op="retract",
        fact_id=fact_id,
        tier=str(row["tier"]),
        owner=str(row["agent"]),
        before=before,
        after=after,
    )


def _queue_retraction(
    ctx: Context, conn: sqlite3.Connection, fact_id: str, reason: str
) -> RetractResult:
    """Approval mode: the retraction of a shared fact waits for the user, like a supersede.

    The fact is marked `check first` until the proposal is decided. Everything is checked
    under the write lock, so two agents cannot queue two changes for the same fact.
    """
    with transaction(conn):
        row = reload_open(conn, fact_id)
        waiting = conn.execute(
            "SELECT id FROM proposals WHERE status = 'pending' "
            "AND (supersedes = :fact OR id = :mark) ORDER BY created_at, id LIMIT 1",
            {"fact": fact_id, "mark": row["pending_proposal"]},
        ).fetchone()
        if waiting is not None:
            raise ValidationError(
                f"Fact {fact_id} already has a change waiting for approval ({waiting['id']}). "
                "The user has to approve or reject it first."
            )
        payload = {
            "retract": fact_id,
            "reason": reason,
            "text": f"Retract {fact_id}: {reason}",
        }
        proposal_id = insert_proposal(
            conn, ctx, tier=str(row["tier"]), payload=payload, similar=[], supersedes=fact_id
        )
        conn.execute("UPDATE facts SET pending_proposal = ? WHERE id = ?", (proposal_id, fact_id))
        audit.write(
            conn,
            agent=ctx.scope.agent,
            **audit.pass_kwargs(ctx),
            op="propose",
            fact_id=proposal_id,
            tier=str(row["tier"]),
            owner=ctx.scope.agent,
            before=None,
            after={
                "id": proposal_id,
                "status": "pending",
                "supersedes": fact_id,
                "similar": [],
                "payload": payload,
                # The fact's `check first` mark is part of this change.
                "affects": [fact_id],
            },
        )
    return RetractResult(
        fact_id,
        False,
        proposal_id,
        f"{fact_id} is a {row['tier']} fact, so the retraction waits for the user's approval "
        f"({proposal_id}). Until then it is shown as 'check first'.",
    )
