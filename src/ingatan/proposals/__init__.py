"""The proposal queue: business and global facts wait here until the user decides.

`pending`, `approve`, `reject` and `purge` are for the CLI only. The MCP layer never calls
them, and an agent never sees a pending proposal (OQ-9).
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from typing import Any

from ingatan import audit
from ingatan.db import scrub, transaction
from ingatan.errors import NotFoundError, ValidationError
from ingatan.facts import RELATIONS, backfill, create_fact
from ingatan.facts._util import (
    closing_columns,
    is_closed,
    mark_derived_sources_changed,
    new_id,
    now_iso,
    resolve_conflicts,
)
from ingatan.facts.create import _find_duplicate, _find_withdrawn, _same_slot_rows
from ingatan.facts.forget import purge_freed_bytes
from ingatan.facts.links import pinned_in_tier
from ingatan.facts.retract import apply_retraction
from ingatan.scope import Context, find_fact
from ingatan.search import embed as embed_store
from ingatan.search import similar_facts, similar_facts_after_seq

__all__ = [
    "Proposal",
    "approve",
    "approve_all",
    "pending",
    "pending_count",
    "pin_capped",
    "purge",
    "purge_rejected",
    "reject",
    "reject_all",
    "skipped_links",
]


@dataclass(frozen=True)
class Proposal:
    id: str
    tier: str
    payload: dict[str, Any]
    similar: list[str]
    supersedes: str | None
    agent: str
    created_at: str
    status: str
    decided_at: str | None
    fact_id: str | None

    @property
    def text(self) -> str:
        return str(self.payload.get("text", ""))


def _proposal(row: sqlite3.Row) -> Proposal:
    return Proposal(
        id=row["id"],
        tier=row["tier"],
        payload=json.loads(row["payload"]),
        similar=[str(i) for i in json.loads(row["similar"])],
        supersedes=row["supersedes"],
        agent=row["agent"],
        created_at=row["created_at"],
        status=row["status"],
        decided_at=row["decided_at"],
        fact_id=row["fact_id"],
    )


def pending(ctx: Context) -> list[Proposal]:
    """Every pending proposal of this business and of the global tier, oldest first."""
    found: list[Proposal] = []
    for conn in ctx.connections():
        rows = conn.execute("SELECT * FROM proposals WHERE status = 'pending'").fetchall()
        found.extend(_proposal(r) for r in rows)
    found.sort(key=lambda p: (p.created_at, p.id))
    return found


def pending_count(ctx: Context) -> int:
    return sum(
        conn.execute("SELECT count(*) FROM proposals WHERE status = 'pending'").fetchone()[0]
        for conn in ctx.connections()
    )


def _load_pending(ctx: Context, proposal_id: str) -> tuple[sqlite3.Connection, sqlite3.Row]:
    for conn in ctx.connections():
        row = conn.execute("SELECT * FROM proposals WHERE id = ?", (proposal_id,)).fetchone()
        if row is not None:
            if row["status"] != "pending":
                raise ValidationError(f"Proposal {proposal_id} is already {row['status']}.")
            return conn, row
    raise NotFoundError(f"No proposal {proposal_id}.")


def _claim(conn: sqlite3.Connection, proposal_id: str) -> None:
    """Check, under the write lock, that the proposal is still pending.

    `_load_pending` looked before the lock was taken; another process may have approved or
    rejected the proposal since. Deciding it twice would create the fact twice.
    """
    row = conn.execute("SELECT status FROM proposals WHERE id = ?", (proposal_id,)).fetchone()
    if row is None:
        raise NotFoundError(f"No proposal {proposal_id}.")
    if row["status"] != "pending":
        raise ValidationError(f"Proposal {proposal_id} is already {row['status']}.")


def _close_target(
    ctx: Context,
    conn: sqlite3.Connection,
    proposal: Proposal,
    replacement: str,
    starts: str,
    now: str,
    extra: dict[str, Any],
) -> None:
    """Close the fact `proposal` supersedes, in favour of `replacement`. In a transaction.

    `starts` is the `valid_from` of the replacement: when it lies ahead the fact stays valid
    until then (`closing_columns`).

    A target that is still open is closed and its open conflicts resolved; `extra` (the
    `approve` log entry's `after`) gets `closed` with what undo needs and `affects`. A target
    that was closed meanwhile is left as it is, and only loses this proposal's "check
    first" mark.
    """
    target = proposal.supersedes
    if target is None:
        return
    old = conn.execute("SELECT * FROM facts WHERE id = ?", (target,)).fetchone()
    if old is None:
        return
    if old["superseded_by"] is None and (old["valid_to"] is None or old["valid_to"] > now):
        before = {
            "valid_to": old["valid_to"],
            "superseded_by": old["superseded_by"],
            "pending_proposal": old["pending_proposal"],
        }
        closed, logged = closing_columns(old, replacement, starts, now)
        conn.execute(
            "UPDATE facts SET valid_to = ?, superseded_by = ?, pending_proposal = NULL "
            "WHERE id = ?",
            (closed["valid_to"], closed["superseded_by"], target),
        )
        closed_after: dict[str, Any] = {
            **logged,
            "pending_proposal": None,
            "resolved_conflicts": resolve_conflicts(ctx, target, "supersede"),
        }
        # Facts derived from the closed one need a second look, as when an agent closes a
        # fact directly. What undo needs (`marked_derived`, ...) is kept next to the rest.
        copied_from = str(proposal.payload.get("origin_fact") or "")
        closed_after.update(
            mark_derived_sources_changed(
                ctx, target, closed["valid_to"], replaced_by=(replacement, copied_from)
            ).fields
        )
        extra["closed"] = {"fact_id": target, "before": before, "after": closed_after}
        extra["affects"] = [target]
    elif old["pending_proposal"] == proposal.id:
        conn.execute("UPDATE facts SET pending_proposal = NULL WHERE id = ?", (target,))
        extra["unmarked"] = target


def _split_links(
    ctx: Context, proposal: Proposal, similar: list[str], extracted: bool
) -> tuple[list[tuple[str, str]], list[str]]:
    """The links a proposal carries (`remember(related_to=..., part_of=...)`), split into
    `(target, relation)` pairs to make and target ids to skip.

    A target that was closed or forgotten since is skipped, and the log entry says which.
    So is a link that a model proposed to a fact the new one may contradict: linking two
    facts settles their conflict, and a model's "related" must not be what removes that flag.
    """
    wanted: list[tuple[str, str]] = []
    skipped: list[str] = []
    for item in proposal.payload.get("links") or []:
        target_id, relation = str(item.get("to") or ""), str(item.get("relation") or "")
        found = find_fact(ctx, target_id) if relation in RELATIONS else None
        if found is None or is_closed(found[1]) or (extracted and target_id in similar):
            skipped.append(target_id)
        else:
            wanted.append((target_id, relation))
    return wanted, skipped


def approve(ctx: Context, proposal_id: str) -> str:
    """Create the proposed fact in its tier (or retire a superseded fact). Returns the fact id.

    The proposing agent stays the fact's `source.agent`. If the proposal replaces a fact,
    that fact is closed and its open conflicts resolved in the same transaction. Similar
    facts are re-evaluated against the current valid store so bulk-queued proposals still
    catch conflicts with each other.
    """
    conn, row = _load_pending(ctx, proposal_id)
    proposal = _proposal(row)
    now = now_iso()

    retract_id = proposal.payload.get("retract")
    if isinstance(retract_id, str) and retract_id:
        return _approve_retract(ctx, conn, proposal, retract_id)

    retire_to = proposal.payload.get("retire_to")
    if isinstance(retire_to, str) and retire_to:
        return _approve_retire(ctx, conn, proposal, retire_to, now)

    # One model call, before any write lock; reused for the conflict check and for storage.
    text = str(proposal.payload.get("text") or "")
    embeddings_on = embed_store.is_enabled(ctx.scope.embeddings)
    vectors = embed_store.embed_fact_chunks(ctx.scope.embeddings, text) if embeddings_on else None
    vector = vectors[0] if vectors else None

    # Re-evaluate similar facts against the live store (merging with stored ids),
    # excluding the fact this proposal intentionally supersedes.
    max_seqs = {
        c: int(c.execute("SELECT coalesce(max(seq), 0) FROM facts").fetchone()[0])
        for c in ctx.connections()
    }
    fresh_similar = [
        h.id
        for h in similar_facts(
            ctx,
            text,
            list(proposal.payload.get("entities") or []),
            list(proposal.payload.get("keywords") or []),
            query_vec=vector or [],
            kind=str(proposal.payload.get("kind") or "volatile"),
        )
    ]
    merged_similar = [
        fid
        for fid in dict.fromkeys([*proposal.similar, *fresh_similar])
        if fid != proposal.supersedes
    ]

    extracted = bool(dict(proposal.payload.get("source") or {}).get("extracted_by"))

    with transaction(ctx.business), transaction(conn), transaction(ctx.glob):
        _claim(conn, proposal_id)
        _refuse_repeat(ctx, conn, proposal, text)
        # Rows another process committed between the watermark and this lock: pair them
        # now, without a model call (the stored vector is reused). A model-suggested
        # link to one of them is skipped the same way as below.
        delta = [
            h.id
            for h in similar_facts_after_seq(
                ctx,
                text,
                list(proposal.payload.get("entities") or []),
                list(proposal.payload.get("keywords") or []),
                min_seq_by_conn=max_seqs,
                query_vec=vector or [],
                kind=str(proposal.payload.get("kind") or "volatile"),
            )
            if h.id != proposal.supersedes
        ]
        # A fact that took the slot while the proposal waited (another proposal, often) says
        # something else about the same thing, in words that need not be alike.
        slot_mates = [
            str(r["id"])
            for r in _same_slot_rows(ctx, conn, proposal.tier, proposal.payload.get("slot"))
            if r["id"] != proposal.supersedes
        ]
        merged_similar = list(dict.fromkeys([*slot_mates, *delta, *merged_similar]))
        fields: dict[str, Any] = dict(proposal.payload)
        fields.pop("origin_fact", None)
        fields.pop("links", None)
        fields.update(tier=proposal.tier, agent=proposal.agent, similar=merged_similar)
        source = dict(fields.get("source") or {})
        source["agent"] = proposal.agent
        fields["source"] = source

        extra: dict[str, Any] = {"proposal_id": proposal_id}
        new_fact_id = new_id("f_")
        fields["id"] = new_fact_id
        starts = str(proposal.payload.get("valid_from") or now)
        _close_target(ctx, conn, proposal, new_fact_id, starts, now, extra)
        # Split links *inside* the write transaction after closing `supersedes`, so any
        # target closed or forgotten since queuing is skipped instead of failing approve.
        wanted_links, skipped_links = _split_links(ctx, proposal, merged_similar, extracted)
        if wanted_links or skipped_links:
            extra["links"] = {
                "created": [[target_id, relation] for target_id, relation in wanted_links],
                "skipped": skipped_links,
            }
        if wanted_links:
            fields["_inline_links"] = wanted_links
        if fields.get("pinned"):
            current_pins = pinned_in_tier(ctx, proposal.tier)
            if len(current_pins) >= ctx.scope.max_pinned:
                fields["pinned"] = False
                # Numbers only: no text of other facts may end up in the log (`forget`).
                extra["pin_capped"] = {
                    "tier": proposal.tier,
                    "pinned": len(current_pins),
                    "limit": ctx.scope.max_pinned,
                }
        fields["_extra"] = extra
        create_fact(conn, ctx, fields, op="approve")
        if vectors:
            embed_store.store_fact_embedding(
                conn, new_fact_id, text, ctx.scope.embeddings, vectors=vectors
            )
        elif embeddings_on:
            backfill.enqueue(conn, new_fact_id, check_conflicts=True)
        conn.execute(
            "UPDATE proposals SET status = 'approved', decided_at = ?, fact_id = ? WHERE id = ?",
            (now, new_fact_id, proposal_id),
        )
    if embeddings_on and not vector:
        backfill.notify(ctx.scope)
    return new_fact_id


def _refuse_repeat(ctx: Context, conn: sqlite3.Connection, proposal: Proposal, text: str) -> None:
    """Refuse a proposal whose statement was retracted, or is already an open fact.

    `remember` checks both when the proposal is queued, but the store can change while it
    waits: the statement may be retracted since, or a second proposal with the same text
    may have been approved first. Checked under the write lock, like `remember` does.
    """
    tier = proposal.tier
    category = str(proposal.payload.get("category") or "fact")
    entities = [str(e) for e in proposal.payload.get("entities") or []]
    withdrawn = _find_withdrawn(
        ctx, conn, tier=tier, category=category, clean_text=text, entities=entities
    )
    if withdrawn is not None:
        raise ValidationError(
            f"Proposal {proposal.id} repeats {withdrawn['id']}, which was retracted. "
            f"Reject it with `ingatan proposals reject {proposal.id}`."
        )
    existing = _find_duplicate(
        ctx, conn, tier=tier, category=category, clean_text=text, entities=entities
    )
    if existing is not None and existing["id"] != proposal.supersedes:
        raise ValidationError(
            f"Proposal {proposal.id} is already saved as {existing['id']}. "
            f"Reject it with `ingatan proposals reject {proposal.id}`."
        )


def pin_capped(ctx: Context, fact_id: str) -> str | None:
    """Why approving `fact_id` saved it unpinned (tier at `max_pinned`), or None if it did not."""
    for entry in audit.entries(ctx, fact_id=fact_id):
        if entry.op == "approve" and entry.change is not None:
            capped = (entry.change.get("after") or {}).get("pin_capped")
            if not capped:
                return None
            return (
                f"Saved unpinned because the {capped['tier']} tier already has "
                f"{capped['pinned']} pinned fact(s) (limit {capped['limit']}). Unpin one with "
                "`ingatan unpin <id>` and pin this fact if it should be pinned."
            )
    return None


def skipped_links(ctx: Context, fact_id: str) -> list[str]:
    """The link targets that approving `fact_id` did not link it to (see `approve`)."""
    for entry in audit.entries(ctx, fact_id=fact_id):
        if entry.op == "approve" and entry.change is not None:
            links = (entry.change.get("after") or {}).get("links") or {}
            return [str(target) for target in links.get("skipped") or []]
    return []


def _approve_retract(
    ctx: Context, conn: sqlite3.Connection, proposal: Proposal, fact_id: str
) -> str:
    """Approve a queued retraction: the fact is retracted now. Returns its id.

    The fact must still be open when the proposal is approved; one that was closed since
    (superseded, expired, retracted, or forgotten) is refused, and the proposal waits to be
    rejected. The `retract` entry names the proposal, so undoing it puts the proposal back
    in the queue.
    """
    with transaction(ctx.business), transaction(conn), transaction(ctx.glob):
        _claim(conn, proposal.id)
        row = conn.execute("SELECT * FROM facts WHERE id = ?", (fact_id,)).fetchone()
        if row is None or is_closed(row):
            state = "no longer exists" if row is None else "is already closed"
            raise ValidationError(
                f"Proposal {proposal.id} would retract {fact_id}, which {state}. "
                f"Reject it with `ingatan proposals reject {proposal.id}`."
            )
        apply_retraction(
            ctx, conn, fact_id, str(proposal.payload.get("reason") or ""), proposal_id=proposal.id
        )
        conn.execute(
            "UPDATE proposals SET status = 'approved', decided_at = ?, fact_id = ? WHERE id = ?",
            (now_iso(), fact_id, proposal.id),
        )
    return fact_id


def _approve_retire(
    ctx: Context, conn: sqlite3.Connection, proposal: Proposal, retire_to: str, now: str
) -> str:
    """Approve a retire-only supersede proposal pointing to an already-valid shared fact.

    The fact to keep must still exist and be open when the proposal is approved. Otherwise
    approving would point the retired fact at a fact that is gone, or close the last fact
    of a cycle (retire A for B, then B for A), after which neither is valid.
    """
    target = proposal.supersedes
    with transaction(ctx.business), transaction(conn), transaction(ctx.glob):
        _claim(conn, proposal.id)
        keep = conn.execute("SELECT * FROM facts WHERE id = ?", (retire_to,)).fetchone()
        if keep is None or is_closed(keep):
            state = "no longer exists" if keep is None else "is closed"
            raise ValidationError(
                f"Proposal {proposal.id} would retire {target} in favour of {retire_to}, "
                f"which {state}. Reject it with `ingatan proposals reject {proposal.id}`."
            )
        extra: dict[str, Any] = {"proposal_id": proposal.id, "retire_only": True, "id": retire_to}
        _close_target(ctx, conn, proposal, retire_to, str(keep["valid_from"]), now, extra)
        audit.write(
            conn,
            agent=ctx.scope.agent,
            op="approve",
            fact_id=retire_to,
            tier=proposal.tier,
            owner=proposal.agent,
            before=None,
            after=extra,
        )
        conn.execute(
            "UPDATE proposals SET status = 'approved', decided_at = ?, fact_id = ? WHERE id = ?",
            (now, retire_to, proposal.id),
        )
    return retire_to


def approve_all(
    ctx: Context, *, skipped: list[tuple[str, str]] | None = None
) -> list[tuple[str, str]]:
    """Approve every pending proposal in creation order. Returns `(proposal_id, fact_id)` pairs.

    A proposal that can no longer be applied (its target was closed or forgotten, its
    statement retracted or already saved) is left pending and does not stop the others.
    Pass a list as `skipped` to receive `(proposal_id, reason)` for each of them.
    """
    done: list[tuple[str, str]] = []
    for p in pending(ctx):
        try:
            done.append((p.id, approve(ctx, p.id)))
        except (ValidationError, NotFoundError) as exc:
            if skipped is not None:
                skipped.append((p.id, str(exc)))
    return done


def reject_all(ctx: Context) -> list[str]:
    """Reject every pending proposal in creation order. Returns rejected proposal ids."""
    done: list[str] = []
    for p in pending(ctx):
        try:
            reject(ctx, p.id)
        except (ValidationError, NotFoundError):
            continue
        done.append(p.id)
    return done


def reject(ctx: Context, proposal_id: str) -> None:
    """Throw a proposal away. The fact it wanted to replace loses its 'check first' mark."""
    conn, row = _load_pending(ctx, proposal_id)
    now = now_iso()
    with transaction(conn):
        _claim(conn, proposal_id)
        row = conn.execute("SELECT * FROM proposals WHERE id = ?", (proposal_id,)).fetchone()
        target = row["supersedes"]
        conn.execute(
            "UPDATE proposals SET status = 'rejected', decided_at = ? WHERE id = ?",
            (now, proposal_id),
        )
        affects: list[str] = []
        if target is not None:
            cursor = conn.execute(
                "UPDATE facts SET pending_proposal = NULL WHERE id = ? AND pending_proposal = ?",
                (target, proposal_id),
            )
            if cursor.rowcount:
                affects.append(target)
        audit.write(
            conn,
            agent=ctx.scope.agent,
            op="reject",
            fact_id=proposal_id,
            tier=row["tier"],
            owner=row["agent"],
            before={"status": "pending", "supersedes": target, "pending_proposal": proposal_id},
            after={"status": "rejected", "pending_proposal": None, "affects": affects},
        )


def _find(ctx: Context, proposal_id: str) -> tuple[sqlite3.Connection, sqlite3.Row]:
    for conn in ctx.connections():
        row = conn.execute("SELECT * FROM proposals WHERE id = ?", (proposal_id,)).fetchone()
        if row is not None:
            return conn, row
    raise NotFoundError(f"No proposal {proposal_id}.")


def _purge_row(ctx: Context, conn: sqlite3.Connection, row: sqlite3.Row) -> bool:
    """Empty one rejected proposal and the content of its log entries. In a transaction."""
    if row["payload"] == "{}":
        return False
    conn.execute(
        "UPDATE proposals SET payload = '{}', similar = '[]' WHERE id = ? AND status = 'rejected'",
        (row["id"],),
    )
    audit.scrub(conn, str(row["id"]))
    audit.write(
        conn,
        agent=ctx.scope.agent,
        op="forget",
        fact_id=str(row["id"]),
        tier=str(row["tier"]),
        owner=str(row["agent"]),
        before=None,
        after=None,
    )
    return True


def purge(ctx: Context, proposal_id: str) -> bool:
    """Remove the text of a rejected proposal for good, down to the bytes on disk.

    A rejected proposal keeps its text (so a model is not shown the same proposal twice),
    and nothing else would ever remove it. This empties its payload and the content of its
    log entries the way `forget` does for a fact, and leaves a content-free `forget` entry.
    It cannot be undone. A pending proposal is rejected first; an approved one holds the
    text of a fact, which `forget` of that fact removes. Returns False when there was
    nothing left to remove.
    """
    conn, row = _find(ctx, proposal_id)
    if row["status"] != "rejected":
        raise ValidationError(
            f"Proposal {proposal_id} is {row['status']}. Only a rejected proposal can be "
            "purged: reject a pending one first, and forget the fact an approved one made."
        )
    with transaction(conn):
        row = conn.execute("SELECT * FROM proposals WHERE id = ?", (proposal_id,)).fetchone()
        done = _purge_row(ctx, conn, row)
        if done:
            scrub.mark(conn)
    if done:
        purge_freed_bytes(conn, "The proposal")
    return done


def purge_rejected(ctx: Context) -> list[str]:
    """`purge` every rejected proposal of this business and of the global tier."""
    done: list[str] = []
    for conn in ctx.connections():
        touched = False
        with transaction(conn):
            rows = conn.execute(
                "SELECT * FROM proposals WHERE status = 'rejected' AND payload != '{}' "
                "ORDER BY created_at, id"
            ).fetchall()
            for row in rows:
                if _purge_row(ctx, conn, row):
                    done.append(str(row["id"]))
                    touched = True
            if touched:
                scrub.mark(conn)
        if touched:
            purge_freed_bytes(conn, "The proposal")
    return done
