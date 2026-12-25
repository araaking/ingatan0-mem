"""`supersede` and `confirm`."""

from __future__ import annotations

import re
import sqlite3
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any

from ingatan import audit
from ingatan.db import transaction
from ingatan.errors import NotFoundError, ValidationError
from ingatan.facts import backfill
from ingatan.facts._util import (
    clean_list,
    clean_text,
    closing_columns,
    fact_dict,
    is_closed,
    loads_list,
    mark_derived_sources_changed,
    now_iso,
    reload_open,
    resolve_conflicts,
)
from ingatan.facts.create import (
    _find_withdrawn,  # pyright: ignore[reportPrivateUsage]
    _same_slot_rows,  # pyright: ignore[reportPrivateUsage]
    create_fact,
    insert_proposal,
    next_review,
    withdrawn_detail,
)
from ingatan.facts.links import pin_cap_message, pinned_in_tier
from ingatan.filerefs import make_stamp, same_project
from ingatan.scope import Context, find_fact
from ingatan.search import embed as embed_store
from ingatan.search.trust import snapshot_and_apply_trust

__all__ = [
    "MAX_REASON_CHARS",
    "ConfirmResult",
    "SupersedeResult",
    "confirm",
    "find_own_proposal",
    "supersede",
]

_FACT_ID = re.compile(r"f_[0-9a-f]{12}")

# A reason says how the agent knows a fact is still true: a sentence or two, not a document.
MAX_REASON_CHARS = 2_000


@dataclass(frozen=True)
class SupersedeResult:
    old_id: str
    new_id: str
    # False when the change waits in the proposal queue (FR-59). True for a replacement that
    # starts later too: the old fact then has its end date, and `message` names it.
    closed: bool
    proposal_id: str | None
    message: str


@dataclass(frozen=True)
class ConfirmResult:
    fact_id: str
    review_after: str | None
    resolved_conflicts: int
    message: str


def find_own_proposal(
    ctx: Context, proposal_id: str
) -> tuple[sqlite3.Connection, sqlite3.Row] | None:
    """A proposal made by the calling agent, in either file. Others behave as missing."""
    for conn in ctx.connections():
        row = conn.execute(
            "SELECT * FROM proposals WHERE id = ? AND agent = ?", (proposal_id, ctx.scope.agent)
        ).fetchone()
        if row is not None:
            return conn, row
    return None


def _require_open(row: sqlite3.Row, what: str) -> None:
    if is_closed(row):
        raise ValidationError(f"{what} {row['id']} is already closed (superseded or expired).")


def supersede(ctx: Context, old_id: str, new_id: str) -> SupersedeResult:
    """Replace `old_id` by `new_id` (a fact id, or a pending proposal id)."""
    old = find_fact(ctx, old_id)
    if old is None:
        raise NotFoundError(f"No fact {old_id}.")
    proposal: tuple[sqlite3.Connection, sqlite3.Row] | None = None
    new_fact: tuple[sqlite3.Connection, sqlite3.Row] | None = None
    if new_id.startswith("p_"):
        proposal = find_own_proposal(ctx, new_id)
        if proposal is None:
            raise NotFoundError(f"No pending proposal {new_id}.")
    else:
        new_fact = find_fact(ctx, new_id)
        if new_fact is None:
            raise NotFoundError(f"No fact {new_id}.")
    if old_id == new_id:
        raise ValidationError("A fact cannot supersede itself.")
    old_conn, old_row = old
    _require_open(old_row, "Fact")
    if new_fact is not None:
        _require_open(new_fact[1], "Fact")

    if old_row["tier"] == "agent":
        if new_fact is None:
            raise ValidationError(
                "An agent fact is replaced by another fact, not by a proposal. "
                "Pass the id of the new fact."
            )
        assert new_fact is not None
        return _close_old(ctx, old_conn, old_row, new_fact[0], new_id)
    if not ctx.scope.require_approval and new_fact is not None:
        source_row = new_fact[1]
        if source_row["tier"] == old_row["tier"]:
            return _close_old(ctx, old_conn, old_row, new_fact[0], new_id)
        if source_row["tier"] == "agent":
            return _promote_and_supersede(ctx, old_conn, old_row, source_row)
        raise ValidationError(
            f"{old_id} is a {old_row['tier']} fact. Replace it with a {old_row['tier']} fact "
            "or one of your own agent facts."
        )
    return _queue_change(ctx, old_conn, old_row, new_id, proposal, new_fact)


def _promoted_sources(ctx: Context, source_id: str, dest_tier: str) -> list[str]:
    """The facts a private fact is `derived_from` that may stay its sources once it is shared.

    Promoting copies the fact into a shared tier, but its edges stay on the private original.
    A source is kept when everyone who can read the promoted fact can read it too: a
    `global` fact for any shared tier, a `business` fact only when the copy is a `business`
    fact (a `global` fact is read in every business, so it never cites one business's
    fact). A source that is private, closed, or not visible to the caller is left out.
    """
    rows = ctx.business.execute(
        "SELECT dst_id FROM edges WHERE src_id = ? AND relation = 'derived_from' ORDER BY id",
        (source_id,),
    ).fetchall()
    kept: list[str] = []
    for r in rows:
        found = find_fact(ctx, str(r["dst_id"]))
        if found is None or is_closed(found[1]):
            continue
        tier = str(found[1]["tier"])
        if tier == "global" or (tier == "business" and dest_tier == "business"):
            kept.append(str(r["dst_id"]))
    return kept


def _promote_and_supersede(
    ctx: Context,
    old_conn: sqlite3.Connection,
    old_row: sqlite3.Row,
    source_row: sqlite3.Row,
) -> SupersedeResult:
    """Promote a private `agent` fact into `old_row`'s shared tier and close `old_row`."""
    payload = fact_dict(source_row)
    text = str(payload["text"])
    source_meta = dict(payload.get("source") or {})
    source_meta["agent"] = ctx.scope.agent

    embeddings_on = embed_store.is_enabled(ctx.scope.embeddings)
    deferred = embeddings_on and ctx.scope.embeddings.defer
    vecs: list[list[float]] = []
    if embeddings_on:
        active_model = embed_store.effective_model(ctx.scope.embeddings)
        try:
            emb_rows = ctx.business.execute(
                "SELECT dims, scale, vec FROM fact_embeddings "
                "WHERE fact_id = ? AND model = ? ORDER BY chunk_idx ASC",
                (source_row["id"], active_model),
            ).fetchall()
        except sqlite3.OperationalError as exc:
            msg = str(exc).lower()
            if "scale" not in msg and "chunk_idx" not in msg:
                raise
            emb_rows = ctx.business.execute(
                "SELECT dims, NULL AS scale, vec FROM fact_embeddings "
                "WHERE fact_id = ? AND model = ?",
                (source_row["id"], active_model),
            ).fetchall()
        for emb_row in emb_rows:
            scale_val = float(emb_row["scale"]) if emb_row["scale"] is not None else None
            unpacked = embed_store.unpack_vector_any(
                bytes(emb_row["vec"]), int(emb_row["dims"]), scale_val
            )
            if unpacked:
                vecs.append(unpacked)
        if not vecs and not deferred:
            vecs = embed_store.embed_fact_chunks(ctx.scope.embeddings, text)

    fields: dict[str, Any] = {
        "text": text,
        "entities": payload["entities"],
        "keywords": payload["keywords"],
        "kind": payload["kind"],
        "category": payload["category"],
        "pinned": bool(payload.get("pinned", False)),
        "review_after": payload.get("review_after") if payload["kind"] == "volatile" else None,
        "review_interval_days": payload.get("review_interval_days"),
        "source": source_meta,
        # The slot and the basis are part of what the fact says: dropping them would let a
        # promotion bypass the one-fact-per-slot check and hide that the fact is inferred.
        "slot": payload.get("slot"),
        "basis": str(payload.get("basis") or "stated"),
        "tier": str(old_row["tier"]),
        "agent": ctx.scope.agent,
        "similar": [],
    }
    now = now_iso()
    if payload.get("valid_from") and str(payload["valid_from"]) > now:
        fields["valid_from"] = str(payload["valid_from"])
    pin_note = ""
    with transaction(ctx.business), transaction(old_conn), transaction(ctx.glob):
        # Read again under the write lock: another process may have closed either fact.
        old_row = reload_open(old_conn, str(old_row["id"]))
        reload_open(ctx.business, str(source_row["id"]))
        # A statement that was withdrawn in this tier does not come back through a promotion:
        # `remember` refuses it, and so must this path (docs/RETRACTION.md). Checked before
        # anything is written, so the fact being replaced stays open.
        tombstone = _find_withdrawn(
            ctx,
            old_conn,
            tier=str(old_row["tier"]),
            category=str(fields["category"]),
            clean_text=text,
            entities=list(fields["entities"]),
        )
        if tombstone is not None:
            raise ValidationError(
                f"Not promoted: this statement was {withdrawn_detail(tombstone)}. "
                f"{old_row['id']} is left as it is. If it is true after all, tell the user."
            )
        # Enforce `max_pinned` on the destination shared tier (excluding `old_row`, which
        # is closed in the same transaction below).
        if fields["pinned"]:
            dest_tier = str(old_row["tier"])
            current_pins = [
                r for r in pinned_in_tier(ctx, dest_tier) if str(r["id"]) != str(old_row["id"])
            ]
            if len(current_pins) >= ctx.scope.max_pinned:
                fields["pinned"] = False
                pin_note = pin_cap_message(
                    dest_tier, current_pins, ctx.scope.max_pinned, saved_unpinned=True
                )
        # Other open facts holding the slot get a conflict pair, as `remember` opens one
        # (the fact being replaced is closed just below, so it is not one of them).
        fields["similar"] = [
            str(r["id"])
            for r in _same_slot_rows(ctx, old_conn, str(old_row["tier"]), fields["slot"])
            if r["id"] != old_row["id"]
        ]
        promoted_id = create_fact(old_conn, ctx, fields, _write_audit=False)
        # The edges to its sources stay on the private original; the copy gets the ones
        # everybody who reads it can read too.
        for dst_id in _promoted_sources(ctx, str(source_row["id"]), str(old_row["tier"])):
            ctx.business.execute(
                "INSERT OR IGNORE INTO edges (src_id, dst_id, relation, created_at) "
                "VALUES (?, ?, 'derived_from', ?)",
                (promoted_id, dst_id, now),
            )
        if vecs:
            embed_store.store_fact_embedding(
                old_conn, promoted_id, text, ctx.scope.embeddings, vectors=vecs
            )
        elif embeddings_on:
            backfill.enqueue(old_conn, promoted_id, check_conflicts=False)
        closed, logged = closing_columns(
            old_row, promoted_id, str(fields.get("valid_from") or now), now
        )
        old_conn.execute(
            "UPDATE facts SET valid_to = ?, superseded_by = ?, pending_proposal = NULL "
            "WHERE id = ?",
            (closed["valid_to"], closed["superseded_by"], old_row["id"]),
        )
        resolved = resolve_conflicts(ctx, old_row["id"], "supersede")
        derived = mark_derived_sources_changed(
            ctx,
            old_row["id"],
            closed["valid_to"],
            replaced_by=(promoted_id, str(source_row["id"])),
        )
        after_entry: dict[str, Any] = {
            **logged,
            "promoted_from": source_row["id"],
            "affects": [promoted_id],
            "resolved_conflicts": resolved,
        }
        after_entry.update(derived.fields)
        audit.write(
            old_conn,
            agent=ctx.scope.agent,
            **audit.pass_kwargs(ctx),
            op="supersede",
            fact_id=old_row["id"],
            tier=old_row["tier"],
            owner=old_row["agent"],
            before={
                "valid_to": old_row["valid_to"],
                "superseded_by": old_row["superseded_by"],
                "pending_proposal": old_row["pending_proposal"],
            },
            after=after_entry,
        )
    if embeddings_on and not vecs:
        backfill.notify(ctx.scope)
    derived_ids = derived.visible
    derived_note = (
        f" Derived fact(s) marked 'check first': {', '.join(derived_ids)}." if derived_ids else ""
    )
    return SupersedeResult(
        old_row["id"],
        promoted_id,
        True,
        None,
        (
            _scheduled_message(old_row["id"], promoted_id, logged)
            or f"{old_row['id']} is closed and replaced by promoted {old_row['tier']} fact "
            f"{promoted_id}."
        )
        + pin_note
        + derived_note,
    )


def _scheduled_message(old_id: str, new_id: str, logged: dict[str, Any]) -> str:
    """What the caller is told when the replacement starts later, else ""."""
    if not logged.get("scheduled"):
        return ""
    return f"{old_id} stays valid until {str(logged['valid_to'])[:10]}, when {new_id} replaces it."


def _close_old(
    ctx: Context,
    conn: sqlite3.Connection,
    old: sqlite3.Row,
    new_conn: sqlite3.Connection,
    new_id: str,
) -> SupersedeResult:
    now = now_iso()
    with transaction(ctx.business), transaction(conn), transaction(ctx.glob):
        # Read again under the write lock: another process may have closed either fact since
        # `supersede` looked, and the log entry must hold what is replaced now.
        old = reload_open(conn, str(old["id"]))
        new = reload_open(new_conn, new_id)
        closed, logged = closing_columns(old, new_id, str(new["valid_from"]), now)
        conn.execute(
            "UPDATE facts SET valid_to = ?, superseded_by = ?, pending_proposal = NULL "
            "WHERE id = ?",
            (closed["valid_to"], closed["superseded_by"], old["id"]),
        )
        resolved = resolve_conflicts(ctx, old["id"], "supersede")
        derived = mark_derived_sources_changed(
            ctx, old["id"], closed["valid_to"], replaced_by=(new_id,)
        )
        after_entry: dict[str, Any] = {**logged, "resolved_conflicts": resolved}
        after_entry.update(derived.fields)
        audit.write(
            conn,
            agent=ctx.scope.agent,
            **audit.pass_kwargs(ctx),
            op="supersede",
            fact_id=old["id"],
            tier=old["tier"],
            owner=old["agent"],
            before={
                "valid_to": old["valid_to"],
                "superseded_by": old["superseded_by"],
                "pending_proposal": old["pending_proposal"],
            },
            after=after_entry,
        )
    derived_ids = derived.visible
    derived_note = (
        f" Derived fact(s) marked 'check first': {', '.join(derived_ids)}." if derived_ids else ""
    )
    return SupersedeResult(
        old["id"],
        new_id,
        True,
        None,
        (
            _scheduled_message(old["id"], new_id, logged)
            or f"{old['id']} is closed and now points to {new_id}."
        )
        + derived_note,
    )


def _queue_change(
    ctx: Context,
    conn: sqlite3.Connection,
    old: sqlite3.Row,
    new_id: str,
    proposal: tuple[sqlite3.Connection, sqlite3.Row] | None,
    new_fact: tuple[sqlite3.Connection, sqlite3.Row] | None,
) -> SupersedeResult:
    """FR-59: a business or global fact is never closed by an agent, only by approval."""
    old_id = str(old["id"])
    after: dict[str, Any]
    lock_business = (
        new_fact is not None and new_fact[0] is ctx.business and conn is not ctx.business
    )
    with transaction(ctx.business) if lock_business else nullcontext(), transaction(conn):
        # Everything is checked under the write lock, so two agents cannot both queue a
        # change for the same fact, and a private source fact cannot be forgotten mid-queue.
        old = reload_open(conn, old_id)
        # A change waits when the fact is marked with it, and also when the mark was cleared
        # by `confirm` while the proposal itself still waits: approving it closes the fact.
        waiting = conn.execute(
            "SELECT id FROM proposals WHERE status = 'pending' "
            "AND (supersedes = :old OR id = :mark) ORDER BY created_at, id LIMIT 1",
            {"old": old_id, "mark": old["pending_proposal"]},
        ).fetchone()
        if waiting is not None:
            raise ValidationError(
                f"Fact {old_id} already has a change waiting for approval ({waiting['id']}). "
                "The user has to approve or reject it first."
            )
        if proposal is not None:
            p = proposal[1]
            if p["tier"] != old["tier"]:
                raise ValidationError(
                    f"Proposal {p['id']} is for the {p['tier']} tier but {old_id} is a "
                    f"{old['tier']} fact. Propose it in the same tier."
                )
            p = conn.execute("SELECT * FROM proposals WHERE id = ?", (p["id"],)).fetchone()
            if p is None:
                raise NotFoundError(f"No pending proposal {proposal[1]['id']}.")
            if p["status"] != "pending":
                raise ValidationError(f"Proposal {p['id']} is already {p['status']}.")
            if p["supersedes"] not in (None, old_id):
                raise ValidationError(f"Proposal {p['id']} already replaces another fact.")
            proposal_id = p["id"]
            conn.execute("UPDATE proposals SET supersedes = ? WHERE id = ?", (old_id, proposal_id))
            after = {"pending_proposal": proposal_id}
        else:
            assert new_fact is not None
            source_row = reload_open(new_fact[0], new_id)
            if source_row["tier"] == old["tier"]:
                # Already-approved shared fact: queue a retire-only proposal without duplicating.
                content: dict[str, Any] = {
                    "retire_to": new_id,
                    "text": (
                        f"Retire {old_id} in favour of existing {source_row['tier']} fact {new_id}"
                    ),
                }
                proposal_id = insert_proposal(
                    conn, ctx, tier=old["tier"], payload=content, similar=[], supersedes=old_id
                )
                after = {"pending_proposal": proposal_id, "proposal_from_fact": new_id}
            elif source_row["tier"] == "agent":
                payload = fact_dict(source_row)
                cleaned_text = clean_text(str(payload["text"]))
                cleaned_entities = clean_list(payload["entities"])
                tombstone = _find_withdrawn(
                    ctx,
                    conn,
                    tier=str(old["tier"]),
                    category=str(payload["category"]),
                    clean_text=cleaned_text,
                    entities=cleaned_entities,
                )
                if tombstone is not None:
                    raise ValidationError(
                        f"Not promoted: this statement was {withdrawn_detail(tombstone)}. "
                        f"{old_id} is left as it is. If it is true after all, tell the user."
                    )
                content = {
                    # Cleaned again: a row written before control characters were removed
                    # at write time may still hold some.
                    "text": cleaned_text,
                    "entities": cleaned_entities,
                    "keywords": clean_list(payload["keywords"]),
                    "kind": payload["kind"],
                    "category": payload["category"],
                    "pinned": bool(payload.get("pinned", False)),
                    "review_after": None,
                    "review_interval_days": payload["review_interval_days"],
                    "source": payload["source"],
                    "origin_fact": new_id,  # lets forget find this copy of the text
                }
                if payload.get("valid_from") and str(payload["valid_from"]) > now_iso():
                    content["valid_from"] = str(payload["valid_from"])
                if payload.get("slot"):
                    content["slot"] = payload["slot"]
                if payload.get("basis") and payload["basis"] != "stated":
                    content["basis"] = payload["basis"]
                # Approving makes these links for every source still visible and open then.
                sources = _promoted_sources(ctx, new_id, str(old["tier"]))
                if sources:
                    content["links"] = [{"to": t, "relation": "derived_from"} for t in sources]
                slot_mates = [
                    str(r["id"])
                    for r in _same_slot_rows(ctx, conn, str(old["tier"]), payload.get("slot"))
                    if r["id"] != old_id
                ]
                proposal_id = insert_proposal(
                    conn,
                    ctx,
                    tier=old["tier"],
                    payload=content,
                    similar=slot_mates,
                    supersedes=old_id,
                )
                after = {"pending_proposal": proposal_id, "proposal_from_fact": new_id}
            else:
                raise ValidationError(
                    f"{old_id} is a {old['tier']} fact. Replace it with a {old['tier']} fact, "
                    "one of your own agent facts, or a pending proposal id for the same tier."
                )
        conn.execute("UPDATE facts SET pending_proposal = ? WHERE id = ?", (proposal_id, old_id))
        audit.write(
            conn,
            agent=ctx.scope.agent,
            **audit.pass_kwargs(ctx),
            op="supersede",
            fact_id=old_id,
            tier=old["tier"],
            owner=old["agent"],
            before={"pending_proposal": old["pending_proposal"]},
            after=after,
        )
    return SupersedeResult(
        old_id,
        new_id,
        False,
        proposal_id,
        f"{old_id} is a {old['tier']} fact, so the change waits for the user's approval "
        f"({proposal_id}). Until then it is shown as 'check first'.",
    )


def confirm(ctx: Context, fact_id: str, reason: str, *, settle_only: bool = False) -> ConfirmResult:
    """Say a fact is still true: push `review_after` out and clear its doubt flags.

    The cheap checks come first: the fact must exist and the reason must be at most
    `MAX_REASON_CHARS` long before any work is done on its text.

    `settle_only` is for a dismissal: it resolves the open pairs and writes the log entry but
    leaves `review_after` and `pending_proposal` alone, because "these two are unrelated"
    says nothing about whether the fact was checked. The entry has the same shape (`before`
    and `after` hold the two keys, equal), so `undo` handles it like any confirm.
    """
    found = find_fact(ctx, fact_id)
    if found is None:
        raise NotFoundError(f"No fact {fact_id}.")
    raw_reason = reason or ""
    if len(raw_reason) > MAX_REASON_CHARS:
        raise ValidationError(
            f"The reason is too long ({len(raw_reason)} characters). Maximum is {MAX_REASON_CHARS}."
        )
    clean_reason = clean_text(raw_reason)
    if not clean_reason:
        raise ValidationError("confirm needs a reason: say how you know the fact is still true.")
    conn, row = found
    _require_open(row, "Fact")
    named = set(_FACT_ID.findall(clean_reason.lower()))
    with transaction(ctx.business), transaction(conn):
        # Read again under the write lock, so the log entry holds the values replaced now.
        row = reload_open(conn, fact_id)
        new_review = row["review_after"]
        new_mark = None
        row_keys = set(row.keys())
        old_sources_changed = (
            row["sources_changed_at"] if "sources_changed_at" in row_keys else None
        )
        old_evidence = str(row["evidence"]) if "evidence" in row_keys and row["evidence"] else None
        old_confidence = (
            float(row["confidence"])
            if "confidence" in row_keys and row["confidence"] is not None
            else None
        )
        has_last_accessed = "last_accessed_at" in row_keys
        old_last_accessed = row["last_accessed_at"] if has_last_accessed else None
        confirm_now = now_iso()
        new_sources_changed = old_sources_changed if settle_only else None
        trust_before: dict[str, Any] | None = None
        old_stamp = row["file_stamps"] if "file_stamps" in row_keys else None
        new_stamp = old_stamp
        root = ctx.scope.project_dir
        if not settle_only and "file_stamps" in row_keys and root:
            # "Still true" is said about the files as they are now. A stamp taken in another
            # project is left for a session there.
            if old_stamp is None or same_project(root, old_stamp):
                new_stamp = make_stamp(root, str(row["text"]), loads_list(row["entities"]))
            if new_stamp != old_stamp:
                conn.execute("UPDATE facts SET file_stamps = ? WHERE id = ?", (new_stamp, fact_id))
        if settle_only:
            new_mark = row["pending_proposal"]
        else:
            if row["kind"] == "volatile" and row["review_interval_days"]:
                new_review = next_review(int(row["review_interval_days"]))
            # G7: a confirm is user verification — set evidence, reset confidence & idle timer,
            # and raise trust.
            if old_confidence is not None and has_last_accessed:
                conn.execute(
                    "UPDATE facts SET review_after = ?, pending_proposal = NULL, "
                    "sources_changed_at = NULL, evidence = 'user_confirmed', "
                    "confidence = 1.0, last_accessed_at = ? WHERE id = ?",
                    (new_review, confirm_now, fact_id),
                )
            elif old_confidence is not None:
                conn.execute(
                    "UPDATE facts SET review_after = ?, pending_proposal = NULL, "
                    "sources_changed_at = NULL, evidence = 'user_confirmed', "
                    "confidence = 1.0 WHERE id = ?",
                    (new_review, fact_id),
                )
            else:
                conn.execute(
                    "UPDATE facts SET review_after = ?, pending_proposal = NULL, "
                    "sources_changed_at = NULL, evidence = 'user_confirmed' WHERE id = ?",
                    (new_review, fact_id),
                )
            category = (
                str(row["category"]) if "category" in row_keys and row["category"] else "fact"
            )
            trust_agent = str(row["agent"]) if row["agent"] else ctx.scope.agent
            trust_before = snapshot_and_apply_trust(conn, trust_agent, category, positive=True)
        resolved = resolve_conflicts(ctx, fact_id, "confirm", only_with=named)
        before_confirm: dict[str, Any] = {
            "review_after": row["review_after"],
            "pending_proposal": row["pending_proposal"],
        }
        after_confirm: dict[str, Any] = {
            "review_after": new_review,
            "pending_proposal": new_mark,
            "reason": clean_reason,
            "resolved_conflicts": resolved,
        }
        if not settle_only and old_evidence is not None:
            before_confirm["evidence"] = old_evidence
            after_confirm["evidence"] = "user_confirmed"
        if not settle_only and old_confidence is not None:
            before_confirm["confidence"] = old_confidence
            after_confirm["confidence"] = 1.0
        if not settle_only and has_last_accessed:
            before_confirm["last_accessed_at"] = old_last_accessed
            after_confirm["last_accessed_at"] = confirm_now
        if not settle_only and trust_before is not None:
            before_confirm["agent_trust"] = trust_before
        if new_stamp != old_stamp:
            before_confirm["file_stamps"] = old_stamp
            after_confirm["file_stamps"] = new_stamp
        if old_sources_changed is not None:
            before_confirm["sources_changed_at"] = old_sources_changed
            after_confirm["sources_changed_at"] = new_sources_changed
        audit.write(
            conn,
            agent=ctx.scope.agent,
            **audit.pass_kwargs(ctx),
            op="confirm",
            fact_id=fact_id,
            tier=row["tier"],
            owner=row["agent"],
            before=before_confirm,
            after=after_confirm,
        )
    return ConfirmResult(fact_id, new_review, len(resolved), f"Confirmed {fact_id}. Reason logged.")
