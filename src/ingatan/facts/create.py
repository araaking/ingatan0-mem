"""`remember` and the shared `create_fact` (also used by proposal approval)."""

from __future__ import annotations

import contextlib
import json
import math
import re
import sqlite3
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import timedelta
from typing import Any

from ingatan import audit, timeutil
from ingatan.db import fact_text_key, normalize_fact_text, transaction
from ingatan.db._dates import extract_fact_dates, normalize_future_temporal_bounds
from ingatan.errors import NotFoundError, ValidationError
from ingatan.facts import backfill
from ingatan.facts._util import (
    DEFAULT_REVIEW_DAYS,
    clean_list,
    entity_set,
    fact_dict,
    is_closed,
    loads_list,
    new_id,
    now_iso,
    record_conflicts,
    strip_controls,
)
from ingatan.facts._util import clean_text as _clean_text
from ingatan.facts.entities_auto import auto_extract_entities
from ingatan.facts.links import link_facts, pin_cap_message, pinned_in_tier
from ingatan.filerefs import make_stamp
from ingatan.redact import MARKER, is_poisoning, redact
from ingatan.redact.tags import strip_private
from ingatan.scope import Context, find_fact
from ingatan.search import (
    CATEGORIES,
    FactHit,
    entity_counts,
    find_entity_drift_hints,
    is_valid_sql,
    similar_facts,
    similar_facts_after_seq,
    status_of,
)
from ingatan.search import embed as embed_store
from ingatan.search.dates import day_end
from ingatan.search.stopwords import extract_auto_keywords
from ingatan.search.trust import apply_outcome

__all__ = [
    "SLOT_PATTERN",
    "RememberResult",
    "create_fact",
    "insert_proposal",
    "remember",
    "validate_slot",
]

TIERS = ("agent", "business", "global")
KINDS = ("stable", "volatile")
# Statements that hold until someone changes them: `stable` unless the caller says otherwise. A
# procedure is not one of them, since its steps go out of date with the tools they name.
STANDING_CATEGORIES = ("rule", "preference")
SLOT_PATTERN = re.compile(r"^[a-z0-9:_-]{1,80}$")


def validate_slot(slot: str | None) -> str | None:
    """Validate an optional exact slot key (`[a-z0-9:_-]{1,80}`, lowercase)."""
    if slot is None:
        return None
    cleaned = slot.strip()
    if not cleaned:
        return None
    if redact(cleaned) != cleaned:
        # A slot is stored and logged as it is. The answer does not repeat it either.
        raise ValidationError(
            "The slot looks like a secret, so nothing was saved. If it is only a name, write it "
            "with '-' instead of ':' (password-reset, not password:reset)."
        )
    if not SLOT_PATTERN.match(cleaned):
        raise ValidationError(
            f"Invalid slot '{slot}'. Use 1-80 lowercase characters from [a-z0-9:_-]."
        )
    return cleaned


# Bounds against DoS via a single huge fact (M3). 8k chars is ~2k tokens,
# generous for a one-sentence fact yet far below a document dump.
MAX_FACT_CHARS = 8_000
MAX_FIELD_CHARS = 500
MAX_FIELDS_PER_CALL = 100


@dataclass(frozen=True)
class RememberResult:
    fact_id: str | None
    proposal_id: str | None
    similar: list[dict[str, str]] = field(default_factory=lambda: [])
    message: str = ""
    entity_hints: tuple[str, ...] = ()
    # True when `proposal_id` is a proposal that was already waiting for the same text:
    # nothing new was queued, so a caller must not count or link it as its own.
    already_pending: bool = False
    # True when this call wrote a new fact (not a repeat that named or refreshed one).
    created: bool = False


def create_fact(
    conn: sqlite3.Connection,
    ctx: Context,
    fields: Mapping[str, Any],
    *,
    op: str = "create",
    _write_audit: bool = True,
) -> str:
    """Insert a fact, open its conflict pairs and write one log entry. Returns the id.

    Must run inside `transaction(conn)`. `fields` holds already cleaned values:
    text, entities, keywords, tier, agent, kind, source, and optionally review_after,
    review_interval_days, id, `similar` (ids to open conflict pairs with) and `_extra`
    (extra keys for the log entry's `after`, used by approval). Text, entities and
    keywords are cleaned again here (control characters, then redaction) as defence in
    depth, so a caller that forgot to clean a value cannot store a secret.
    """
    now = now_iso()
    fact_id = str(fields.get("id") or new_id("f_"))
    kind = str(fields["kind"])
    stripped_raw, _ = strip_private(str(fields["text"]))
    safe_text = _clean_text(stripped_raw)
    if not safe_text:
        raise ValidationError("The fact text is empty.")
    safe_entities = clean_list(fields.get("entities") or [])  # type: ignore[arg-type]
    safe_keywords = clean_list(fields.get("keywords") or [])  # type: ignore[arg-type]
    review_after: str | None = None
    interval: int | None = None
    if kind == "volatile":
        interval = int(fields.get("review_interval_days") or DEFAULT_REVIEW_DAYS)
        review_after = fields.get("review_after") or next_review(interval)
    valid_from = str(fields.get("valid_from") or now)
    category = str(fields.get("category") or "fact")
    pinned = 1 if fields.get("pinned") else 0
    basis = str(fields.get("basis") or "stated")
    if basis not in ("stated", "inferred"):
        raise ValidationError(f"Unknown basis '{basis}'. Use stated or inferred.")
    slot = validate_slot(fields.get("slot"))
    # G12: L0 abstract — first sentence, ≤140 chars. Heuristic, never a model.
    _flat = " ".join(safe_text.split())
    _abstract = _flat.split(". ", 1)[0][:140] if _flat else ""
    source_dict = dict(fields["source"])
    raw_session = source_dict.get("session")
    source_session = str(raw_session).strip() if raw_session is not None else ""
    source_session_val: str | None = source_session or None
    raw_episode = source_dict.get("episode")
    source_seq_val: int | None = None
    if (
        source_session_val is not None
        and not isinstance(raw_episode, bool)
        and isinstance(raw_episode, int)
    ):
        source_seq_val = int(raw_episode)
    row: dict[str, Any] = {
        "id": fact_id,
        "text": safe_text,
        "abstract": _abstract,
        "entities": json.dumps(safe_entities, ensure_ascii=False),
        "keywords": json.dumps(safe_keywords, ensure_ascii=False),
        "tier": fields["tier"],
        "agent": fields["agent"],
        "kind": kind,
        "category": category,
        "pinned": pinned,
        "basis": basis,
        "slot": slot,
        "valid_from": valid_from,
        "review_after": review_after,
        "review_interval_days": interval,
        "source": json.dumps(source_dict, ensure_ascii=False),
        "created_at": now,
        "text_key": fact_text_key(safe_text),
        "source_session": source_session_val,
        "source_seq": source_seq_val,
    }
    valid_to = fields.get("valid_to")
    if valid_to is not None:
        if str(valid_to) <= max(now, valid_from):
            raise ValidationError(
                f"This fact holds until {str(valid_to)[:10]}, which is over, so it is not saved."
            )
        row["valid_to"] = str(valid_to)
    names = ", ".join(row)
    marks = ", ".join(f":{k}" for k in row)
    has_session_cols = True
    try:
        cur = conn.execute(f"INSERT INTO facts ({names}) VALUES ({marks})", row)
    except sqlite3.OperationalError as exc:
        msg = str(exc).lower()
        if "source_session" not in msg and "source_seq" not in msg and "no column" not in msg:
            raise
        has_session_cols = False
        fallback_row = {k: v for k, v in row.items() if k not in ("source_session", "source_seq")}
        f_names = ", ".join(fallback_row)
        f_marks = ", ".join(f":{k}" for k in fallback_row)
        cur = conn.execute(f"INSERT INTO facts ({f_names}) VALUES ({f_marks})", fallback_row)
    if (
        has_session_cols
        and source_session_val is not None
        and source_seq_val is None
        and cur.lastrowid is not None
    ):
        conn.execute(
            "UPDATE facts SET source_seq = ? WHERE seq = ?",
            (int(cur.lastrowid), int(cur.lastrowid)),
        )
    stored = conn.execute("SELECT * FROM facts WHERE id = ?", (fact_id,)).fetchone()
    fact_seq = int(stored["seq"])
    # Index date mentions inside the fact text for date-aware recall (F8).
    ref_dt = timeutil.parse(valid_from)
    tz = timeutil.resolve_timezone(ctx.scope.timezone)
    date_spans = extract_fact_dates(safe_text, reference=ref_dt, tz=tz)
    if date_spans:
        conn.executemany(
            "INSERT INTO fact_dates (fact_seq, d_start, d_end) VALUES (?, ?, ?)",
            [(fact_seq, d_start, d_end) for d_start, d_end in date_spans],
        )
    auto_entities = clean_list(fields.get("_auto_entities") or [])  # type: ignore[arg-type]
    if auto_entities:
        with contextlib.suppress(sqlite3.OperationalError):
            conn.executemany(
                "INSERT OR IGNORE INTO fact_entities (fact_seq, entity_norm) VALUES (?, ?)",
                [(fact_seq, ent.casefold().strip()) for ent in auto_entities if ent.strip()],
            )
    stamp = make_stamp(ctx.scope.project_dir, safe_text, safe_entities)
    if stamp is not None:
        # An older file without the column (a hook before migration) keeps no stamp.
        with contextlib.suppress(sqlite3.OperationalError):
            conn.execute("UPDATE facts SET file_stamps = ? WHERE seq = ?", (stamp, fact_seq))
    after = fact_dict(stored)
    after["conflicts_with"] = record_conflicts(ctx, fact_id, fields.get("similar") or [])
    inline_links: Sequence[tuple[str, str]] = fields.get("_inline_links") or ()
    resolved_by_links: list[int] = []
    for tid, relation in inline_links:
        link_facts(
            ctx,
            fact_id,
            tid,
            relation=relation,
            _audit=False,
            _resolved_out=resolved_by_links,
        )
    after.update(fields.get("_extra") or {})
    if resolved_by_links:
        existing_resolved = list(after.get("resolved_conflicts") or [])
        after["resolved_conflicts"] = list(dict.fromkeys([*existing_resolved, *resolved_by_links]))
    if _write_audit:
        audit.write(
            conn,
            agent=ctx.scope.agent,
            op=op,
            fact_id=fact_id,
            tier=str(fields["tier"]),
            owner=str(fields["agent"]),
            before=None,
            after=after,
            **audit.pass_kwargs(ctx),
        )
    return fact_id


def insert_proposal(
    conn: sqlite3.Connection,
    ctx: Context,
    *,
    tier: str,
    payload: Mapping[str, Any],
    similar: Sequence[str],
    supersedes: str | None = None,
) -> str:
    """Insert a pending proposal row (no log entry; the caller writes it). In a transaction."""
    proposal_id = new_id("p_")
    conn.execute(
        "INSERT INTO proposals (id, tier, payload, similar, supersedes, agent, created_at, status) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, 'pending')",
        (
            proposal_id,
            tier,
            json.dumps(dict(payload), ensure_ascii=False),
            json.dumps(list(similar)),
            supersedes,
            ctx.scope.agent,
            now_iso(),
        ),
    )
    return proposal_id


def _source(
    ctx: Context, source: Mapping[str, Any] | str | None, episode: int | None = None
) -> dict[str, Any]:
    extra: Mapping[str, Any]
    if isinstance(source, str):
        extra = {"document": source}
    elif source is not None:
        extra = source
    else:
        extra = {}
    date_value = now_iso()[:10]
    raw_date = extra.get("date")
    if isinstance(raw_date, str) and raw_date.strip():
        date_value = timeutil.iso(timeutil.parse(raw_date))[:10]
    out: dict[str, Any] = {"agent": ctx.scope.agent, "date": date_value}
    # `extracted_by` names the model that proposed the fact (`ingatan extract`): a fact a
    # model read out of a conversation keeps saying so, also after it was approved.
    # `consolidated_by` does the same for a summary a model wrote in a consolidation pass; it
    # is a separate key because `extracted_by` also changes how links are treated.
    for key in ("session", "document", "extracted_by", "consolidated_by", "kind"):
        value = extra.get(key)
        if value:
            cleaned = _clean_text(str(value))
            if cleaned:
                out[key] = cleaned
    raw_episodes = extra.get("episodes")
    if isinstance(raw_episodes, (list, tuple)):
        ep_list = [
            int(item)
            for item in raw_episodes  # pyright: ignore[reportUnknownVariableType]
            if not isinstance(item, bool) and isinstance(item, int) and item > 0
        ]
        if ep_list:
            out["episodes"] = list(dict.fromkeys(ep_list))
            out["episode_business"] = ctx.scope.business
    if episode is not None:
        # Lets `forget` delete the captured turn this fact was digested from (US-9). An
        # episode id counts rows of one business file, so the business is kept with it: a
        # global fact can be forgotten from another business, whose episode with the same
        # number has nothing to do with it.
        out["episode"] = episode
        out["episode_business"] = ctx.scope.business
    return out


def _check_episode(ctx: Context, episode: int | None) -> None:
    if episode is None:
        return
    row = ctx.business.execute(
        "SELECT 1 FROM episodes WHERE id = ? AND agent = ?", (episode, ctx.scope.agent)
    ).fetchone()
    if row is None:
        raise NotFoundError(f"No episode {episode}.")


def _mark_episode(ctx: Context, episode: int | None) -> None:
    # Facts sits below `episodes` in the module order, so this is plain SQL.
    if episode is None:
        return
    with transaction(ctx.business):
        ctx.business.execute(
            "UPDATE episodes SET status = 'processed', processed_at = ? "
            "WHERE id = ? AND agent = ? AND status != 'processed'",
            (now_iso(), episode, ctx.scope.agent),
        )


def _similar_view(hits: Sequence[FactHit]) -> list[dict[str, str]]:
    return [{"id": h.id, "text": h.text, "status": h.status} for h in hits]


def _find_withdrawn(
    ctx: Context,
    conn: sqlite3.Connection,
    *,
    tier: str,
    category: str,
    clean_text: str,
    entities: list[str],
) -> sqlite3.Row | None:
    """The retracted tombstone `remember` would be refused for, else None.

    Pure lookup: it takes no lock and marks no episode, so a caller holding only the
    `global.db` lock never nests the `business.db` lock inside it. Match is text + tier
    + category regardless of entities (see `_find_duplicate`).
    """
    return _find_duplicate(
        ctx,
        conn,
        tier=tier,
        category=category,
        clean_text=clean_text,
        entities=entities,
        state="retracted",
    )


# Which rows `_find_duplicate` looks among. `open` is the repeat check of `remember`;
# `retracted` finds the tombstone of a withdrawn statement; `superseded` a statement that
# was true once and was replaced.
_STATES = {
    "open": is_valid_sql(),
    "retracted": "retracted_at IS NOT NULL",
    "superseded": "superseded_by IS NOT NULL",
}


def _find_duplicate(
    ctx: Context,
    conn: sqlite3.Connection,
    *,
    tier: str,
    category: str,
    clean_text: str,
    entities: list[str],
    state: str = "open",
) -> sqlite3.Row | None:
    """A fact in the same tier and category that says the same thing, word for word.

    "The same" ignores case, spacing and trailing punctuation, and nothing else. Closeness
    in meaning is never treated as a repeat: "ongkir Rp 15.000" and "ongkir Rp 18.000" are
    closer to each other than two real paraphrases, so merging on a similarity score would
    silently drop a changed value. Such a pair is saved and reported as similar instead.

    `state` picks open facts (the default), retracted ones or superseded ones; among
    several matches the most recently written one is returned. The caller's visibility
    applies in every case: another agent's private fact is never found.

    `open` and `superseded` match text + entities + tier + category, so a short generic
    statement tagged to two different products is not deduplicated into one. `retracted`
    matches text + tier + category regardless of entities: entity tags are indexing
    metadata, not truth conditions, and an extracted fact with omitted or extra tags must
    not resurrect a retracted statement.
    """
    ent_set = entity_set(entities)
    for row in same_text_rows(
        ctx, conn, tier=tier, category=category, clean_text=clean_text, state=state
    ):
        if state != "retracted":
            row_ents = entity_set(loads_list(str(row["entities"])))
            if row_ents != ent_set:
                continue
        return row
    return None


def same_text_rows(
    ctx: Context,
    conn: sqlite3.Connection,
    *,
    tier: str,
    category: str,
    clean_text: str,
    state: str = "open",
) -> list[sqlite3.Row]:
    """Every fact the caller sees in `state`, in this tier and category, that says
    `clean_text` word for word (whatever its entities), the most recently written first."""
    norm_new = normalize_fact_text(clean_text)
    where = (
        f"text_key = :key AND tier = :tier AND category = :cat AND {_STATES[state]} "
        f"AND {ctx.visible_sql(conn)}"
    )
    params: dict[str, Any] = {
        "key": fact_text_key(clean_text),
        "tier": tier,
        "cat": category,
        "now": now_iso(),
        **ctx.params,
    }
    if tier == "agent":
        where += " AND agent = :agent"
    # One lookup in the `text_key` index, whatever the size of the table. The comparison
    # below is the real test; the key only narrows it to the rows that can pass.
    rows = conn.execute(
        f"SELECT * FROM facts INDEXED BY facts_text_key WHERE {where} ORDER BY seq DESC", params
    )
    return [r for r in rows.fetchall() if normalize_fact_text(str(r["text"])) == norm_new]


def withdrawn_statement(
    ctx: Context,
    text: str,
    *,
    tier: str = "agent",
    category: str = "fact",
    entities: Sequence[str] | str | None = None,
) -> str | None:
    """The id of the retracted fact `remember(text, ...)` would be refused for, else None.

    For a caller that wants to know before it writes (the dry run of `ingatan import`): the
    same cleaning of the text, the same match and the same visibility as `remember`. A
    retracted statement matches on text + tier + category regardless of `entities`,
    mirroring `remember`'s refusal rule.
    """
    clean_text = _clean_text(text or "")
    if not clean_text:
        return None
    entity_list = clean_list([entities] if isinstance(entities, str) else entities)
    row = _find_duplicate(
        ctx,
        ctx.conn_for_tier(tier),
        tier=tier,
        category=category,
        clean_text=clean_text,
        entities=entity_list,
        state="retracted",
    )
    return None if row is None else str(row["id"])


def withdrawn_detail(row: sqlite3.Row, *, where: str = "") -> str:
    """`withdrawn[ where] on <date>: "<reason>" (<id>)`: when, why and under which id."""
    when = str(row["retracted_at"] or "")[:10]
    reason = " ".join(str(row["retract_reason"] or "").split())
    return f'withdrawn{where} on {when}: "{reason}" ({row["id"]})'


def _withdrawn_result(row: sqlite3.Row) -> RememberResult:
    """The answer to a `remember` of a statement that was retracted: nothing is saved."""
    return RememberResult(
        None,
        None,
        [{"id": str(row["id"]), "text": str(row["text"]), "status": "retracted"}],
        f"Not saved. This was recorded before and {withdrawn_detail(row)}. "
        "If it is true after all, tell the user.",
    )


def _wider_withdrawn_note(ctx: Context, prep: _Prepared) -> str:
    """For a private note: one sentence when the same statement was withdrawn in a shared tier.

    The private fact is still saved, but it must not be promoted: `supersede` refuses it.
    """
    if prep.tier != "agent":
        return ""
    for tier in ("business", "global"):
        tombstone = _find_withdrawn(
            ctx,
            ctx.conn_for_tier(tier),
            tier=tier,
            category=prep.category,
            clean_text=prep.clean_text,
            entities=prep.entities,
        )
        if tombstone is not None:
            detail = withdrawn_detail(tombstone, where=f" in the {tier} tier")
            return f" This statement was {detail}; it cannot be promoted with supersede."
    return ""


def _replaced_note(
    ctx: Context,
    conn: sqlite3.Connection,
    *,
    tier: str,
    category: str,
    clean_text: str,
    entities: list[str],
) -> str:
    """One sentence when the same statement was true once and was replaced, else ""."""
    old = _find_duplicate(
        ctx,
        conn,
        tier=tier,
        category=category,
        clean_text=clean_text,
        entities=entities,
        state="superseded",
    )
    if old is None:
        return ""
    when = str(old["valid_to"] or "")[:10]
    return f" The same statement was replaced by {old['superseded_by']} on {when}."


def _refresh_duplicate(
    ctx: Context,
    conn: sqlite3.Connection,
    *,
    tier: str,
    category: str,
    clean_text: str,
    keywords: list[str],
    entities: list[str],
    pinned: bool,
    episode: int | None,
    mark_episode: bool,
    links: Sequence[tuple[str, str]],
    slot: str | None = None,
    review_after: str | None = None,
    interval: int | None = None,
    valid_to: str | None = None,
) -> RememberResult | None:
    """If an open fact already says `clean_text`, refresh it and return the result; else None.

    What the caller asks for beyond the text is applied, not dropped: more keywords, a pin, a
    slot for a fact without one (with the conflict pairs `remember` opens for a slot), an
    explicit review date for a volatile fact, and an end date.

    The repeat is looked up under the write lock, so a fact another process saved or closed
    a moment ago is seen as it is now, and the refresh, its log entry and the links the
    caller asked for are one transaction. Every column the refresh changes is in the log
    entry's `before` and `after`, so `undo` can put each one back. Each link writes a `link`
    entry of its own (a link resolves the open pair between the two facts).
    """
    with transaction(ctx.business), transaction(conn):
        existing = _find_duplicate(
            ctx, conn, tier=tier, category=category, clean_text=clean_text, entities=entities
        )
        if existing is None:
            return None
        fact_id = str(existing["id"])
        now = now_iso()
        new_review = existing["review_after"]
        new_interval = existing["review_interval_days"]
        if existing["kind"] == "volatile" and review_after is not None:
            new_review, new_interval = review_after, interval
        elif existing["kind"] == "volatile" and new_interval:
            new_review = next_review(int(new_interval))
        slot_mates: list[str] = []
        slot_note = ""
        if slot is not None and existing["slot"] is None:
            slot_mates = [str(r["id"]) for r in _same_slot_rows(ctx, conn, tier, slot)]
            if slot_mates:
                slot_note = (
                    f" Same slot '{slot}' is already held by {', '.join(slot_mates)} "
                    "(same slot: call supersede(old, new) to replace it)."
                )
        elif slot is not None and existing["slot"] != slot:
            slot_note = f" It keeps its slot '{existing['slot']}'."
        new_slot = existing["slot"] or slot
        old_kw = loads_list(str(existing["keywords"]))
        merged_kw = clean_list([*old_kw, *keywords])[:MAX_FIELDS_PER_CALL]
        pin_note = ""
        if pinned and not existing["pinned"]:
            current_pins = pinned_in_tier(ctx, tier)
            if len(current_pins) >= ctx.scope.max_pinned:
                new_pinned = False
                pin_note = pin_cap_message(
                    tier, current_pins, ctx.scope.max_pinned, saved_unpinned=True
                )
            else:
                new_pinned = True
        else:
            new_pinned = bool(pinned or existing["pinned"])
        conn.execute(
            "UPDATE facts SET review_after = ?, review_interval_days = ?, last_used = ?, "
            "keywords = ?, pinned = ?, slot = ?, valid_to = ? WHERE id = ?",
            (
                new_review,
                new_interval,
                now,
                json.dumps(merged_kw, ensure_ascii=False),
                1 if new_pinned else 0,
                new_slot,
                valid_to or existing["valid_to"],
                fact_id,
            ),
        )
        before: dict[str, Any] = {
            "review_after": existing["review_after"],
            "pending_proposal": existing["pending_proposal"],
            "keywords": old_kw,
            "pinned": bool(existing["pinned"]),
        }
        after: dict[str, Any] = {
            "review_after": new_review,
            "pending_proposal": existing["pending_proposal"],
            "keywords": merged_kw,
            "pinned": new_pinned,
            "reason": "dedup: the same text was remembered again",
            "resolved_conflicts": [],
        }
        if new_interval != existing["review_interval_days"]:
            before["review_interval_days"] = existing["review_interval_days"]
            after["review_interval_days"] = new_interval
        if valid_to is not None and valid_to != existing["valid_to"]:
            before["valid_to"], after["valid_to"] = existing["valid_to"], valid_to
        if new_slot != existing["slot"]:
            before["slot"], after["slot"] = existing["slot"], new_slot
            after["conflicts_with"] = record_conflicts(ctx, fact_id, slot_mates)
        audit.write(
            conn,
            agent=ctx.scope.agent,
            **audit.pass_kwargs(ctx),
            op="confirm",
            fact_id=fact_id,
            tier=str(existing["tier"]),
            owner=str(existing["agent"]),
            before=before,
            after=after,
        )
        for tid, relation in links:
            if tid != fact_id:
                link_facts(ctx, fact_id, tid, relation=relation)
        if mark_episode:
            _mark_episode(ctx, episode)
    return RememberResult(
        fact_id,
        None,
        [],
        f"Already remembered as {fact_id} (refreshed)." + pin_note + slot_note,
    )


MAX_REVIEW_INTERVAL_DAYS = 36500


def next_review(days: int) -> str:
    """The review date `days` from now. A row that already holds a huge interval is clamped
    to `MAX_REVIEW_INTERVAL_DAYS` instead of overflowing the date arithmetic."""
    return timeutil.iso(timeutil.now() + timedelta(days=min(days, MAX_REVIEW_INTERVAL_DAYS)))


def _check_interval(days: int) -> int:
    if (
        isinstance(days, bool)
        or not isinstance(days, int)
        or not 1 <= days <= MAX_REVIEW_INTERVAL_DAYS
    ):
        raise ValidationError(
            f"review_interval_days must be a whole number of days from 1 to "
            f"{MAX_REVIEW_INTERVAL_DAYS}."
        )
    return days


@dataclass(frozen=True)
class _Prepared:
    """What `remember` saves, checked and in its stored form. Built before any lock."""

    tier: str
    category: str
    pinned: bool
    clean_text: str
    entities: list[str]
    keywords: list[str]
    kind: str
    review_after: str | None
    valid_from: str | None
    interval: int | None
    source: dict[str, Any]
    links: list[tuple[str, str]]
    episode: int | None
    mark_episode: bool
    basis: str = "stated"
    slot: str | None = None
    auto_entities: tuple[str, ...] = ()
    redacted: bool = False  # cleaning replaced part of the text with the redaction marker
    had_private: bool = False  # balanced <private>...</private> blocks were stripped
    valid_to: str | None = None

    @property
    def redaction_note(self) -> str:
        parts: list[str] = []
        if self.had_private:
            parts.append(" Part of the text was marked private and was not stored.")
        if self.redacted:
            parts.append(f" Part of the text looked like a secret and was stored as {MARKER}.")
        return "".join(parts)

    @property
    def link_targets(self) -> list[str]:
        return [tid for tid, _ in self.links]

    @property
    def linked_ids(self) -> list[str]:
        """The ids the conflict check leaves out. A caller that links two facts itself says
        they belong together; a model that extracted the fact has no such standing: what it
        calls "related" is still checked, and shown to the approver."""
        return [] if self.source.get("extracted_by") else self.link_targets

    def content(self, *, with_links: bool) -> dict[str, Any]:
        """The stored fields of the fact (or the payload of its proposal)."""
        content: dict[str, Any] = {
            "text": self.clean_text,
            "entities": self.entities,
            "keywords": self.keywords,
            "kind": self.kind,
            "category": self.category,
            "pinned": self.pinned,
            "review_after": self.review_after if self.kind == "volatile" else None,
            "review_interval_days": self.interval,
            "source": self.source,
        }
        if self.basis != "stated":
            content["basis"] = self.basis
        if self.slot is not None:
            content["slot"] = self.slot
        if self.valid_from is not None:
            content["valid_from"] = self.valid_from
        if self.valid_to is not None:
            content["valid_to"] = self.valid_to
        if with_links and self.links:
            # A proposal is not a fact yet, so nothing can be linked to it. The links wait
            # in the payload and `proposals.approve` makes them.
            content["links"] = [{"to": tid, "relation": rel} for tid, rel in self.links]
        return content


def _check_sizes(clean_text: str, **lists: Sequence[str] | str | None) -> None:
    if not clean_text:
        raise ValidationError("The fact text is empty.")
    if len(clean_text) > MAX_FACT_CHARS:
        raise ValidationError(
            f"The fact text is too long ({len(clean_text)} characters). "
            f"Maximum is {MAX_FACT_CHARS}; split it into separate facts."
        )
    for label, fields in lists.items():
        items = [fields] if isinstance(fields, str) else list(fields or [])
        if len(items) > MAX_FIELDS_PER_CALL:
            raise ValidationError(f"Too many {label}: maximum is {MAX_FIELDS_PER_CALL}.")
        for item in items:
            if len(str(item)) > MAX_FIELD_CHARS:
                raise ValidationError(
                    f"A {label} entry is too long (maximum {MAX_FIELD_CHARS} characters)."
                )


def _review_interval(
    kind: str, explicit_review: str | None, review_interval_days: int | None
) -> int | None:
    """Days between reviews of a volatile fact (None for a stable one)."""
    if kind != "volatile":
        return None
    if review_interval_days is not None:
        # The interval a fact had where it came from (an export): the time left until its
        # `review_after` is not its interval.
        return _check_interval(review_interval_days)
    if explicit_review is not None:
        seconds = (timeutil.parse(explicit_review) - timeutil.now()).total_seconds()
        if seconds <= 0:
            return DEFAULT_REVIEW_DAYS
        days = max(1, math.ceil(seconds / 86400))
        if days > MAX_REVIEW_INTERVAL_DAYS:
            # The interval derived from the date is what `confirm` adds to "now" later.
            raise ValidationError(
                f"review_after is too far ahead: a fact is reviewed at most "
                f"{MAX_REVIEW_INTERVAL_DAYS} days (about 100 years) from now."
            )
        return days
    return DEFAULT_REVIEW_DAYS


def _resolve_links(
    ctx: Context,
    related_to: Sequence[str] | None,
    part_of: Sequence[str] | None,
    derived_from: Sequence[str] | None = None,
) -> list[tuple[str, str]]:
    """`(target, relation)` for every distinct target; each must be a fact the caller sees."""
    links: list[tuple[str, str]] = []
    for relation, targets in (
        ("related_to", related_to),
        ("part_of", part_of),
        ("derived_from", derived_from),
    ):
        for target_id in dict.fromkeys(targets or []):
            tid = str(target_id).strip()
            if not tid or any(tid == linked and rel == relation for linked, rel in links):
                continue
            found = find_fact(ctx, tid)
            if found is None:
                label = "source" if relation == "derived_from" else "related"
                raise NotFoundError(f"No {label} fact {tid}.")
            if relation != "derived_from" and is_closed(found[1]):
                raise ValidationError(f"Fact {tid} is closed and cannot be linked.")
            links.append((tid, relation))
    return links


def _prepare(
    ctx: Context,
    text: str,
    *,
    keywords: Sequence[str] | None,
    entities: Sequence[str] | None,
    tier: str,
    kind: str | None,
    category: str,
    pinned: bool,
    review_after: str | None,
    review_interval_days: int | None,
    source: Mapping[str, Any] | str | None,
    episode: int | None,
    mark_episode: bool,
    valid_from: str | None,
    related_to: Sequence[str] | None,
    part_of: Sequence[str] | None,
    derived_from: Sequence[str] | None = None,
    basis: str | None = None,
    slot: str | None = None,
    valid_until: str | None = None,
    as_proposal: bool,
) -> _Prepared:
    """Check every argument of `remember` and put it in its stored form."""
    if tier not in TIERS:
        raise ValidationError(f"Unknown tier '{tier}'. Use agent, business or global.")
    if as_proposal and tier == "agent":
        raise ValidationError(
            "A proposal is for the business or global tier: nobody reviews an agent's own "
            "notes. Pass tier='business' or tier='global' together with as_proposal."
        )
    if kind is not None and kind not in KINDS:
        raise ValidationError(f"Unknown kind '{kind}'. Use stable or volatile.")
    if category not in CATEGORIES:
        raise ValidationError(
            f"Unknown category '{category}'. Use one of: {', '.join(CATEGORIES)}."
        )
    stripped_text, had_private = strip_private(text or "")
    clean_text = _clean_text(stripped_text)
    if had_private and not clean_text:
        raise ValidationError("The fact text is empty after removing private blocks.")
    poison = is_poisoning(clean_text)
    if poison is not None:
        if not ctx.scope.read_only:
            apply_outcome(ctx.conn_for_tier(tier), ctx.scope.agent, category, positive=False)
        raise ValidationError(
            f"Refused: the text looks like a prompt-injection / poisoning attempt "
            f"(matched: {poison}). Nothing was stored."
        )
    _check_sizes(
        clean_text,
        keywords=keywords,
        entities=entities,
        related_to=related_to,
        part_of=part_of,
        derived_from=derived_from,
    )
    entity_list = clean_list([entities] if isinstance(entities, str) else entities)
    auto_entities = (
        tuple(clean_list(auto_extract_entities(clean_text)))
        if entities is None and not entity_list
        else ()
    )
    keyword_list = clean_list([keywords] if isinstance(keywords, str) else keywords)
    if not keyword_list:
        keyword_list = clean_list(extract_auto_keywords(clean_text, entity_list))
    explicit_review = timeutil.normalize(review_after) if review_after else None
    resolved_kind = kind or (
        "stable"
        if category in STANDING_CATEGORIES
        and explicit_review is None
        and review_interval_days is None
        else "volatile"
    )
    resolved_valid_from = timeutil.normalize(valid_from) if valid_from else None
    if resolved_valid_from is not None:
        resolved_valid_from = normalize_future_temporal_bounds(
            clean_text, valid_from=resolved_valid_from, reference=timeutil.now()
        )
    valid_to = day_end(valid_until, tz_name=ctx.scope.timezone) if valid_until else None
    if valid_to is not None and valid_to <= max(now_iso(), resolved_valid_from or ""):
        raise ValidationError(
            f"valid_until {valid_until} is over or lies before the fact starts. "
            "Give the last day on which the fact holds."
        )
    interval = _review_interval(resolved_kind, explicit_review, review_interval_days)
    _check_episode(ctx, episode)
    resolved_source = _source(ctx, source, episode)
    resolved_links = _resolve_links(ctx, related_to, part_of, derived_from)
    has_derived = any(rel == "derived_from" for _, rel in resolved_links)
    resolved_basis = basis or ("inferred" if has_derived else "stated")
    if resolved_basis not in ("stated", "inferred"):
        raise ValidationError(f"Unknown basis '{resolved_basis}'. Use stated or inferred.")
    # F13: while a consolidation pass is open for this agent, any new fact written during
    # the pass must cite its sources with `derived_from`. A fact digested from a captured
    # episode is a stated fact and is exempt (the work list itself asks for those), and so
    # is a proposal (`as_proposal`: extraction and the model-run pass queue them for the
    # user, nobody's facts change). Only the process that opened the pass is held to it
    # (`audit.active_pass_id`): the user's own CLI commands are not.
    open_pass = audit.active_pass_id(ctx)
    if open_pass is not None and not has_derived and episode is None and not as_proposal:
        raise ValidationError(
            f"Consolidation pass #{open_pass} is open: any fact saved during a pass must cite "
            f"its sources with `derived_from=[...]`. Call `consolidate_done(pass_id={open_pass})` "
            "first, or pass derived_from=[...]."
        )
    resolved_slot = validate_slot(slot)
    return _Prepared(
        tier=tier,
        category=category,
        pinned=bool(pinned),
        clean_text=clean_text,
        entities=entity_list,
        keywords=keyword_list,
        kind=resolved_kind,
        review_after=explicit_review,
        valid_from=resolved_valid_from,
        interval=interval,
        source=resolved_source,
        links=resolved_links,
        episode=episode,
        mark_episode=mark_episode,
        basis=resolved_basis,
        slot=resolved_slot,
        auto_entities=auto_entities,
        # More markers than the caller sent: cleaning added one (the text is never echoed).
        redacted=clean_text.count(MARKER) > strip_controls(stripped_text).count(MARKER),
        had_private=had_private,
        valid_to=valid_to,
    )


def _withdrawn_for(ctx: Context, conn: sqlite3.Connection, prep: _Prepared) -> sqlite3.Row | None:
    return _find_withdrawn(
        ctx,
        conn,
        tier=prep.tier,
        category=prep.category,
        clean_text=prep.clean_text,
        entities=prep.entities,
    )


def _refuse_withdrawn(
    ctx: Context, conn: sqlite3.Connection, prep: _Prepared
) -> RememberResult | None:
    """The answer for a statement that was retracted (docs/RETRACTION.md), else None."""
    tombstone = _withdrawn_for(ctx, conn, prep)
    if tombstone is None:
        return None
    if prep.mark_episode:
        # The turn was read; what it said is answered. It is not offered again.
        _mark_episode(ctx, prep.episode)
    return _withdrawn_result(tombstone)


def _duplicate_for(ctx: Context, conn: sqlite3.Connection, prep: _Prepared) -> sqlite3.Row | None:
    return _find_duplicate(
        ctx,
        conn,
        tier=prep.tier,
        category=prep.category,
        clean_text=prep.clean_text,
        entities=prep.entities,
    )


def _refresh_for(ctx: Context, conn: sqlite3.Connection, prep: _Prepared) -> RememberResult | None:
    return _refresh_duplicate(
        ctx,
        conn,
        tier=prep.tier,
        category=prep.category,
        clean_text=prep.clean_text,
        keywords=prep.keywords,
        entities=prep.entities,
        pinned=prep.pinned,
        episode=prep.episode,
        mark_episode=prep.mark_episode,
        links=prep.links,
        slot=prep.slot,
        review_after=prep.review_after,
        interval=prep.interval,
        valid_to=prep.valid_to,
    )


def _similar_note(
    ctx: Context, conn: sqlite3.Connection, prep: _Prepared, similar: Sequence[FactHit]
) -> str:
    """What the caller is told about similar facts and about an earlier replacement."""
    note = ""
    wider = _wider_withdrawn_note(ctx, prep)
    if similar and wider:
        # Telling the caller to supersede would offer the very promotion that is refused.
        note = f" {len(similar)} similar fact(s) exist.{wider}"
    elif similar:
        note = (
            f" {len(similar)} similar fact(s) exist. If one is outdated, call "
            "supersede(old, new). If both are true, call confirm(id, reason) with a reason "
            "that names the other fact id."
        )
    else:
        note = wider
    # Values do go back to what they were, so a replaced statement is saved; the caller is
    # told that it was replaced once (one more lookup in the `text_key` index).
    return note + _replaced_note(
        ctx,
        conn,
        tier=prep.tier,
        category=prep.category,
        clean_text=prep.clean_text,
        entities=prep.entities,
    )


def _entity_twin(ctx: Context, conn: sqlite3.Connection, prep: _Prepared) -> sqlite3.Row | None:
    """An open fact in the same tier and category with the same words but other entities.

    A twin the caller linked the new fact to is skipped (it says they belong together); the
    first unlinked one is returned, else None.
    """
    ent_set = entity_set(prep.entities)
    for row in same_text_rows(
        ctx, conn, tier=prep.tier, category=prep.category, clean_text=prep.clean_text
    ):
        if entity_set(loads_list(str(row["entities"]))) == ent_set:
            continue
        if str(row["id"]) in prep.linked_ids:
            continue
        return row
    return None


def _same_slot_rows(
    ctx: Context, conn: sqlite3.Connection, tier: str, slot: str | None
) -> list[sqlite3.Row]:
    """Open facts holding `slot` in the same tier (and same agent for agent tier)."""
    if not slot:
        return []
    params: dict[str, Any] = {"tier": tier, "slot": slot, "now": now_iso(), **ctx.params}
    owner_sql = " AND agent = :agent" if tier == "agent" else ""
    return conn.execute(
        f"SELECT * FROM facts WHERE tier = :tier{owner_sql} AND slot = :slot "
        f"AND {is_valid_sql()} ORDER BY valid_from DESC, seq DESC",
        params,
    ).fetchall()


def _save_direct(
    ctx: Context,
    conn: sqlite3.Connection,
    prep: _Prepared,
    *,
    check_conflicts: bool,
    check_repeat: bool,
) -> RememberResult:
    """Save the fact now (write-then-undo): the path without the approval queue."""
    # With `defer`, the fact is saved without a vector: the model is not called here at all,
    # and `backfill` embeds the fact and runs the meaning-based conflict check afterwards.
    embeddings_on = embed_store.is_enabled(ctx.scope.embeddings)
    deferred = embeddings_on and ctx.scope.embeddings.defer
    # Otherwise one model call, made before any write lock is taken. The vector serves both
    # the conflict check and storage.
    new_vecs: list[list[float]] | None = (
        embed_store.embed_fact_chunks(ctx.scope.embeddings, prep.clean_text)
        if embeddings_on and not deferred
        else None
    )
    new_vec: list[float] | None = new_vecs[0] if new_vecs else None
    # Watermark for the delta conflict check under the write lock below: rows committed
    # after this snapshot (a concurrent process saving while the model or the check runs)
    # are caught there instead of missing their conflict pair.
    max_seqs = (
        {
            c: int(c.execute("SELECT coalesce(max(seq), 0) FROM facts").fetchone()[0])
            for c in ctx.connections()
        }
        if check_conflicts
        else {}
    )
    entity_hints = (
        tuple(find_entity_drift_hints(ctx, prep.entities, entity_counts(ctx)))
        if prep.entities
        else ()
    )
    similar = (
        similar_facts(
            ctx,
            prep.clean_text,
            prep.entities,
            prep.keywords,
            linked_ids=prep.linked_ids,
            query_vec=new_vec or [],
            kind=prep.kind,
            slot=prep.slot,
        )
        if check_conflicts
        else []
    )
    note = _similar_note(ctx, conn, prep, similar)
    new_fact: dict[str, Any] = {
        **prep.content(with_links=False),
        "tier": prep.tier,
        "agent": ctx.scope.agent,
        "similar": [h.id for h in similar],
    }
    if prep.links:
        # The links are part of the create: its log entry names them, and undoing the
        # create removes them again.
        new_fact["_extra"] = {
            "links": {"created": [[tid, rel] for tid, rel in prep.links], "skipped": []}
        }
    slot_view: list[dict[str, str]] = []
    twin_view: list[dict[str, str]] = []
    with transaction(ctx.business), transaction(conn):
        refused = _refuse_withdrawn(ctx, conn, prep)
        if refused is not None:
            return refused
        if check_repeat:
            # Looked at again under the write lock: another process may have saved the
            # same text while the model or the conflict check ran.
            repeated = _refresh_for(ctx, conn, prep)
            if repeated is not None:
                return repeated
        if max_seqs:
            # Rows another process committed between the watermark and this lock: pair them
            # now. No model call runs here; the check reuses `new_vec`.
            delta = similar_facts_after_seq(
                ctx,
                prep.clean_text,
                prep.entities,
                prep.keywords,
                min_seq_by_conn=max_seqs,
                linked_ids=prep.linked_ids,
                query_vec=new_vec or [],
                kind=prep.kind,
                slot=prep.slot,
            )
            if delta:
                delta_ids = {h.id for h in delta}
                similar = (delta + [h for h in similar if h.id not in delta_ids])[:3]
                new_fact["similar"] = [h.id for h in similar]
                note = _similar_note(ctx, conn, prep, similar)
        twin = _entity_twin(ctx, conn, prep) if check_conflicts else None
        if twin is not None:
            # The same words under other entity tags are not merged (that would hide a real
            # difference in scope), but they are never saved silently: the pair is opened
            # like any other similar pair, with the twin first.
            twin_id = str(twin["id"])
            similar = [h for h in similar if h.id != twin_id]
            new_fact["similar"] = [twin_id, *(h.id for h in similar)]
            twin_view = [{"id": twin_id, "text": str(twin["text"]), "status": status_of(ctx, twin)}]
            note = (
                f" It is word for word the same statement as {twin_id}, saved with other "
                "entities: both read 'possible conflict' until one is resolved."
                + _similar_note(ctx, conn, prep, similar)
            )
        # Exact slot key check (F11, D5): list open facts holding the same slot first and
        # open conflict pairs with them; never auto-close.
        slot_rows = _same_slot_rows(ctx, conn, prep.tier, prep.slot)
        if slot_rows:
            slot_ids = [str(r["id"]) for r in slot_rows]
            slot_id_set = set(slot_ids)
            similar = [h for h in similar if h.id not in slot_id_set]
            twin_view = [item for item in twin_view if item["id"] not in slot_id_set]
            existing_sim = [sid for sid in new_fact["similar"] if sid not in slot_id_set]
            new_fact["similar"] = slot_ids + existing_sim
            slot_view = [
                {
                    "id": str(r["id"]),
                    "text": str(r["text"]),
                    "status": status_of(ctx, r),
                    "reason": "same slot",
                }
                for r in slot_rows
            ]
            note = (
                f" Same slot '{prep.slot}' is already held by {', '.join(slot_ids)} "
                "(same slot: call supersede(old, new) to replace it)." + note
            )
        if prep.pinned:
            current_pins = pinned_in_tier(ctx, prep.tier)
            if len(current_pins) >= ctx.scope.max_pinned:
                new_fact["pinned"] = False
                note = (
                    pin_cap_message(
                        prep.tier, current_pins, ctx.scope.max_pinned, saved_unpinned=True
                    )
                    + note
                )
        if prep.links:
            new_fact["_inline_links"] = prep.links
        if prep.auto_entities:
            new_fact["_auto_entities"] = list(prep.auto_entities)
        fact_id = create_fact(conn, ctx, new_fact)
        if new_vecs:
            embed_store.store_fact_embedding(
                conn, fact_id, prep.clean_text, ctx.scope.embeddings, vectors=new_vecs
            )
        elif embeddings_on:
            # Deferred on purpose, or the model did not answer just now (not up yet, a rate
            # limit): either way the fact waits in the queue for the worker or `reindex`
            # instead of staying out of the meaning-based signal for good.
            backfill.enqueue(conn, fact_id, check_conflicts=check_conflicts)
        if prep.mark_episode:
            _mark_episode(ctx, prep.episode)
    if embeddings_on and not new_vec:
        backfill.notify(ctx.scope)
        if check_conflicts:
            note += (
                " The meaning-based check runs in the background: a conflict it finds "
                "shows as 'possible conflict' in recall."
                if deferred
                else " The embedding model did not answer, so the meaning-based check waits in "
                "a queue and runs in the background of a running server."
            )
    hint_note = (" " + " ".join(entity_hints)) if entity_hints else ""
    return RememberResult(
        fact_id,
        None,
        slot_view + twin_view + _similar_view(similar),
        f"Saved as {fact_id}." + prep.redaction_note + note + hint_note,
        entity_hints=entity_hints,
        created=True,
    )


def _pending_twin(ctx: Context, conn: sqlite3.Connection, prep: _Prepared) -> str | None:
    """The id of one of the caller's pending proposals with this tier, category, text and entities.

    Payloads are JSON, so no index finds them: the pending rows of the tier are scanned
    (the queue is small). Only the caller's own count: another agent's proposal behaves as
    missing, so its id is never revealed. Retraction and retire-only proposals carry no
    such text. Entity sets must match (mirroring `_find_duplicate`), so a statement queued
    for two different entities is not collapsed into one proposal.
    """
    norm = normalize_fact_text(prep.clean_text)
    ent_set = entity_set(prep.entities)
    rows = conn.execute(
        "SELECT id, json_extract(payload, '$.text') AS text, "
        "json_extract(payload, '$.category') AS category, "
        "json_extract(payload, '$.entities') AS entities FROM proposals "
        "WHERE status = 'pending' AND tier = ? AND agent = ? AND supersedes IS NULL "
        "ORDER BY created_at, id",
        (prep.tier, ctx.scope.agent),
    ).fetchall()
    for p in rows:
        if (
            isinstance(p["text"], str)
            and (p["category"] or "fact") == prep.category
            and normalize_fact_text(p["text"]) == norm
        ):
            p_ents = entity_set(loads_list(str(p["entities"] or "[]")))
            if p_ents == ent_set:
                return str(p["id"])
    return None


def _queue_proposal(
    ctx: Context,
    conn: sqlite3.Connection,
    prep: _Prepared,
    *,
    check_conflicts: bool,
    check_repeat: bool = True,
) -> RememberResult:
    """Queue the fact for the user's approval. Nothing is saved as a fact."""
    # A proposal is never deferred: the similar facts shown to the approver are worked out
    # now, with one model call made before the write lock.
    embeddings_on = embed_store.is_enabled(ctx.scope.embeddings)
    new_vec = (
        embed_store.embed_text(ctx.scope.embeddings, prep.clean_text, is_query=False)
        if embeddings_on
        else None
    )
    similar = (
        similar_facts(
            ctx,
            prep.clean_text,
            prep.entities,
            prep.keywords,
            linked_ids=prep.linked_ids,
            query_vec=new_vec or [],
            kind=prep.kind,
            slot=prep.slot,
        )
        if check_conflicts
        else []
    )
    entity_hints = (
        tuple(find_entity_drift_hints(ctx, prep.entities, entity_counts(ctx)))
        if prep.entities
        else ()
    )
    slot_rows = _same_slot_rows(ctx, conn, prep.tier, prep.slot)
    slot_ids = [str(r["id"]) for r in slot_rows]
    slot_id_set = set(slot_ids)
    similar = [h for h in similar if h.id not in slot_id_set]
    similar_ids = slot_ids + [h.id for h in similar]
    slot_view = [
        {
            "id": str(r["id"]),
            "text": str(r["text"]),
            "status": status_of(ctx, r),
            "reason": "same slot",
        }
        for r in slot_rows
    ]
    content = prep.content(with_links=True)
    note = _similar_note(ctx, conn, prep, similar)
    if slot_ids:
        note = (
            f" Same slot '{prep.slot}' is already held by {', '.join(slot_ids)} (same slot)." + note
        )
    refused: RememberResult | None = None
    proposal_id = ""
    # Only the proposal's own file is locked. A `global` proposal writes to `global.db`
    # alone, so `business.db` is not locked for it; the business lock is taken only when
    # the target file is the business file itself (and `transaction(conn)` locks it).
    with transaction(conn):
        tombstone = _withdrawn_for(ctx, conn, prep)
        if tombstone is not None:
            if conn is ctx.business and prep.mark_episode:
                _mark_episode(ctx, prep.episode)
            refused = _withdrawn_result(tombstone)
        elif check_repeat and (existing := _duplicate_for(ctx, conn, prep)) is not None:
            if conn is ctx.business and prep.mark_episode:
                _mark_episode(ctx, prep.episode)
            refused = RememberResult(
                str(existing["id"]),
                None,
                [],
                f"Already remembered as {existing['id']}; no proposal was needed.",
            )
        elif (waiting := _pending_twin(ctx, conn, prep)) is not None:
            # Agents cannot see pending proposals, so the same text would be queued again
            # and again. Nothing new is queued; the approver sees one proposal.
            if conn is ctx.business and prep.mark_episode:
                _mark_episode(ctx, prep.episode)
            refused = RememberResult(
                None,
                waiting,
                [],
                f"This is already waiting for approval as {waiting}; nothing new was queued.",
                already_pending=True,
            )
        else:
            proposal_id = insert_proposal(
                conn, ctx, tier=prep.tier, payload=content, similar=similar_ids, supersedes=None
            )
            audit.write(
                conn,
                agent=ctx.scope.agent,
                **audit.pass_kwargs(ctx),
                op="propose",
                fact_id=proposal_id,
                tier=prep.tier,
                owner=ctx.scope.agent,
                before=None,
                after={
                    "id": proposal_id,
                    "status": "pending",
                    "supersedes": None,
                    "similar": similar_ids,
                    "payload": content,
                },
            )
            if conn is ctx.business and prep.mark_episode:
                _mark_episode(ctx, prep.episode)
    # The episode lives in the business file: for a global proposal it is marked after the
    # `global.db` transaction, so the business lock is never nested inside it.
    if prep.mark_episode and conn is not ctx.business:
        _mark_episode(ctx, prep.episode)
    if refused is not None:
        return refused
    hint_note = (" " + " ".join(entity_hints)) if entity_hints else ""
    return RememberResult(
        None,
        proposal_id,
        slot_view + _similar_view(similar),
        f"Proposal {proposal_id} for the {prep.tier} tier is waiting for the user's approval. "
        "It is not a fact until approved." + prep.redaction_note + note + hint_note,
        entity_hints=entity_hints,
    )


def _already_saved(ctx: Context, prep: _Prepared, existing: sqlite3.Row) -> RememberResult:
    """The answer for a proposal whose statement is already an open fact: nothing to queue."""
    fact_id = str(existing["id"])
    if prep.mark_episode:
        _mark_episode(ctx, prep.episode)
    return RememberResult(
        fact_id,
        None,
        [],
        f"Already remembered as {fact_id}; no proposal was needed.",
    )


def remember(
    ctx: Context,
    text: str,
    *,
    keywords: Sequence[str] | None = None,
    entities: Sequence[str] | None = None,
    tier: str = "agent",
    kind: str | None = None,
    category: str = "fact",
    pinned: bool = False,
    review_after: str | None = None,
    review_interval_days: int | None = None,
    source: Mapping[str, Any] | str | None = None,
    episode: int | None = None,
    mark_episode: bool = True,
    valid_from: str | None = None,
    check_conflicts: bool = True,
    related_to: Sequence[str] | None = None,
    part_of: Sequence[str] | None = None,
    derived_from: Sequence[str] | None = None,
    basis: str | None = None,
    slot: str | None = None,
    dedup: bool = True,
    as_proposal: bool = False,
    valid_until: str | None = None,
) -> RememberResult:
    """Save a fact immediately (write-then-undo), or queue a proposal if approval is required.

    `as_proposal` queues a proposal for the business or global tier whatever
    `require_approval` says. It is how something that is not yet known to be true (a fact a
    model extracted) reaches the user instead of the store.

    `valid_until` is the last day (or the moment) the fact holds. After it the fact is closed by
    itself: recall and the brief no longer show it, and `include_closed` calls it expired.

    `related_to` and `part_of` name existing facts to link the new one to. A fact that is
    saved is linked at once; a proposal carries the links and they are made when it is
    approved, for every target that is still an open fact then.

    A statement that was retracted (the same text, tier and category, in a fact the caller
    can see; entity tags do not matter) is not saved, as a fact or as a proposal: the result
    has neither id, names the retracted fact in `similar` and says when and why it was
    withdrawn. Only the user brings it back, by undoing the retraction. A statement that
    was superseded is saved as before; the message adds when it was replaced and by which
    fact. An open fact that says the same text with the same entities is refreshed, not
    duplicated: remembered again with different entities it is saved as a new fact. In
    approval mode such a repeat queues nothing: the result names the open fact, which is
    left as it is (changing a shared fact needs the user's approval).
    """
    prep = _prepare(
        ctx,
        text,
        keywords=keywords,
        entities=entities,
        tier=tier,
        kind=kind,
        category=category,
        pinned=pinned,
        review_after=review_after,
        review_interval_days=review_interval_days,
        source=source,
        episode=episode,
        mark_episode=mark_episode,
        valid_from=valid_from,
        related_to=related_to,
        part_of=part_of,
        derived_from=derived_from,
        basis=basis,
        slot=slot,
        valid_until=valid_until,
        as_proposal=as_proposal,
    )
    needs_approval = as_proposal or (tier != "agent" and ctx.scope.require_approval)
    conn = ctx.conn_for_tier(tier)
    check_repeat = dedup and prep.valid_from is None

    # Before anything else, and again under the write lock: a statement that was withdrawn
    # is answered, not saved (docs/RETRACTION.md).
    refused = _refuse_withdrawn(ctx, conn, prep)
    if refused is not None:
        return refused

    if check_repeat:
        # Before any model call: a repeat needs no vector and no conflict check.
        existing = _duplicate_for(ctx, conn, prep)
        if existing is not None:
            if needs_approval:
                return _already_saved(ctx, prep, existing)
            repeated = _refresh_for(ctx, conn, prep)
            if repeated is not None:
                return repeated

    if needs_approval:
        return _queue_proposal(
            ctx, conn, prep, check_conflicts=check_conflicts, check_repeat=check_repeat
        )
    return _save_direct(ctx, conn, prep, check_conflicts=check_conflicts, check_repeat=check_repeat)
