"""Small helpers shared by the facts modules (not part of the public API)."""

from __future__ import annotations

import json
import re
import sqlite3
import unicodedata
import uuid
from collections.abc import Collection, Iterable, Mapping
from dataclasses import dataclass
from typing import Any

from ingatan import timeutil
from ingatan.audit import digest_id
from ingatan.db import transaction
from ingatan.errors import NotFoundError, ValidationError
from ingatan.redact import redact
from ingatan.scope import Context

DEFAULT_REVIEW_DAYS = 30

# Characters that change how a terminal shows the text around them instead of being text:
# C0 controls other than tab and newline (NUL, ESC, ...), DEL, C1 controls, and the
# bidirectional overrides and isolates. A fact holding "\r\x1b[2K" can hide what it says
# from the person who reviews it, and a NUL breaks the full text index.
_CONTROLS = re.compile("[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f‪-‮⁦-⁩]")
_LINE_BREAKS = re.compile("\r\n?")


def strip_controls(text: str) -> str:
    """`text` without control characters: CRLF and a lone CR become LF, tab and LF stay.

    Letters come out composed (NFC). macOS and some input methods write "é" as "e" plus an
    accent: the same text to a reader, but another string to every comparison."""
    return unicodedata.normalize("NFC", _CONTROLS.sub("", _LINE_BREAKS.sub("\n", text)))


def clean_text(text: str) -> str:
    """What every written text goes through: control characters out first (so they cannot
    split a secret and hide it from the patterns), then redaction, then outer whitespace."""
    return redact(strip_controls(text)).strip()


def new_id(prefix: str) -> str:
    return prefix + uuid.uuid4().hex[:12]


def now_iso() -> str:
    return timeutil.iso(timeutil.now())


def clean_list(items: Iterable[str] | None) -> list[str]:
    """Clean (see `clean_text`) and de-duplicate (case-insensitively) a list of short strings."""
    seen: set[str] = set()
    out: list[str] = []
    for item in items or []:
        value = clean_text(str(item))
        key = value.casefold()
        if value and key not in seen:
            seen.add(key)
            out.append(value)
    return out


def entity_set(entities: Iterable[str]) -> set[str]:
    """`entities` for a comparison: without case, and composed (rows from before letters were
    composed at write time may not be)."""
    return {unicodedata.normalize("NFC", e).casefold() for e in entities}


def loads_list(raw: str) -> list[str]:
    value: Any = json.loads(raw)
    return [str(v) for v in value] if isinstance(value, list) else []


def loads_dict(raw: str) -> dict[str, Any]:
    value: Any = json.loads(raw)
    return value if isinstance(value, dict) else {}


# Columns that never leave the row. `text_key` is derived from the text: copying it into
# the log or a proposal would leave a trace of a fact that is later forgotten.
# `file_stamps` means something only in the folder it was taken in.
_INTERNAL_COLUMNS = frozenset({"seq", "text_key", "file_stamps"})


def fact_dict(row: Mapping[str, Any] | sqlite3.Row) -> dict[str, Any]:
    """Every column of a fact row (JSON columns decoded) except the internal ones."""
    data: Any = row
    keys = data.keys()
    out: dict[str, Any] = {k: data[k] for k in keys if k not in _INTERNAL_COLUMNS}
    # Omit default/empty optional extension columns so audit entries stay compact.
    if out.get("basis") == "stated":
        out.pop("basis", None)
    if out.get("sources_changed_at") is None:
        out.pop("sources_changed_at", None)
    if out.get("slot") is None:
        out.pop("slot", None)
    if out.get("source_session") is None:
        out.pop("source_session", None)
    if out.get("source_seq") is None:
        out.pop("source_seq", None)
    out["entities"] = loads_list(out["entities"])
    out["keywords"] = loads_list(out["keywords"])
    out["source"] = loads_dict(out["source"])
    return out


def existing_fact_ids(ctx: Context, ids: Iterable[str], *, open_only: bool = True) -> list[str]:
    """The ids that exist as facts in either file and that the caller may see.

    A fact the caller cannot see (another agent's private fact) behaves as missing: a pair
    with it would put its id into log entries that every agent can read. With `open_only`
    (the default), closed facts (superseded, expired, retracted) are skipped so conflict
    pairs are never opened against facts that were closed concurrently.
    """
    found: list[str] = []
    for fact_id in dict.fromkeys(ids):
        for conn in ctx.connections():
            row = conn.execute(
                f"SELECT valid_to, superseded_by, retracted_at FROM facts "
                f"WHERE id = :id AND {ctx.visible_sql(conn)}",
                {"id": fact_id, **ctx.params},
            ).fetchone()
            if row is not None:
                if not open_only or not is_closed(row):
                    found.append(fact_id)
                break
    return found


def record_conflicts(ctx: Context, new_id_: str, others: Iterable[str]) -> list[str]:
    """Open a `conflicts` pair between `new_id_` and each visible existing id. Returns those.

    Pairs always live in the business file, even when one fact is global. Pairs that were
    already recorded (whether open or previously resolved) are skipped so a confirmed pair
    is never re-opened.
    """
    ids = [i for i in existing_fact_ids(ctx, others) if i != new_id_]
    if not ids:
        return []
    now = now_iso()
    added: list[str] = []
    with transaction(ctx.business):
        for other in ids:
            already = ctx.business.execute(
                "SELECT 1 FROM conflicts "
                "WHERE (fact_a = ? AND fact_b = ?) OR (fact_a = ? AND fact_b = ?) LIMIT 1",
                (new_id_, other, other, new_id_),
            ).fetchone()
            if already is not None:
                continue
            ctx.business.execute(
                "INSERT INTO conflicts (fact_a, fact_b, created_at) VALUES (?, ?, ?)",
                (new_id_, other, now),
            )
            added.append(other)
    return added


def resolve_conflicts(
    ctx: Context, fact_id: str, resolution: str, *, only_with: Iterable[str] | None = None
) -> list[int]:
    """Resolve open pairs of `fact_id` (all, or only those naming one of `only_with`).

    Returns the ids of the pair rows that were resolved.
    """
    wanted = None if only_with is None else set(only_with)
    now = now_iso()
    with transaction(ctx.business):
        rows = ctx.business.execute(
            "SELECT id, fact_a, fact_b FROM conflicts "
            "WHERE resolved_at IS NULL AND (fact_a = :id OR fact_b = :id)",
            {"id": fact_id},
        ).fetchall()
        resolved: list[int] = []
        for r in rows:
            other = r["fact_b"] if r["fact_a"] == fact_id else r["fact_a"]
            if wanted is not None and other not in wanted:
                continue
            ctx.business.execute(
                "UPDATE conflicts SET resolved_at = ?, resolution = ? WHERE id = ?",
                (now, resolution, r["id"]),
            )
            resolved.append(r["id"])
    return resolved


def is_closed(row: sqlite3.Row) -> bool:
    retracted = "retracted_at" in tuple(row.keys()) and row["retracted_at"] is not None
    return (
        retracted
        or row["superseded_by"] is not None
        or (row["valid_to"] is not None and row["valid_to"] <= now_iso())
    )


def closing_columns(
    old: sqlite3.Row, new_id_: str, new_valid_from: str, now: str
) -> tuple[dict[str, Any], dict[str, Any]]:
    """How `old` ends when `new_id_` replaces it: (values for its row, keys for the log entry).

    A replacement that is already valid closes `old` now. One that starts later leaves `old`
    valid until that day: the row gets only the end date, because `superseded_by` means
    "closed now" to every reader, and the log entry names the replacement with `scheduled`.
    An `old` that would not have started before its replacement is closed now as well.
    """
    if new_valid_from <= now or str(old["valid_from"]) >= new_valid_from:
        closed = {"valid_to": now, "superseded_by": new_id_}
        return closed, dict(closed)
    end = new_valid_from
    if old["valid_to"] is not None:
        end = min(end, str(old["valid_to"]))
    return (
        {"valid_to": end, "superseded_by": None},
        {"valid_to": end, "superseded_by": new_id_, "scheduled": True},
    )


def reload_open(conn: sqlite3.Connection, fact_id: str, what: str = "Fact") -> sqlite3.Row:
    """The fact row as it is now. Called inside the caller's write transaction on `conn`.

    Checks made before `BEGIN IMMEDIATE` can be outdated by another process by the time the
    lock is held. Raises `NotFoundError` for a fact that is gone and `ValidationError` for
    one that was closed meanwhile.
    """
    row = conn.execute("SELECT * FROM facts WHERE id = ?", (fact_id,)).fetchone()
    if row is None:
        raise NotFoundError(f"No fact {fact_id}.")
    if is_closed(row):
        raise ValidationError(f"{what} {fact_id} is already closed (superseded or expired).")
    return row


@dataclass(frozen=True)
class DerivedMarks:
    """What `mark_derived_sources_changed` did.

    `visible` is every direct open dependant the caller may see (for replies). `fields` are
    the keys to merge into the log entry's `after`: `marked_derived` holds the ids newly
    stamped that the caller may see, and `marked_derived_hidden` a digest (`audit.digest_id`)
    of each stamped dependant it may not (another agent's private fact). An entry is
    readable by every agent of the business, so an id the writer cannot see must not be in
    it; the digests are what `undo` needs to find those dependants again.
    """

    visible: list[str]
    fields: dict[str, Any]


def mark_derived_sources_changed(
    ctx: Context, source_id: str, now: str, *, replaced_by: Collection[str] = ()
) -> DerivedMarks:
    """Mark every direct open dependant (`src_id --derived_from--> source_id`) with
    `sources_changed_at = now` (if not already marked), whoever owns it.

    `replaced_by` names the fact that takes the place of the source, which is often derived
    from it (a summary of the notes it closes, a corrected copy): the change is no news to it,
    so it is not marked.

    Call it inside the caller's write transaction on the business file and on `global.db`
    (business first, the repo's lock order): a dependant in the global file is written
    through the caller's transaction. A caller that holds no transaction on that file gets
    one for the single update, so the write is never a bare autocommit.
    """
    rows = ctx.business.execute(
        "SELECT src_id FROM edges WHERE dst_id = ? AND relation = 'derived_from' ORDER BY id ASC",
        (source_id,),
    ).fetchall()
    if not rows:
        return DerivedMarks([], {})
    marked: list[str] = []
    hidden: list[str] = []
    visible: list[str] = []
    seen: set[str] = set(replaced_by)
    for edge in rows:
        dep_id = str(edge["src_id"])
        if dep_id in seen:
            continue
        seen.add(dep_id)
        for conn in ctx.connections():
            fact = conn.execute("SELECT * FROM facts WHERE id = ?", (dep_id,)).fetchone()
            if fact is None:
                continue
            if is_closed(fact):
                break
            can_see = (
                conn.execute(
                    f"SELECT 1 FROM facts WHERE id = :id AND {ctx.visible_sql(conn)}",
                    {"id": dep_id, **ctx.params},
                ).fetchone()
                is not None
            )
            if fact["sources_changed_at"] is None:
                with transaction(conn):
                    conn.execute(
                        "UPDATE facts SET sources_changed_at = ? WHERE id = ?", (now, dep_id)
                    )
                (marked if can_see else hidden).append(dep_id)
            if can_see:
                visible.append(dep_id)
            break
    fields: dict[str, Any] = {}
    if marked:
        fields["marked_derived"] = marked
    if hidden:
        fields["marked_derived_hidden"] = [digest_id(i) for i in hidden]
    return DerivedMarks(visible, fields)
