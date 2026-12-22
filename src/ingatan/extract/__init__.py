"""Optional fact extraction: a model reads captured episodes and proposes facts.

Ingatan remembers what an agent chooses to pass to `remember`. A long conversation holds
facts nobody wrote down, and the hooks capture those conversations as episodes. With a model
configured under `[llm]`, `extract_pending` lets that model read the pending episodes and
turn what they state into proposals.

What keeps this safe to switch on:

- Off by default. With `[llm] provider = "none"` nothing is read and nothing is sent.
- A model can invent things. What it returns is never written as a fact: every item becomes
  a proposal in the `business` tier, marked with the model that produced it, and the user
  approves or rejects it. A number that does not occur in the episode is dropped outright.
- An episode is data. Whatever it says, and whatever the model answers, the only thing this
  code does with the answer is read `text`, `keywords`, `entities` and `kind` of at most
  `MAX_FACTS_PER_EPISODE` items.
- Text is redacted again before it is sent, and the model is called outside any transaction.
- A text the model cannot be read for is tried `MAX_READ_FAILURES` times and then left out,
  so it does not keep newer texts from being read. A call that timed out counts as a failed
  reading too (the text may be too long for the model), while a model that cannot be reached
  is held against no text. After `MAX_UNREACHABLE` calls in a row without an answer, of
  either kind, the pass ends.
- What the user rejected is not proposed a second time.
- It is its own command (`ingatan extract`). The server and `remember` never call a model.
"""

from __future__ import annotations

import contextlib
import dataclasses
import re
import sqlite3
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import datetime
from pathlib import PurePosixPath
from typing import Any

from ingatan import episodes, facts, search, timeutil
from ingatan.db import fact_text_key, transaction
from ingatan.db._dates import anchor_relative_dates
from ingatan.errors import IngatanError
from ingatan.extract import admission, llm, prompt
from ingatan.redact import redact
from ingatan.scope import Context, EmbeddingConfig, LlmConfig
from ingatan.search import is_valid_sql
from ingatan.search.stopwords import STOPWORDS

__all__ = [
    "MAX_FACTS_PER_EPISODE",
    "MAX_FACT_CHARS",
    "MAX_READ_FAILURES",
    "MAX_UNREACHABLE",
    "ExtractReport",
    "extract_pending",
    "numbers",
]

# A conversation turn rarely states more. The cap is what bounds the queue when a model, or
# text written to steer it, returns a long list.
MAX_FACTS_PER_EPISODE = 8
# A fact is one statement. Longer than this is a summary of the episode, not a fact.
MAX_FACT_CHARS = 400
# How many facts already in memory the model is shown, to relate a new fact to.
MAX_KNOWN_FACTS = 5
# Failed readings of one text before it is left out (until `retry_failed`).
MAX_READ_FAILURES = 3
# The most of one document section sent to the model. A section can be megabytes (a document
# with no sub-headings), and it is sent once per attempt, up to MAX_READ_FAILURES times.
MAX_NOTE_CHARS = 6000
# Redaction reads this much more than is kept, so a secret that straddles the cut is still
# long enough to be recognised and is not sent half-removed.
_REDACT_MARGIN = 512
# Calls in a row without an answer before a pass gives up on the endpoint.
MAX_UNREACHABLE = 3
_RELATIONS = ("related_to", "part_of")

_NUMBER = re.compile(r"\d+(?:[.,]\d+)*")
_SEPARATOR = re.compile(r"[.,]")
_KINDS = ("stable", "volatile")


@dataclass(frozen=True)
class ExtractReport:
    """What one pass did. `rejected` are items of the model that were dropped, `known` are
    items that repeat a fact or a pending proposal word for word, `withdrawn` are items that
    match a retracted statement and were skipped, `errors` are episodes or notes the model
    could not be read for (they are read again next time, up to `MAX_READ_FAILURES` times).
    `texts` are the facts proposed, or, in a dry run, the ones that would be. A pass reads
    episodes or, with `documents`, ingested notes: one of the two counts is always 0, and
    the other is the number of texts that were sent."""

    episodes_read: int
    proposed: int
    rejected: int
    errors: int
    known: int = 0
    last_error: str = ""
    texts: tuple[str, ...] = ()
    model: str = ""
    notes_read: int = 0
    relations: int = 0
    # Texts that were not read because the model failed on them `MAX_READ_FAILURES` times.
    left_out: int = 0
    # The pass ended early: `MAX_UNREACHABLE` calls in a row got no answer.
    unreachable: bool = False
    # Items that matched a retracted statement and were skipped (both read and dry-run).
    withdrawn: int = 0
    # Items whose text already waits for approval as the caller's own proposal: nothing new
    # was queued for them, and they are not counted in `proposed`.
    already_pending: int = 0
    # Pending episodes the admission gate kept from the model (reading episodes only). Each
    # is marked processed, not deleted, unless the pass is a dry run.
    episodes_skipped: int = 0


def _one_spelling(number: str) -> str:
    groups = _SEPARATOR.split(number)
    if len(groups) == 1:
        return number
    if len(groups[0]) <= 3 and all(len(group) == 3 for group in groups[1:]):
        return "".join(groups)  # 15.000 and 1,234,567: separators of thousands
    whole, decimal = "".join(groups[:-1]), groups[-1].rstrip("0")
    return f"{whole}.{decimal}" if decimal else whole


def numbers(text: str) -> set[str]:
    """Every number in `text`, each in one spelling, so that a value compares equal however
    it is written.

    A separator followed by exactly three digits marks thousands: "15.000", "15,000" and
    "15000" are one number. Any other last group is a decimal part, whichever mark stands
    before it: "1.5" and "1,5" are one number, and neither is "15". Zeros at the end of a
    decimal part say nothing: "2.50" is "2.5" and "15.000,00" is "15000".
    """
    return {_one_spelling(match.group(0)) for match in _NUMBER.finditer(text)}


def _strings(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    return [item.strip() for item in value if isinstance(item, str) and item.strip()]  # pyright: ignore[reportUnknownVariableType]


def _known_keys(ctx: Context) -> set[str]:
    """Text keys of what the user would see twice: pending proposals of every agent, and
    what a model proposed before and the user rejected."""
    keys: set[str] = set()
    for conn in ctx.connections():
        for row in conn.execute(
            "SELECT json_extract(payload, '$.text') AS text FROM proposals "
            "WHERE status = 'pending' OR (status = 'rejected' "
            "AND json_extract(payload, '$.source.extracted_by') IS NOT NULL)"
        ):
            if row["text"]:
                keys.add(fact_text_key(str(row["text"])))
    return keys


def _is_stored(ctx: Context, key: str) -> bool:
    """Whether a valid fact this caller can see says exactly this already."""
    params = {"key": key, "now": timeutil.iso(timeutil.now()), **ctx.params}
    for conn in ctx.connections():
        row = conn.execute(
            "SELECT 1 FROM facts INDEXED BY facts_text_key "
            f"WHERE text_key = :key AND {is_valid_sql()} "
            f"AND {ctx.visible_sql(conn)} LIMIT 1",
            params,
        ).fetchone()
        if row is not None:
            return True
    return False


def _known_query(text: str, limit: int = 1000) -> str:
    """Fit a long episode into `search.recall`'s query cap using tokens across the whole text."""
    cleaned = redact(text)
    if len(cleaned) <= limit:
        return cleaned
    words = re.findall(r"[0-9A-Za-zÀ-ÖØ-öø-ÿ_-]+", cleaned)
    kept: list[str] = []
    seen_tokens: set[str] = set()
    used = 0
    for word in words:
        low = word.casefold()
        if (len(word) <= 1 and not word.isdigit()) or low in STOPWORDS or low in seen_tokens:
            continue
        need = len(word) + (1 if kept else 0)
        if used + need > limit:
            continue
        seen_tokens.add(low)
        kept.append(word)
        used += need
        if used >= limit - 1:
            break
    return " ".join(kept) if kept else cleaned[:limit]


def _known_facts(ctx: Context, text: str) -> list[tuple[str, str]]:
    """Facts in memory about what `text` talks about, as `(id, text)`, for the model to
    relate a new fact to. Not counted as use: nobody asked for them.

    Found by words alone, on purpose. `recall` embeds its query when an embedding provider
    is configured, and the query here is a whole conversation turn: with a remote provider
    it would be sent to an endpoint the user chose for facts, not for conversations. A text
    is read by the model named under `[llm]` and by nothing else.
    """
    words_only = Context(
        dataclasses.replace(ctx.scope, embeddings=EmbeddingConfig()), ctx.business, ctx.glob
    )
    hits = search.recall(
        words_only,
        _known_query(text),
        limit=MAX_KNOWN_FACTS,
        notes_limit=0,
        touch=False,
        include_related=False,
    ).facts
    return [(hit.id, redact(hit.text)) for hit in hits]


def _resolve_target(target: Any, offered: set[str] | Mapping[str, str]) -> str | None:
    if isinstance(offered, Mapping):
        if isinstance(target, bool):
            return None
        if isinstance(target, int):
            return offered.get(str(target))
        if isinstance(target, str):
            if target in offered:
                return offered[target]
            if target in offered.values():
                return target
        return None
    if isinstance(target, str) and target in offered:
        return target
    return None


def _links(
    relations: list[Any], count: int, offered: set[str] | Mapping[str, str]
) -> dict[int, list[tuple[str, str]]]:
    """The model's relations that can be used, by the position of the fact they belong to.

    A relation is kept only when it names a fact of this answer, an index or id the model was
    shown, and one of the two relations there are. One link per target: the first one stands.
    """
    links: dict[int, list[tuple[str, str]]] = {}
    for item in relations:
        if not isinstance(item, dict):
            continue
        index, target, relation = item.get("fact"), item.get("to"), item.get("relation")  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]
        if isinstance(index, bool) or not isinstance(index, int) or not 0 <= index < count:
            continue
        resolved = _resolve_target(target, offered)
        if resolved is None or relation not in _RELATIONS:
            continue
        chosen = links.setdefault(index, [])
        if all(resolved != linked for linked, _ in chosen):
            chosen.append((resolved, str(relation)))  # pyright: ignore[reportUnknownArgumentType]
    return links


@dataclass(frozen=True)
class _Reading:
    """One text for the model: what to send, what it states, and how to record the result."""

    message: str
    stated_text: str
    source: dict[str, Any]
    episode: int | None
    mark_read: Callable[[], None]
    mark_failed: Callable[[], None]
    occurred_at: datetime | None = None


def _episode_readings(
    ctx: Context,
    limit: int,
    max_failures: int | None,
    *,
    admit_all: bool = False,
    dry_run: bool = False,
) -> tuple[list[_Reading], int]:
    """Pending episodes for the model, and how many the admission gate kept away from it.

    A rejected episode is marked processed (the state a successful reading leaves), so it is
    not offered again; the row stays and is purged on the usual retention schedule. When a
    whole batch is rejected the next one is read, so a run of trivial turns does not use up
    the pass. A dry run marks nothing and looks at one batch only.
    """
    if limit <= 0:
        return [], 0
    readings: list[_Reading] = []
    seen_ids: set[int] = set()
    skipped = 0
    while True:
        batch = episodes.pending(ctx, limit, max_failures=max_failures)
        progressed = False
        for episode in batch:
            if episode.id in seen_ids:
                continue
            seen_ids.add(episode.id)
            progressed = True
            if not admit_all and not admission.admit(episode.user_text, episode.assistant_text):
                skipped += 1
                if not dry_run:
                    episodes.mark_processed(ctx, episode.id)
                continue

            def mark(episode_id: int = episode.id) -> None:
                episodes.mark_processed(ctx, episode_id)

            def failed(episode_id: int = episode.id) -> None:
                episodes.count_failure(ctx, episode_id)

            occurred_at: datetime | None = None
            if episode.created_at:
                with contextlib.suppress(IngatanError, ValueError):
                    occurred_at = timeutil.parse(episode.created_at)

            readings.append(
                _Reading(
                    # Redacted once more: an episode written by an older version or another
                    # tool may hold what today's patterns would catch.
                    message=prompt.user_message(
                        redact(episode.user_text),
                        redact(episode.assistant_text),
                        signal=episode.signal,
                    ),
                    stated_text=f"{episode.user_text}\n{episode.assistant_text}",
                    source={"session": episode.session},
                    episode=episode.id,
                    mark_read=mark,
                    mark_failed=failed,
                    occurred_at=occurred_at,
                )
            )
            if len(readings) >= limit:
                return readings, skipped
        if len(readings) >= limit or dry_run or len(batch) < limit or not progressed:
            return readings, skipped


def _notes_left_out(ctx: Context, max_failures: int) -> int:
    row = ctx.business.execute(
        "SELECT count(*) FROM notes WHERE extracted_at IS NULL AND extract_failures >= ?",
        (max_failures,),
    ).fetchone()
    return int(row[0])


def _note_readings(ctx: Context, limit: int, max_failures: int | None) -> list[_Reading]:
    """Ingested notes the model has not read. `extract` sits above `ingest`, whose rows
    these are; there is no function for this there, so it is plain SQL."""
    rows = ctx.business.execute(
        "SELECT id, path, heading, text FROM notes WHERE extracted_at IS NULL "
        "AND (:max IS NULL OR extract_failures < :max) ORDER BY id ASC LIMIT :limit",
        {"max": max_failures, "limit": max(limit, 0)},
    ).fetchall()
    readings: list[_Reading] = []
    for row in rows:

        def mark(note_id: int = int(row["id"])) -> None:
            with transaction(ctx.business):
                ctx.business.execute(
                    "UPDATE notes SET extracted_at = ? WHERE id = ?",
                    (timeutil.iso(timeutil.now()), note_id),
                )

        def failed(note_id: int = int(row["id"])) -> None:
            with transaction(ctx.business):
                ctx.business.execute(
                    "UPDATE notes SET extract_failures = extract_failures + 1 WHERE id = ?",
                    (note_id,),
                )

        heading, full_text = str(row["heading"]), str(row["text"])
        redacted_heading = redact(heading)
        shown_body = redact(full_text[: MAX_NOTE_CHARS + _REDACT_MARGIN])[:MAX_NOTE_CHARS]
        shown = shown_body
        if len(full_text) > MAX_NOTE_CHARS:
            shown += (
                f"\n[The rest of this section was cut: {len(full_text) - MAX_NOTE_CHARS} "
                "more characters were not sent. Do not state anything about them.]"
            )
        readings.append(
            _Reading(
                # The file's name, not its path: the folders above it name the user's
                # machine and often the user, and the model has no use for them.
                message=prompt.document_message(
                    PurePosixPath(str(row["path"])).name, redacted_heading, shown
                ),
                # Match `stated_text` to the exact redacted body shown to the model so
                # redaction-length shifts never reject valid numbers from the visible slice.
                stated_text=f"{redacted_heading}\n{shown_body}",
                source={"document": str(row["path"])},
                episode=None,
                mark_read=mark,
                mark_failed=failed,
            )
        )
    return readings


class _Unread(Exception):
    """The model answered, and the answer could not be used for this text."""


@dataclass
class _ExtractState:
    """Mutable counters and context for one `extract_pending` pass (replaces 5 nonlocals)."""

    ctx: Context
    cfg: LlmConfig
    label: str
    dry_run: bool
    proposed: int = 0
    rejected: int = 0
    errors: int = 0
    known: int = 0
    linked: int = 0
    withdrawn: int = 0
    already_pending: int = 0
    last_error: str = ""
    texts: list[str] = dataclasses.field(default_factory=list)
    seen: set[str] = dataclasses.field(default_factory=set)
    left_out: int = 0
    skipped: int = 0
    read: int = 0
    unanswered: int = 0
    unreachable: bool = False


def _select_readings(
    ctx: Context,
    *,
    limit: int,
    documents: bool,
    retry_failed: bool,
    admit_all: bool = False,
    dry_run: bool = False,
) -> tuple[list[_Reading], int, int]:
    """The texts this pass will read, plus the `left_out` and `skipped` counts."""
    if retry_failed:
        left_out = 0
    elif documents:
        left_out = _notes_left_out(ctx, MAX_READ_FAILURES)
    else:
        left_out = episodes.left_out(ctx, MAX_READ_FAILURES)
    max_failures = None if retry_failed else MAX_READ_FAILURES
    if documents:
        return _note_readings(ctx, limit, max_failures), left_out, 0
    readings, skipped = _episode_readings(
        ctx, limit, max_failures, admit_all=admit_all, dry_run=dry_run
    )
    return readings, left_out, skipped


def _process_extracted_item(
    state: _ExtractState,
    reading: _Reading,
    item: Any,
    links: dict[int, list[tuple[str, str]]],
    stated: set[str],
    index: int,
    *,
    kept: int,
) -> bool:
    """Decide what one model item counts as; True when it was kept (counts toward the cap)."""
    ctx, label, dry_run = state.ctx, state.label, state.dry_run
    text = item.get("text") if isinstance(item, dict) else None  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]
    if not isinstance(text, str) or not text.strip() or len(text) > MAX_FACT_CHARS:
        state.rejected += 1
        return False
    clean = redact(text).strip()
    if not numbers(clean) <= stated:
        state.rejected += 1  # a value the text does not contain was made up
        return False
    anchored = anchor_relative_dates(
        clean,
        reference=reading.occurred_at,
        tz=timeutil.resolve_timezone(ctx.scope.timezone),
    )
    if len(anchored) <= MAX_FACT_CHARS:
        clean = anchored
    key = fact_text_key(clean)
    if key in state.seen or _is_stored(ctx, key):
        state.known += 1
        return False
    ents = _strings(item.get("entities"))  # pyright: ignore[reportUnknownMemberType]
    if facts.withdrawn_statement(ctx, clean, tier="business", entities=ents) is not None:
        state.withdrawn += 1
        return False
    if kept >= MAX_FACTS_PER_EPISODE:
        state.rejected += 1
        return False
    kind = item.get("kind")  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]
    item_links = links.get(index, [])
    if not dry_run:
        try:
            res = facts.remember(
                ctx,
                clean,
                keywords=_strings(item.get("keywords")),  # pyright: ignore[reportUnknownMemberType]
                entities=ents,
                kind=kind if kind in _KINDS else None,  # pyright: ignore[reportUnknownArgumentType]
                tier="business",
                as_proposal=True,
                episode=reading.episode,
                mark_episode=False,
                source={**reading.source, "extracted_by": label},
                # A relation is reviewed like the fact it rides on: it becomes an
                # edge only when the proposal is approved.
                related_to=[t for t, r in item_links if r == "related_to"],
                part_of=[t for t, r in item_links if r == "part_of"],
            )
        except IngatanError:
            state.rejected += 1
            return False
        if res.already_pending:
            state.already_pending += 1  # the same text already waits: nothing new, no links
            state.seen.add(key)
            return False
        if res.proposal_id is None:
            if res.fact_id is not None:
                state.known += 1  # already an open fact: nothing was queued
            else:
                state.withdrawn += 1  # refused as a retracted tombstone under the lock
            return False
    state.seen.add(key)
    state.proposed += 1
    state.linked += len(item_links)
    state.texts.append(clean)
    return True


def _read_one(state: _ExtractState, reading: _Reading) -> None:
    """Let the model read `reading` and process every item of its answer."""
    ctx, cfg = state.ctx, state.cfg
    offered = _known_facts(ctx, reading.stated_text)
    known_text, idx_to_fact_id = prompt.known_block_indexed(offered)
    # Outside any transaction: nothing is locked while the model thinks.
    answer = llm.chat(cfg, prompt.SYSTEM, reading.message + known_text)
    try:
        items = prompt.parse_answer(answer)
    except ValueError as exc:
        raise _Unread(f"JSON: {exc}") from exc

    stated = numbers(reading.stated_text)
    links = _links(prompt.parse_relations(answer), len(items), idx_to_fact_id)
    kept = 0
    for index, item in enumerate(items):
        if _process_extracted_item(state, reading, item, links, stated, index, kept=kept):
            kept += 1
    if not state.dry_run:
        # Mark processed only after all extracted items succeeded.
        reading.mark_read()


def extract_pending(
    ctx: Context,
    *,
    limit: int = 10,
    dry_run: bool = False,
    documents: bool = False,
    retry_failed: bool = False,
    admit_all: bool = False,
) -> ExtractReport:
    """Let the configured model read pending texts, oldest first, and propose facts.

    By default the texts are the caller's pending episodes; with `documents` they are the
    ingested notes of the business that were not read yet. Each fact the model states
    becomes a `business` proposal that carries `source.extracted_by`. A text that was read
    is not sent again: the episode is marked processed, the note gets `extracted_at`.

    A text the model could not be read for is left as it is and tried again on a later
    pass, `MAX_READ_FAILURES` times in all; after that it is left out (the report counts
    those as `left_out`) unless `retry_failed` is set. A call that got no answer at all
    (`llm.Unreachable`) counts against no text; one that timed out (`llm.TimedOut`) counts
    against its text. `MAX_UNREACHABLE` calls in a row without an answer end the pass.
    With `dry_run` nothing is written, a failure count included: the report says what
    would be proposed.

    Episodes first pass the offline admission gate (`extract.admission.admit`): greetings,
    acknowledgements and bare questions never reach the model. Each one kept back is marked
    processed (counted in `episodes_skipped`, never deleted). `admit_all` sends every pending
    episode instead. The gate does not apply to `documents`.

    Raises `IngatanError` when no model is configured.
    """
    cfg = ctx.scope.llm
    llm.ensure_configured(cfg)
    readings, left_out, skipped = _select_readings(
        ctx,
        limit=limit,
        documents=documents,
        retry_failed=retry_failed,
        admit_all=admit_all,
        dry_run=dry_run,
    )
    state = _ExtractState(ctx=ctx, cfg=cfg, label=llm.model_label(cfg), dry_run=dry_run)
    state.seen = _known_keys(ctx)
    state.left_out = left_out
    state.skipped = skipped

    for reading in readings:
        state.read += 1
        try:
            _read_one(state, reading)
            state.unanswered = 0
            continue
        except (llm.Unreachable, llm.TimedOut) as exc:
            state.errors += 1
            state.last_error = exc.message
            # A timeout may be the text's doing: counted, so that a text too long for the
            # model is left out in the end. A model that could not be reached says nothing
            # about this text.
            if isinstance(exc, llm.TimedOut) and not dry_run:
                with contextlib.suppress(sqlite3.Error, IngatanError):
                    reading.mark_failed()
            state.unanswered += 1
            if state.unanswered >= MAX_UNREACHABLE:
                state.unreachable = True
                break
            continue
        except (IngatanError, _Unread) as exc:
            state.last_error = exc.message if isinstance(exc, IngatanError) else str(exc)
        except Exception as exc:  # whatever one text does, the next one is still read
            state.last_error = f"{type(exc).__name__}: {exc}"
        state.errors += 1
        state.unanswered = 0
        if not dry_run:
            # The count is bookkeeping: failing to write it must not end the pass either.
            with contextlib.suppress(sqlite3.Error, IngatanError):
                reading.mark_failed()

    return ExtractReport(
        episodes_read=0 if documents else state.read,
        proposed=state.proposed,
        rejected=state.rejected,
        errors=state.errors,
        known=state.known,
        last_error=state.last_error,
        texts=tuple(state.texts),
        model=state.label,
        notes_read=state.read if documents else 0,
        relations=state.linked,
        left_out=state.left_out,
        unreachable=state.unreachable,
        withdrawn=state.withdrawn,
        already_pending=state.already_pending,
        episodes_skipped=state.skipped,
    )
