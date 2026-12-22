"""Token-budgeted recall assembly and in-memory session recall ledger (F7).

Everything here is pure in-memory logic: nothing is written to disk, so `forget` never has
an extra copy to scrub, and restarting a server starts with an empty ledger.
"""

from __future__ import annotations

import hashlib
import re
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass

from ingatan.db import is_server_session
from ingatan.search.core import FactHit, NoteHit, RecallResult
from ingatan.search.gaps import MissMemory

__all__ = [
    "DEFAULT_LEDGER_TTL_SECONDS",
    "MAX_LEDGER_ENTRIES",
    "NEAR_DUPE_JACCARD",
    "NOTES_BUDGET_SHARE",
    "RELATED_BUDGET_SHARE",
    "AssembledRecall",
    "RecallLedger",
    "assemble_recall",
    "brief_fact_ids",
    "dedupe_hits",
    "estimate_tokens",
    "fact_fingerprint",
]

CHARS_PER_TOKEN = 4
DEFAULT_LEDGER_TTL_SECONDS = 1800.0
MAX_LEDGER_ENTRIES = 512
RELATED_BUDGET_SHARE = 0.15
NOTES_BUDGET_SHARE = 0.25
# G2: token-Jaccard at or above this collapses a near-duplicate into `also matched`.
NEAR_DUPE_JACCARD = 0.72

_BRIEF_ID_RE = re.compile(r"^- \[(f_[0-9a-f]{12})\]", re.MULTILINE)
_WORD_RE = re.compile(r"[^\W_]+", re.UNICODE)


def _dedupe_tokens(text: str) -> set[str]:
    return {w.casefold() for w in _WORD_RE.findall(text or "") if len(w) >= 2}


def _norm_text(text: str) -> str:
    return " ".join((text or "").split()).strip().rstrip(".,;:!?").casefold()


def _stated_session(hit: FactHit) -> object:
    """The session the fact's writer named. A server's own tag does not count as one: the
    same statement saved again by a later server process still collapses."""
    session = hit.source.get("session") if isinstance(hit.source, dict) else None
    return None if is_server_session(session) else session


def dedupe_hits(hits: tuple[FactHit, ...]) -> tuple[tuple[FactHit, ...], tuple[str, ...]]:
    """Split hits into kept (rank order) and near-duplicates.

    Exact: same normalized text + same tier/category + same entity set
    (twins with different entities are *not* collapsed — they are a
    possible conflict both sides should see).
    Near: token Jaccard >= 0.72, same session (both absent counts as same),
    same tier/category and overlapping entities (or both entity-free).
    The first (higher-ranked) of a group is kept; the rest are returned as
    duplicate ids for the `also matched:` line. Ranking order is untouched.
    """
    kept: list[FactHit] = []
    dup_ids: list[str] = []
    kept_tokens: list[set[str]] = []
    kept_keys: list[tuple[str, str, str, frozenset[str]]] = []
    for hit in hits:
        entities = frozenset(e.casefold() for e in hit.entities)
        key = (_norm_text(hit.text), hit.tier, hit.category, entities)
        tokens = _dedupe_tokens(hit.text)
        is_dup = False
        for idx, prior in enumerate(kept):
            if key == kept_keys[idx]:
                is_dup = True
                break
            prior_tokens = kept_tokens[idx]
            if not tokens or not prior_tokens:
                continue
            union = tokens | prior_tokens
            if not union:
                continue
            overlap = len(tokens & prior_tokens) / len(union)
            if overlap < NEAR_DUPE_JACCARD:
                continue
            if hit.tier != prior.tier or hit.category != prior.category:
                continue
            prior_ents = frozenset(e.casefold() for e in prior.entities)
            if entities and prior_ents and not (entities & prior_ents):
                continue
            # Same session guard (eling): facts from different sessions stay distinct.
            sess = _stated_session(hit)
            prior_sess = _stated_session(prior)
            if sess is not None and prior_sess is not None and sess != prior_sess:
                continue
            is_dup = True
            break
        if is_dup:
            dup_ids.append(hit.id)
        else:
            kept.append(hit)
            kept_tokens.append(tokens)
            kept_keys.append(key)
    return tuple(kept), tuple(dup_ids)


def estimate_tokens(text: str) -> int:
    """Rough token count (`ceil(len / 4)`), matching `brief.estimate_tokens`."""
    return -(-len(text) // CHARS_PER_TOKEN) if text else 0


def fact_fingerprint(hit: FactHit, *, detail: str = "L2") -> str:
    """Short hash of a fact's content, status, and detail level."""
    raw = f"{hit.text}\x00{hit.status}\x00{hit.tier}\x00{hit.pinned}\x00{hit.sources_changed}"
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]
    return f"{detail}:{digest}"


def brief_fact_ids(brief_text: str) -> list[str]:
    """Return every fact id listed as a bullet item in a built brief (excludes Episodes section)."""
    head, _, _ = brief_text.partition("\n## Episodes to digest")
    return _BRIEF_ID_RE.findall(head)


class RecallLedger:
    """In-memory record of fact ids already shown in the current session, with TTL expiry."""

    def __init__(
        self,
        *,
        ttl_seconds: float = DEFAULT_LEDGER_TTL_SECONDS,
        max_entries: int = MAX_LEDGER_ENTRIES,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self._ttl = ttl_seconds
        self._max = max_entries
        self._clock = clock or time.monotonic
        self._lock = threading.Lock()
        # This session's weak searches, so a later save or find can offer their words.
        self.misses = MissMemory(clock=self._clock)
        # fact_id -> (fingerprint_or_None, recorded_at_monotonic)
        self._entries: OrderedDict[str, tuple[str | None, float]] = OrderedDict()

    def _prune_locked(self, now: float) -> None:
        cutoff = now - self._ttl
        expired = [fid for fid, (_, ts) in self._entries.items() if ts < cutoff]
        for fid in expired:
            del self._entries[fid]
        while len(self._entries) > self._max:
            self._entries.popitem(last=False)

    def record(self, fact_id: str, fingerprint: str | None = None) -> None:
        now = self._clock()
        with self._lock:
            self._prune_locked(now)
            existing = self._entries.pop(fact_id, None)
            effective_fp = fingerprint
            # Never downgrade an L2 entry to L0 for the same content/status digest.
            if (
                existing is not None
                and fingerprint is not None
                and fingerprint.startswith("L0:")
                and existing[0] == "L2:" + fingerprint[3:]
            ):
                effective_fp = existing[0]
            self._entries[fact_id] = (effective_fp, now)

    def was_shown(self, fact_id: str, fingerprint: str) -> bool:
        """True if `fact_id` was shown recently with the same (or higher-detail) `fingerprint`."""
        now = self._clock()
        with self._lock:
            self._prune_locked(now)
            item = self._entries.get(fact_id)
            if item is None:
                return False
            saved_fp, _ = item
            # A brief-recorded id has `saved_fp is None` unless fingerprinted; exact match
            # ensures a changed fact is always shown again. An L2 entry also satisfies L0
            # requests for the same content/status digest, while L0 does not satisfy L2.
            if saved_fp == fingerprint:
                return True
            return (
                saved_fp is not None
                and fingerprint.startswith("L0:")
                and saved_fp == "L2:" + fingerprint[3:]
            )

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()

    def __len__(self) -> int:
        now = self._clock()
        with self._lock:
            self._prune_locked(now)
            return len(self._entries)


@dataclass(frozen=True)
class AssembledRecall:
    """Planned rendering of a `RecallResult` under a token budget and optional session ledger."""

    full: tuple[FactHit, ...]
    compact: tuple[FactHit, ...]
    id_only: tuple[str, ...]
    skipped_served: tuple[str, ...]
    related: tuple[FactHit, ...]
    notes: tuple[NoteHit, ...]
    abstract: tuple[FactHit, ...] = ()

    @property
    def rendered_ids(self) -> tuple[str, ...]:
        """Ids of facts actually rendered (full, compact, or abstract): only these count as used."""
        return tuple(
            [h.id for h in self.full] + [h.id for h in self.compact] + [h.id for h in self.abstract]
        )


def assemble_recall(
    result: RecallResult,
    *,
    max_tokens: int | None,
    format_full: Callable[[FactHit], str],
    format_compact: Callable[[FactHit], str],
    format_related: Callable[[FactHit], str],
    format_note: Callable[[NoteHit], str],
    format_abstract: Callable[[FactHit], str] | None = None,
    as_abstract: bool = False,
    overhead_chars: int = 0,
    ledger: RecallLedger | None = None,
    skip_served: bool = False,
) -> AssembledRecall:
    """Place hits in rank order: full -> compact -> abstract -> id-only, never cutting mid-line.

    When `as_abstract=True`, hits start at the abstract (L0) tier and degrade to `id_only` if
    over budget. When `skip_served=True` and `ledger` is given, facts already shown in this
    session at the requested (or higher) detail level with unchanged content/status move into
    `skipped_served`. Notes and related facts receive bounded shares of `max_tokens`.
    """
    req_detail = "L0" if as_abstract else "L2"
    candidates: list[FactHit] = []
    skipped_served: list[str] = []
    for hit in result.facts:
        if (
            skip_served
            and ledger is not None
            and ledger.was_shown(hit.id, fact_fingerprint(hit, detail=req_detail))
        ):
            skipped_served.append(hit.id)
        else:
            candidates.append(hit)

    # G2: collapse exact/near duplicates before packing (rank order untouched;
    # duplicates join the `also matched:` line as ids).
    kept_hits, dup_ids = dedupe_hits(tuple(candidates))
    candidates = list(kept_hits)

    if max_tokens is None:
        return AssembledRecall(
            full=() if as_abstract else tuple(candidates),
            compact=(),
            id_only=dup_ids,
            skipped_served=tuple(skipped_served),
            related=tuple(result.related),
            notes=tuple(result.notes),
            abstract=tuple(candidates) if as_abstract else (),
        )

    budget_chars = max(0, max_tokens * CHARS_PER_TOKEN)
    # Reserve space for header/footer overhead and the "already shown" line if present.
    served_line_chars = (
        len("already shown in this session: " + ", ".join(skipped_served)) + 2
        if skipped_served
        else 0
    )
    remaining = max(0, budget_chars - overhead_chars - served_line_chars)

    # Fixed shares for related facts and notes; unused share flows back to facts.
    related_cap = int(remaining * RELATED_BUDGET_SHARE) if result.related else 0
    notes_cap = int(remaining * NOTES_BUDGET_SHARE) if result.notes else 0

    kept_related: list[FactHit] = []
    related_used = 0
    if result.related and related_cap > 0:
        header_len = len("\nRelated facts (linked via edges):\n")
        for rel in result.related:
            block = format_related(rel)
            cost = len(block) + 1 + (header_len if not kept_related else 0)
            if related_used + cost <= related_cap:
                kept_related.append(rel)
                related_used += cost

    kept_notes: list[NoteHit] = []
    notes_used = 0
    if result.notes and notes_cap > 0:
        header_len = len(
            "\nDocument excerpts (from imported files; not facts, use as reference only):\n"
        )
        for note in result.notes:
            block = format_note(note)
            cost = len(block) + 2 + (header_len if not kept_notes else 0)
            if notes_used + cost <= notes_cap:
                kept_notes.append(note)
                notes_used += cost

    facts_budget = max(0, remaining - related_used - notes_used)

    full_hits: list[FactHit] = []
    compact_hits: list[FactHit] = []
    abstract_hits: list[FactHit] = []
    id_only: list[str] = []
    used = 0
    # Once we fall back from full -> compact -> abstract -> id_only, preserve strict rank
    # order by never jumping back up to a more verbose tier for a lower-ranked hit.
    level = 2 if as_abstract else 0  # 0 = full, 1 = compact, 2 = abstract, 3 = id_only

    for hit in candidates:
        if level == 0:
            full_str = format_full(hit)
            full_cost = len(full_str) + 2
            if used + full_cost <= facts_budget:
                full_hits.append(hit)
                used += full_cost
                continue
            level = 1

        if level == 1:
            compact_str = format_compact(hit)
            compact_cost = len(compact_str) + 1
            if used + compact_cost <= facts_budget:
                compact_hits.append(hit)
                used += compact_cost
                continue
            level = 2

        if level == 2:
            abs_fmt = format_abstract or (format_compact if as_abstract else None)
            if abs_fmt is not None:
                abs_str = abs_fmt(hit)
                abs_cost = len(abs_str) + 1
                if used + abs_cost <= facts_budget:
                    abstract_hits.append(hit)
                    used += abs_cost
                    continue
            level = 3

        # Level 3: id-only line ("also matched: f_a, f_b").
        id_cost = len(hit.id) + (len("\nalso matched: ") if not id_only else 2)
        if used + id_cost <= facts_budget or (
            not full_hits and not compact_hits and not abstract_hits and not id_only
        ):
            id_only.append(hit.id)
            used += id_cost

    if dup_ids:
        # Append duplicate ids only while they fit within `facts_budget` (unless nothing was
        # placed yet and a duplicate is all we have).
        for dup_id in dup_ids:
            dup_cost = len(dup_id) + (len("\nalso matched: ") if not id_only else 2)
            if used + dup_cost <= facts_budget or (
                not full_hits and not compact_hits and not abstract_hits and not id_only
            ):
                id_only.append(dup_id)
                used += dup_cost
            else:
                break

    return AssembledRecall(
        full=tuple(full_hits),
        compact=tuple(compact_hits),
        id_only=tuple(id_only),
        skipped_served=tuple(skipped_served),
        related=tuple(kept_related),
        notes=tuple(kept_notes),
        abstract=tuple(abstract_hits),
    )
