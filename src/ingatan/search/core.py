"""Recall: BM25 + trigram + entity match + recency, fused by reciprocal rank fusion."""

from __future__ import annotations

import hashlib
import json
import math
import re
import sqlite3
import threading
import unicodedata
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from itertools import pairwise
from typing import Any

from ingatan import timeutil
from ingatan.db import transaction
from ingatan.errors import ValidationError
from ingatan.redact import MARKER, redact
from ingatan.scope import Context
from ingatan.search import embed, stem_en, stem_id, trust
from ingatan.search.aliases import expand_query_with_aliases
from ingatan.search.dates import (
    DateWindow,
    parse_between,
    parse_query_date_window,
    parse_temporal_hints,
    temporal_alignment_score,
)
from ingatan.search.feedback import (
    feedback_factor as _compute_feedback_factor,
)
from ingatan.search.feedback import (
    feedback_for_fact,
    feedback_for_facts,
)
from ingatan.search.stopwords import (
    CONFLICT_NOISE_WORDS,
    STOPWORDS,
    distinct_dated_snapshots,
    extract_content_tokens,
    extract_figures,
    extract_identifier_parts,
    extract_identifier_phrases,
    extract_quoted_phrases,
    extract_resource_ids,
)

__all__ = [
    "CATEGORIES",
    "CONFIDENCE_CHECK_FIRST",
    "FactHit",
    "NoteHit",
    "RecallExplain",
    "RecallResult",
    "SignalDetail",
    "clear_caches",
    "drop_connection_caches",
    "entity_counts",
    "is_valid_sql",
    "open_conflict_ids",
    "recall",
    "similar_facts",
    "similar_facts_after_seq",
    "status_of",
    "touch_facts",
]

CATEGORIES = ("fact", "rule", "procedure", "preference")

RRF_K = 60
CANDIDATES_PER_SIGNAL = 50
# How many `superseded_by` links recall follows from a superseded fact to its live successor.
MAX_SUPERSEDE_CHAIN = 8
# Superseded candidates fetched per signal, apart from the CANDIDATES_PER_SIGNAL live ones.
SUPERSEDED_CANDIDATES_PER_SIGNAL = 10
MAX_QUERY_TOKENS = 40
MIN_TRIGRAM_LENGTH = 3
MAX_EXPANDED_TOKENS = 60
# Weight of the two "expanded" signals (affix-stripped roots of the query words) in the
# fusion, against 1.0 for an exact signal. Two exact signals at the worst rank (50) add up
# to 2/110, and two expanded signals at the best rank to 2*0.25/61, so a fact that matches
# the literal word outranks one that only matches a root, apart from recency and entity bonuses.
EXPANDED_WEIGHT = 0.25
# Freshness of a volatile fact, from its age and not from its rank among the candidates: the
# score is multiplied by 1 + RECENCY_BOOST * (0.5 ** (age_days / half_life) - 0.5). A fact
# written today gains 2%, one a half-life old is unchanged, a very old one loses 2%. That is
# enough to pass a neighbour ranked one place higher (1/61 against 1/62 is 1.6%) and never
# more. Stable facts are not time-sensitive and keep their score. The half-life equals the
# default review interval, so a fact starts to lose ground about when it is due for review.
RECENCY_BOOST = 0.04
RECENCY_HALF_LIFE_DAYS = 30.0
# Usage: a fact that `recall` returned often and recently gains up to USAGE_BOOST. The score
# is multiplied by 1 + USAGE_BOOST * often * recent, where `often` is
# 1 - 0.5 ** (use_count / USAGE_COUNT_SATURATION) and `recent` is
# 0.5 ** (days_since_last_used / USAGE_HALF_LIFE_DAYS). A fact never recalled keeps its score.
#
# What the 1% bound gives. It is smaller than the gap between two neighbouring ranks of one
# signal among the first forty (1/100 against 1/101), so within a single signal usage cannot
# reorder two facts. Fused scores of facts that several signals rank differently can be
# closer than 1%, and there usage decides: that is what it is for, and it is why the bound
# is no larger. The count saturates (five recalls give half the effect, twenty give 94%) and
# the effect halves every 30 days without use, because `recall` itself raises the count:
# without both, what was returned once would be returned more and more.
#
# What keeps a popular wrong value down. A fact named by an unresolved conflict pair gets no
# boost at all: its popularity is exactly what is in doubt. And when both facts of such a
# pair are among the results, the newer one is placed ahead of the older one, whatever their
# scores (`_newer_of_a_pair_first`): without a model the withheld boost was enough, but a
# semantic score a hair closer to the old value put it first again. Where the two were
# never paired (no shared entity, or `check_conflicts=False`), the older one can still lead
# a fact that is only a few days younger: freshness separates two volatile facts by less
# than 1% until they are about twelve days apart, and stable facts not at all.
#
# Measured with `python -m evals` without an embedding model (48 scenarios, 2026-11-23):
# `usage-02-pemakaian-memecah-seri` passes (xfail before), `usage-01-fakta-populer-yang-salah`
# still passes (through the conflict rule), no other scenario changes, recall@5 100.0% over
# 55 checks. With the local model (`--embeddings local`, 56 scenarios, 2026-12-02)
# `usage-01` failed (the old value first) until the newer fact of a pair was put first; with
# that rule it passes in both modes and no other scenario changes.
USAGE_BOOST = 0.01
USAGE_HALF_LIFE_DAYS = 30.0
USAGE_COUNT_SATURATION = 5
# A lexical hit this far below the best hit of its own index and file is a weak tail hit.
LEXICAL_TAIL_RATIO = 0.25
NOTE_TAIL_RATIO = 0.35
# Identifier phrase bonus (e.g. `sync_report` -> `"sync report"` matching `sync_report.py`).
PHRASE_WEIGHT = 1.0
# Contiguous content-word bigram phrase boost in RRF.
BIGRAM_PHRASE_WEIGHT = 0.55
# Project alias glossary expansion weight.
ALIAS_WEIGHT = 0.85
# Qualifier phrase ("toko b", "gudang 2"): a one-character word names the subject of the word
# before it. It is a separate, weaker signal than an identifier phrase, and no gate counts it
# as a strong signal: it only orders facts and notes that the word signals already found.
QUALIFIER_WEIGHT = 0.5
# Semantic embedding similarity weight in RRF (strong enough to surface synonym-only matches).
SEMANTIC_WEIGHT = 1.5
# Pseudo-relevance feedback expanded semantic signal in RRF.
SEMANTIC_PRF_WEIGHT = 0.45
# Date window signal weight in RRF: orders facts overlapping a parsed date phrase ahead of
# out-of-window word matches without hiding out-of-window matches.
DATE_WEIGHT = 1.0
# Half-strength date signal for soft query date phrases (not strict `between`) when a fact
# sits within ±2 days of the window (e.g. a May 2 session mentioning "yesterday" = May 1).
NEAR_DATE_WEIGHT = 0.55
NEAR_DATE_DAYS = 2.0
# Soft temporal alignment boost (weekday, window proximity, earliness/recency cue).
TEMPORAL_SOFT_WEIGHT = 0.25 / (RRF_K + 1)
# Identifier split (G1): camelCase / snake / kebab pieces of query tokens as a
# weak extra signal. Well below an exact match (like the affix-root signals).
IDENTIFIER_WEIGHT = 0.35
# Literal fallback (G1): exact `LIKE` substring hits (error codes, paths).
# Only runs when lexical signals are sparse, so it costs one query only when
# BM25/trigram found almost nothing.
LITERAL_WEIGHT = 0.75
LITERAL_MIN_QUERY = 3
LITERAL_TRIGGER_HITS = 3
# Query-term coverage weight in RRF scale: ensures a fact matching most specific query tokens
# outranks older facts that only match one or two common words plus generic signals.
COVERAGE_WEIGHT = 1.5
# Proper-noun weight inside IDF term coverage.
PROPER_NOUN_WEIGHT = 1.45
# Relative boost for user-turn dialogue digest chunks on first-person queries.
USER_CHUNK_BOOST = 1.16
# Gentle discount for volatile facts whose `review_after` has passed (`check first`) when
# competing against fresh valid facts. Never hides an overdue fact when it is the best match.
OVERDUE_FACTOR = 0.94
# Confidence threshold below which non-rule/non-procedure/non-pinned facts read as `check first`.
CONFIDENCE_CHECK_FIRST = 0.35
# Minimum multiplier applied to low-confidence non-rule/non-procedure/non-pinned facts.
CONFIDENCE_MIN_FACTOR = 0.90
# Gentle tie-breaking boost for pinned facts, rules, and procedures.
ROLE_BOOST = 0.25 / (RRF_K + 1)
# G4/G7: verified facts (user_confirmed / tool_verified) get a small boost (eling +0.015).
VERIFIED_BOOST = 0.015
# Default maximum number of document excerpts and 1-hop related facts returned alongside hits.
DEFAULT_NOTES_LIMIT = 2
MAX_RELATED = 3
# How many links away a related fact may be. Two reaches the fact behind a neighbour (an
# order, its vendor, the vendor's closing day); more would return what nobody asked about.
MAX_HOPS = 2

# Conflict detection tuning (prevents false positives on generic entities and noisy overlaps).
GENERIC_ENTITY_MIN_FACTS = 10
GENERIC_ENTITY_FREQ_RATIO = 0.35
MIN_CONFLICT_OVERLAP_RATIO = 0.35
GENERIC_ONLY_OVERLAP_RATIO = 0.50
# Recall input caps (search/core.py).
MAX_QUERY_CHARS = 1000
MAX_RECALL_LIMIT = 50
# Noise gate / tail gates: below MIN_NOISE_GATE_QUERY_TOKENS terms the gates never drop
# facts; MIN_CORPUS_FOR_TAIL_GATE / MIN_NOTES_FOR_TAIL_GATE are the store sizes below
# which the tail gates (facts / notes) never run.
MIN_NOISE_GATE_QUERY_TOKENS = 3
MIN_CORPUS_FOR_TAIL_GATE = 8
MIN_NOTES_FOR_TAIL_GATE = 4
# similar_facts guards: two facts naming different external resources are a conflict only
# when nearly alike (RESOURCE_ID_OVERRIDE_RATIO); a specific shared entity needs at least
# MIN_CONFLICT_SHARED_TOKENS topic tokens (SHORT_FACT_MAX_TOKENS for tiny facts), while a
# generic-only shared entity needs MIN_GENERIC_SHARED_TOKENS.
RESOURCE_ID_OVERRIDE_RATIO = 0.75
MIN_CONFLICT_SHARED_TOKENS = 2
SHORT_FACT_MAX_TOKENS = 4
MIN_GENERIC_SHARED_TOKENS = 3
# How many lexically closest facts per file `similar_facts` examines in detail. A store with
# fewer facts sharing the entity than this is examined in full.
SIMILAR_CANDIDATE_LIMIT = 200
# The lexical fallback of `similar_facts`, for a new fact that names no entity. Two facts are
# "the same statement, a different value" only when, with numbers masked out, they share at
# least LEXICAL_MIN_SHARED_WORDS words and nearly all the words of the shorter one
# (LEXICAL_MIN_OVERLAP_RATIO: in a statement of five or six words none may differ, so "paket A"
# against "paket B" is two subjects, not a change), and each holds a figure the other lacks.
# A miss is cheap, a flood of false "possible conflict" flags is not, so both err strict.
LEXICAL_MIN_SHARED_WORDS = 3
LEXICAL_MIN_OVERLAP_RATIO = 0.85

# Column weights for bm25(): (text, entities, keywords), notes_fts (heading, text, fts_date_tokens),
# and notes_tri (heading, text).
_FACT_WEIGHTS = "1.0, 3.0, 2.0"
_NOTE_WEIGHTS = "4.0, 1.0"
_NOTE_FTS_WEIGHTS = "4.0, 1.0, 0.5"
_NOTE_TRI_WEIGHTS = "4.0, 1.0"

# Recall-miss log bounds (F14, D8): opt-in via `[stats] record_misses = true`.
MAX_RECALL_MISS_ROWS = 500
RECALL_MISS_RETENTION_DAYS = 60

# How long a recall waits for a locked file to count its hits as used (see `_touch`).
TOUCH_BUSY_TIMEOUT_MS = 250

# English connectives that carry no topic, dropped from every query: "harga and ongkir"
# must not match every English fact, and a query of nothing but them finds nothing. Every
# term is quoted, so none of them could be an FTS5 operator anyway; `near` is not here, as
# it is also a real word ("Near Mart").
_CONNECTIVE_WORDS = frozenset({"and", "or", "not"})
_WORD = re.compile(r"[^\W_]+", re.UNICODE)
_CLAUSE_BOUNDARY_RE = re.compile(r"[,.;:!?()\n]+")
_FIRST_PERSON_QUERY_RE = re.compile(
    r"\b(?:i|i'm|i've|i'd|my|me|mine|aku|saya|punyaku|milikku)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class FactHit:
    id: str
    text: str
    tier: str
    source: dict[str, Any]
    date: str
    status: str
    entities: list[str]
    keywords: list[str]
    score: float
    category: str = "fact"
    pinned: bool = False
    basis: str = "stated"
    derived_from: tuple[str, ...] = ()
    sources_changed: bool = False
    slot: str | None = None
    # Set when this hit stands in for a superseded fact that matched the query: the id of that
    # older fact. The hit itself is the live end of its `superseded_by` chain.
    replaces: str | None = None
    abstract: str = ""


@dataclass(frozen=True)
class NoteHit:
    id: int
    path: str
    heading: str
    text: str


@dataclass(frozen=True)
class SignalDetail:
    """One ranking signal's contribution to a hit (see `RecallExplain`)."""

    rank: int | None
    raw_score: float
    weight: float
    rrf_delta: float


@dataclass(frozen=True)
class RecallExplain:
    """Why one hit ranked where it did, for `recall(..., explain=True)` only."""

    fact_id: str
    final_score: float
    signals: dict[str, SignalDetail]
    coverage_bonus: float
    role_boost: float
    freshness_factor: float
    overdue_factor: float
    usage_factor: float
    conflict_reordered: bool
    feedback_factor: float = 1.0


@dataclass(frozen=True)
class RecallResult:
    facts: list[FactHit] = field(default_factory=lambda: [])
    notes: list[NoteHit] = field(default_factory=lambda: [])
    related: list[FactHit] = field(default_factory=lambda: [])
    explanations: dict[str, RecallExplain] = field(default_factory=dict)
    dropped: dict[str, str] = field(default_factory=dict)
    query_date_window: tuple[str, str] | None = None


def is_valid_sql(alias: str = "", *, as_of_mode: bool = False) -> str:
    """The validity filter. Bind `:now` to `timeutil.iso(timeutil.now())` (or `as_of`).

    When `as_of_mode` is True (time-travel query), facts that were valid at `:now` are included
    even if they were superseded at a later timestamp. A retracted fact is not: it was
    withdrawn as never true, so it was not valid at any time.
    """
    p = f"{alias}." if alias else ""
    if as_of_mode:
        return (
            f"({p}valid_from <= :now AND ({p}valid_to IS NULL OR {p}valid_to > :now) "
            f"AND {p}retracted_at IS NULL)"
        )
    return (
        f"({p}valid_from <= :now AND ({p}valid_to IS NULL OR {p}valid_to > :now) "
        f"AND {p}superseded_by IS NULL AND {p}retracted_at IS NULL)"
    )


def _only_superseded_sql(alias: str = "f") -> str:
    """Facts closed only by a later version (never retracted ones: those were never true).

    A superseded fact can match a query its replacement does not, because a correction is
    often worded differently. These rows are looked up apart from the live candidates (see
    `_admit_superseded`), so they can never crowd a live fact out of a candidate list.
    """
    p = f"{alias}."
    return f"({p}valid_from <= :now AND {p}superseded_by IS NOT NULL AND {p}retracted_at IS NULL)"


def _has_superseded(ctx: Context) -> bool:
    """True when any visible fact is superseded (cached per DB change marker)."""
    conns = tuple(ctx.connections())
    key = (
        tuple(id(conn) for conn in conns),
        tuple(_change_marker(conn) for conn in conns),
        ctx.scope.agent,
    )
    with _cache_lock:
        cached = _has_superseded_cache.get(key)
        if cached is not None and all(a is b for a, b in zip(cached[0], conns, strict=True)):
            _has_superseded_cache.move_to_end(key)
            return cached[1]
    found = False
    for conn in conns:
        row = conn.execute(
            "SELECT 1 FROM facts f WHERE f.superseded_by IS NOT NULL AND f.retracted_at IS NULL "
            f"AND {ctx.visible_sql(conn, alias='f')} LIMIT 1",
            ctx.params,
        ).fetchone()
        if row is not None:
            found = True
            break
    with _cache_lock:
        _has_superseded_cache[key] = (conns, found)
        _has_superseded_cache.move_to_end(key)
        while len(_has_superseded_cache) > _GENERIC_CACHE_MAX:
            _has_superseded_cache.popitem(last=False)
    return found


def _cached_aliases(ctx: Context) -> tuple[tuple[str, str], ...]:
    """Cached `(term, canonical)` rows from `ctx.business.aliases`, invalidated on DB writes."""
    conn = ctx.business
    marker = _change_marker(conn)
    with _cache_lock:
        cached = _aliases_cache.get(id(conn))
        if cached is not None and cached[0] is conn and cached[1] == marker:
            _aliases_cache.move_to_end(id(conn))
            return cached[2]
    rows = conn.execute("SELECT term, canonical FROM aliases").fetchall()
    pairs = tuple((str(r["term"]), str(r["canonical"])) for r in rows)
    with _cache_lock:
        _aliases_cache[id(conn)] = (conn, marker, pairs)
        _aliases_cache.move_to_end(id(conn))
        while len(_aliases_cache) > _GENERIC_CACHE_MAX:
            _aliases_cache.popitem(last=False)
    return pairs


def _now() -> str:
    return timeutil.iso(timeutil.now())


def _tokens(*texts: str) -> list[str]:
    """Distinct word tokens, in order, without connective words, capped in number."""
    seen: set[str] = set()
    found: list[str] = []
    for text in texts:
        # NFC first: a decomposed accent (`e` + U+0301) is a combining mark, which is not a
        # word character, so the word would split there and find nothing.
        for word in _WORD.findall(unicodedata.normalize("NFC", text)):
            key = word.casefold()
            if key in seen or key in _CONNECTIVE_WORDS:
                continue
            seen.add(key)
            found.append(word)
            if len(found) >= MAX_QUERY_TOKENS:
                return found
    return found


def _qualifier_phrases(query: str) -> list[str]:
    """Two-word phrases from a one-character word and the word just before it in `query`.

    "ongkir toko b" gives `toko b`. A single letter or digit is no search term on its own (it
    would match far too much), but after a word it is what tells "toko b" from "toko a". The
    pairs come from the query text in order, so a repeated word is not lost. The word before
    must be a real word: not a stopword or connective, and not itself one character.
    """
    norm = unicodedata.normalize("NFC", query)
    matches = list(_WORD.finditer(norm))
    found: list[str] = []
    for prev_m, cur_m in pairwise(matches):
        before = prev_m.group(0)
        word = cur_m.group(0)
        head = before.casefold()
        if len(word) != 1 or len(before) <= 1 or head in STOPWORDS or head in _CONNECTIVE_WORDS:
            continue
        # Skip apostrophe possessives/contractions (`Melanie's`, `don't`, `I'm`) and the
        # English first-person pronoun `I` (`amount I paid`), while keeping qualifiers like
        # `toko a`, `toko b`, `gudang 2`.
        between = norm[prev_m.end() : cur_m.start()]
        if "'" in between or "\u2019" in between:
            continue
        if word == "I":
            continue
        phrase = f"{before} {word}"
        if phrase not in found:
            found.append(phrase)
    return found[:MAX_QUERY_TOKENS]


def _bigram_phrases(query: str) -> list[str]:
    """Adjacent content-word bigrams inside contiguous clauses, in order."""
    found: list[str] = []
    seen: set[str] = set()
    for clause in _CLAUSE_BOUNDARY_RE.split(unicodedata.normalize("NFC", query or "")):
        words = _WORD.findall(clause)
        for first, second in pairwise(words):
            a_cf = first.casefold()
            b_cf = second.casefold()
            if (
                len(first) < 2
                or len(second) < 2
                or a_cf in STOPWORDS
                or b_cf in STOPWORDS
                or a_cf in _CONNECTIVE_WORDS
                or b_cf in _CONNECTIVE_WORDS
            ):
                continue
            phrase = f"{first} {second}"
            key = phrase.casefold()
            if key not in seen:
                seen.add(key)
                found.append(phrase)
                if len(found) >= MAX_QUERY_TOKENS:
                    return found
    return found


def _is_proper_noun_token(tok: str, idx: int) -> bool:
    """True when `tok` carries proper-noun or identifier casing/shape cues."""
    if len(tok) < 2:
        return False
    if idx > 0 and tok[0].isupper():
        return True
    if tok.isupper() and any(ch.isalpha() for ch in tok):
        return True
    if any(ch.isupper() for ch in tok[1:]):
        return True
    return "_" in tok or "-" in tok or "." in tok


def _is_first_person_user_query(query: str) -> bool:
    return bool(_FIRST_PERSON_QUERY_RE.search(query or ""))


def _fact_dates_for_pool(pool: Mapping[str, _Candidate]) -> dict[str, list[tuple[str, str]]]:
    """Batch-load extracted calendar dates (`fact_dates`) for facts currently in `pool`."""
    if not pool:
        return {}
    by_conn: dict[int, tuple[sqlite3.Connection, list[tuple[str, int]]]] = {}
    for fid, cand in pool.items():
        seq = cand.row["seq"] if "seq" in set(cand.row.keys()) else None
        if seq is not None:
            by_conn.setdefault(id(cand.conn), (cand.conn, []))[1].append((fid, int(seq)))
    out: dict[str, list[tuple[str, str]]] = {}
    for conn, items in by_conn.values():
        seq_to_fid = {seq: fid for fid, seq in items}
        seqs = list(seq_to_fid)
        for start in range(0, len(seqs), 250):
            chunk = seqs[start : start + 250]
            marks = ",".join("?" for _ in chunk)
            rows = conn.execute(
                f"SELECT fact_seq, d_start, d_end FROM fact_dates WHERE fact_seq IN ({marks})",
                chunk,
            ).fetchall()
            for row in rows:
                fid = seq_to_fid.get(int(row["fact_seq"]))
                if fid is not None:
                    out.setdefault(fid, []).append((str(row["d_start"]), str(row["d_end"])))
    return out


def _expansions(tokens: Sequence[str]) -> list[str]:
    """Extra query terms: Indonesian + English morphological roots/siblings, capped in number."""
    have = {t.casefold() for t in tokens}
    extra: list[str] = []
    for token in tokens:
        for root in (*stem_id.candidates(token), *stem_en.candidates(token)):
            if root not in have:
                have.add(root)
                extra.append(root)
                if len(extra) >= MAX_EXPANDED_TOKENS:
                    return extra
    return extra


def _tri_expansions(tokens: Sequence[str]) -> list[str]:
    """Longer (`>= 4` chars) roots for trigram expansion, avoiding short-token trigram noise."""
    have = {t.casefold() for t in tokens}
    extra: list[str] = []
    for token in tokens:
        for root in (*stem_id.candidates(token), *stem_en.tri_candidates(token)):
            if root not in have:
                have.add(root)
                extra.append(root)
                if len(extra) >= MAX_EXPANDED_TOKENS:
                    return extra
    return extra


def _match(tokens: Sequence[str]) -> str:
    # Every token is quoted (see `_quoted`), so user text can never be an FTS5 syntax error.
    return " OR ".join(_quoted(t) for t in tokens)


def _fold(text: str) -> str:
    """`text` casefolded and without diacritics, as the word index compares words.

    The word index is built with `remove_diacritics 2`, so `cafe` finds `Café`. Every check
    made in Python on what that index found (query-term coverage, entity names) folds the
    same way, or it would throw away the hit the index just returned.
    """
    low = text.casefold()
    if low.isascii():
        return low
    decomposed = unicodedata.normalize("NFD", low)
    return unicodedata.normalize(
        "NFC", "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    )


def _json_list(raw: str) -> list[str]:
    value: Any = json.loads(raw)
    return [str(v) for v in value] if isinstance(value, list) else []


def _json_dict(raw: str) -> dict[str, Any]:
    value: Any = json.loads(raw)
    return value if isinstance(value, dict) else {}


def status_of(
    ctx: Context,
    fact_row: Mapping[str, Any] | sqlite3.Row,
    *,
    open_conflicts: set[str] | None = None,
    misleading_ids: set[str] | None = None,
) -> str:
    """`valid`, `check first`, `possible conflict` (both joined with a comma),
    or for a closed fact `retracted` / `superseded` / `expired`.

    `retracted` is a fact withdrawn as never true (`facts.retract`); its reason is shown by
    `history`, not here. `open_conflicts`, from `open_conflict_ids`, answers the conflict
    question for many rows at once; without it each row asks the database itself.
    """
    row: Any = fact_row
    now = _now()
    keys = row.keys()  # a sqlite3.Row: `in` on the row itself would test its values
    if "retracted_at" in keys and row["retracted_at"] is not None:
        return "retracted"
    if row["superseded_by"] is not None:
        return "superseded"
    if row["valid_to"] is not None and row["valid_to"] <= now:
        return "expired"
    parts: list[str] = []
    review = row["review_after"]
    overdue = row["kind"] == "volatile" and review is not None and review < now
    sources_changed = "sources_changed_at" in keys and row["sources_changed_at"] is not None
    flagged_misleading = (
        row["id"] in misleading_ids
        if misleading_ids is not None
        else feedback_for_fact(ctx, str(row["id"]), reference=timeutil.parse(now)).needs_check
    )
    cat = str(row["category"]) if "category" in keys and row["category"] else "fact"
    pinned = bool(row["pinned"]) if "pinned" in keys else False
    low_confidence = (
        "confidence" in keys
        and row["confidence"] is not None
        and float(row["confidence"]) < CONFIDENCE_CHECK_FIRST
        and cat not in ("rule", "procedure")
        and not pinned
    )
    if (
        overdue
        or row["pending_proposal"]
        or sources_changed
        or flagged_misleading
        or low_confidence
    ):
        parts.append("check first")
    # An open fact is live, so it is in `open_conflicts` exactly when its partner is too.
    in_conflict = (
        row["id"] in open_conflicts
        if open_conflicts is not None
        else _in_open_conflict(ctx, row["id"])
    )
    if in_conflict:
        parts.append("possible conflict")
    return ", ".join(parts) if parts else "valid"


def _in_open_conflict(ctx: Context, fact_id: str) -> bool:
    """An unresolved pair counts only while the other fact is still valid and visible."""
    now = _now()
    rows = ctx.business.execute(
        "SELECT CASE WHEN fact_a = :id THEN fact_b ELSE fact_a END AS other FROM conflicts "
        "WHERE resolved_at IS NULL AND (fact_a = :id OR fact_b = :id)",
        {"id": fact_id},
    ).fetchall()
    for r in rows:
        for conn in ctx.connections():
            hit = conn.execute(
                f"SELECT 1 FROM facts WHERE id = :other AND {is_valid_sql()} "
                f"AND {ctx.visible_sql(conn)}",
                {"other": r["other"], "now": now, **ctx.params},
            ).fetchone()
            if hit is not None:
                return True
    return False


@dataclass
class _Candidate:
    row: sqlite3.Row
    conn: sqlite3.Connection
    score: float = 0.0


# Scopes in tie-break order, narrowest first.
_TIER_ORDER = {"agent": 0, "business": 1, "global": 2}


def _write_order(row: sqlite3.Row) -> tuple[int, int]:
    """Tie-break for equal facts stamped in the same second (`valid_from` holds whole
    seconds, and a frozen clock stamps every fact alike): the narrower scope first, then
    the later write within its own file. A fact id is random, so ending on the id alone
    made equal facts swap places from one run to the next."""
    keys = set(row.keys())
    tier = _TIER_ORDER.get(row["tier"], len(_TIER_ORDER)) if "tier" in keys else len(_TIER_ORDER)
    seq = -int(row["seq"]) if "seq" in keys and row["seq"] is not None else 0
    return tier, seq


def _fact_matches(
    ctx: Context,
    conn: sqlite3.Connection,
    table: str,
    match: str,
    validity: str,
    time_param: str,
    category: str | None = None,
    *,
    limit: int = CANDIDATES_PER_SIGNAL,
    window: DateWindow | None = None,
) -> list[sqlite3.Row]:
    # The category is part of the query, not a filter on its results: the results are cut
    # at CANDIDATES_PER_SIGNAL, and a rule ranked below that many facts would be lost.
    in_category = " AND f.category = :category" if category is not None else ""
    # With `between` the window is part of the query too, so an in-window fact ranked below
    # the global top candidates is still found.
    in_window = f" AND {_IN_WINDOW_SQL}" if window is not None else ""
    sql = (
        f"SELECT f.*, bm25({table}, {_FACT_WEIGHTS}) AS bm FROM {table} "
        f"JOIN facts f ON f.seq = {table}.rowid "
        f"WHERE {table} MATCH :q AND {validity} AND {ctx.visible_sql(conn, alias='f')}"
        f"{in_category}{in_window} ORDER BY bm LIMIT :lim"
    )
    params: dict[str, Any] = {"q": match, "now": time_param, "lim": limit}
    if window is not None:
        params.update(
            w_start=window.start,
            w_end=window.end,
            d_start=window.start_date,
            d_end=window.end_date,
        )
    if category is not None:
        params["category"] = category
    params.update(ctx.params)
    return conn.execute(sql, params).fetchall()


def _bm25_scores(
    ctx: Context,
    table: str,
    match: str,
    validity: str,
    time_param: str,
    pool: dict[str, _Candidate],
    strength: dict[str, float] | None = None,
    category: str | None = None,
    *,
    limit: int = CANDIDATES_PER_SIGNAL,
    window: DateWindow | None = None,
    tops: dict[int, float] | None = None,
) -> dict[str, float]:
    """How well every candidate of one index matches, from both files. Fills `pool`.

    The value is each hit's BM25 as a share of the best hit of the same index in the same
    file (1.0 for that best hit; higher is better). A raw BM25 value depends on the index,
    the column weights and the size of the file, so only this share is comparable between
    the business file and the global one: in a global file of a few facts every term is
    common, its inverse document frequency is clamped to almost nothing, and a raw value
    would put its best match below every hit of the business file. `strength`, when given,
    receives the same share for the tail filter.
    """
    scores: dict[str, float] = {}
    for conn in ctx.connections():
        rows = _fact_matches(
            ctx, conn, table, match, validity, time_param, category, limit=limit, window=window
        )
        top = max((abs(float(row["bm"])) for row in rows), default=0.0)
        if tops is not None:
            tops[id(conn)] = top
        for row in rows:
            pool.setdefault(row["id"], _Candidate(row, conn))
            share = abs(float(row["bm"])) / top if top > 0.0 else 1.0
            scores[row["id"]] = share
            if strength is not None:
                strength[row["id"]] = max(strength.get(row["id"], 0.0), share)
    return scores


def _escape_like(pattern: str) -> str:
    """Escape LIKE wildcards (`%`, `_`, backslash) for an ESCAPE clause."""
    return pattern.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def _literal_scores(
    ctx: Context,
    query: str,
    validity: str,
    time_param: str,
    pool: dict[str, _Candidate],
    category: str | None = None,
    *,
    limit: int = CANDIDATES_PER_SIGNAL,
    window: DateWindow | None = None,
) -> dict[str, float]:
    """Exact substring hits over `facts.text` (case-insensitive), from both files.

    Runs only as a fallback for punctuation-heavy or code queries that FTS5
    tokenizes away (error codes, file paths). Visibility, validity, the
    category filter and the date window are in the SQL, so nothing the caller
    cannot see is ever returned. Scores are 1.0 for a hit (higher is better);
    the caller fuses them as one RRF signal with `LITERAL_WEIGHT`.
    """
    needle = (query or "").strip()
    if len(needle) < LITERAL_MIN_QUERY:
        return {}
    pattern = f"%{_escape_like(needle)}%"
    in_category = " AND f.category = :category" if category is not None else ""
    in_window = f" AND {_IN_WINDOW_SQL}" if window is not None else ""
    scores: dict[str, float] = {}
    for conn in ctx.connections():
        sql = (
            "SELECT f.* FROM facts f "
            "WHERE lower(f.text) LIKE lower(:patn) ESCAPE '\\' "
            f"AND {validity} AND {ctx.visible_sql(conn, alias='f')}"
            f"{in_category}{in_window} ORDER BY f.valid_from DESC, f.seq DESC LIMIT :lim"
        )
        params: dict[str, Any] = {"patn": pattern, "now": time_param, "lim": limit}
        if window is not None:
            params.update(
                w_start=window.start,
                w_end=window.end,
                d_start=window.start_date,
                d_end=window.end_date,
            )
        if category is not None:
            params["category"] = category
        params.update(ctx.params)
        for row in conn.execute(sql, params):
            fid = str(row["id"])
            # Exact full-query containment scores 1.0; other LIKE hits are the only
            # ones that reached us, so they are scored equally (the RRF rank then
            # falls back to recency within this signal).
            pool.setdefault(fid, _Candidate(row, conn))
            scores[fid] = 1.0
    return scores


def _entity_count(entities: list[str], query: str, *, exclude: frozenset[str] = frozenset()) -> int:
    lowered = _fold(query)
    count = 0
    for entity in entities:
        name = entity.casefold().strip()
        if not name or name in exclude:
            continue
        if re.search(rf"(?<!\w){re.escape(_fold(name))}(?!\w)", lowered):
            count += 1
    return count


def _competition_ranks(values: Mapping[str, float]) -> dict[str, int]:
    """Rank 1 for the highest value; equal values share a rank."""
    ordered = sorted(values.items(), key=lambda kv: -kv[1])
    ranks: dict[str, int] = {}
    previous: float | None = None
    rank = 0
    for position, (key, value) in enumerate(ordered, start=1):
        if value != previous:
            rank = position
            previous = value
        ranks[key] = rank
    return ranks


def _derived_source_ids_batch(ctx: Context, fact_ids: Sequence[str]) -> dict[str, tuple[str, ...]]:
    """Batch-load visible `derived_from` source ids for all `fact_ids` in 1+N_db queries."""
    ids = list(dict.fromkeys(fact_ids))
    if not ids:
        return {}
    rows = ctx.business.execute(
        "SELECT src_id, dst_id FROM edges "
        "WHERE src_id IN (SELECT value FROM json_each(:ids)) AND relation = 'derived_from' "
        "ORDER BY id ASC",
        {"ids": json.dumps(ids)},
    ).fetchall()
    if not rows:
        return {}
    all_dsts = list(dict.fromkeys(str(r["dst_id"]) for r in rows))
    visible: set[str] = set()
    dst_payload = json.dumps(all_dsts)
    for conn in ctx.connections():
        visible.update(
            str(r["id"])
            for r in conn.execute(
                "SELECT id FROM facts WHERE id IN (SELECT value FROM json_each(:ids)) "
                f"AND {ctx.visible_sql(conn)}",
                {"ids": dst_payload, **ctx.params},
            )
        )
    grouped: dict[str, list[str]] = {}
    for edge in rows:
        dst_id = str(edge["dst_id"])
        if dst_id in visible:
            grouped.setdefault(str(edge["src_id"]), []).append(dst_id)
    return {fid: tuple(dsts) for fid, dsts in grouped.items()}


def _derived_source_ids(ctx: Context, fact_id: str) -> tuple[str, ...]:
    """Visible `derived_from` source ids for `fact_id`."""
    return _derived_source_ids_batch(ctx, [fact_id]).get(fact_id, ())


def _derive_abstract(text: str) -> str:
    """Heuristic L0 abstract (first sentence, <=140 chars), matching `facts.create`."""
    flat = " ".join(text.split())
    return flat.split(". ", 1)[0][:140] if flat else ""


def _hit(
    ctx: Context,
    cand: _Candidate,
    *,
    as_of: str | None = None,
    open_conflicts: set[str] | None = None,
    misleading_ids: set[str] | None = None,
    replaces: str | None = None,
    derived_by_id: Mapping[str, tuple[str, ...]] | None = None,
) -> FactHit:
    row = cand.row
    source = _json_dict(row["source"])
    keys = row.keys()
    category = str(row["category"]) if "category" in keys and row["category"] else "fact"
    pinned = bool(row["pinned"]) if "pinned" in keys else False
    basis = str(row["basis"]) if "basis" in keys and row["basis"] else "stated"
    sources_changed = bool("sources_changed_at" in keys and row["sources_changed_at"] is not None)
    slot = str(row["slot"]) if "slot" in keys and row["slot"] else None
    raw_abstract = str(row["abstract"]) if "abstract" in keys and row["abstract"] else ""
    abstract = raw_abstract if raw_abstract.strip() else _derive_abstract(str(row["text"]))
    if basis == "inferred":
        derived_from = (
            derived_by_id.get(str(row["id"]), ())
            if derived_by_id is not None
            else _derived_source_ids(ctx, str(row["id"]))
        )
    else:
        derived_from = ()
    status = (
        "valid (as of)"
        if as_of is not None
        else status_of(ctx, row, open_conflicts=open_conflicts, misleading_ids=misleading_ids)
    )
    return FactHit(
        id=row["id"],
        text=row["text"],
        tier=row["tier"],
        source=source,
        date=str(source.get("date") or row["valid_from"][:10]),
        status=status,
        entities=_json_list(row["entities"]),
        keywords=_json_list(row["keywords"]),
        score=cand.score,
        category=category,
        pinned=pinned,
        basis=basis,
        derived_from=derived_from,
        sources_changed=sources_changed,
        slot=slot,
        replaces=replaces,
        abstract=abstract,
    )


def _exec_touch_sql(conn: sqlite3.Connection, ids: Sequence[str], now: str) -> None:
    """Bump `use_count`, `last_used`, and `last_accessed_at` (failing open on pre-0020 DBs)."""
    try:
        conn.executemany(
            "UPDATE facts SET use_count = use_count + 1, last_used = ?, last_accessed_at = ? "
            "WHERE id = ?",
            [(now, now, fid) for fid in ids],
        )
    except sqlite3.OperationalError as exc:
        msg = str(exc).lower()
        if "last_accessed_at" not in msg and "no such column" not in msg:
            raise
        conn.executemany(
            "UPDATE facts SET use_count = use_count + 1, last_used = ? WHERE id = ?",
            [(now, fid) for fid in ids],
        )


def touch_facts(ctx: Context, fact_ids: Sequence[str]) -> None:
    """Increment `use_count` and update `last_used` / `last_accessed_at` for visible fact ids.

    No-op in read-only mode or when `fact_ids` is empty. Best effort on busy files.
    """
    if ctx.scope.read_only or not fact_ids:
        return
    ids = list(dict.fromkeys(fact_ids))
    now = _now()
    for conn in ctx.connections():
        saved = int(conn.execute("PRAGMA busy_timeout").fetchone()[0])
        conn.execute(f"PRAGMA busy_timeout = {TOUCH_BUSY_TIMEOUT_MS}")
        try:
            before = conn.total_changes
            with transaction(conn):
                _exec_touch_sql(conn, ids, now)
            _note_usage_writes(conn, conn.total_changes - before)
        except sqlite3.OperationalError:
            continue
        finally:
            conn.execute(f"PRAGMA busy_timeout = {saved}")


def _record_miss(ctx: Context, query: str, *, reference: datetime) -> None:
    """Record a zero-result query's redacted content words (opt-in `[stats] record_misses`)."""
    redacted = redact(query or "")
    has_marker = MARKER in redacted
    # Strip the literal marker before tokenizing so we re-attach it verbatim.
    clean_for_tokens = redacted.replace(MARKER, " ") if has_marker else redacted
    raw_toks = _tokens(clean_for_tokens)
    words: list[str] = []
    seen: set[str] = set()
    for tok in raw_toks:
        cf = tok.casefold()
        if cf in STOPWORDS or cf in seen:
            continue
        seen.add(cf)
        words.append(cf)
    if has_marker:
        words.append(MARKER)
    if not words:
        return
    words_str = " ".join(words)[:400]
    key = hashlib.sha256(" ".join(sorted(words)).encode("utf-8")).hexdigest()[:32]
    now = timeutil.iso(reference)
    cutoff = timeutil.iso(reference - timedelta(days=RECALL_MISS_RETENTION_DAYS))
    conn = ctx.business
    saved = int(conn.execute("PRAGMA busy_timeout").fetchone()[0])
    conn.execute(f"PRAGMA busy_timeout = {TOUCH_BUSY_TIMEOUT_MS}")
    try:
        with transaction(conn):
            conn.execute("DELETE FROM recall_misses WHERE last_at < ?", (cutoff,))
            conn.execute(
                "INSERT INTO recall_misses (key, words, n, first_at, last_at) "
                "VALUES (?, ?, 1, ?, ?) "
                "ON CONFLICT(key) DO UPDATE SET n = n + 1, last_at = excluded.last_at",
                (key, words_str, now, now),
            )
            count = int(conn.execute("SELECT count(*) FROM recall_misses").fetchone()[0])
            if count > MAX_RECALL_MISS_ROWS:
                conn.execute(
                    "DELETE FROM recall_misses WHERE key IN ("
                    "  SELECT key FROM recall_misses ORDER BY last_at ASC, key ASC LIMIT ?"
                    ")",
                    (count - MAX_RECALL_MISS_ROWS,),
                )
    except sqlite3.OperationalError:
        return
    finally:
        conn.execute(f"PRAGMA busy_timeout = {saved}")


def _touch(hits: list[FactHit], pool: dict[str, _Candidate]) -> None:
    """Count the returned facts as used. Best effort: a busy file skips the count.

    The answer is already found when this runs, so a file another process holds locked
    must not turn it into an error, nor make the caller wait the full busy timeout for a
    usage counter. The wait is cut to `TOUCH_BUSY_TIMEOUT_MS` and a lock error is ignored.
    """
    now = _now()
    by_conn: dict[int, tuple[sqlite3.Connection, list[str]]] = {}
    for hit in hits:
        conn = pool[hit.id].conn
        by_conn.setdefault(id(conn), (conn, []))[1].append(hit.id)
    for conn, ids in by_conn.values():
        before = conn.total_changes
        if conn.in_transaction:  # the caller's transaction already holds the lock
            _exec_touch_sql(conn, ids, now)
            _note_usage_writes(conn, conn.total_changes - before)
            continue
        saved = int(conn.execute("PRAGMA busy_timeout").fetchone()[0])
        conn.execute(f"PRAGMA busy_timeout = {TOUCH_BUSY_TIMEOUT_MS}")
        try:
            with transaction(conn):
                _exec_touch_sql(conn, ids, now)
        except sqlite3.OperationalError:
            continue
        finally:
            conn.execute(f"PRAGMA busy_timeout = {saved}")
        _note_usage_writes(conn, conn.total_changes - before)


def _valid_fact_count(
    ctx: Context, validity_sql: str | None = None, time_param: str | None = None
) -> int:
    """How many visible facts the search runs over: valid now, or at `time_param` by
    `validity_sql` (written for the alias `f`) for a point-in-time or closed-fact recall."""
    where = validity_sql if validity_sql is not None else is_valid_sql("f")
    when = time_param if time_param is not None else _now()
    total = 0
    for conn in ctx.connections():
        total += int(
            conn.execute(
                f"SELECT count(*) FROM facts f WHERE {where} "
                f"AND {ctx.visible_sql(conn, alias='f')}",
                {"now": when, **ctx.params},
            ).fetchone()[0]
        )
    return total


def _freshness_factor(row: sqlite3.Row, reference: datetime) -> float:
    """Score multiplier between 1 - RECENCY_BOOST/2 and 1 + RECENCY_BOOST/2 (stable: 1)."""
    if row["kind"] != "volatile":
        return 1.0
    try:
        written = timeutil.parse(str(row["valid_from"]))
    except ValidationError:
        return 1.0
    age_days = max(0.0, (reference - written).total_seconds() / 86400.0)
    freshness = 0.5 ** (age_days / RECENCY_HALF_LIFE_DAYS)
    return 1.0 + RECENCY_BOOST * (freshness - 0.5)


def _usage_factor(row: sqlite3.Row, reference: datetime) -> float:
    """Score multiplier between 1 and 1 + USAGE_BOOST (see the constants). Never used: 1."""
    count = int(row["use_count"] or 0)
    last_used = row["last_used"]
    if count <= 0 or not last_used:
        return 1.0
    try:
        used = timeutil.parse(str(last_used))
    except ValidationError:
        return 1.0
    idle_days = max(0.0, (reference - used).total_seconds() / 86400.0)
    often = 1.0 - 0.5 ** (count / USAGE_COUNT_SATURATION)
    recent = 0.5 ** (idle_days / USAGE_HALF_LIFE_DAYS)
    return 1.0 + USAGE_BOOST * often * recent


def _open_conflict_ids(ctx: Context) -> set[str]:
    """Every fact whose status would say `possible conflict`, found in one pass.

    The rule of `_in_open_conflict`: an unresolved pair counts for a fact only while the
    other fact of the pair is still valid and visible to the caller. Pairs live in the
    business file; the facts they name may be in either file.
    """
    biz = ctx.business
    marker = _change_marker(biz)
    with _cache_lock:
        cached_pairs = _open_conflicts_pairs_cache.get(id(biz))
        if cached_pairs is not None and cached_pairs[0] is biz and cached_pairs[1] == marker:
            _open_conflicts_pairs_cache.move_to_end(id(biz))
            pairs = cached_pairs[2]
        else:
            pairs = None
    if pairs is None:
        pairs = tuple(
            (str(row["fact_a"]), str(row["fact_b"]))
            for row in biz.execute("SELECT fact_a, fact_b FROM conflicts WHERE resolved_at IS NULL")
        )
        with _cache_lock:
            _open_conflicts_pairs_cache[id(biz)] = (biz, marker, pairs)
            _open_conflicts_pairs_cache.move_to_end(id(biz))
            while len(_open_conflicts_pairs_cache) > _GENERIC_CACHE_MAX:
                _open_conflicts_pairs_cache.popitem(last=False)
    if not pairs:
        return set()
    named = json.dumps(sorted({fact_id for pair in pairs for fact_id in pair}))
    live: set[str] = set()
    for conn in ctx.connections():
        live.update(
            str(row["id"])
            for row in conn.execute(
                "SELECT id FROM facts WHERE id IN (SELECT value FROM json_each(:ids)) "
                f"AND {is_valid_sql()} AND {ctx.visible_sql(conn)}",
                {"ids": named, "now": _now(), **ctx.params},
            )
        )
    # Both must be live: a fact the caller cannot see is never named, not even here.
    return {fact_id for pair in pairs if live.issuperset(pair) for fact_id in pair}


open_conflict_ids = _open_conflict_ids


def _row_blob(row: sqlite3.Row) -> str:
    ents = " ".join(_json_list(row["entities"]))
    kws = " ".join(_json_list(row["keywords"]))
    return _fold(f"{row['text']} {ents} {kws}")


def _term_coverage(
    blob: str,
    terms: Sequence[str],
    extra: Sequence[str],
    *,
    words: set[str] | None = None,
) -> tuple[int, int, set[int]]:
    """Return `(exact_hits, root_only_hits, matched_indices)` for `terms` against `blob`.

    `blob` is folded with `_fold`; so is each term here, as the word index folds both.
    """
    if words is None:
        words = {w.casefold() for w in _WORD.findall(blob)}
    exact_hits = 0
    root_hits = 0
    matched: set[int] = set()
    for idx, tok in enumerate(terms):
        low = _fold(tok)
        if low in words or (len(low) >= MIN_TRIGRAM_LENGTH and low in blob):
            exact_hits += 1
            matched.add(idx)
            continue
        for root in (*stem_id.candidates(low), *stem_en.candidates(low)):
            if root in words or (len(root) >= 4 and root in blob):
                root_hits += 1
                matched.add(idx)
                break
    if exact_hits == 0 and root_hits == 0 and extra:
        for root in extra:
            if root in words or (len(root) >= MIN_TRIGRAM_LENGTH and root in blob):
                root_hits += 1
                break
    return exact_hits, root_hits, matched


def _matched_term_count(
    blob: str,
    terms: Sequence[str],
    extra: Sequence[str],
    *,
    words: set[str] | None = None,
) -> int:
    """Count distinct query tokens matched in `blob` (exact word or trigram/root substring)."""
    exact_hits, root_hits, _ = _term_coverage(blob, terms, extra, words=words)
    return exact_hits + root_hits


def _neighbor_map(ctx: Context, fact_ids: Sequence[str]) -> dict[str, list[str]]:
    """The facts linked to each of `fact_ids` in either direction, in the order they were
    linked. One query for all of them."""
    found: dict[str, list[str]] = {fact_id: [] for fact_id in fact_ids}
    if not found:
        return found
    rows = ctx.business.execute(
        "SELECT src_id, dst_id FROM edges "
        "WHERE src_id IN (SELECT value FROM json_each(:ids)) "
        "OR dst_id IN (SELECT value FROM json_each(:ids)) ORDER BY id ASC",
        {"ids": json.dumps(list(found))},
    ).fetchall()
    for row in rows:
        src, dst = str(row["src_id"]), str(row["dst_id"])
        if src in found:
            found[src].append(dst)
        if dst in found and dst != src:
            found[dst].append(src)
    return found


# Facts looked up per query while walking links: enough to fill MAX_RELATED many times
# over, few enough that a fact linked to thousands is not read in full for three of them.
_RELATED_LOOKUP_CHUNK = 64


def _rows_by_id(
    ctx: Context, fact_ids: Sequence[str], validity_sql: str, time_param: str
) -> dict[str, tuple[sqlite3.Connection, sqlite3.Row]]:
    """The valid visible rows among `fact_ids`, from either file (the business file first)."""
    found: dict[str, tuple[sqlite3.Connection, sqlite3.Row]] = {}
    ids = json.dumps(list(fact_ids))
    for conn in ctx.connections():
        for row in conn.execute(
            "SELECT f.* FROM facts f WHERE f.id IN (SELECT value FROM json_each(:ids)) "
            f"AND {validity_sql} AND {ctx.visible_sql(conn, alias='f')}",
            {"ids": ids, "now": time_param, **ctx.params},
        ):
            found.setdefault(str(row["id"]), (conn, row))
    return found


def _related_hits(
    ctx: Context,
    hits: Sequence[FactHit],
    validity_sql: str,
    time_param: str,
    *,
    as_of: str | None = None,
    limit: int = MAX_RELATED,
    open_conflicts: set[str] | None = None,
    reference: datetime | None = None,
) -> list[FactHit]:
    """Valid visible facts linked to the top `hits`, up to `MAX_HOPS` links away.

    Breadth first: every direct neighbour comes before anything behind it, so a second hop
    is shown only in the room the first hop leaves under `limit`. A fact that is closed, or
    that the caller cannot see, is not shown and is not walked through either: nothing is
    reached by way of a fact one may not read. Links and facts are read a hop (or a chunk
    of one) at a time, not one query per link.
    """
    if not hits or limit <= 0:
        return []
    seen = {h.id for h in hits}
    collected: list[tuple[sqlite3.Connection, sqlite3.Row]] = []
    frontier = [h.id for h in hits]
    for _hop in range(MAX_HOPS):
        neighbors = _neighbor_map(ctx, frontier)
        wanted: list[str] = []
        for fact_id in frontier:
            for other in neighbors.get(fact_id, []):
                if other not in seen:
                    seen.add(other)
                    wanted.append(other)
        reached: list[str] = []
        for start in range(0, len(wanted), _RELATED_LOOKUP_CHUNK):
            chunk = wanted[start : start + _RELATED_LOOKUP_CHUNK]
            rows = _rows_by_id(ctx, chunk, validity_sql, time_param)
            for other in chunk:
                found = rows.get(other)
                if found is None:
                    continue
                collected.append(found)
                reached.append(other)
                if len(collected) >= limit:
                    break
            if len(collected) >= limit:
                break
        if len(collected) >= limit:
            break
        frontier = reached
        if not frontier:
            break
    if not collected:
        return []
    rel_ids = [str(row["id"]) for _, row in collected]
    rel_misleading: set[str] | None = None
    if as_of is None:
        rel_misleading = {
            fid
            for fid, summary in feedback_for_facts(ctx, rel_ids, reference=reference).items()
            if summary.needs_check
        }
    inferred_ids = [
        str(row["id"])
        for _, row in collected
        if "basis" in set(row.keys()) and row["basis"] == "inferred"
    ]
    derived_by_id = _derived_source_ids_batch(ctx, inferred_ids) if inferred_ids else {}
    return [
        _hit(
            ctx,
            _Candidate(row, conn),
            as_of=as_of,
            open_conflicts=open_conflicts,
            misleading_ids=rel_misleading,
            derived_by_id=derived_by_id,
        )
        for conn, row in collected
    ]


_MENTION_OVERLAP_SQL = (
    "EXISTS (SELECT 1 FROM fact_dates fd "
    "WHERE fd.fact_seq = f.seq AND fd.d_start <= :d_end AND fd.d_end >= :d_start)"
)


_IN_WINDOW_SQL = (
    f"((f.valid_from >= :w_start AND f.valid_from <= :w_end) OR {_MENTION_OVERLAP_SQL})"
)


def _window_membership(pool: Mapping[str, _Candidate], window: DateWindow) -> dict[str, float]:
    """Exact window membership of every fact in `pool`: `{fact_id: date score}`.

    A fact is in the window when its `valid_from` lies in the UTC bounds or any `fact_dates`
    mention overlaps the calendar dates. Decided for exactly the ids given, so a window with
    more than CANDIDATES_PER_SIGNAL facts in it never loses one. The score prefers a date
    mention over the creation time, then recency across all connections (so
    `_competition_ranks` is deterministic across business and global files)."""
    by_conn: dict[int, tuple[sqlite3.Connection, list[str]]] = {}
    for fid, cand in pool.items():
        by_conn.setdefault(id(cand.conn), (cand.conn, []))[1].append(fid)
    matched: list[tuple[int, str, str]] = []
    for conn, ids in by_conn.values():
        rows = conn.execute(
            f"SELECT f.id, f.valid_from, {_MENTION_OVERLAP_SQL} AS mention_hit "
            "FROM facts f WHERE f.id IN (SELECT value FROM json_each(:ids)) "
            f"AND {_IN_WINDOW_SQL}",
            {
                "ids": json.dumps(ids),
                "w_start": window.start,
                "w_end": window.end,
                "d_start": window.start_date,
                "d_end": window.end_date,
            },
        ).fetchall()
        for row in rows:
            matched.append((int(row["mention_hit"]), str(row["valid_from"]), str(row["id"])))
    # Global order across all connections: mention_hit DESC, valid_from DESC, id ASC.
    matched.sort(key=lambda item: item[2])
    matched.sort(key=lambda item: item[1], reverse=True)
    matched.sort(key=lambda item: item[0], reverse=True)
    return {
        fid: 1_000_000.0 + (100_000.0 if mention_hit else 0.0) - float(idx)
        for idx, (mention_hit, _vf, fid) in enumerate(matched)
    }


def _date_window_matches(
    ctx: Context,
    window: DateWindow,
    validity_sql: str,
    time_param: str,
    category: str | None,
    *,
    limit: int = CANDIDATES_PER_SIGNAL,
) -> dict[str, tuple[sqlite3.Connection, sqlite3.Row, float]]:
    """Up to `limit` visible facts in `window`, newest first across all files: fills the
    pool of a purely temporal query. It is not the membership test (see `_window_membership`).

    Returns `{fact_id: (conn, row, score)}`."""
    cat_sql = " AND f.category = :category" if category is not None else ""
    combined: list[tuple[int, str, str, sqlite3.Connection, sqlite3.Row]] = []
    for conn in ctx.connections():
        where = ctx.visible_sql(conn, alias="f")
        params: dict[str, Any] = {
            **ctx.params,
            "now": time_param,
            "w_start": window.start,
            "w_end": window.end,
            "d_start": window.start_date,
            "d_end": window.end_date,
            "lim": limit,
        }
        if category is not None:
            params["category"] = category
        rows = conn.execute(
            f"SELECT f.*, {_MENTION_OVERLAP_SQL} AS mention_hit "
            f"FROM facts f WHERE {where} AND {validity_sql}{cat_sql} "
            f"AND {_IN_WINDOW_SQL} "
            "ORDER BY mention_hit DESC, f.valid_from DESC, f.id ASC LIMIT :lim",
            params,
        ).fetchall()
        for row in rows:
            combined.append(
                (int(row["mention_hit"]), str(row["valid_from"]), str(row["id"]), conn, row)
            )
    combined.sort(key=lambda item: item[2])
    combined.sort(key=lambda item: item[1], reverse=True)
    combined.sort(key=lambda item: item[0], reverse=True)
    found: dict[str, tuple[sqlite3.Connection, sqlite3.Row, float]] = {}
    for idx, (mention_hit, _vf, fid, conn, row) in enumerate(combined[:limit]):
        found[fid] = (
            conn,
            row,
            1_000_000.0 + (100_000.0 if mention_hit else 0.0) - float(idx),
        )
    return found


def _live_successors(
    ctx: Context, firsts: Mapping[str, str], now: str
) -> dict[str, tuple[sqlite3.Row, sqlite3.Connection]]:
    """For each superseded fact id, the live end of its `superseded_by` chain, if it has one.

    `firsts` maps a superseded id to the id that replaced it. A chain is followed level by
    level, one batched lookup per level (usually one in all), at most MAX_SUPERSEDE_CHAIN
    links deep. It ends without a successor when a link is missing or not visible to the
    caller (the same visibility rule as every other hit), is retracted (a retracted fact
    leads nowhere), loops back on itself, is too deep, or ends in a fact that is expired or
    not yet valid.
    """
    rows: dict[str, tuple[sqlite3.Row, sqlite3.Connection]] = {}
    absent: set[str] = set()
    frontier = dict(firsts)
    seen: dict[str, set[str]] = {old: {old} for old in firsts}
    found: dict[str, tuple[sqlite3.Row, sqlite3.Connection]] = {}
    for _ in range(MAX_SUPERSEDE_CHAIN):
        need = sorted({cur for cur in frontier.values() if cur not in rows and cur not in absent})
        for start in range(0, len(need), 500):
            chunk = need[start : start + 500]
            marks = ",".join(f":i{n}" for n in range(len(chunk)))
            params: dict[str, Any] = {f"i{n}": fid for n, fid in enumerate(chunk)}
            for conn in ctx.connections():
                for row in conn.execute(
                    f"SELECT * FROM facts WHERE id IN ({marks}) AND {ctx.visible_sql(conn)}",
                    {**params, **ctx.params},
                ):
                    rows.setdefault(str(row["id"]), (row, conn))
        absent.update(cur for cur in need if cur not in rows)
        onward: dict[str, str] = {}
        for old, cur in frontier.items():
            entry = rows.get(cur)
            if entry is None or cur in seen[old]:
                continue
            seen[old].add(cur)
            row = entry[0]
            if row["retracted_at"] is not None:
                continue
            if row["superseded_by"] is not None:
                onward[old] = str(row["superseded_by"])
            elif row["valid_from"] <= now and (row["valid_to"] is None or row["valid_to"] > now):
                found[old] = entry
        if not onward:
            break
        frontier = onward
    return found


def _admit_superseded(
    ctx: Context,
    pool: Mapping[str, _Candidate],
    sup_rows: Mapping[str, tuple[sqlite3.Row, sqlite3.Connection]],
    sup_signals: Mapping[str, Mapping[str, float]],
    *,
    now: str,
    category: str | None,
) -> tuple[list[str], dict[str, tuple[sqlite3.Row, sqlite3.Connection]]]:
    """Which superseded candidates may join the pool, and the live end of each one's chain.

    One batched chain lookup for all of them. A candidate is dropped when its chain has no
    live, visible end (or the end is outside the `category`), and when that end is already in
    `pool`: the successor matched on its own and keeps its own rank. Of several candidates
    with the same live end only the best stays (the highest share or similarity in any
    signal, then the id), so a successor adds at most one entry to the pool however many old
    versions matched.
    """
    ends = _live_successors(
        ctx, {fid: str(row["superseded_by"]) for fid, (row, _) in sup_rows.items()}, now
    )
    best: dict[str, tuple[float, str]] = {}
    for old, (end_row, _) in ends.items():
        succ = str(end_row["id"])
        if succ in pool:
            continue
        if category is not None and (
            "category" not in set(end_row.keys()) or end_row["category"] != category
        ):
            continue
        key = (-max(sup_signals[old].values()), old)
        if succ not in best or key < best[succ]:
            best[succ] = key
    admitted = sorted(key[1] for key in best.values())
    return admitted, {old: ends[old] for old in admitted}


def _swap_superseded(
    ordered: list[str],
    pool: dict[str, _Candidate],
    scores: dict[str, float],
    live: Mapping[str, tuple[sqlite3.Row, sqlite3.Connection]],
    *,
    category: str | None,
    details: dict[str, dict[str, SignalDetail]] | None,
    explain_maps: Sequence[dict[str, float] | None] = (),
) -> tuple[list[str], dict[str, str], list[str]]:
    """`ordered` with every superseded fact replaced, at its place, by its live successor.

    `live` maps each superseded fact in `pool` (admitted by `_admit_superseded`) to its live
    successor.

    Returns `(order, replaces, added)`: `replaces` maps a successor shown in place of an older
    fact to that fact's id, `added` lists the successors that were not in `pool` before
    (they are added to it, with the score of the fact they replace). A superseded fact
    without a live, visible successor is dropped. A successor that is already in the results
    keeps its better place and is not repeated: the first place in the order wins.
    """
    olds = {fid for fid in ordered if pool[fid].row["superseded_by"] is not None}
    if not olds:
        return ordered, {}, []
    result: list[str] = []
    placed: set[str] = set()
    replaces: dict[str, str] = {}
    added: list[str] = []
    for fid in ordered:
        if fid not in olds:
            if fid not in placed:
                result.append(fid)
                placed.add(fid)
            continue
        entry = live.get(fid)
        if entry is None:
            continue
        row, conn = entry
        succ = str(row["id"])
        if succ in placed:
            continue
        if category is not None and (
            "category" not in set(row.keys()) or row["category"] != category
        ):
            continue
        if succ in pool:
            scores[succ] = max(scores[succ], scores[fid])
        else:
            pool[succ] = _Candidate(row, conn)
            scores[succ] = scores[fid]
            added.append(succ)
            if details is not None and fid in details:
                details[succ] = dict(details[fid])
            for m in explain_maps:
                if m is not None and fid in m:
                    m[succ] = m[fid]
        replaces[succ] = fid
        result.append(succ)
        placed.add(succ)
    return result, replaces, added


def recall(
    ctx: Context,
    query: str,
    *,
    limit: int = 5,
    notes_limit: int = DEFAULT_NOTES_LIMIT,
    include_closed: bool = False,
    touch: bool = True,
    as_of: str | None = None,
    category: str | None = None,
    include_related: bool = True,
    explain: bool = False,
    between: Sequence[str] | None = None,
    record_miss: bool | None = None,
) -> RecallResult:
    """Facts (both files, visibility applied), document notes, and related facts.

    `record_miss` says whether an empty answer is logged as a recall miss (opt-in
    `[stats] record_misses`); None means the same as `touch`.

    With `explain=True`, every hit carries a `RecallExplain` breakdown and gate
    drops are recorded; with the default `explain=False`, neither field is
    populated, so MCP responses and evals stay exactly as before."""
    if category is not None and category not in CATEGORIES:
        raise ValidationError(
            f"Unknown category '{category}'. Use one of: {', '.join(CATEGORIES)}."
        )
    if len(query or "") > MAX_QUERY_CHARS:
        raise ValidationError(
            f"The recall query is too long (maximum {MAX_QUERY_CHARS} characters)."
        )
    if limit < 0 or limit > MAX_RECALL_LIMIT:
        raise ValidationError(f"The recall limit must be between 0 and {MAX_RECALL_LIMIT}.")

    resolved_as_of = timeutil.normalize(as_of) if as_of else None
    time_param = resolved_as_of if resolved_as_of is not None else _now()
    ref_dt = timeutil.parse(time_param)
    between_window = (
        parse_between(between, tz_name=ctx.scope.timezone) if between is not None else None
    )
    date_window: DateWindow | None = None
    # The words of the query are searched as written: a date-looking word (a size, a name)
    # must never be removed from the search. The remainder after the date phrase only tells
    # whether the query is purely temporal ("kemarin"); then the phrase itself is no topic
    # word, so only the remainder (stopwords at most) is searched.
    search_query = query
    temporal_only = False
    if query and between_window is None:
        date_window, remainder = parse_query_date_window(
            query, reference=ref_dt, tz_name=ctx.scope.timezone
        )
        if date_window is not None:
            temporal_only = all(t.casefold() in STOPWORDS for t in _tokens(remainder))
            if temporal_only:
                search_query = remainder
    window = between_window if between_window is not None else date_window
    temporal_hints = parse_temporal_hints(query or "")

    raw_tokens = _tokens(search_query)
    if limit <= 0 or (not raw_tokens and window is None):
        return RecallResult()

    if resolved_as_of is not None:
        validity_sql = is_valid_sql("f", as_of_mode=True)
    elif include_closed:
        validity_sql = "f.valid_from <= :now"
    else:
        validity_sql = is_valid_sql("f")
    # A current recall (not `include_closed`, not a look into the past, not a `between`
    # window, whose dates belong to the matched fact itself) lets a superseded fact match and
    # then shows its live successor instead. Everything else keeps `validity_sql` as is.
    follow_superseded = resolved_as_of is None and not include_closed and between_window is None
    superseded_in_play = follow_superseded and _has_superseded(ctx)

    has_multi_content = any(len(t) > 1 and t.casefold() not in STOPWORDS for t in raw_tokens)
    non_stop_tokens = [
        t
        for t in raw_tokens
        if t.casefold() not in STOPWORDS and (not has_multi_content or t.casefold() != "a")
    ]
    tokens = non_stop_tokens or raw_tokens
    non_noise = [t for t in tokens if t.casefold() not in CONFLICT_NOISE_WORDS]
    trigram_tokens = [t for t in tokens if len(t) >= MIN_TRIGRAM_LENGTH]
    phrases = extract_identifier_phrases(search_query)
    # Quoted spans (`"kopi susu"`) are looked up as phrases too (G1).
    quoted = extract_quoted_phrases(search_query or "")
    if quoted:
        seen_p = {p.casefold() for p in phrases}
        for q in quoted:
            if q.casefold() not in seen_p:
                phrases.append(q)
                seen_p.add(q.casefold())
    # Split identifier pieces (camelCase / snake / kebab) for the weak `identifier` signal (G1).
    identifier_terms = extract_identifier_parts(search_query or "")
    bigrams = _bigram_phrases(search_query)
    qualifiers = _qualifier_phrases(search_query)

    # Project alias glossary expansion (deterministic, 0 ms; cached per DB change marker).
    alias_phrases = (
        expand_query_with_aliases(ctx, search_query, aliases=_cached_aliases(ctx))
        if search_query
        else []
    )
    # Each expansion is matched as the phrase it is: "bayar di tempat" is not the three words
    # "bayar", "di" and "tempat" (an OR of them would match every fact holding "di").
    alias_terms = [p for p in alias_phrases if _WORD.search(p)][:MAX_QUERY_TOKENS]
    alias_tri = [p for p in alias_terms if len(p) >= MIN_TRIGRAM_LENGTH]

    pool: dict[str, _Candidate] = {}
    lexical_strength: dict[str, float] = {}

    # Superseded candidates, kept apart from the live ones until `_admit_superseded`:
    # fact id -> (row, connection), fact id -> {signal: its share/score}, and the live
    # score dict (plus tail-gate strengths) of every signal, which the admitted ones join.
    sup_rows: dict[str, tuple[sqlite3.Row, sqlite3.Connection]] = {}
    sup_signals: dict[str, dict[str, float]] = {}
    signal_scores: dict[str, tuple[dict[str, float], dict[str, float] | None]] = {}

    def lexical(
        name: str, table: str, terms: Sequence[str], strength: dict[str, float] | None = None
    ) -> dict[str, float]:
        if not terms:
            return {}
        tops: dict[int, float] = {}
        live = _bm25_scores(
            ctx,
            table,
            _match(terms),
            validity_sql,
            time_param,
            pool,
            strength,
            category,
            window=between_window,
            tops=tops,
        )
        if superseded_in_play:
            signal_scores[name] = (live, strength)
            for conn in ctx.connections():
                dead = _fact_matches(
                    ctx,
                    conn,
                    table,
                    _match(terms),
                    _only_superseded_sql("f"),
                    time_param,
                    category,
                    limit=SUPERSEDED_CANDIDATES_PER_SIGNAL,
                )
                # The same BM25 order as the live rows, as a share of the best live hit of
                # this index and file (above 1.0 when a dead version matches better).
                base = tops.get(id(conn), 0.0) or max(
                    (abs(float(r["bm"])) for r in dead), default=0.0
                )
                for row in dead:
                    share = abs(float(row["bm"])) / base if base > 0.0 else 1.0
                    sup_rows.setdefault(str(row["id"]), (row, conn))
                    sup_signals.setdefault(str(row["id"]), {})[name] = share
        return live

    word_bm = lexical("word", "facts_fts", tokens, lexical_strength)
    tri_bm = lexical("tri", "facts_tri", trigram_tokens, lexical_strength)
    phrase_bm = lexical("phrase", "facts_fts", phrases)
    # Weak identifier-piece signal (camelCase split, etc.) — below an exact match.
    identifier_bm = lexical("identifier", "facts_fts", identifier_terms)
    # Literal fallback: only when BM25/trigram found almost nothing (error codes, paths).
    # Live-only (like the `date` signal): a superseded fact that matches literally does not
    # route to its successor — the correction wordings are found by the lexical signals above.
    literal_bm: dict[str, float] = {}
    if (
        len(word_bm) + len(tri_bm) < LITERAL_TRIGGER_HITS
        and len((search_query or "").strip()) >= LITERAL_MIN_QUERY
    ):
        literal_bm = _literal_scores(
            ctx,
            search_query or "",
            validity_sql,
            time_param,
            pool,
            category,
            window=between_window,
        )
    bigram_bm = lexical("bigram", "facts_fts", bigrams)
    qualifier_bm = lexical("qualifier", "facts_fts", qualifiers)
    alias_word_bm = lexical("alias_word", "facts_fts", alias_terms)
    alias_tri_bm = lexical("alias_tri", "facts_tri", alias_tri)

    # Roots & morphological siblings of the query words, against both indexes, as weaker signals.
    extra = _expansions(tokens)
    extra_tri = _tri_expansions(tokens)
    # A hit through a root is judged by the tail gate like a literal one-word hit, so it too
    # records its share of the best hit of its index (otherwise it would need two matched terms).
    exp_word_bm = lexical("exp_word", "facts_fts", extra, lexical_strength)
    exp_tri_bm = lexical("exp_tri", "facts_tri", extra_tri, lexical_strength)

    # Optional semantic embedding signal (pluggable, fails gracefully to empty).
    query_vec: list[float] | None = None
    sem_scores: dict[str, float] = {}
    prf_scores: dict[str, float] = {}
    if embed.is_enabled(ctx.scope.embeddings):
        sem_query = search_query if temporal_only else query
        query_vec = (
            embed.embed_text(ctx.scope.embeddings, sem_query, is_query=True) if sem_query else None
        )
        if query_vec:
            if superseded_in_play:
                sem_scores, sem_rows, dead_scores, dead_sem_rows = embed.semantic_fact_scores_split(
                    ctx,
                    sem_query,
                    live_sql=validity_sql,
                    superseded_sql=_only_superseded_sql("f"),
                    time_param=time_param,
                    query_vec=query_vec,
                    category=category,
                    window=between_window,
                    superseded_top_k=SUPERSEDED_CANDIDATES_PER_SIGNAL,
                )
                for fid, (conn, row) in sem_rows.items():
                    pool.setdefault(fid, _Candidate(row, conn))
                signal_scores["semantic"] = (sem_scores, None)
                best_dead = sorted(dead_scores.items(), key=lambda item: (-item[1], item[0]))
                for fid, sim in best_dead[:SUPERSEDED_CANDIDATES_PER_SIGNAL]:
                    sup_rows.setdefault(fid, (dead_sem_rows[fid][1], dead_sem_rows[fid][0]))
                    sup_signals.setdefault(fid, {})["semantic"] = sim
            else:
                sem_scores, sem_rows = embed.semantic_fact_scores(
                    ctx,
                    sem_query,
                    validity_sql=validity_sql,
                    time_param=time_param,
                    query_vec=query_vec,
                    category=category,
                    window=between_window,
                )
                for fid, (conn, row) in sem_rows.items():
                    pool.setdefault(fid, _Candidate(row, conn))
            if sem_scores:
                anchor_floor = embed.similarity_profile(ctx.scope.embeddings).conflict
                anchor_seeds = [
                    fid
                    for fid, sim in sorted(sem_scores.items(), key=lambda item: (-item[1], item[0]))
                    if sim >= anchor_floor
                ][:2]
                if anchor_seeds:
                    prf_scores, prf_rows = embed.semantic_prf_scores(
                        ctx,
                        query_vec,
                        anchor_seeds,
                        validity_sql=validity_sql,
                        time_param=time_param,
                        category=category,
                        window=between_window,
                    )
                    for fid, (conn, row) in prf_rows.items():
                        pool.setdefault(fid, _Candidate(row, conn))

    # Superseded candidates join the pool only when they lead to a live fact the live
    # candidates did not find; every signal they matched in takes them into its ranking.
    live_ends: dict[str, tuple[sqlite3.Row, sqlite3.Connection]] = {}
    if sup_rows:
        admitted, live_ends = _admit_superseded(
            ctx, pool, sup_rows, sup_signals, now=time_param, category=category
        )
        for old in admitted:
            row, conn = sup_rows[old]
            pool[old] = _Candidate(row, conn)
            for name, share in sup_signals[old].items():
                live, strength = signal_scores[name]
                live[old] = share
                if strength is not None:
                    strength[old] = max(strength.get(old, 0.0), share)

    # Optional date-window signal (F8):
    # - `between` filters strictly to facts overlapping `[b_start, b_end]`.
    # - A date phrase parsed from `query` adds a `date` RRF signal that orders overlapping
    #   word matches ahead without ever hiding out-of-window word matches; if the query has
    #   no topic words left beyond stopwords, it directly surfaces facts in that window.
    if window is not None and not non_stop_tokens:
        # No topic words (a pure temporal query such as "kemarin", or a `between` with an
        # empty query): populate the pool from the window.
        for fid, (conn, row, _) in _date_window_matches(
            ctx, window, validity_sql, time_param, category
        ).items():
            pool.setdefault(fid, _Candidate(row, conn))

    scores: dict[str, float] = dict.fromkeys(pool, 0.0)
    details: dict[str, dict[str, SignalDetail]] | None = {} if explain else None

    def _record(
        fid: str, name: str, rank: int | None, raw: float, weight: float, delta: float
    ) -> None:
        if details is None:
            return
        details.setdefault(fid, {})[name] = SignalDetail(rank, raw, weight, delta)

    for (bm, weight), name in (
        ((word_bm, 1.0), "word"),
        ((tri_bm, 1.0), "tri"),
        ((phrase_bm, PHRASE_WEIGHT), "phrase"),
        ((identifier_bm, IDENTIFIER_WEIGHT), "identifier"),
        ((literal_bm, LITERAL_WEIGHT), "literal"),
        ((bigram_bm, BIGRAM_PHRASE_WEIGHT), "bigram"),
        ((qualifier_bm, QUALIFIER_WEIGHT), "qualifier"),
        ((alias_word_bm, ALIAS_WEIGHT), "alias_word"),
        ((alias_tri_bm, ALIAS_WEIGHT), "alias_tri"),
        ((exp_word_bm, EXPANDED_WEIGHT), "exp_word"),
        ((exp_tri_bm, EXPANDED_WEIGHT), "exp_tri"),
    ):
        # A higher share is a better match; equal shares share a rank.
        for fact_id, rank in _competition_ranks(bm).items():
            delta = weight / (RRF_K + rank)
            scores[fact_id] += delta
            _record(fact_id, name, rank, bm[fact_id], weight, delta)

    if sem_scores:
        for fact_id, rank in _competition_ranks(sem_scores).items():
            delta = SEMANTIC_WEIGHT / (RRF_K + rank)
            scores[fact_id] += delta
            _record(fact_id, "semantic", rank, sem_scores[fact_id], SEMANTIC_WEIGHT, delta)

    if prf_scores:
        for fact_id, rank in _competition_ranks(prf_scores).items():
            delta = SEMANTIC_PRF_WEIGHT / (RRF_K + rank)
            scores[fact_id] += delta
            _record(fact_id, "semantic_prf", rank, prf_scores[fact_id], SEMANTIC_PRF_WEIGHT, delta)

    # Exact membership for every fact in the pool (used by the `date` signal and `between`).
    date_scores = _window_membership(pool, window) if window is not None else {}
    if date_scores:
        for fact_id, rank in _competition_ranks(date_scores).items():
            delta = DATE_WEIGHT / (RRF_K + rank)
            scores[fact_id] += delta
            _record(fact_id, "date", rank, date_scores[fact_id], DATE_WEIGHT, delta)

    # Soft ±2-day proximity signal for query date phrases (never applied to strict `between`).
    near_date_scores: dict[str, float] = {}
    if window is not None and between_window is None and pool:
        w_s = timeutil.parse(window.start)
        w_e = timeutil.parse(window.end)
        for fid, cand in pool.items():
            if fid in date_scores:
                continue
            vf = cand.row["valid_from"]
            if not vf:
                continue
            try:
                dt = timeutil.parse(str(vf))
            except ValidationError:
                continue
            if dt < w_s:
                gap_days = (w_s - dt).total_seconds() / 86400.0
            elif dt > w_e:
                gap_days = (dt - w_e).total_seconds() / 86400.0
            else:
                gap_days = 0.0
            if gap_days <= NEAR_DATE_DAYS:
                near_date_scores[fid] = 1.0 / (1.0 + gap_days)
        if near_date_scores:
            for fact_id, rank in _competition_ranks(near_date_scores).items():
                delta = NEAR_DATE_WEIGHT / (RRF_K + rank)
                scores[fact_id] += delta
                _record(
                    fact_id, "near_date", rank, near_date_scores[fact_id], NEAR_DATE_WEIGHT, delta
                )

    # A signal adds nothing for a fact it did not match, so a specific entity match lifts a
    # fact above an otherwise equal one. Scope/generic entities (business name, agent name,
    # or entities appearing in >= 35% of facts) are excluded so old facts carrying the business
    # name do not outrank newer exact matches that omit it.
    total_valid = _valid_fact_count(ctx, validity_sql, time_param) if pool else 0
    generic_ents = (
        frozenset(_generic_entities(ctx, total_valid, time_param)) if pool else frozenset()
    )
    expanded_query = f"{query} {' '.join(alias_phrases)}" if alias_phrases else query
    entity_counts: dict[str, float] = {}
    for fact_id, cand in pool.items():
        count = _entity_count(
            _json_list(cand.row["entities"]), expanded_query, exclude=generic_ents
        )
        if count:
            entity_counts[fact_id] = float(count)
    for fact_id, rank in _competition_ranks(entity_counts).items():
        delta = 1.0 / (RRF_K + rank)
        scores[fact_id] += delta
        _record(fact_id, "entity", rank, entity_counts[fact_id], 1.0, delta)

    # Precompute query-term coverage against every candidate once (used for ranking & noise gate).
    target_terms = non_noise or tokens
    blobs: dict[str, str] = {}
    word_sets: dict[str, set[str]] = {}
    specific_counts: dict[str, int] = {}
    cov_counts: dict[str, tuple[int, int]] = {}
    matched_indices_by_fact: dict[str, set[int]] = {}
    coverage_bonuses: dict[str, float] | None = {} if explain else None
    for fact_id, cand in pool.items():
        blob = _row_blob(cand.row)
        blobs[fact_id] = blob
        words = {w.casefold() for w in _WORD.findall(blob)}
        word_sets[fact_id] = words
        exact_spec, root_spec, matched_idx = _term_coverage(blob, target_terms, extra, words=words)
        specific_counts[fact_id] = exact_spec + root_spec
        cov_counts[fact_id] = (exact_spec, root_spec)
        matched_indices_by_fact[fact_id] = matched_idx

    if pool and target_terms:
        n_docs = max(len(pool), 2)
        term_weights: dict[int, float] = {}
        for idx, tok in enumerate(target_terms):
            df = sum(1 for m in matched_indices_by_fact.values() if idx in m)
            idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
            p_mult = (
                PROPER_NOUN_WEIGHT if _is_proper_noun_token(tok, idx) and df * 2 < n_docs else 1.0
            )
            term_weights[idx] = idf * p_mult
        total_term_weight = sum(term_weights.values())
        if total_term_weight > 0.0:
            folded_terms = [_fold(t) for t in target_terms]
            for fact_id in pool:
                exact_spec, root_spec = cov_counts[fact_id]
                matched_idx = matched_indices_by_fact[fact_id]
                if not matched_idx:
                    cov = (
                        (exact_spec + EXPANDED_WEIGHT * root_spec) / len(target_terms)
                        if root_spec
                        else 0.0
                    )
                else:
                    words = word_sets[fact_id]
                    blob = blobs[fact_id]
                    weighted_hits = 0.0
                    for idx in matched_idx:
                        if root_spec == 0:
                            is_exact = True
                        elif exact_spec == 0:
                            is_exact = False
                        else:
                            ft = folded_terms[idx]
                            is_exact = ft in words or (len(ft) >= MIN_TRIGRAM_LENGTH and ft in blob)
                        weighted_hits += term_weights[idx] * (1.0 if is_exact else EXPANDED_WEIGHT)
                    cov = weighted_hits / total_term_weight
                bonus = COVERAGE_WEIGHT * cov / (RRF_K + 1)
                scores[fact_id] += bonus
                if coverage_bonuses is not None:
                    coverage_bonuses[fact_id] = bonus

    dropped: dict[str, str] | None = {} if explain else None

    # Filter out noise-only hits on multi-term queries (preserving semantic & alias hits).
    # This check is lazy: a fact a strong signal already keeps is never re-tokenized.
    if pool and len(tokens) >= MIN_NOISE_GATE_QUERY_TOKENS and non_noise:
        kept: dict[str, _Candidate] = {}
        # The (maybe narrower) noise-free term list, shared with the precompute pass.
        same_terms = len(target_terms) == len(tokens)
        for fact_id, cand in pool.items():
            if (
                specific_counts[fact_id] >= 1
                or fact_id in entity_counts
                or fact_id in phrase_bm
                or fact_id in identifier_bm
                or fact_id in literal_bm
                or fact_id in sem_scores
                or fact_id in alias_word_bm
                or fact_id in alias_tri_bm
            ) or (
                not same_terms
                and _matched_term_count(blobs[fact_id], tokens, extra, words=word_sets[fact_id])
                >= 2
            ):
                kept[fact_id] = cand
        if dropped is not None:
            dropped.update({fid: "noise_gate" for fid in pool if fid not in kept})
        pool = kept
        # Off-topic collision gate on non-trivial stores: if a 3+ specific-word query only
        # matched ONE single token anywhere in the entire store (e.g. "resep rendang padang"
        # colliding only on "resep") with no entity, phrase, alias, or semantic match, drop it.
        if (
            pool
            and len(non_noise) >= MIN_NOISE_GATE_QUERY_TOKENS
            and total_valid >= MIN_CORPUS_FOR_TAIL_GATE
        ):
            has_strong_signal = any(
                fid in entity_counts
                or fid in phrase_bm
                or fid in identifier_bm
                or fid in literal_bm
                or fid in sem_scores
                or fid in alias_word_bm
                or fid in alias_tri_bm
                or (window is not None and fid in date_scores)
                for fid in pool
            )
            if not has_strong_signal:
                all_matched: set[int] = set()
                for fid in pool:
                    all_matched.update(matched_indices_by_fact.get(fid, ()))
                if len(all_matched) <= 1:
                    if dropped is not None:
                        dropped.update(dict.fromkeys(pool, "off_topic_collision"))
                    pool = {}
        # When the store is non-trivial, drop weak single-term tail hits: those far below
        # the best hit of their own index and file, with nothing else speaking for them.
        if len(pool) > 1 and total_valid >= MIN_CORPUS_FOR_TAIL_GATE:
            before_tail = dict(pool) if dropped is not None else None
            pool = {
                fid: cand
                for fid, cand in pool.items()
                if (
                    specific_counts.get(fid, 0) >= 2
                    or fid in entity_counts
                    or fid in phrase_bm
                    or fid in identifier_bm
                    or fid in literal_bm
                    or fid in sem_scores
                    or fid in alias_word_bm
                    or fid in alias_tri_bm
                    or (window is not None and (fid in date_scores or fid in near_date_scores))
                    or lexical_strength.get(fid, 0.0) >= LEXICAL_TAIL_RATIO
                )
            }
            if before_tail is not None and dropped is not None:
                dropped.update({fid: "tail_ratio" for fid in before_tail if fid not in pool})

    # Explicit `between` filter: keep only facts overlapping `[b_start, b_end]`.
    if between_window is not None and pool:
        pool = {fid: cand for fid, cand in pool.items() if fid in date_scores}
    if between_window is not None and dropped is not None and tokens:
        # The candidate queries already ran inside the window; for the explanation, name the
        # word matches outside it (an explain call only, so the extra query is not paid by
        # ordinary recalls).
        outside: dict[str, _Candidate] = {}
        _bm25_scores(
            ctx, "facts_fts", _match(tokens), validity_sql, time_param, outside, None, category
        )
        dropped.update({fid: "between_filter" for fid in outside if fid not in pool})

    # Optional cognitive category filter.
    if category is not None:
        before_cat = dict(pool) if dropped is not None else None
        pool = {
            fid: cand
            for fid, cand in pool.items()
            if ("category" in set(cand.row.keys()) and cand.row["category"] == category)
        }
        if before_cat is not None and dropped is not None:
            dropped.update({fid: "category_filter" for fid in before_cat if fid not in pool})

    # Soft temporal alignment (window proximity, weekday match, recency/earliness tie-break),
    # strictly gated on kept candidates with topical or temporal relevance.
    reference = timeutil.parse(time_param)
    if pool and (
        window is not None
        or temporal_hints.target_weekdays
        or temporal_hints.prefer_recent
        or temporal_hints.prefer_earliest
    ):
        tz = timeutil.resolve_timezone(ctx.scope.timezone)
        mentions_by_fid = _fact_dates_for_pool(pool)
        for fact_id, cand in pool.items():
            if (
                non_stop_tokens
                and specific_counts.get(fact_id, 0) == 0
                and fact_id not in entity_counts
                and fact_id not in sem_scores
                and fact_id not in phrase_bm
                and fact_id not in alias_word_bm
            ):
                continue
            align = temporal_alignment_score(
                str(cand.row["valid_from"]),
                mentions_by_fid.get(fact_id, ()),
                window=window,
                hints=temporal_hints,
                reference=reference,
                tz=tz,
            )
            if align > 0.0:
                delta = TEMPORAL_SOFT_WEIGHT * align
                scores[fact_id] += delta
                _record(fact_id, "temporal", None, align, TEMPORAL_SOFT_WEIGHT, delta)

    # For superseded candidates that will swap to their live successor, evaluate metadata
    # boosts & multipliers (role, freshness, overdue, usage, feedback, recency tie-break) on
    # the live successor row itself rather than the closed predecessor.
    def _effective_row(fid: str, cand: _Candidate) -> sqlite3.Row:
        end = live_ends.get(fid)
        return end[0] if end is not None else cand.row

    def _effective_id(fid: str) -> str:
        end = live_ends.get(fid)
        return str(end[0]["id"]) if end is not None else fid

    # Gentle priority boost for pinned facts, rules, and procedures.
    role_boosts: dict[str, float] | None = {} if explain else None
    for fact_id, cand in pool.items():
        eff_row = _effective_row(fact_id, cand)
        keys = eff_row.keys()
        is_pinned = bool(eff_row["pinned"]) if "pinned" in keys else False
        cat = str(eff_row["category"]) if "category" in keys else "fact"
        if is_pinned or cat in ("rule", "procedure"):
            scores[fact_id] += ROLE_BOOST
            if role_boosts is not None:
                role_boosts[fact_id] = ROLE_BOOST
        evidence = (
            str(eff_row["evidence"]) if "evidence" in keys and eff_row["evidence"] else "unverified"
        )
        if evidence in ("user_confirmed", "tool_verified"):
            scores[fact_id] += VERIFIED_BOOST

    # Freshness: a bounded boost from the age of a volatile fact (see RECENCY_BOOST), plus a
    # gentle discount when a volatile fact is past its review date (`check first`) or has
    # decayed confidence (combined via min so an overdue fact is not double-penalized).
    freshness: dict[str, float] | None = {} if explain else None
    overdue_factors: dict[str, float] | None = {} if explain else None
    for fact_id, cand in pool.items():
        eff_row = _effective_row(fact_id, cand)
        factor = _freshness_factor(eff_row, reference)
        if freshness is not None:
            freshness[fact_id] = factor
        scores[fact_id] *= factor
        overdue_factor = 1.0
        conf_factor = 1.0
        if resolved_as_of is None:
            if (
                eff_row["kind"] == "volatile"
                and eff_row["review_after"] is not None
                and eff_row["review_after"] < time_param
            ):
                overdue_factor = OVERDUE_FACTOR
            eff_keys = set(eff_row.keys())
            eff_cat = (
                str(eff_row["category"])
                if "category" in eff_keys and eff_row["category"]
                else "fact"
            )
            eff_pinned = bool(eff_row["pinned"]) if "pinned" in eff_keys else False
            if (
                eff_cat not in ("rule", "procedure")
                and not eff_pinned
                and "confidence" in eff_keys
                and eff_row["confidence"] is not None
            ):
                conf_val = float(eff_row["confidence"])
                conf_factor = CONFIDENCE_MIN_FACTOR + (1.0 - CONFIDENCE_MIN_FACTOR) * max(
                    0.0, min(1.0, conf_val)
                )
        effective_factor = min(overdue_factor, conf_factor)
        if effective_factor < 1.0:
            if overdue_factors is not None:
                overdue_factors[fact_id] = effective_factor
            scores[fact_id] *= effective_factor

    # Usage: a bounded boost for what was recalled often and recently (see USAGE_BOOST). Not
    # for a look into the past, where today's usage says nothing, and not for a fact whose
    # truth is in doubt.
    # The same set gives every hit its `possible conflict` status below: one pass over the
    # open pairs instead of one lookup per fact shown.
    doubted = _open_conflict_ids(ctx) if resolved_as_of is None and pool else None
    usage_factors: dict[str, float] | None = {} if explain else None
    if doubted is not None and any(
        int(_effective_row(fid, c)["use_count"] or 0) > 0 for fid, c in pool.items()
    ):
        for fact_id, cand in pool.items():
            eff_id = _effective_id(fact_id)
            if eff_id not in doubted:
                factor = _usage_factor(_effective_row(fact_id, cand), reference)
                if usage_factors is not None:
                    usage_factors[fact_id] = factor
                scores[fact_id] *= factor

    # Feedback (F12): bounded identically to usage; positive requires >=2 distinct sessions.
    eff_ids_for_feedback = [_effective_id(fid) for fid in pool]
    feedback_summaries = (
        feedback_for_facts(ctx, eff_ids_for_feedback, reference=reference)
        if resolved_as_of is None and pool
        else {}
    )
    misleading_ids = {fid for fid, s in feedback_summaries.items() if s.needs_check}
    feedback_factors: dict[str, float] | None = {} if explain else None
    if feedback_summaries:
        for fact_id in pool:
            eff_id = _effective_id(fact_id)
            summary = feedback_summaries.get(eff_id)
            if summary is None:
                continue
            ff = _compute_feedback_factor(
                summary, doubted=(doubted is not None and eff_id in doubted)
            )
            if feedback_factors is not None:
                feedback_factors[fact_id] = ff
            scores[fact_id] *= ff

    # ISO strings sort as text, so map them to ordinals for the tie-break below.
    eff_rows = {fid: _effective_row(fid, c) for fid, c in pool.items()}
    stamps = sorted({row["valid_from"] for row in eff_rows.values()})
    ordinal = {stamp: float(i) for i, stamp in enumerate(stamps)}
    recency = {i: ordinal[eff_rows[i]["valid_from"]] for i in pool}

    # Ties on score fall back to the newest fact, then scope and write order, then the id.
    ordered = sorted(
        pool,
        key=lambda i: (-round(scores[i], 12), -recency[i], *_write_order(eff_rows[i]), i),
    )
    replaces: dict[str, str] = {}
    if live_ends:
        ordered, replaces, added = _swap_superseded(
            ordered,
            pool,
            scores,
            live_ends,
            category=category,
            details=details,
            explain_maps=(
                coverage_bonuses,
                role_boosts,
                freshness,
                overdue_factors,
                usage_factors,
                feedback_factors,
            ),
        )
        if added:
            missing_fb = [fid for fid in added if fid not in feedback_summaries]
            if missing_fb:
                misleading_ids.update(
                    fid
                    for fid, summary in feedback_for_facts(
                        ctx, missing_fb, reference=reference
                    ).items()
                    if summary.needs_check
                )
    moved: set[str] = set()
    if doubted:
        ordered, moved = _newer_of_a_pair_first(ctx, ordered, pool, doubted, reference=reference)
    ordered = ordered[:limit]
    for fact_id in ordered:
        pool[fact_id].score = scores[fact_id]
    inferred_ordered = [
        i
        for i in ordered
        if "basis" in set(pool[i].row.keys()) and pool[i].row["basis"] == "inferred"
    ]
    derived_by_id = _derived_source_ids_batch(ctx, inferred_ordered) if inferred_ordered else {}
    hits = [
        _hit(
            ctx,
            pool[i],
            as_of=resolved_as_of,
            open_conflicts=doubted,
            misleading_ids=misleading_ids,
            replaces=replaces.get(i),
            derived_by_id=derived_by_id,
        )
        for i in ordered
    ]
    if touch and not ctx.scope.read_only and hits and resolved_as_of is None:
        _touch(hits, pool)
    related = (
        _related_hits(
            ctx,
            hits,
            validity_sql,
            time_param,
            as_of=resolved_as_of,
            open_conflicts=doubted,
            reference=reference,
        )
        if include_related and hits
        else []
    )
    # Notes carry no date of their own, so a `between` window leaves them out.
    effective_notes = min(limit, notes_limit) if notes_limit > 0 and between_window is None else 0
    notes = (
        _notes(
            ctx,
            query,
            tokens,
            non_noise,
            trigram_tokens,
            extra,
            alias_terms,
            alias_tri,
            qualifiers,
            effective_notes,
            query_vec,
        )
        if effective_notes > 0
        else []
    )
    explanations: dict[str, RecallExplain] = {}
    if explain:
        for fact_id in ordered:
            explanations[fact_id] = RecallExplain(
                fact_id=fact_id,
                final_score=scores[fact_id],
                signals=details.get(fact_id, {}) if details is not None else {},
                coverage_bonus=(
                    coverage_bonuses.get(fact_id, 0.0) if coverage_bonuses is not None else 0.0
                ),
                role_boost=role_boosts.get(fact_id, 0.0) if role_boosts is not None else 0.0,
                freshness_factor=freshness.get(fact_id, 1.0) if freshness is not None else 1.0,
                overdue_factor=(
                    overdue_factors.get(fact_id, 1.0) if overdue_factors is not None else 1.0
                ),
                usage_factor=(
                    usage_factors.get(fact_id, 1.0) if usage_factors is not None else 1.0
                ),
                conflict_reordered=fact_id in moved,
                feedback_factor=(
                    feedback_factors.get(fact_id, 1.0) if feedback_factors is not None else 1.0
                ),
            )
    if (
        not hits
        and not notes
        and ctx.scope.record_misses
        and not ctx.scope.read_only
        and (touch if record_miss is None else record_miss)
        and resolved_as_of is None
    ):
        _record_miss(ctx, query, reference=reference)
    return RecallResult(
        facts=hits,
        notes=notes,
        related=related,
        explanations=explanations,
        dropped=dropped if dropped is not None else {},
        query_date_window=(window.start, window.end) if window is not None else None,
    )


def _newer_of_a_pair_first(
    ctx: Context,
    ordered: list[str],
    pool: Mapping[str, _Candidate],
    doubted: set[str],
    *,
    reference: datetime | None = None,
) -> tuple[list[str], set[str]]:
    """`ordered` with the higher-CRT (or newer on near-tie) fact of each open pair first.

    Also returns the exact set of preferred fact ids that actually moved during the swap loop.
    Applies to a pair whose two facts are both among the results. Uses deterministic CRT
    (`0.30*recency + 0.45*evidence + 0.25*trust`): if `|crt_a - crt_b| >= CRT_TAU`, the
    higher-CRT fact leads; on a near-tie (`< CRT_TAU`), falls back to newer `valid_from` first.
    Both facts stay in the results with `possible conflict`.
    """
    shown = [fact_id for fact_id in ordered if fact_id in doubted]
    if len(shown) < 2:
        return ordered, set()
    pairs = [
        (str(row["fact_a"]), str(row["fact_b"]))
        for row in ctx.business.execute(
            "SELECT fact_a, fact_b FROM conflicts WHERE resolved_at IS NULL "
            "AND fact_a IN (SELECT value FROM json_each(:ids)) "
            "AND fact_b IN (SELECT value FROM json_each(:ids))",
            {"ids": json.dumps(shown)},
        )
    ]
    ref = reference if reference is not None else timeutil.now()
    trust_cache: dict[tuple[int, str, str], float] = {}

    def _crt(fid: str) -> float:
        cand = pool[fid]
        row = cand.row
        keys = set(row.keys())
        agent = str(row["agent"]) if "agent" in keys and row["agent"] else ""
        category = str(row["category"]) if "category" in keys and row["category"] else "fact"
        evidence = str(row["evidence"]) if "evidence" in keys and row["evidence"] else "unverified"
        cache_key = (id(cand.conn), agent, category)
        tr = trust_cache.get(cache_key)
        if tr is None:
            tr = trust.load_trust(cand.conn, agent, category)
            trust_cache[cache_key] = tr
        try:
            written = timeutil.parse(str(row["valid_from"]))
            age_days = max(0.0, (ref - written).total_seconds() / 86400.0)
        except ValidationError:
            age_days = 0.0
        return trust.crt_score(evidence=evidence, trust=tr, age_days=age_days)

    newer_older: list[tuple[str, str]] = []
    for a, b in pairs:
        crt_a, crt_b = _crt(a), _crt(b)
        if abs(crt_a - crt_b) >= trust.CRT_TAU:
            newer_older.append((a, b) if crt_a > crt_b else (b, a))
            continue
        written_a, written_b = str(pool[a].row["valid_from"]), str(pool[b].row["valid_from"])
        if written_a != written_b:  # ISO timestamps compare as text
            newer_older.append((a, b) if written_a > written_b else (b, a))
    order = list(ordered)
    pos = {fact_id: idx for idx, fact_id in enumerate(order)}
    moved_ids: set[str] = set()
    # A chain of pairs can need more than one pass; the bound only guards against a loop.
    for _ in range(len(order) * len(order)):
        moved = False
        for newer, older in newer_older:
            at_newer, at_older = pos[newer], pos[older]
            if at_newer > at_older:
                order.insert(at_older, order.pop(at_newer))
                for idx in range(at_older, at_newer + 1):
                    pos[order[idx]] = idx
                moved_ids.add(newer)
                moved = True
        if not moved:
            break
    return order, moved_ids


def _notes(
    ctx: Context,
    query: str,
    tokens: list[str],
    non_noise: list[str],
    trigram_tokens: list[str],
    extra: list[str],
    alias_terms: list[str],
    alias_tri: list[str],
    qualifiers: list[str],
    limit: int,
    query_vec: list[float] | None,
) -> list[NoteHit]:
    conn = ctx.business
    rows: dict[int, sqlite3.Row] = {}
    scores: dict[int, float] = {}
    # Each lexical-signal hit's BM25 as a share of the best hit of the same index.
    strength: dict[int, float] = {}
    alias_note_ids: set[int] = set()  # notes that hold an alias phrase
    bigrams = _bigram_phrases(query)
    signals = (
        ("notes_fts", tokens, 1.0, True, False),
        ("notes_tri", trigram_tokens, 1.0, True, False),
        ("notes_fts", bigrams, BIGRAM_PHRASE_WEIGHT, False, False),
        ("notes_fts", alias_terms, ALIAS_WEIGHT, False, True),
        ("notes_tri", alias_tri, ALIAS_WEIGHT, False, True),
        ("notes_fts", qualifiers, QUALIFIER_WEIGHT, False, False),
        ("notes_fts", extra, EXPANDED_WEIGHT, True, False),
        ("notes_tri", extra, EXPANDED_WEIGHT, True, False),
    )
    weights_by_table = {
        "notes_fts": _NOTE_FTS_WEIGHTS,
        "notes_tri": _NOTE_TRI_WEIGHTS,
    }
    for table, toks, weight, tracks_strength, is_alias in signals:
        if not toks:
            continue
        col_weights = weights_by_table[table]
        found = conn.execute(
            f"SELECT n.*, bm25({table}, {col_weights}) AS bm FROM {table} "
            f"JOIN notes n ON n.id = {table}.rowid WHERE {table} MATCH :q "
            "ORDER BY bm LIMIT :lim",
            {"q": _match(toks), "lim": CANDIDATES_PER_SIGNAL},
        ).fetchall()
        top = max((abs(float(row["bm"])) for row in found), default=0.0)
        shares: dict[str, float] = {}
        for row in found:
            nid = int(row["id"])
            rows.setdefault(nid, row)
            share = abs(float(row["bm"])) / top if top > 0.0 else 1.0
            shares[str(nid)] = share
            if is_alias:
                alias_note_ids.add(nid)
            if tracks_strength:
                strength[nid] = max(strength.get(nid, 0.0), share)
        for nid_str, rank in _competition_ranks(shares).items():
            nid = int(nid_str)
            scores[nid] = scores.get(nid, 0.0) + weight / (RRF_K + rank)

    sem_note_ids: set[int] = set()
    if query_vec:
        sem_scores, sem_rows = embed.semantic_note_scores(ctx, query, query_vec=query_vec)
        for nid, row in sem_rows.items():
            rows.setdefault(nid, row)
            sem_note_ids.add(nid)
        for nid_str, rank in _competition_ranks({str(k): v for k, v in sem_scores.items()}).items():
            nid = int(nid_str)
            scores[nid] = scores.get(nid, 0.0) + SEMANTIC_WEIGHT / (RRF_K + rank)

    if not rows:
        return []

    # Drop noise-only notes on multi-term queries and weak tail notes on non-trivial note stores.
    kept_ids = list(rows)
    note_total = int(conn.execute("SELECT count(*) FROM notes").fetchone()[0])
    if len(tokens) >= MIN_NOISE_GATE_QUERY_TOKENS and non_noise:
        note_matched: dict[int, set[int]] = {}
        filtered: list[int] = []
        for nid in kept_ids:
            row = rows[nid]
            date_toks = row["fts_date_tokens"] if "fts_date_tokens" in set(row.keys()) else ""
            exact_n, root_n, idx_n = _term_coverage(
                _fold(f"{row['heading']} {row['text']} {date_toks}"), non_noise, extra
            )
            note_matched[nid] = idx_n
            if nid in sem_note_ids or nid in alias_note_ids or (exact_n + root_n) >= 1:
                filtered.append(nid)
        kept_ids = filtered
        if (
            kept_ids
            and len(non_noise) >= MIN_NOISE_GATE_QUERY_TOKENS
            and note_total >= MIN_NOTES_FOR_TAIL_GATE
            and alias_note_ids.isdisjoint(kept_ids)
            and not any(nid in sem_note_ids for nid in kept_ids)
        ):
            covered: set[int] = set()
            for nid in kept_ids:
                covered.update(note_matched.get(nid, ()))
            if len(covered) <= 1:
                kept_ids = []
    if len(kept_ids) > 1 and note_total >= MIN_NOTES_FOR_TAIL_GATE and strength:
        kept_ids = [
            nid
            for nid in kept_ids
            if nid in sem_note_ids
            or nid in alias_note_ids
            or strength.get(nid, 0.0) >= NOTE_TAIL_RATIO
        ]

    if kept_ids and _is_first_person_user_query(query):
        for nid in kept_ids:
            row = rows[nid]
            if "is_user_chunk" in set(row.keys()) and int(row["is_user_chunk"]):
                scores[nid] *= USER_CHUNK_BOOST

    best = sorted(kept_ids, key=lambda i: (-scores[i], i))[:limit]
    out = [
        NoteHit(id=i, path=rows[i]["path"], heading=rows[i]["heading"], text=rows[i]["text"])
        for i in best
    ]
    if best and (len(best) < limit or (limit >= 2 and scores[best[-1]] < 0.55 * scores[best[0]])):
        top_id = best[0]
        best_set = set(best)
        try:
            link_rows = conn.execute(
                "SELECT CASE WHEN note_id = ? THEN target_id ELSE note_id END AS neighbor_id "
                "FROM note_links "
                "WHERE (note_id = ? AND target_id IS NOT NULL) OR target_id = ? "
                "ORDER BY CASE WHEN note_id = ? THEN 0 ELSE 1 END, neighbor_id ASC",
                (top_id, top_id, top_id, top_id),
            ).fetchall()
        except sqlite3.OperationalError:
            link_rows = []
        for lrow in link_rows:
            nid = int(lrow["neighbor_id"])
            if nid in best_set:
                continue
            nrow = rows.get(nid)
            if nrow is None:
                nrow = conn.execute(
                    "SELECT id, path, heading, text FROM notes WHERE id = ?", (nid,)
                ).fetchone()
            if nrow is None:
                continue
            companion = NoteHit(
                id=int(nrow["id"]),
                path=nrow["path"],
                heading=nrow["heading"],
                text=nrow["text"],
            )
            if len(out) >= limit:
                out = out[: limit - 1]
            out.append(companion)
            break
    return out


# `_generic_entities` counts every entity of every valid fact: a pass over the whole table
# (about 0.1 s at 50,000 facts), on every recall and every `remember`. Its answer is kept
# until a file changes. `_touch` writes on every recall but never changes an entity, so its
# own writes are left out of the comparison.
_GENERIC_CACHE_MAX = 16
_cache_lock = threading.Lock()
_entity_counts_cache: OrderedDict[
    tuple[object, ...], tuple[tuple[sqlite3.Connection, ...], dict[str, tuple[str, int]]]
] = OrderedDict()
# Exact validity interval `(floor_ts, ceil_ts)` for each key in `_entity_counts_cache`:
# `floor_ts <= stamp < ceil_ts` guarantees no fact became valid or expired since computation.
_entity_counts_bounds: dict[tuple[object, ...], tuple[str, str]] = {}
# Backwards-compatible alias for tests inspecting the entity cache directly.
_generic_cache = _entity_counts_cache
# Auxiliary per-connection caches keyed on `_change_marker` (excluding `_touch` writes).
_aliases_cache: OrderedDict[
    int, tuple[sqlite3.Connection, tuple[int, int], tuple[tuple[str, str], ...]]
] = OrderedDict()
_has_superseded_cache: OrderedDict[
    tuple[object, ...], tuple[tuple[sqlite3.Connection, ...], bool]
] = OrderedDict()
_open_conflicts_pairs_cache: OrderedDict[
    int, tuple[sqlite3.Connection, tuple[int, int], tuple[tuple[str, str], ...]]
] = OrderedDict()
# Rows `_touch` changed, per connection (the connection is kept so its id is not reused).
_usage_writes: OrderedDict[int, tuple[sqlite3.Connection, int]] = OrderedDict()


def drop_connection_caches(conn: sqlite3.Connection) -> None:
    """Forget every cache entry that pins `conn` (call when a context is closed).

    Long-lived HTTP processes open and close many contexts; without an explicit drop the
    caches keep closed connections alive until evicted by newer entries.
    """
    with _cache_lock:
        entry = _usage_writes.get(id(conn))
        if entry is not None and entry[0] is conn:
            _usage_writes.pop(id(conn), None)
        alias_entry = _aliases_cache.get(id(conn))
        if alias_entry is not None and alias_entry[0] is conn:
            _aliases_cache.pop(id(conn), None)
        conf_entry = _open_conflicts_pairs_cache.get(id(conn))
        if conf_entry is not None and conf_entry[0] is conn:
            _open_conflicts_pairs_cache.pop(id(conn), None)
        for key in list(_entity_counts_cache):
            if conn in _entity_counts_cache[key][0]:
                _entity_counts_cache.pop(key, None)
                _entity_counts_bounds.pop(key, None)
        for key in list(_has_superseded_cache):
            if conn in _has_superseded_cache[key][0]:
                _has_superseded_cache.pop(key, None)


def clear_caches() -> None:
    """Drop all connection caches (call on server shutdown)."""
    with _cache_lock:
        _entity_counts_cache.clear()
        _entity_counts_bounds.clear()
        _aliases_cache.clear()
        _has_superseded_cache.clear()
        _open_conflicts_pairs_cache.clear()
        _usage_writes.clear()


def _note_usage_writes(conn: sqlite3.Connection, rows: int) -> None:
    with _cache_lock:
        entry = _usage_writes.pop(id(conn), None)
        previous = entry[1] if entry is not None and entry[0] is conn else 0
        _usage_writes[id(conn)] = (conn, previous + rows)
        while len(_usage_writes) > 4 * _GENERIC_CACHE_MAX:
            _usage_writes.popitem(last=False)


def _change_marker(conn: sqlite3.Connection) -> tuple[int, int]:
    """Changes to this file: commits by other connections (`data_version`), and this
    connection's own writes apart from `_touch`'s usage counts."""
    version = int(conn.execute("PRAGMA data_version").fetchone()[0])
    with _cache_lock:
        entry = _usage_writes.get(id(conn))
        usage = entry[1] if entry is not None and entry[0] is conn else 0
    return version, conn.total_changes - usage


def entity_counts(ctx: Context, now: str | None = None) -> dict[str, tuple[str, int]]:
    """Cached `{casefold_entity: (most_common_spelling, valid_fact_count)}` for `ctx`.

    Counted inside SQLite so no fact row is read into Python, and cached until a file
    changes (excluding `_touch` usage writes) or a fact crosses a `valid_from`/`valid_to`
    boundary. Shared by `_generic_entities` and F10 entity-drift hints.
    """
    stamp = now if now is not None else _now()
    conns = tuple(ctx.connections())
    key = (
        tuple(id(conn) for conn in conns),
        tuple(_change_marker(conn) for conn in conns),
        ctx.scope.agent,
    )
    with _cache_lock:
        cached = _entity_counts_cache.get(key)
        bounds = _entity_counts_bounds.get(key)
        if (
            cached is not None
            and bounds is not None
            and bounds[0] <= stamp < bounds[1]
            and all(a is b for a, b in zip(cached[0], conns, strict=True))
        ):
            _entity_counts_cache.move_to_end(key)
            return cached[1]
    # Track exact spelling counts per casefolded entity so we return the canonical spelling.
    per_cf: dict[str, dict[str, int]] = {}
    floor_ts = ""
    ceil_ts = "\uffff"
    for conn in conns:
        rows = conn.execute(
            "SELECT j.value AS entity, count(DISTINCT f.seq) AS n "
            "FROM facts f, json_each(f.entities) j "
            f"WHERE {is_valid_sql('f')} AND {ctx.visible_sql(conn, alias='f')} "
            "GROUP BY j.value",
            {"now": stamp, **ctx.params},
        )
        for row in rows:
            raw_name = str(row["entity"]).strip()
            cf = raw_name.casefold()
            if cf:
                bucket = per_cf.setdefault(cf, {})
                bucket[raw_name] = bucket.get(raw_name, 0) + int(row["n"])
        b_row = conn.execute(
            "SELECT "
            "  max(CASE WHEN f.valid_from <= :now THEN f.valid_from END) AS max_vf_past, "
            "  max(CASE WHEN f.valid_to IS NOT NULL AND f.valid_to <= :now "
            "    THEN f.valid_to END) AS max_vt_past, "
            "  min(CASE WHEN f.valid_from > :now THEN f.valid_from END) AS min_vf_future, "
            "  min(CASE WHEN f.valid_to IS NOT NULL AND f.valid_to > :now "
            "    THEN f.valid_to END) AS min_vt_future "
            f"FROM facts f WHERE f.superseded_by IS NULL AND f.retracted_at IS NULL "
            f"AND {ctx.visible_sql(conn, alias='f')}",
            {"now": stamp, **ctx.params},
        ).fetchone()
        if b_row is not None:
            for past_val in (b_row["max_vf_past"], b_row["max_vt_past"]):
                if past_val is not None and str(past_val) > floor_ts:
                    floor_ts = str(past_val)
            for fut_val in (b_row["min_vf_future"], b_row["min_vt_future"]):
                if fut_val is not None and str(fut_val) < ceil_ts:
                    ceil_ts = str(fut_val)
    result: dict[str, tuple[str, int]] = {}
    for cf, spellings in per_cf.items():
        total_n = sum(spellings.values())
        best_spelling = max(spellings.items(), key=lambda kv: (kv[1], kv[0]))[0]
        result[cf] = (best_spelling, total_n)
    with _cache_lock:
        _entity_counts_cache[key] = (conns, result)
        _entity_counts_bounds[key] = (floor_ts, ceil_ts)
        _entity_counts_cache.move_to_end(key)
        while len(_entity_counts_cache) > _GENERIC_CACHE_MAX:
            evicted_key, _ = _entity_counts_cache.popitem(last=False)
            _entity_counts_bounds.pop(evicted_key, None)
    return result


def _generic_entities(ctx: Context, total: int, now: str) -> set[str]:
    """Entities that represent the scope or appear too widely to signal a conflict."""
    generic = {ctx.scope.business.casefold(), ctx.scope.agent.casefold()}
    if total < GENERIC_ENTITY_MIN_FACTS:
        return generic
    counts = entity_counts(ctx, now)
    cutoff = total * GENERIC_ENTITY_FREQ_RATIO
    frequent = {name for name, (_disp, freq) in counts.items() if freq >= cutoff}
    return generic | frequent


# Control characters (NUL above all: the FTS5 query parser stops reading at it and reports
# an unterminated string). The tokenizers treat them as separators, so a space is the same.
_CONTROL = re.compile(r"[\x00-\x1f\x7f-\x9f]")


def _quoted(text: str) -> str:
    """`text` as one FTS5 string, so the index's own tokenizer splits it.

    A hand-made split can disagree with the tokenizer (it does at a combining accent, where
    `unicode61` keeps one token), and then the phrase would never match what is indexed.
    Quotes are doubled and control characters become spaces, so no text can make the
    query a syntax error.
    """
    return '"' + _CONTROL.sub(" ", text).replace('"', '""') + '"'


def _shared_entity_rows(
    ctx: Context, wanted: set[str], topic_tokens: set[str], now: str
) -> list[tuple[sqlite3.Connection, sqlite3.Row]]:
    """Valid visible facts whose `entities` column mentions one of `wanted`.

    The word index answers this, so no fact row is read only to be skipped (the lookup still
    gets slower as more facts mention the entity). The match is on word tokens and is
    therefore a superset of "has exactly this entity"; the caller still compares the entity
    names themselves. When more than `SIMILAR_CANDIDATE_LIMIT` facts in a file mention the
    entity, the ones that also share topic words come first.
    """
    named = sorted(name for name in wanted if _WORD.search(name))[:MAX_QUERY_TOKENS]
    # A name with no letter or digit (an emoji, "++") has no token in the word index.
    symbolic = sorted(wanted - set(named))[:MAX_QUERY_TOKENS]
    found: list[tuple[sqlite3.Connection, sqlite3.Row]] = []
    if named:
        phrases = [_quoted(name) for name in named]
        ranking = [
            *phrases,
            *(_quoted(token) for token in sorted(topic_tokens)[:MAX_QUERY_TOKENS]),
        ]
        # Every row that satisfies the left side also satisfies the right side through the
        # same phrase, so the right side never filters. It only lets topic words raise the
        # rank.
        match = f"(entities : ({' OR '.join(phrases)})) AND ({' OR '.join(ranking)})"
        for conn in ctx.connections():
            rows = conn.execute(
                "SELECT f.* FROM facts_fts JOIN facts f ON f.seq = facts_fts.rowid "
                f"WHERE facts_fts MATCH :q AND {is_valid_sql('f')} "
                f"AND {ctx.visible_sql(conn, alias='f')} "
                f"ORDER BY bm25(facts_fts, {_FACT_WEIGHTS}) LIMIT :lim",
                {"q": match, "now": now, "lim": SIMILAR_CANDIDATE_LIMIT, **ctx.params},
            ).fetchall()
            found.extend((conn, row) for row in rows)
    for name in symbolic:
        # Rare enough to afford the one pass SQLite makes over the entities column.
        for conn in ctx.connections():
            rows = conn.execute(
                "SELECT f.* FROM facts f WHERE EXISTS "
                "(SELECT 1 FROM json_each(f.entities) j WHERE trim(j.value) = :name) "
                f"AND {is_valid_sql('f')} AND {ctx.visible_sql(conn, alias='f')} LIMIT :lim",
                {"name": name, "now": now, "lim": SIMILAR_CANDIDATE_LIMIT, **ctx.params},
            ).fetchall()
            found.extend((conn, row) for row in rows)
    return found


def _linked_neighbors(ctx: Context, fact_id: str | None) -> set[str]:
    if not fact_id:
        return set()
    rows = ctx.business.execute(
        "SELECT CASE WHEN src_id = :id THEN dst_id ELSE src_id END AS other "
        "FROM edges WHERE src_id = :id OR dst_id = :id",
        {"id": fact_id},
    ).fetchall()
    return {str(r["other"]) for r in rows}


def _lexical_rows(
    ctx: Context, tokens: set[str], now: str
) -> list[tuple[sqlite3.Connection, sqlite3.Row]]:
    """The valid visible facts closest by word index to `tokens`, at most
    `SIMILAR_CANDIDATE_LIMIT` per file. Like `_shared_entity_rows`, a lookup: no fact row is
    read only to be skipped."""
    named = sorted(tokens)[:MAX_QUERY_TOKENS]
    if not named:
        return []
    match = " OR ".join(_quoted(token) for token in named)
    found: list[tuple[sqlite3.Connection, sqlite3.Row]] = []
    for conn in ctx.connections():
        rows = conn.execute(
            "SELECT f.* FROM facts_fts JOIN facts f ON f.seq = facts_fts.rowid "
            f"WHERE facts_fts MATCH :q AND {is_valid_sql('f')} "
            f"AND {ctx.visible_sql(conn, alias='f')} "
            f"ORDER BY bm25(facts_fts, {_FACT_WEIGHTS}) LIMIT :lim",
            {"q": match, "now": now, "lim": SIMILAR_CANDIDATE_LIMIT, **ctx.params},
        ).fetchall()
        found.extend((conn, row) for row in rows)
    return found


_VARIANT_CODE_RE = re.compile(
    r"(?<![A-Za-z0-9_.-])"
    r"([A-Za-z]{2,20})"
    r"(?:(?:[-_][A-Za-z0-9]+)*[-_][A-Za-z0-9]*\d[A-Za-z0-9]*|\d+[A-Za-z0-9]*)"
    r"(?![A-Za-z0-9_-]|(?:\.[A-Za-z0-9]))"
)
_VARIANT_URL_RE = re.compile(r"https?://\S+", re.IGNORECASE)
_IGNORED_VARIANT_STEMS = STOPWORDS | frozenset(
    {
        "rp",
        "idr",
        "usd",
        "sgd",
        "myr",
        "eur",
        "gbp",
        "jpy",
        "rm",
        "aud",
        "cad",
        "chf",
        "cny",
        "hkd",
        "krw",
        "thb",
        "vnd",
        "php",
        "jan",
        "januari",
        "january",
        "feb",
        "februari",
        "february",
        "mar",
        "maret",
        "march",
        "apr",
        "april",
        "mei",
        "may",
        "jun",
        "juni",
        "june",
        "jul",
        "juli",
        "july",
        "agu",
        "agust",
        "agustus",
        "aug",
        "august",
        "sep",
        "sept",
        "september",
        "okt",
        "oktober",
        "oct",
        "october",
        "nov",
        "november",
        "des",
        "desember",
        "dec",
        "december",
    }
)


def _extract_variant_codes(text: str) -> dict[str, set[str]]:
    """Map normalized alpha stem -> full alphanumeric code tokens (e.g. `SKU-B101` -> `sku`).

    Ignores currency amounts (`rp18000`), units (`15kg`, `30d`, `24h`, `100ml`, `10rb`, `50k`),
    ISO dates (`2026-01`), single-letter versions (`v1`/`v2`), month markers, and URLs.
    """
    cleaned = _VARIANT_URL_RE.sub(" ", text or "")
    codes: dict[str, set[str]] = {}
    for match in _VARIANT_CODE_RE.finditer(cleaned):
        raw = match.group(0)
        if len(raw) > 32:
            continue
        stem = match.group(1).casefold()
        if stem in _IGNORED_VARIANT_STEMS:
            continue
        codes.setdefault(stem, set()).add(raw.casefold())
    return codes


def _variant_codes_disjoint(
    codes_a: Mapping[str, set[str]], codes_b: Mapping[str, set[str]]
) -> bool:
    """True when two texts share a variant stem with disjoint code sets (distinct SKUs/items)."""
    for stem, values_a in codes_a.items():
        values_b = codes_b.get(stem)
        if values_b and values_a.isdisjoint(values_b):
            return True
    return False


def _words_and_figures(
    text: str, resource_ids: set[str], exclude: frozenset[str]
) -> tuple[set[str], set[str]]:
    """The words of `text` (any length: the `A` of "paket A" is the subject) and its numbers.

    Resource ids are cut out first: the digits inside a sheet id are not figures.
    """
    for rid in resource_ids:
        text = re.sub(re.escape(rid), " ", text, flags=re.IGNORECASE)
    return extract_content_tokens(text, exclude=exclude, min_length=1), extract_figures(text)


def _same_statement_new_figure(
    new: tuple[set[str], set[str]], other: tuple[set[str], set[str]]
) -> bool:
    new_words, new_figures = new
    other_words, other_figures = other
    if not (new_figures - other_figures) or not (other_figures - new_figures):
        return False
    shared = len(new_words & other_words)
    if shared < LEXICAL_MIN_SHARED_WORDS:
        return False
    return shared / max(1, min(len(new_words), len(other_words))) >= LEXICAL_MIN_OVERLAP_RATIO


def similar_facts(
    ctx: Context,
    text: str,
    entities: Sequence[str],
    keywords: Sequence[str],
    *,
    exclude_id: str | None = None,
    linked_ids: Sequence[str] = (),
    query_vec: Sequence[float] | None = None,
    kind: str = "volatile",
    slot: str | None = None,
    limit: int = 3,
) -> list[FactHit]:
    """Valid visible facts that share an entity (or strong semantic meaning) and overlap in topic.

    Filters out generic scope/high-frequency entities, boilerplate words, facts already linked
    as complementary via `edges`, and distinct external resource IDs. Never touches `use_count`.
    """
    wanted = {e.casefold().strip() for e in entities if e.strip()}
    cfg = ctx.scope.embeddings
    profile = embed.similarity_profile(cfg)
    sem_enabled = embed.is_enabled(cfg)
    # With no entity to share, two facts are linked by an entity-free model cut-off when the
    # model family has one, and otherwise by the lexical fallback (`_score_similar_candidates`).
    if limit <= 0:
        return []

    now = _now()
    total = _valid_fact_count(ctx)
    if total == 0:
        return []

    skip_linked = set(linked_ids) | _linked_neighbors(ctx, exclude_id)
    generic = _generic_entities(ctx, total, now)
    generic_words = frozenset(w.casefold() for g in generic for w in _WORD.findall(g))
    new_tokens = extract_content_tokens(text, " ".join(keywords), exclude=generic_words)
    new_res_ids = extract_resource_ids(text)

    vec: list[float] = []
    if sem_enabled:
        vec = (
            list(query_vec)
            if query_vec is not None
            else embed.embed_text(cfg, text, is_query=False) or []
        )

    # Candidates are looked up, not found by reading every fact row: the facts that mention
    # one of the entities and, for a model family with an entity-free cut-off, the facts
    # that close in meaning.
    candidates: dict[str, tuple[sqlite3.Connection, sqlite3.Row]] = {}
    if wanted:
        for conn, row in _shared_entity_rows(ctx, wanted, new_tokens, now):
            candidates.setdefault(str(row["id"]), (conn, row))
    else:
        for conn, row in _lexical_rows(ctx, new_tokens, now):
            candidates.setdefault(str(row["id"]), (conn, row))
    if vec and profile.conflict_strict is not None:
        _, close_rows = embed.semantic_fact_scores(
            ctx,
            text,
            validity_sql=is_valid_sql("f"),
            time_param=now,
            min_similarity=profile.conflict_strict,
            query_vec=vec,
        )
        for fid, pair in close_rows.items():
            candidates.setdefault(fid, pair)
    # Every candidate is scored itself. The nearest-neighbour list of the whole file is no
    # substitute: it is cut at fifty, and look-alike facts about other subjects would push
    # the one fact that shares the entity out of it.
    sem_map = (
        embed.fact_similarities(ctx, ((conn, fid) for fid, (conn, _row) in candidates.items()), vec)
        if vec and candidates
        else {}
    )
    return _score_similar_candidates(
        ctx,
        text=text,
        wanted=wanted,
        generic=generic,
        generic_words=generic_words,
        new_tokens=new_tokens,
        new_res_ids=new_res_ids,
        candidates=candidates,
        sem_map=sem_map,
        profile=profile,
        skip_linked=skip_linked,
        exclude_id=exclude_id,
        kind=kind,
        slot=slot,
        limit=limit,
        lexical_fallback=not wanted,
    )


def similar_facts_after_seq(
    ctx: Context,
    text: str,
    entities: Sequence[str],
    keywords: Sequence[str],
    *,
    min_seq_by_conn: Mapping[sqlite3.Connection, int],
    exclude_id: str | None = None,
    linked_ids: Sequence[str] = (),
    query_vec: Sequence[float] | None = None,
    kind: str = "volatile",
    slot: str | None = None,
    limit: int = 3,
) -> list[FactHit]:
    """Like `similar_facts`, but restricted to facts written since a snapshot watermark.

    For the concurrency race between `similar_facts` and `create_fact`: a caller captures
    `SELECT coalesce(max(seq), 0)` per connection before its first check, then runs this
    under the write lock to catch rows a concurrent process committed in between. It only
    reads rows with `seq` above the watermark (typically zero), scores them with the exact
    same predicate as `similar_facts`, and never calls the embedding model: a semantic
    score, if any, comes from the already-stored vector of the candidate compared against
    the caller-supplied `query_vec`.
    """
    wanted = {e.casefold().strip() for e in entities if e.strip()}
    cfg = ctx.scope.embeddings
    profile = embed.similarity_profile(cfg)
    if limit <= 0:
        return []
    now = _now()
    candidates: dict[str, tuple[sqlite3.Connection, sqlite3.Row]] = {}
    for conn in ctx.connections():
        if conn not in min_seq_by_conn:
            # Without a watermark this "delta" would read every fact under the write lock.
            raise ValueError("similar_facts_after_seq needs a watermark for every file")
        min_seq = min_seq_by_conn[conn]
        for row in conn.execute(
            f"SELECT f.* FROM facts f WHERE f.seq > :min_seq AND {is_valid_sql('f')} "
            f"AND {ctx.visible_sql(conn, alias='f')}",
            {"min_seq": min_seq, "now": now, **ctx.params},
        ):
            candidates.setdefault(str(row["id"]), (conn, row))
    if not candidates:
        return []

    vec = list(query_vec) if query_vec else []
    total = _valid_fact_count(ctx)
    if total == 0:
        return []
    skip_linked = set(linked_ids) | _linked_neighbors(ctx, exclude_id)
    generic = _generic_entities(ctx, total, now)
    generic_words = frozenset(w.casefold() for g in generic for w in _WORD.findall(g))
    new_tokens = extract_content_tokens(text, " ".join(keywords), exclude=generic_words)
    new_res_ids = extract_resource_ids(text)
    sem_map = (
        embed.fact_similarities(ctx, ((conn, fid) for fid, (conn, _row) in candidates.items()), vec)
        if vec
        else {}
    )
    return _score_similar_candidates(
        ctx,
        text=text,
        wanted=wanted,
        generic=generic,
        generic_words=generic_words,
        new_tokens=new_tokens,
        new_res_ids=new_res_ids,
        candidates=candidates,
        sem_map=sem_map,
        profile=profile,
        skip_linked=skip_linked,
        exclude_id=exclude_id,
        kind=kind,
        slot=slot,
        limit=limit,
        lexical_fallback=not wanted,
    )


def _score_similar_candidates(
    ctx: Context,
    *,
    text: str,
    wanted: set[str],
    generic: set[str],
    generic_words: frozenset[str],
    new_tokens: set[str],
    new_res_ids: set[str],
    candidates: dict[str, tuple[sqlite3.Connection, sqlite3.Row]],
    sem_map: dict[str, float],
    profile: embed.SimilarityProfile,
    skip_linked: set[str],
    exclude_id: str | None,
    kind: str,
    slot: str | None = None,
    limit: int,
    lexical_fallback: bool = False,
) -> list[FactHit]:
    """The filtering/scoring predicate shared by `similar_facts` and the delta check.

    Scores each candidate against the new statement, applies the same guards (generic
    entities, resource ids, dated snapshots, variant/SKU codes) and returns the top `limit`.
    With `lexical_fallback` (the new fact names no entity), a candidate that shares none and
    is not close in meaning is still accepted when it is the same statement with a changed
    figure (`_same_statement_new_figure`).
    """
    new_profile = _words_and_figures(text, new_res_ids, generic_words) if lexical_fallback else None
    new_codes = _extract_variant_codes(text)
    scored: list[tuple[float, float, int, int, str, sqlite3.Connection, sqlite3.Row]] = []
    for fid, (conn, row) in candidates.items():
        if fid == exclude_id or fid in skip_linked:
            continue
        row_keys = set(row.keys())
        same_slot = bool(slot and "slot" in row_keys and row["slot"] == slot)
        if not same_slot and new_codes:
            cand_codes = _extract_variant_codes(str(row["text"]))
            if _variant_codes_disjoint(new_codes, cand_codes):
                continue
        row_entities = {e.casefold().strip() for e in _json_list(row["entities"]) if e.strip()}
        shared_ents = wanted & row_entities
        sem_sim = sem_map.get(fid, 0.0)

        # Close enough in meaning to count without a shared entity (never, for a model
        # family whose scores cannot tell two subjects on one template apart).
        close_alone = profile.conflict_strict is not None and sem_sim >= profile.conflict_strict
        if not shared_ents and not close_alone and not lexical_fallback:
            continue

        specific_shared = shared_ents - generic
        shared_ent_words = frozenset(w.casefold() for e in shared_ents for w in _WORD.findall(e))
        cand_tokens = extract_content_tokens(
            str(row["text"]),
            " ".join(_json_list(row["keywords"])),
            exclude=generic_words,
        )
        overlap_all = new_tokens & cand_tokens
        overlap_non_ent = overlap_all - shared_ent_words
        min_len = max(1, min(len(new_tokens), len(cand_tokens)))
        ratio_all = len(overlap_all) / min_len

        # Guard: two facts that name different external resources (two Google Sheets, two
        # URLs) are about two things unless their wording is nearly the same. A similarity
        # score does not override this: such facts are usually written on one template.
        cand_res_ids: set[str] | None = None
        if new_res_ids and ratio_all < RESOURCE_ID_OVERRIDE_RATIO:
            # Only looked up when it can decide something: the new text names a resource.
            cand_res_ids = extract_resource_ids(str(row["text"]))
            if cand_res_ids and new_res_ids.isdisjoint(cand_res_ids):
                continue

        # Guard: two volatile snapshots/logs explicitly dated to different calendar dates or
        # weeks (e.g. "Update 28 Nov" vs "Update 12 Nov", "Worklog W47" vs "W46") are separate
        # time-series observations, not contradictions.
        if (
            kind == "volatile"
            and row["kind"] == "volatile"
            and distinct_dated_snapshots(text, str(row["text"]))
        ):
            continue

        new_non_ent = new_tokens - shared_ent_words
        cand_non_ent = cand_tokens - shared_ent_words

        accepted = False
        if close_alone or (specific_shared and sem_sim >= profile.conflict):
            accepted = True
        elif not shared_ents:
            # Only reached by the lexical fallback: nothing in common but the wording.
            # Here the wording is the whole case, so there is no override by similar wording
            # (as above): another resource is another subject, however alike the sentences.
            if cand_res_ids is None:
                cand_res_ids = extract_resource_ids(str(row["text"]))
            if new_res_ids and cand_res_ids and new_res_ids.isdisjoint(cand_res_ids):
                continue
            assert new_profile is not None
            accepted = _same_statement_new_figure(
                new_profile, _words_and_figures(str(row["text"]), cand_res_ids, generic_words)
            )
        elif specific_shared:
            if (
                (
                    len(overlap_non_ent) >= MIN_CONFLICT_SHARED_TOKENS
                    and ratio_all >= MIN_CONFLICT_OVERLAP_RATIO
                )
                or (len(overlap_non_ent) >= 1 and min_len <= SHORT_FACT_MAX_TOKENS)
                or (len(new_non_ent) <= 1 and len(cand_non_ent) <= 1 and len(overlap_all) >= 1)
            ):
                accepted = True
        elif (
            shared_ents
            and len(overlap_non_ent) >= MIN_GENERIC_SHARED_TOKENS
            and ratio_all >= GENERIC_ONLY_OVERLAP_RATIO
        ):
            # Only generic/scope entities shared (e.g. business name or frequent entity):
            # require strong lexical overlap on actual topic content.
            accepted = True

        if accepted:
            scored.append(
                (
                    ratio_all,
                    sem_sim,
                    len(overlap_non_ent),
                    len(specific_shared),
                    fid,
                    conn,
                    row,
                )
            )

    # Word overlap and cosine are on different scales (an E5 cosine of 0.85 is noise, a word
    # overlap of 0.85 is not), so they are never compared as numbers: each orders the
    # candidates, and the two orders are fused by rank, as `recall` fuses its signals.
    lexical_ranks = _competition_ranks({item[4]: item[0] for item in scored})
    semantic_ranks = _competition_ranks({item[4]: item[1] for item in scored}) if sem_map else {}
    fused = {
        fid: 1.0 / (RRF_K + rank)
        + (1.0 / (RRF_K + semantic_ranks[fid]) if fid in semantic_ranks else 0.0)
        for fid, rank in lexical_ranks.items()
    }
    scored.sort(
        key=lambda item: (-fused[item[4]], -item[2], -item[3], *_write_order(item[6]), item[4])
    )
    return [_hit(ctx, _Candidate(row, conn)) for *_, conn, row in scored[:limit]]
