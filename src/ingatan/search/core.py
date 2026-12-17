"""Recall: BM25 + trigram + entity match + recency, fused by reciprocal rank fusion."""

from __future__ import annotations

import hashlib
import sqlite3
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any

from ingatan import timeutil
from ingatan.db import transaction
from ingatan.errors import ValidationError
from ingatan.redact import MARKER, redact
from ingatan.scope import Context
from ingatan.search import (
    _cache,
    _lookups,
    _ranking,
    conflict_sim,
    embed,
    lexical,
    notes,
    stem_en,
    stem_id,
    stopwords,
    trust,
)
from ingatan.search._cache import (
    _cached_aliases,
    _has_superseded,
    _in_open_conflict,
    _json_dict,
    _json_list,
    _note_usage_writes,
    _now,
    _only_superseded_sql,
    _write_order,
    clear_caches,
    drop_connection_caches,
    entity_counts,
    entity_doc_freqs,
    is_valid_sql,
    open_conflict_ids,
)
from ingatan.search._lookups import (
    MAX_SUPERSEDE_CHAIN,
    SUPERSEDED_CANDIDATES_PER_SIGNAL,
    _admit_superseded,
    _date_window_matches,
    _derived_source_ids,
    _derived_source_ids_batch,
    _event_dates_batch,
    _exec_touch_sql,
    _related_hits,
    _swap_superseded,
    _window_membership,
)
from ingatan.search._ranking import (
    CONFIDENCE_CHECK_FIRST,
    _apply_coverage_bonus,
    _apply_date_and_entity_signals,
    _apply_noise_and_tail_gates,
    _apply_temporal_and_metadata_factors,
    _collect_semantic_signals,
    _newer_of_a_pair_first,
    _open_conflict_pairs_for,
    _score_rrf_signals,
)
from ingatan.search.aliases import expand_query_with_aliases
from ingatan.search.conflict_sim import similar_facts, similar_facts_after_seq
from ingatan.search.dates import (
    DateWindow,
    parse_between,
    parse_query_date_window,
    parse_temporal_hints,
)
from ingatan.search.entity_graph import (
    BRIDGE_MAX_IN_POOL_TEXT_CHARS,
    ENTITY_BRIDGE_IN_POOL_WEIGHT,
    ENTITY_BRIDGE_WEIGHT,
    expand_bridge_entities,
)
from ingatan.search.feedback import feedback_for_fact, feedback_for_facts
from ingatan.search.lexical import (
    _WORD,
    ALIAS_WEIGHT,
    BIGRAM_PHRASE_WEIGHT,
    EXPANDED_WEIGHT,
    IDENTIFIER_WEIGHT,
    LITERAL_MIN_QUERY,
    LITERAL_TRIGGER_HITS,
    LITERAL_WEIGHT,
    MAX_QUERY_TOKENS,
    MIN_TRIGRAM_LENGTH,
    PHRASE_WEIGHT,
    QUALIFIER_WEIGHT,
    _bigram_phrases,
    _bm25_scores,
    _Candidate,
    _expansions,
    _fact_matches,
    _literal_scores,
    _match,
    _qualifier_phrases,
    _row_blob,
    _term_coverage,
    _tokens,
    _tri_expansions,
)
from ingatan.search.mmr import (
    MMR_MIN_POOL,
    MMR_POOL_MULT,
    partition_long_identifier_eligibility,
    select_mmr,
)
from ingatan.search.notes import DEFAULT_NOTES_LIMIT, NoteHit, _notes
from ingatan.search.stopwords import (
    CONFLICT_NOISE_WORDS,
    STOPWORDS,
    extract_identifier_parts,
    extract_identifier_phrases,
    extract_quoted_phrases,
)
from ingatan.search.vocab import fact_term_dfs

# Backward-compatible re-exports of moved constants, caches, and private helpers.
GENERIC_ENTITY_FREQ_RATIO = _cache.GENERIC_ENTITY_FREQ_RATIO
GENERIC_ENTITY_MIN_FACTS = _cache.GENERIC_ENTITY_MIN_FACTS
_GENERIC_CACHE_MAX = _cache._GENERIC_CACHE_MAX
_TIER_ORDER = _cache._TIER_ORDER
_aliases_cache = _cache._aliases_cache
_cache_lock = _cache._cache_lock
_change_marker = _cache._change_marker
_entity_counts_bounds = _cache._entity_counts_bounds
_entity_counts_cache = _cache._entity_counts_cache
_generic_cache = _cache._generic_cache
_generic_entities = _cache._generic_entities
_has_superseded_cache = _cache._has_superseded_cache
_open_conflict_ids = _cache._open_conflict_ids
_open_conflicts_pairs_cache = _cache._open_conflicts_pairs_cache
_usage_writes = _cache._usage_writes
_valid_fact_count = _cache._valid_fact_count
MAX_HOPS = _lookups.MAX_HOPS
MAX_RELATED = _lookups.MAX_RELATED
_RELATED_LOOKUP_CHUNK = _lookups._RELATED_LOOKUP_CHUNK
_fact_dates_for_pool = _lookups._fact_dates_for_pool
_live_successors = _lookups._live_successors
_neighbor_map = _lookups._neighbor_map
_rows_by_id = _lookups._rows_by_id
CONFIDENCE_MIN_FACTOR = _ranking.CONFIDENCE_MIN_FACTOR
OVERDUE_FACTOR = _ranking.OVERDUE_FACTOR
RECENCY_BOOST = _ranking.RECENCY_BOOST
RECENCY_HALF_LIFE_DAYS = _ranking.RECENCY_HALF_LIFE_DAYS
ROLE_BOOST = _ranking.ROLE_BOOST
USAGE_BOOST = _ranking.USAGE_BOOST
USAGE_COUNT_SATURATION = _ranking.USAGE_COUNT_SATURATION
USAGE_HALF_LIFE_DAYS = _ranking.USAGE_HALF_LIFE_DAYS
VERIFIED_BOOST = _ranking.VERIFIED_BOOST
_freshness_factor = _ranking._freshness_factor
_usage_factor = _ranking._usage_factor
GENERIC_ONLY_OVERLAP_RATIO = conflict_sim.GENERIC_ONLY_OVERLAP_RATIO
LEXICAL_MIN_OVERLAP_RATIO = conflict_sim.LEXICAL_MIN_OVERLAP_RATIO
LEXICAL_MIN_SHARED_WORDS = conflict_sim.LEXICAL_MIN_SHARED_WORDS
MIN_CONFLICT_OVERLAP_RATIO = conflict_sim.MIN_CONFLICT_OVERLAP_RATIO
MIN_CONFLICT_SHARED_TOKENS = conflict_sim.MIN_CONFLICT_SHARED_TOKENS
MIN_GENERIC_SHARED_TOKENS = conflict_sim.MIN_GENERIC_SHARED_TOKENS
RESOURCE_ID_OVERRIDE_RATIO = conflict_sim.RESOURCE_ID_OVERRIDE_RATIO
SHORT_FACT_MAX_TOKENS = conflict_sim.SHORT_FACT_MAX_TOKENS
SIMILAR_CANDIDATE_LIMIT = conflict_sim.SIMILAR_CANDIDATE_LIMIT
_IGNORED_VARIANT_STEMS = conflict_sim._IGNORED_VARIANT_STEMS
_VARIANT_CODE_RE = conflict_sim._VARIANT_CODE_RE
_VARIANT_URL_RE = conflict_sim._VARIANT_URL_RE
_extract_variant_codes = conflict_sim._extract_variant_codes
_lexical_rows = conflict_sim._lexical_rows
_linked_neighbors = conflict_sim._linked_neighbors
_same_statement_new_figure = conflict_sim._same_statement_new_figure
_score_similar_candidates = conflict_sim._score_similar_candidates
_shared_entity_rows = conflict_sim._shared_entity_rows
_variant_codes_disjoint = conflict_sim._variant_codes_disjoint
_words_and_figures = conflict_sim._words_and_figures
CANDIDATES_PER_SIGNAL = lexical.CANDIDATES_PER_SIGNAL
COVERAGE_WEIGHT = lexical.COVERAGE_WEIGHT
DATE_WEIGHT = lexical.DATE_WEIGHT
LEXICAL_TAIL_RATIO = lexical.LEXICAL_TAIL_RATIO
MAX_EXPANDED_TOKENS = lexical.MAX_EXPANDED_TOKENS
MIN_CORPUS_FOR_TAIL_GATE = lexical.MIN_CORPUS_FOR_TAIL_GATE
MIN_NOISE_GATE_QUERY_TOKENS = lexical.MIN_NOISE_GATE_QUERY_TOKENS
NEAR_DATE_DAYS = lexical.NEAR_DATE_DAYS
NEAR_DATE_WEIGHT = lexical.NEAR_DATE_WEIGHT
PROPER_NOUN_WEIGHT = lexical.PROPER_NOUN_WEIGHT
RRF_K = lexical.RRF_K
SEMANTIC_PRF_WEIGHT = lexical.SEMANTIC_PRF_WEIGHT
SEMANTIC_WEIGHT = lexical.SEMANTIC_WEIGHT
TEMPORAL_SOFT_WEIGHT = lexical.TEMPORAL_SOFT_WEIGHT
USER_CHUNK_BOOST = lexical.USER_CHUNK_BOOST
_CLAUSE_BOUNDARY_RE = lexical._CLAUSE_BOUNDARY_RE
_CONNECTIVE_WORDS = lexical._CONNECTIVE_WORDS
_CONTROL = lexical._CONTROL
_FACT_WEIGHTS = lexical._FACT_WEIGHTS
_FIRST_PERSON_QUERY_RE = lexical._FIRST_PERSON_QUERY_RE
_IN_WINDOW_SQL = lexical._IN_WINDOW_SQL
_MENTION_OVERLAP_SQL = lexical._MENTION_OVERLAP_SQL
_competition_ranks = lexical._competition_ranks
_entity_count = lexical._entity_count
_escape_like = lexical._escape_like
_fold = lexical._fold
_is_first_person_user_query = lexical._is_first_person_user_query
_is_proper_noun_token = lexical._is_proper_noun_token
_matched_term_count = lexical._matched_term_count
_quoted = lexical._quoted
MIN_NOTES_FOR_TAIL_GATE = notes.MIN_NOTES_FOR_TAIL_GATE
NOTE_TAIL_RATIO = notes.NOTE_TAIL_RATIO
_NOTE_FTS_WEIGHTS = notes._NOTE_FTS_WEIGHTS
_NOTE_TRI_WEIGHTS = notes._NOTE_TRI_WEIGHTS
_NOTE_WEIGHTS = notes._NOTE_WEIGHTS
extract_content_tokens = stopwords.extract_content_tokens
extract_resource_ids = stopwords.extract_resource_ids
_REEXPORTS_KEEPALIVE = (embed, stem_en, stem_id, trust)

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
    "entity_doc_freqs",
    "is_valid_sql",
    "open_conflict_ids",
    "recall",
    "similar_facts",
    "similar_facts_after_seq",
    "status_of",
    "touch_facts",
]

CATEGORIES = ("fact", "rule", "procedure", "preference")

MAX_QUERY_CHARS = 1000
MAX_RECALL_LIMIT = 50

# Recall-miss log bounds (F14, D8): opt-in via `[stats] record_misses = true`.
MAX_RECALL_MISS_ROWS = 500
RECALL_MISS_RETENTION_DAYS = 60

# How long a recall waits for a locked file to count its hits as used (see `_touch`).
TOUCH_BUSY_TIMEOUT_MS = 250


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
    replaces: str | None = None
    abstract: str = ""
    relation: str | None = None
    event_dates: tuple[str, ...] = ()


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


def status_of(
    ctx: Context,
    fact_row: Mapping[str, Any] | sqlite3.Row,
    *,
    open_conflicts: set[str] | None = None,
    misleading_ids: set[str] | None = None,
) -> str:
    """`valid`, `check first`, `possible conflict` (both joined with a comma),
    or for a closed fact `retracted` / `superseded` / `expired`."""
    row: Any = fact_row
    now = _now()
    keys = row.keys()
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
    in_conflict = (
        row["id"] in open_conflicts
        if open_conflicts is not None
        else _in_open_conflict(ctx, row["id"])
    )
    if in_conflict:
        parts.append("possible conflict")
    return ", ".join(parts) if parts else "valid"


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
    relation: str | None = None,
    event_dates: tuple[str, ...] = (),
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
        relation=relation,
        event_dates=event_dates,
    )


def touch_facts(ctx: Context, fact_ids: Sequence[str]) -> None:
    """Increment `use_count` and update `last_used` / `last_accessed_at` for visible fact ids."""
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
    """Count the returned facts as used. Best effort: a busy file skips the count."""
    now = _now()
    by_conn: dict[int, tuple[sqlite3.Connection, list[str]]] = {}
    for hit in hits:
        conn = pool[hit.id].conn
        by_conn.setdefault(id(conn), (conn, []))[1].append(hit.id)
    for conn, ids in by_conn.values():
        before = conn.total_changes
        if conn.in_transaction:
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
    """Facts (both files, visibility applied), document notes, and related facts."""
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
    quoted = extract_quoted_phrases(search_query or "")
    if quoted:
        seen_p = {p.casefold() for p in phrases}
        for q in quoted:
            if q.casefold() not in seen_p:
                phrases.append(q)
                seen_p.add(q.casefold())
    identifier_terms = extract_identifier_parts(search_query or "")
    bigrams = _bigram_phrases(search_query)
    qualifiers = _qualifier_phrases(search_query)

    alias_phrases = (
        expand_query_with_aliases(ctx, search_query, aliases=_cached_aliases(ctx))
        if search_query
        else []
    )
    alias_terms = [p for p in alias_phrases if _WORD.search(p)][:MAX_QUERY_TOKENS]
    alias_tri = [p for p in alias_terms if len(p) >= MIN_TRIGRAM_LENGTH]

    pool: dict[str, _Candidate] = {}
    lexical_strength: dict[str, float] = {}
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
    identifier_bm = lexical("identifier", "facts_fts", identifier_terms)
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

    extra = _expansions(tokens)
    extra_tri = _tri_expansions(tokens)
    exp_word_bm = lexical("exp_word", "facts_fts", extra, lexical_strength)
    exp_tri_bm = lexical("exp_tri", "facts_tri", extra_tri, lexical_strength)

    query_vec, sem_scores, prf_scores = _collect_semantic_signals(
        ctx,
        query=query,
        search_query=search_query,
        temporal_only=temporal_only,
        validity_sql=validity_sql,
        superseded_sql=_only_superseded_sql("f"),
        time_param=time_param,
        category=category,
        between_window=between_window,
        superseded_in_play=superseded_in_play,
        pool=pool,
        sup_rows=sup_rows,
        sup_signals=sup_signals,
        signal_scores=signal_scores,
    )

    live_ends: dict[str, tuple[sqlite3.Row, sqlite3.Connection]] = {}
    if sup_rows:
        admitted, live_ends = _admit_superseded(
            ctx,
            pool,
            sup_rows,
            sup_signals,
            now=time_param,
            category=category,
            max_chain=MAX_SUPERSEDE_CHAIN,
        )
        for old in admitted:
            row, conn = sup_rows[old]
            pool[old] = _Candidate(row, conn)
            for name, share in sup_signals[old].items():
                live, strength = signal_scores[name]
                live[old] = share
                if strength is not None:
                    strength[old] = max(strength.get(old, 0.0), share)

    if window is not None and not non_stop_tokens:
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

    _score_rrf_signals(
        (
            (word_bm, 1.0, "word"),
            (tri_bm, 1.0, "tri"),
            (phrase_bm, PHRASE_WEIGHT, "phrase"),
            (identifier_bm, IDENTIFIER_WEIGHT, "identifier"),
            (literal_bm, LITERAL_WEIGHT, "literal"),
            (bigram_bm, BIGRAM_PHRASE_WEIGHT, "bigram"),
            (qualifier_bm, QUALIFIER_WEIGHT, "qualifier"),
            (alias_word_bm, ALIAS_WEIGHT, "alias_word"),
            (alias_tri_bm, ALIAS_WEIGHT, "alias_tri"),
            (exp_word_bm, EXPANDED_WEIGHT, "exp_word"),
            (exp_tri_bm, EXPANDED_WEIGHT, "exp_tri"),
        ),
        sem_scores,
        prf_scores,
        scores,
        _record,
    )

    date_scores = _window_membership(pool, window) if window is not None else {}
    near_date_scores, entity_counts_map, total_valid = _apply_date_and_entity_signals(
        ctx,
        pool,
        scores,
        query=query,
        alias_phrases=alias_phrases,
        window=window,
        between_window=between_window,
        date_scores=date_scores,
        validity_sql=validity_sql,
        time_param=time_param,
        record_fn=_record,
    )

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

    corpus_dfs = fact_term_dfs(ctx, non_noise) if pool and len(non_noise) >= 2 else {}
    _apply_coverage_bonus(
        pool,
        target_terms,
        blobs,
        word_sets,
        cov_counts,
        matched_indices_by_fact,
        scores,
        coverage_bonuses,
        corpus_dfs=corpus_dfs,
        total_valid=total_valid,
    )

    dropped: dict[str, str] | None = {} if explain else None
    pre_gate_ids = set(pool)
    pool = _apply_noise_and_tail_gates(
        ctx,
        pool,
        tokens=tokens,
        non_noise=non_noise,
        target_terms=target_terms,
        extra=extra,
        total_valid=total_valid,
        blobs=blobs,
        word_sets=word_sets,
        specific_counts=specific_counts,
        matched_indices_by_fact=matched_indices_by_fact,
        entity_counts=entity_counts_map,
        phrase_bm=phrase_bm,
        identifier_bm=identifier_bm,
        literal_bm=literal_bm,
        sem_scores=sem_scores,
        alias_word_bm=alias_word_bm,
        alias_tri_bm=alias_tri_bm,
        date_scores=date_scores,
        near_date_scores=near_date_scores,
        lexical_strength=lexical_strength,
        window=window,
        between_window=between_window,
        validity_sql=validity_sql,
        time_param=time_param,
        category=category,
        match_tokens=_match(tokens),
        dropped=dropped,
    )
    gate_rejected = pre_gate_ids - set(pool)
    for fid in gate_rejected:
        scores.pop(fid, None)
        if details is not None:
            details.pop(fid, None)
        if coverage_bonuses is not None:
            coverage_bonuses.pop(fid, None)

    if pool:
        seed_candidates = [
            (fid, pool[fid], scores[fid])
            for fid in sorted(pool, key=lambda i: (-round(scores[i], 12), i))
        ]
        bridge_scores, bridge_candidates = expand_bridge_entities(
            ctx,
            seed_candidates=seed_candidates,
            query=query,
            query_tokens={t.casefold() for t in tokens},
            validity_sql=validity_sql,
            time_param=time_param,
            category=category,
            between_window=between_window,
            total_valid=total_valid,
        )
        if bridge_scores:
            already_in_pool = set(pool)
            skipped_rejected: set[str] = set()
            for fid, cand in bridge_candidates.items():
                if (
                    fid in gate_rejected
                    and len(str(cand.row["text"])) > BRIDGE_MAX_IN_POOL_TEXT_CHARS
                ):
                    skipped_rejected.add(fid)
                    continue
                if fid not in pool:
                    pool[fid] = cand
                    scores[fid] = 0.0
            for fid, rank in _competition_ranks(bridge_scores).items():
                if fid in skipped_rejected or fid not in pool:
                    continue
                if fid not in already_in_pool:
                    weight = ENTITY_BRIDGE_WEIGHT
                elif len(str(pool[fid].row["text"])) <= BRIDGE_MAX_IN_POOL_TEXT_CHARS:
                    weight = ENTITY_BRIDGE_IN_POOL_WEIGHT
                else:
                    weight = 0.0
                if weight <= 0.0:
                    continue
                delta = weight / (RRF_K + rank)
                scores[fid] += delta
                _record(fid, "entity_bridge", rank, bridge_scores[fid], weight, delta)

    reference = timeutil.parse(time_param)
    (
        doubted,
        feedback_summaries,
        misleading_ids,
        role_boosts,
        freshness,
        overdue_factors,
        usage_factors,
        feedback_factors,
    ) = _apply_temporal_and_metadata_factors(
        ctx,
        pool,
        scores,
        live_ends=live_ends,
        window=window,
        temporal_hints=temporal_hints,
        reference=reference,
        time_param=time_param,
        resolved_as_of=resolved_as_of,
        non_stop_tokens=non_stop_tokens,
        specific_counts=specific_counts,
        entity_counts=entity_counts_map,
        sem_scores=sem_scores,
        phrase_bm=phrase_bm,
        alias_word_bm=alias_word_bm,
        record_fn=_record,
        explain=explain,
    )

    def _effective_row(fid: str, cand: _Candidate) -> sqlite3.Row:
        end = live_ends.get(fid)
        return end[0] if end is not None else cand.row

    eff_rows = {fid: _effective_row(fid, c) for fid, c in pool.items()}
    stamps = sorted({row["valid_from"] for row in eff_rows.values()})
    ordinal = {stamp: float(i) for i, stamp in enumerate(stamps)}
    recency = {i: ordinal[eff_rows[i]["valid_from"]] for i in pool}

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
    lexical_ids = (
        set(word_bm)
        | set(tri_bm)
        | set(phrase_bm)
        | set(identifier_bm)
        | set(literal_bm)
        | set(bigram_bm)
        | set(qualifier_bm)
        | set(alias_word_bm)
        | set(alias_tri_bm)
        | set(exp_word_bm)
        | set(exp_tri_bm)
    )
    semantic_only_ids = {
        fid
        for fid in ordered
        if fid not in lexical_ids and (fid in sem_scores or fid in prf_scores or fid in replaces)
    }
    eligible_ids, demoted_ids = partition_long_identifier_eligibility(
        ordered,
        pool,
        scores,
        query=query,
        semantic_only_ids=semantic_only_ids,
    )
    ordered = [*eligible_ids, *demoted_ids]
    conflict_pairs: set[tuple[str, str]] = (
        _open_conflict_pairs_for(ctx, [fid for fid in ordered if fid in doubted])
        if doubted
        else set()
    )
    moved: set[str] = set()
    window_cap = max(MMR_MIN_POOL, limit * MMR_POOL_MULT)
    if demoted_ids:
        eff_limit = min(len(eligible_ids), window_cap) if doubted else limit
        selected = select_mmr(
            eligible_ids,
            pool,
            scores,
            limit=eff_limit,
            conflict_pairs=conflict_pairs,
            mmr_lambda=ctx.scope.mmr_lambda,
        )
        target_len = min(len(ordered), window_cap) if doubted else limit
        if len(selected) < target_len:
            selected.extend(demoted_ids[: target_len - len(selected)])
        ordered = selected
    else:
        eff_limit = min(len(ordered), window_cap) if doubted else limit
        ordered = select_mmr(
            ordered,
            pool,
            scores,
            limit=eff_limit,
            conflict_pairs=conflict_pairs,
            mmr_lambda=ctx.scope.mmr_lambda,
        )
    if doubted:
        ordered, moved = _newer_of_a_pair_first(
            ctx,
            ordered,
            pool,
            doubted,
            reference=reference,
            conflict_pairs=conflict_pairs,
        )
    ordered = ordered[:limit]
    for fact_id in ordered:
        pool[fact_id].score = scores[fact_id]
    inferred_ordered = [
        i
        for i in ordered
        if "basis" in set(pool[i].row.keys()) and pool[i].row["basis"] == "inferred"
    ]
    derived_by_id = _derived_source_ids_batch(ctx, inferred_ordered) if inferred_ordered else {}
    event_dates_by_id = _event_dates_batch(ordered, pool) if ordered else {}
    hits = [
        _hit(
            ctx,
            pool[i],
            as_of=resolved_as_of,
            open_conflicts=doubted,
            misleading_ids=misleading_ids,
            replaces=replaces.get(i),
            derived_by_id=derived_by_id,
            event_dates=event_dates_by_id.get(i, ()),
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
            pool=pool,
        )
        if include_related and hits
        else []
    )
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
