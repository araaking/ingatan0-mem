"""Lexical tokenization, FTS5 matching, BM25/literal scoring, and term coverage."""

from __future__ import annotations

import re
import sqlite3
import unicodedata
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from itertools import pairwise
from typing import Any

from ingatan.scope import Context
from ingatan.search import stem_en, stem_id
from ingatan.search._cache import _json_dict, _json_list
from ingatan.search.dates import DateWindow
from ingatan.search.stopwords import STOPWORDS

RRF_K = 60
CANDIDATES_PER_SIGNAL = 50
MAX_QUERY_TOKENS = 40
MIN_TRIGRAM_LENGTH = 3
MAX_EXPANDED_TOKENS = 60
# Weight of the two "expanded" signals (affix-stripped roots of the query words) in the
# fusion, against 1.0 for an exact signal.
EXPANDED_WEIGHT = 0.25
# A lexical hit this far below the best hit of its own index and file is a weak tail hit.
LEXICAL_TAIL_RATIO = 0.25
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
# Identifier split (G1): camelCase / snake / kebab pieces of query tokens as a weak extra signal.
IDENTIFIER_WEIGHT = 0.35
# Literal fallback (G1): exact `LIKE` substring hits (error codes, paths).
LITERAL_WEIGHT = 0.75
LITERAL_MIN_QUERY = 3
LITERAL_TRIGGER_HITS = 3
# Query-term coverage weight in RRF scale.
COVERAGE_WEIGHT = 1.5
# Conversation context: how much of the question the candidates near a fact in the same
# conversation cover, in the same scale as `COVERAGE_WEIGHT`. It stays below that weight so that
# the words of the fact itself always count for more than the words said around it.
CONVERSATION_WEIGHT = 1.0
# Turns after which a mention counts for 1/e. An agent session moves from one subject to the
# next, so a word said fifty turns ago is no context. 3 to 15 rank alike.
CONVERSATION_SPAN = 8.0
# Saturation of repeated mentions inside one conversation (`n / (n + k)`, the BM25 `k1`): the
# tenth turn about a subject says little more than the third, so a long talk cannot win on size.
CONVERSATION_K = 1.2
# Proper-noun weight inside IDF term coverage.
PROPER_NOUN_WEIGHT = 1.45
# Relative boost for user-turn dialogue digest chunks on first-person queries.
USER_CHUNK_BOOST = 1.16
# Pseudo-relevance feedback (RM3-lite) lexical 2nd-pass weight (opt-in via `lexical_prf=True`).
LEXICAL_PRF_WEIGHT = 0.25
LEXICAL_PRF_LIMIT = 20
_HYDRATE_CHUNK = 250
_VOCAB_CHUNK = 250
# Noise gate / tail gates thresholds.
MIN_NOISE_GATE_QUERY_TOKENS = 3
MIN_CORPUS_FOR_TAIL_GATE = 8

# Column weights for bm25(): (text, entities, keywords).
_FACT_WEIGHTS = "1.0, 3.0, 2.0"

# English connectives that carry no topic, dropped from every query.
_CONNECTIVE_WORDS = frozenset({"and", "or", "not"})
_WORD = re.compile(r"[^\W_]+", re.UNICODE)
_CLAUSE_BOUNDARY_RE = re.compile(r"[,.;:!?()\n]+")
_FIRST_PERSON_QUERY_RE = re.compile(
    r"\b(?:i|i'm|i've|i'd|my|me|mine|aku|saya|punyaku|milikku)\b",
    re.IGNORECASE,
)
# Control characters (NUL above all: the FTS5 query parser stops reading at it and reports
# an unterminated string). The tokenizers treat them as separators, so a space is the same.
_CONTROL = re.compile(r"[\x00-\x1f\x7f-\x9f]")

_MENTION_OVERLAP_SQL = (
    "EXISTS (SELECT 1 FROM fact_dates fd "
    "WHERE fd.fact_seq = f.seq AND fd.d_start <= :d_end AND fd.d_end >= :d_start)"
)
_IN_WINDOW_SQL = (
    f"((f.valid_from >= :w_start AND f.valid_from <= :w_end) OR {_MENTION_OVERLAP_SQL})"
)


@dataclass
class _Candidate:
    row: sqlite3.Row
    conn: sqlite3.Connection
    score: float = 0.0
    _keys: frozenset[str] | None = field(default=None, repr=False, compare=False)
    _entities: list[str] | None = field(default=None, repr=False, compare=False)
    _keywords: list[str] | None = field(default=None, repr=False, compare=False)
    _source: dict[str, Any] | None = field(default=None, repr=False, compare=False)
    _blob: str | None = field(default=None, repr=False, compare=False)
    _word_set: set[str] | None = field(default=None, repr=False, compare=False)
    _text_word_set: set[str] | None = field(default=None, repr=False, compare=False)
    _mmr_tokens: dict[tuple[str, ...], set[str]] | None = field(
        default=None, repr=False, compare=False
    )

    @property
    def keys(self) -> frozenset[str]:
        keys = self._keys
        if keys is None:
            keys = frozenset(self.row.keys())
            self._keys = keys
        return keys

    @property
    def entities(self) -> list[str]:
        ents = self._entities
        if ents is None:
            if "entities" in self.keys and self.row["entities"]:
                raw = self.row["entities"]
                ents = _json_list(raw) if isinstance(raw, str) else [str(v) for v in raw]
            else:
                ents = []
            self._entities = ents
        return ents

    @property
    def keywords(self) -> list[str]:
        kws = self._keywords
        if kws is None:
            if "keywords" in self.keys and self.row["keywords"]:
                raw = self.row["keywords"]
                kws = _json_list(raw) if isinstance(raw, str) else [str(v) for v in raw]
            else:
                kws = []
            self._keywords = kws
        return kws

    @property
    def source(self) -> dict[str, Any]:
        src = self._source
        if src is None:
            if "source" in self.keys and self.row["source"]:
                raw = self.row["source"]
                src = _json_dict(raw) if isinstance(raw, str) else dict(raw)
            else:
                src = {}
            self._source = src
        return src

    @property
    def blob(self) -> str:
        blob = self._blob
        if blob is None:
            ents = " ".join(self.entities)
            kws = " ".join(self.keywords)
            blob = _fold(f"{self.row['text']} {ents} {kws}")
            self._blob = blob
        return blob

    @property
    def word_set(self) -> set[str]:
        ws = self._word_set
        if ws is None:
            raw_text = str(self.row["text"])
            if raw_text.isascii():
                text_ws = set(_WORD.findall(raw_text.lower()))
                self._text_word_set = text_ws
                meta = _fold(f"{' '.join(self.entities)} {' '.join(self.keywords)}")
                ws = text_ws | set(_WORD.findall(meta)) if meta else set(text_ws)
            else:
                ws = {w.casefold() for w in _WORD.findall(self.blob)}
            self._word_set = ws
        return ws


def _quoted(text: str) -> str:
    """`text` as one FTS5 string, so the index's own tokenizer splits it.

    A hand-made split can disagree with the tokenizer (it does at a combining accent, where
    `unicode61` keeps one token), and then the phrase would never match what is indexed.
    Quotes are doubled and control characters become spaces, so no text can make the
    query a syntax error.
    """
    return '"' + _CONTROL.sub(" ", text).replace('"', '""') + '"'


def _tokens(*texts: str, limit: int | None = MAX_QUERY_TOKENS) -> list[str]:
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
            if limit is not None and len(found) >= limit:
                return found
    return found


def _vocab_doc_freqs(ctx: Context, terms: Sequence[str]) -> tuple[dict[str, int], bool]:
    """Lookup `{folded_term: total_df}` in `facts_fts_vocab` without importing `vocab`."""
    seen: set[str] = set()
    norm: list[str] = []
    for term in terms:
        folded = _fold(term).strip()
        if folded and folded not in seen:
            seen.add(folded)
            norm.append(folded)
    if not norm:
        return {}, True
    total: dict[str, int] = {}
    has_vocab = False
    for conn in ctx.connections():
        conn_ok = True
        for start in range(0, len(norm), _VOCAB_CHUNK):
            chunk = norm[start : start + _VOCAB_CHUNK]
            marks = ",".join("?" for _ in chunk)
            try:
                rows = conn.execute(
                    f"SELECT term, doc FROM facts_fts_vocab WHERE term IN ({marks})",
                    chunk,
                ).fetchall()
            except sqlite3.OperationalError:
                conn_ok = False
                break
            for row in rows:
                t = str(row["term"])
                total[t] = total.get(t, 0) + int(row["doc"])
        if conn_ok:
            has_vocab = True
    return total, has_vocab


def select_selective_query_tokens(
    ctx: Context,
    raw_tokens: Sequence[str],
    *,
    max_tokens: int = MAX_QUERY_TOKENS,
) -> list[str]:
    """Keep up to `max_tokens` lowest-df tokens via `facts_fts_vocab`, preserving order.

    Inspired by `hindsight/bm25_term_selection.py`: blind first-N truncation drops
    discriminative terms at the end of long queries. When `len(raw_tokens) <= max_tokens`
    no SQL query runs. Fails open to `raw_tokens[:max_tokens]` on pre-0024 DBs or errors.
    """
    if max_tokens <= 0 or len(raw_tokens) <= max_tokens:
        return list(raw_tokens)
    fallback = list(raw_tokens[:max_tokens])
    dfs, has_vocab = _vocab_doc_freqs(ctx, raw_tokens)
    if not has_vocab:
        return fallback
    scored = [(dfs.get(_fold(tok), 0), idx) for idx, tok in enumerate(raw_tokens)]
    scored.sort(key=lambda pair: (pair[0], pair[1]))
    kept_idxs = sorted(idx for _df, idx in scored[:max_tokens])
    return [raw_tokens[idx] for idx in kept_idxs]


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


def _escape_like(pattern: str) -> str:
    """Escape LIKE wildcards (`%`, `_`, backslash) for an ESCAPE clause."""
    return pattern.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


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


def _fact_match_ids(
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
    include_superseded_by: bool = False,
) -> list[sqlite3.Row]:
    """Phase-1 FTS5 fetch: lightweight `(seq, id[, superseded_by], bm)` rows without `f.*`."""
    in_category = " AND f.category = :category" if category is not None else ""
    in_window = f" AND {_IN_WINDOW_SQL}" if window is not None else ""
    extra_col = ", f.superseded_by AS superseded_by" if include_superseded_by else ""
    sql = (
        f"SELECT f.seq AS seq, f.id AS id{extra_col}, bm25({table}, {_FACT_WEIGHTS}) AS bm "
        f"FROM {table} JOIN facts f ON f.seq = {table}.rowid "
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


def _hydrate_candidates(
    pool: dict[str, _Candidate],
    pending: Mapping[int, tuple[sqlite3.Connection, Mapping[str, int]]],
) -> None:
    """Phase-2 fetch: hydrate `SELECT * FROM facts WHERE seq IN (...)` once per unique seq."""
    for conn, id_to_seq in pending.values():
        missing_seqs = [seq for fid, seq in id_to_seq.items() if fid not in pool]
        if not missing_seqs:
            continue
        seqs = list(dict.fromkeys(missing_seqs))
        for start in range(0, len(seqs), _HYDRATE_CHUNK):
            chunk = seqs[start : start + _HYDRATE_CHUNK]
            marks = ",".join("?" for _ in chunk)
            for row in conn.execute(f"SELECT * FROM facts WHERE seq IN ({marks})", chunk):
                fid = str(row["id"])
                pool.setdefault(fid, _Candidate(row, conn))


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
    deferred: dict[int, tuple[sqlite3.Connection, dict[str, int]]] | None = None,
) -> dict[str, float]:
    """How well every candidate of one index matches, from both files. Fills `pool`.

    Uses two-phase FTS5 fetching: phase 1 selects `(seq, id, bm)` without full row payloads;
    phase 2 hydrates unique `seq` rows once (immediately when `deferred is None`, or queued
    into `deferred` so callers can batch-hydrate across all lexical signals in one pass).
    """
    scores: dict[str, float] = {}
    local_pending: dict[int, tuple[sqlite3.Connection, dict[str, int]]] = (
        {} if deferred is None else deferred
    )
    for conn in ctx.connections():
        rows = _fact_match_ids(
            ctx, conn, table, match, validity, time_param, category, limit=limit, window=window
        )
        top = max((abs(float(row["bm"])) for row in rows), default=0.0)
        if tops is not None:
            tops[id(conn)] = top
        bucket = local_pending.setdefault(id(conn), (conn, {}))[1]
        for row in rows:
            fid = str(row["id"])
            if fid not in pool:
                bucket.setdefault(fid, int(row["seq"]))
            share = abs(float(row["bm"])) / top if top > 0.0 else 1.0
            scores[fid] = share
            if strength is not None:
                strength[fid] = max(strength.get(fid, 0.0), share)
    if deferred is None:
        _hydrate_candidates(pool, local_pending)
    return scores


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
    """Exact substring hits over `facts.text` (case-insensitive), from both files."""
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
            pool.setdefault(fid, _Candidate(row, conn))
            scores[fid] = 1.0
    return scores


def _entity_count(
    entities: list[str],
    query: str,
    *,
    exclude: frozenset[str] = frozenset(),
    lowered_query: str | None = None,
) -> int:
    if not entities:
        return 0
    lowered = lowered_query if lowered_query is not None else _fold(query)
    count = 0
    for entity in entities:
        name = entity.casefold().strip()
        if not name or name in exclude:
            continue
        folded_name = _fold(name)
        if folded_name not in lowered:
            continue
        if re.search(rf"(?<!\w){re.escape(folded_name)}(?!\w)", lowered):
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
