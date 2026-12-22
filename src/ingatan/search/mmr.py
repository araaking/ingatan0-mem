"""Smart-seed session-aware MMR diversity and long-identifier eligibility guard."""

from __future__ import annotations

import re
import sqlite3
from collections.abc import Mapping, Sequence
from collections.abc import Set as AbstractSet
from typing import Any

from ingatan.db import conversation_session
from ingatan.search._cache import _json_dict
from ingatan.search.lexical import _WORD, _Candidate
from ingatan.search.stopwords import CONFLICT_NOISE_WORDS, STOPWORDS, extract_content_tokens

_MMR_BLOCKED = STOPWORDS | CONFLICT_NOISE_WORDS

__all__ = [
    "MMR_CROSS_SESSION_JACC_FLOOR",
    "MMR_JACCARD_WEIGHT",
    "MMR_LAMBDA",
    "MMR_MAX_RERANK",
    "MMR_MIN_POOL",
    "MMR_POOL_MULT",
    "MMR_SESSION_WEIGHT",
    "MMR_TOKEN_TEXT_CAP",
    "SMART_SEED_FLOOR_RATIO",
    "SMART_SEED_HIGH_RATIO",
    "apply_long_identifier_eligibility",
    "extract_mmr_window",
    "has_long_identifier",
    "select_mmr",
]

MMR_LAMBDA = 0.78
MMR_JACCARD_WEIGHT = 0.65
MMR_SESSION_WEIGHT = 0.35
SMART_SEED_FLOOR_RATIO = 0.62
SMART_SEED_HIGH_RATIO = 0.70
MMR_POOL_MULT = 4
MMR_MIN_POOL = 20
MMR_MAX_RERANK = 5
MMR_TOKEN_TEXT_CAP = 600
MMR_CROSS_SESSION_JACC_FLOOR = 0.45

_RAW_TOKEN_RE = re.compile(r"[^\s\"'`()\[\]{}<>,;:!?]+")
_DOT_EXT_RE = re.compile(r"\.[A-Za-z0-9]{1,8}$")


def has_long_identifier(query: str) -> list[str]:
    """Return distinct identifier-like tokens of `len >= 6` in `query` (order preserved).

    Matches code filenames (`sync_report.py`), paths (`src/db/init.py`), error/SKU codes
    (`ERR_4092`, `SKU-B101`), and alphanumeric hashes/IDs containing digits, underscores,
    slashes, or dot-extensions.
    """
    found: list[str] = []
    seen: set[str] = set()
    for match in _RAW_TOKEN_RE.finditer(query or ""):
        tok = match.group(0).strip(".,;:!?\"'()[]{}<>")
        if len(tok) < 6:
            continue
        if not any(ch.isalpha() for ch in tok):
            continue
        is_ident = (
            any(ch.isdigit() for ch in tok)
            or "_" in tok
            or "/" in tok
            or "\\" in tok
            or bool(_DOT_EXT_RE.search(tok))
        )
        if not is_ident:
            continue
        key = tok.casefold()
        if key not in seen:
            seen.add(key)
            found.append(tok)
    return found


def _row_contains_any_identifier(
    row: sqlite3.Row,
    lower_identifiers: Sequence[str],
    *,
    keys: AbstractSet[str] | None = None,
) -> bool:
    row_keys = keys if keys is not None else frozenset(row.keys())
    parts = [str(row["text"])]
    if "entities" in row_keys and row["entities"]:
        parts.append(str(row["entities"]))
    if "keywords" in row_keys and row["keywords"]:
        parts.append(str(row["keywords"]))
    blob = " ".join(parts).casefold()
    return any(ident in blob for ident in lower_identifiers)


def partition_long_identifier_eligibility(
    ordered: Sequence[str],
    pool: Mapping[str, _Candidate],
    scores: Mapping[str, float],
    *,
    query: str,
    semantic_only_ids: AbstractSet[str],
) -> tuple[list[str], list[str]]:
    """Split `ordered` into `(eligible, demoted_semantic_only)` for long-identifier queries."""
    del scores
    identifiers = has_long_identifier(query)
    if not identifiers:
        return list(ordered), []
    lower_ids = [ident.casefold() for ident in identifiers]
    contains = {
        fid: _row_contains_any_identifier(pool[fid].row, lower_ids, keys=pool[fid].keys)
        for fid in ordered
        if fid in pool
    }
    has_lexical_match = any(
        fid not in semantic_only_ids and contains.get(fid, False) for fid in ordered
    )
    if not has_lexical_match:
        return list(ordered), []
    eligible: list[str] = []
    demoted: list[str] = []
    for fid in ordered:
        if fid in semantic_only_ids and not contains.get(fid, False):
            demoted.append(fid)
        else:
            eligible.append(fid)
    return eligible, demoted


def apply_long_identifier_eligibility(
    ordered: Sequence[str],
    pool: Mapping[str, _Candidate],
    scores: Mapping[str, float],
    *,
    query: str,
    semantic_only_ids: AbstractSet[str],
) -> list[str]:
    """Order `semantic_only` hits lacking a queried long identifier strictly after exact hits."""
    eligible, demoted = partition_long_identifier_eligibility(
        ordered,
        pool,
        scores,
        query=query,
        semantic_only_ids=semantic_only_ids,
    )
    return [*eligible, *demoted]


def _session_of(
    row: sqlite3.Row,
    *,
    keys: AbstractSet[str] | None = None,
    cand: _Candidate | None = None,
) -> str:
    """The conversation the fact is a turn of, or "" (`db.conversation_session`)."""
    row_keys = keys if keys is not None else frozenset(row.keys())
    if "source_session" in row_keys:
        raw = row["source_session"]
        if raw is not None:
            cleaned = str(raw).strip()
            if cleaned:
                return conversation_session(cleaned)
    if "source" in row_keys and row["source"]:
        if cand is not None:
            src: Any = cand.source
        else:
            raw_src = row["source"]
            src = _json_dict(raw_src) if isinstance(raw_src, str) else raw_src
        if isinstance(src, Mapping):
            sess = src.get("session")
            if sess is not None:
                return conversation_session(sess)
    return ""


def extract_mmr_window(
    text: str,
    query_tokens: AbstractSet[str] | None = None,
    *,
    cap: int = MMR_TOKEN_TEXT_CAP,
) -> str:
    """Return a `cap`-char slice centered on the densest matched `query_tokens` span.

    Falls back to the leading `cap` characters when `text` is short, `query_tokens` is empty,
    or no query token appears in `text`. Keeps long session chunks from blinding MMR when the
    relevant turn sits past offset `MMR_TOKEN_TEXT_CAP`.
    """
    if len(text) <= cap or not query_tokens:
        return text[:cap]
    norm_qtokens = {tok.casefold() for tok in query_tokens if tok}
    if not norm_qtokens:
        return text[:cap]
    low = text.casefold()
    if not any(tok in low for tok in norm_qtokens):
        return text[:cap]
    hits: list[tuple[int, int]] = []
    for match in _WORD.finditer(text):
        if match.group(0).casefold() in norm_qtokens:
            hits.append((match.start(), match.end()))
    if not hits:
        return text[:cap]
    best_count = 0
    best_left = 0
    best_right = 0
    left = 0
    for right, (_r_start, r_end) in enumerate(hits):
        while left < right and r_end - hits[left][0] > cap:
            left += 1
        count = right - left + 1
        if count > best_count:
            best_count = count
            best_left = left
            best_right = right
    mid = (hits[best_left][0] + hits[best_right][1]) // 2
    start = max(0, min(len(text) - cap, mid - cap // 2))
    return text[start : start + cap]


def _candidate_mmr_tokens(
    cand: _Candidate,
    query_tokens: AbstractSet[str] | None,
    norm_key: tuple[str, ...],
) -> set[str]:
    text = str(cand.row["text"])
    cache = cand._mmr_tokens
    if len(text) <= MMR_TOKEN_TEXT_CAP:
        window_key: tuple[str, ...] = ()
        if cache is not None and window_key in cache:
            return cache[window_key]
        if cand._text_word_set is not None:
            toks = {
                w
                for w in cand._text_word_set
                if len(w) >= 3 and w not in _MMR_BLOCKED and not w.isdigit()
            }
        else:
            toks = extract_content_tokens(text)
        if cache is None:
            cache = {}
            cand._mmr_tokens = cache
        cache[window_key] = toks
        return toks
    if cache is not None and norm_key in cache:
        return cache[norm_key]
    window_text = extract_mmr_window(text, query_tokens, cap=MMR_TOKEN_TEXT_CAP)
    toks = extract_content_tokens(window_text)
    if cache is None:
        cache = {}
        cand._mmr_tokens = cache
    cache[norm_key] = toks
    return toks


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    if len(a) > len(b):
        a, b = b, a
    inter = len(a & b)
    if inter == 0:
        return 0.0
    return inter / (len(a) + len(b) - inter)


def select_mmr(
    ordered: Sequence[str],
    pool: Mapping[str, _Candidate],
    scores: Mapping[str, float],
    *,
    limit: int,
    conflict_pairs: AbstractSet[tuple[str, str]] = frozenset(),
    mmr_lambda: float = MMR_LAMBDA,
    query_tokens: AbstractSet[str] | None = None,
    token_sets: Mapping[str, set[str]] | None = None,
) -> list[str]:
    """Select up to `limit` diverse facts via incremental O(K * N) session-aware MMR.

    - `same_session` redundancy applies only when both facts have a non-empty `source_session`.
    - Cross-session / sessionless hits tolerate normal topical overlap up to
      `MMR_CROSS_SESSION_JACC_FLOOR` without penalty.
    - Open conflict pairs in `conflict_pairs` never penalize each other (`redundancy = 0.0`).
    - Smart-seed precision guard prevents weak candidates (`< SMART_SEED_FLOOR_RATIO`) from
      displacing strong candidates (`>= SMART_SEED_HIGH_RATIO`).
    - Reranks up to `MMR_MAX_RERANK` slots via greedy MMR, preserving original score order
      beyond that cap.
    - Long texts (`> MMR_TOKEN_TEXT_CAP`) center their token window around the densest matched
      `query_tokens` span (falling back to the leading characters when absent or unmatched).
    - Optional `token_sets` reuses precomputed token sets to skip duplicate tokenization.
    """
    if limit <= 0 or not ordered:
        return []
    if len(ordered) <= 1 or limit <= 1 or mmr_lambda >= 1.0:
        return list(ordered[:limit])

    window_size = min(len(ordered), max(MMR_MIN_POOL, limit * MMR_POOL_MULT))
    window = list(ordered[:window_size])
    top_score = scores.get(window[0], 0.0)
    if top_score <= 0.0:
        return list(ordered[:limit])

    norm_key = (
        tuple(sorted({tok.casefold() for tok in query_tokens if tok})) if query_tokens else ()
    )
    norm: dict[str, float] = {fid: scores.get(fid, 0.0) / top_score for fid in window}
    tokens: dict[str, set[str]] = {}
    sessions: dict[str, str] = {}
    for fid in window:
        cand = pool[fid]
        if token_sets is not None and fid in token_sets:
            tokens[fid] = token_sets[fid]
        else:
            tokens[fid] = _candidate_mmr_tokens(cand, query_tokens, norm_key)
        sessions[fid] = _session_of(cand.row, keys=cand.keys, cand=cand)
    rank_in_window: dict[str, int] = {fid: idx for idx, fid in enumerate(window)}

    mmr_k = min(limit, MMR_MAX_RERANK)
    selected: list[str] = [window[0]]
    remaining: list[str] = list(window[1:])
    strength = max(0.0, (1.0 - mmr_lambda) / (1.0 - MMR_LAMBDA))

    max_jacc: dict[str, float] = dict.fromkeys(remaining, 0.0)
    same_sess_count: dict[str, int] = dict.fromkeys(remaining, 0)
    last_picked = window[0]

    while len(selected) < mmr_k and remaining:
        lp_toks = tokens[last_picked]
        lp_sess = sessions[last_picked]
        for cid in remaining:
            if (cid, last_picked) in conflict_pairs or (last_picked, cid) in conflict_pairs:
                continue
            jacc = _jaccard(tokens[cid], lp_toks)
            if jacc > max_jacc[cid]:
                max_jacc[cid] = jacc
            if lp_sess and sessions[cid] == lp_sess:
                same_sess_count[cid] += 1

        max_high = max(norm[c] for c in remaining)
        has_high = max_high >= SMART_SEED_HIGH_RATIO

        best_id = remaining[0]
        best_key: tuple[int, float, int] | None = None

        for cid in remaining:
            c_norm = norm[cid]
            tier_eligible = 0 if (has_high and c_norm < SMART_SEED_FLOOR_RATIO) else 1
            count_s = same_sess_count[cid]
            mj = max_jacc[cid]
            if count_s >= 1:
                jacc_pen = 0.12 * mj * strength
                sess_pen = (0.20 if count_s == 1 else (0.32 if count_s == 2 else 0.42)) * strength
            else:
                excess = max(0.0, mj - MMR_CROSS_SESSION_JACC_FLOOR) / (
                    1.0 - MMR_CROSS_SESSION_JACC_FLOOR
                )
                jacc_pen = 0.12 * excess * strength
                sess_pen = 0.0
            mmr_val = c_norm - (jacc_pen + sess_pen)
            key = (tier_eligible, round(mmr_val, 12), -rank_in_window[cid])
            if best_key is None or key > best_key:
                best_key = key
                best_id = cid

        selected.append(best_id)
        remaining.remove(best_id)
        last_picked = best_id

    if len(selected) < limit:
        picked = set(selected)
        for fid in ordered:
            if fid not in picked:
                selected.append(fid)
                picked.add(fid)
                if len(selected) >= limit:
                    break

    return selected
