"""Smart-seed session-aware MMR diversity and long-identifier eligibility guard."""

from __future__ import annotations

import re
import sqlite3
from collections.abc import Mapping, Sequence
from collections.abc import Set as AbstractSet

from ingatan.search._cache import _json_dict
from ingatan.search.lexical import _Candidate
from ingatan.search.stopwords import extract_content_tokens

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
    "has_long_identifier",
    "select_mmr",
]

MMR_LAMBDA = 0.78
MMR_JACCARD_WEIGHT = 0.65
MMR_SESSION_WEIGHT = 0.35
SMART_SEED_FLOOR_RATIO = 0.55
SMART_SEED_HIGH_RATIO = 0.80
MMR_POOL_MULT = 4
MMR_MIN_POOL = 20
MMR_MAX_RERANK = 20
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


def _row_contains_any_identifier(row: sqlite3.Row, lower_identifiers: Sequence[str]) -> bool:
    keys = set(row.keys())
    parts = [str(row["text"])]
    if "entities" in keys and row["entities"]:
        parts.append(str(row["entities"]))
    if "keywords" in keys and row["keywords"]:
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
        fid: _row_contains_any_identifier(pool[fid].row, lower_ids)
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


def _session_of(row: sqlite3.Row) -> str:
    keys = set(row.keys())
    if "source_session" in keys:
        raw = row["source_session"]
        if raw is not None:
            cleaned = str(raw).strip()
            if cleaned:
                return cleaned
    if "source" in keys and row["source"]:
        raw_src = row["source"]
        src = _json_dict(raw_src) if isinstance(raw_src, str) else raw_src
        if isinstance(src, Mapping):
            sess = src.get("session")
            if sess is not None:
                cleaned = str(sess).strip()
                if cleaned:
                    return cleaned
    return ""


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

    norm: dict[str, float] = {fid: scores.get(fid, 0.0) / top_score for fid in window}
    tokens: dict[str, set[str]] = {
        fid: extract_content_tokens(str(pool[fid].row["text"])[:MMR_TOKEN_TEXT_CAP])
        for fid in window
    }
    sessions: dict[str, str] = {fid: _session_of(pool[fid].row) for fid in window}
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
