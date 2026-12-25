"""Internal recall pipeline helpers: scoring factors, gates, and semantic signal collection."""

from __future__ import annotations

import json
import math
import re
import sqlite3
from collections.abc import Callable, Mapping, Sequence
from collections.abc import Set as AbstractSet
from datetime import datetime
from typing import Any

from ingatan import timeutil
from ingatan.errors import ValidationError
from ingatan.scope import Context
from ingatan.search import embed, trust
from ingatan.search._cache import (
    _generic_entities,
    _json_dict,
    _open_conflict_ids,
    _valid_fact_count,
)
from ingatan.search._lookups import SUPERSEDED_CANDIDATES_PER_SIGNAL, _fact_dates_for_pool
from ingatan.search.dates import DateWindow, TemporalHints, temporal_alignment_score
from ingatan.search.feedback import feedback_factor as _compute_feedback_factor
from ingatan.search.feedback import feedback_for_facts
from ingatan.search.lexical import (
    _WORD,
    CONVERSATION_K,
    CONVERSATION_SPAN,
    CONVERSATION_WEIGHT,
    COVERAGE_WEIGHT,
    DATE_WEIGHT,
    EXPANDED_WEIGHT,
    LEXICAL_TAIL_RATIO,
    MIN_CORPUS_FOR_TAIL_GATE,
    MIN_NOISE_GATE_QUERY_TOKENS,
    MIN_TRIGRAM_LENGTH,
    NEAR_DATE_DAYS,
    NEAR_DATE_WEIGHT,
    PROPER_NOUN_WEIGHT,
    RRF_K,
    SEMANTIC_PRF_WEIGHT,
    SEMANTIC_WEIGHT,
    TEMPORAL_SOFT_WEIGHT,
    _Candidate,
    _competition_ranks,
    _entity_count,
    _fact_match_ids,
    _fold,
    _is_proper_noun_token,
    _matched_term_count,
)
from ingatan.search.mmr import _session_of
from ingatan.search.stopwords import CONFLICT_NOISE_WORDS, STOPWORDS
from ingatan.search.vocab import RARE_TERM_COVERAGE_BOOST, RARE_TERM_MAX_DF

RECENCY_BOOST = 0.04
RECENCY_HALF_LIFE_DAYS = 30.0
USAGE_BOOST = 0.01
USAGE_HALF_LIFE_DAYS = 30.0
USAGE_COUNT_SATURATION = 5
OVERDUE_FACTOR = 0.94
CONFIDENCE_CHECK_FIRST = 0.35
CONFIDENCE_MIN_FACTOR = 0.90
ROLE_BOOST = 0.25 / (RRF_K + 1)
VERIFIED_BOOST = 0.015

MAGNITUDE_RANK_K = 20.0
MAGNITUDE_DENSE_SPAN = 0.30
MAGNITUDE_DENSE_ALPHA = 0.72
MAGNITUDE_DENSE_RRF_BETA = 0.28
MAGNITUDE_LEX_ALPHA = 0.75
MAGNITUDE_LEX_RRF_BETA = 0.25
MAGNITUDE_GEO_BONUS = 0.15
MAGNITUDE_COV_BONUS = 0.15


def rank_space_rrf_score(rank: int, weight: float, k: int = RRF_K) -> float:
    """Rank-space boosted RRF score (`hindsight/recall_boost.py`).

    Uses `1 / (k + rank / weight)` when `weight >= 1.0`, so a boosted arm at rank `r` beats
    an unboosted arm at rank `s` iff `r < weight * s`, independent of `k` and pool size.
    For `0 < weight < 1.0`, returns standard `weight / (k + rank)`.
    """
    if rank <= 0 or weight <= 0.0:
        return 0.0
    if weight >= 1.0:
        return 1.0 / (k + rank / weight)
    return weight / (k + rank)


def rank_space_rrf_delta(rank: int, weight: float, k: int = RRF_K) -> float:
    """Delta promoting an unboosted `1 / (k + rank)` contribution into rank space."""
    if rank <= 0 or weight <= 1.0:
        return 0.0
    return 1.0 / (k + rank / weight) - 1.0 / (k + rank)


def interleave_fusion(ranked_lists: Sequence[Sequence[str]]) -> list[str]:
    """Round-robin fusion across ranked arms (`hindsight/fusion.py`), deduplicated."""
    ordered: list[str] = []
    seen: set[str] = set()
    max_len = max((len(arm) for arm in ranked_lists), default=0)
    for rank_idx in range(max_len):
        for arm in ranked_lists:
            if rank_idx < len(arm):
                item = arm[rank_idx]
                if item not in seen:
                    seen.add(item)
                    ordered.append(item)
    return ordered


def _normalize_magnitude_channel(
    raw_scores: Mapping[str, float],
    *,
    alpha: float,
    beta: float,
    rank_k: float,
    floor_span: float | None = None,
) -> dict[str, float]:
    items = [(fid, float(val)) for fid, val in raw_scores.items() if val > 0.0]
    if not items:
        return {}
    items.sort(key=lambda pair: (-pair[1], pair[0]))
    max_val = items[0][1]
    if floor_span is not None:
        floor = max(max_val - floor_span, 0.0)
        span = max(max_val - floor, 1e-6)
    else:
        floor = 0.0
        span = max(max_val, 1e-6)
    out: dict[str, float] = {}
    for rank_idx, (fid, val) in enumerate(items):
        mag = max(0.0, min(1.0, (val - floor) / span))
        rrf = (rank_k + 1.0) / (rank_k + float(rank_idx) + 1.0)
        out[fid] = alpha * mag + beta * rrf
    return out


def magnitude_hybrid_fusion(
    dense_scores: Mapping[str, float],
    lex_scores: Mapping[str, float],
    idf_cov: Mapping[str, float] | None = None,
    *,
    dense_weight: float = 0.55,
    lex_weight: float = 0.45,
    geo_bonus: float = MAGNITUDE_GEO_BONUS,
    cov_bonus: float = MAGNITUDE_COV_BONUS,
    rank_k: float = MAGNITUDE_RANK_K,
) -> dict[str, float]:
    """Magnitude-preserving hybrid fusion (`eling/src/retrieval/channels.rs`).

    Blends normalized score magnitude with rank decay (`0.72*mag + 0.28*rrf` dense,
    `0.75*mag + 0.25*rrf` lexical), adds geometric consensus `sqrt(d * l)` when both
    channels fire, and adds optional IDF query-term coverage.
    """
    dense_ch = _normalize_magnitude_channel(
        dense_scores,
        alpha=MAGNITUDE_DENSE_ALPHA,
        beta=MAGNITUDE_DENSE_RRF_BETA,
        rank_k=rank_k,
        floor_span=MAGNITUDE_DENSE_SPAN,
    )
    lex_ch = _normalize_magnitude_channel(
        lex_scores,
        alpha=MAGNITUDE_LEX_ALPHA,
        beta=MAGNITUDE_LEX_RRF_BETA,
        rank_k=rank_k,
    )
    keys = set(dense_ch) | set(lex_ch)
    if not keys:
        return {}
    has_both = bool(dense_ch) and bool(lex_ch)
    out: dict[str, float] = {}
    for fid in keys:
        d = dense_ch.get(fid, 0.0)
        lex_v = lex_ch.get(fid, 0.0)
        if has_both:
            score = dense_weight * d + lex_weight * lex_v + geo_bonus * math.sqrt(d * lex_v)
        elif dense_ch:
            score = d
        else:
            score = lex_v
        if idf_cov is not None and fid in idf_cov:
            score += cov_bonus * max(0.0, min(1.0, float(idf_cov[fid])))
        out[fid] = score
    return out


def lexical_prf_terms(
    pool_texts: Sequence[str],
    query_tokens: AbstractSet[str] | Sequence[str],
    corpus_dfs: Mapping[str, int],
    *,
    max_terms: int = 6,
    total_docs: int = 0,
) -> list[str]:
    """RM3-lite zero-LLM pseudo-relevance feedback term selection from top BM25 hit texts.

    Extracts up to `max_terms` rare content terms absent from `query_tokens`, scored by
    saturated normalized TF across `pool_texts` times corpus IDF from `corpus_dfs`.
    """
    if max_terms <= 0 or not pool_texts:
        return []
    blocked = STOPWORDS | CONFLICT_NOISE_WORDS
    q_folded = {_fold(tok) for tok in query_tokens if tok}
    tf_weights: dict[str, float] = {}
    for text in pool_texts:
        counts: dict[str, int] = {}
        doc_len = 0
        for raw in _WORD.findall(text or ""):
            folded = _fold(raw)
            if len(folded) < 3 or folded.isdigit() or folded in blocked or folded in q_folded:
                continue
            counts[folded] = counts.get(folded, 0) + 1
            doc_len += 1
        if doc_len == 0:
            continue
        denom = math.log1p(doc_len) + 1.0
        for term, tf in counts.items():
            tf_weights[term] = tf_weights.get(term, 0.0) + (1.0 + math.log(tf)) / denom
    if not tf_weights:
        return []
    n_ref = max(total_docs, max(corpus_dfs.values(), default=0) + 1, len(pool_texts), 2)
    scored: list[tuple[float, int, str]] = []
    for term, tf_w in tf_weights.items():
        df = max(0, int(corpus_dfs.get(term, 0)))
        if total_docs >= 10 and df * 4 > total_docs:
            continue
        idf = math.log(1.0 + (n_ref - df + 0.5) / (df + 0.5))
        scored.append((-round(tf_w * idf, 12), df, term))
    scored.sort()
    return [term for _neg_score, _df, term in scored[:max_terms]]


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


def _collect_semantic_signals(
    ctx: Context,
    *,
    query: str,
    search_query: str,
    temporal_only: bool,
    validity_sql: str,
    superseded_sql: str,
    time_param: str,
    category: str | None,
    between_window: DateWindow | None,
    superseded_in_play: bool,
    pool: dict[str, _Candidate],
    sup_rows: dict[str, tuple[sqlite3.Row, sqlite3.Connection]],
    sup_signals: dict[str, dict[str, float]],
    signal_scores: dict[str, tuple[dict[str, float], dict[str, float] | None]],
) -> tuple[list[float] | None, dict[str, float], dict[str, float]]:
    """Run optional semantic & PRF signals and populate `pool` / `sup_*`."""
    query_vec: list[float] | None = None
    sem_scores: dict[str, float] = {}
    prf_scores: dict[str, float] = {}
    if not embed.is_enabled(ctx.scope.embeddings):
        return query_vec, sem_scores, prf_scores
    sem_query = search_query if temporal_only else query
    query_vec = (
        embed.embed_text(ctx.scope.embeddings, sem_query, is_query=True) if sem_query else None
    )
    if not query_vec:
        return query_vec, sem_scores, prf_scores
    if superseded_in_play:
        sem_scores, sem_rows, dead_scores, dead_sem_rows = embed.semantic_fact_scores_split(
            ctx,
            sem_query,
            live_sql=validity_sql,
            superseded_sql=superseded_sql,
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
    return query_vec, sem_scores, prf_scores


def _apply_date_and_entity_signals(
    ctx: Context,
    pool: Mapping[str, _Candidate],
    scores: dict[str, float],
    *,
    query: str,
    alias_phrases: Sequence[str],
    window: DateWindow | None,
    between_window: DateWindow | None,
    date_scores: Mapping[str, float],
    validity_sql: str,
    time_param: str,
    record_fn: Callable[[str, str, int | None, float, float, float], None],
) -> tuple[dict[str, float], dict[str, float], int]:
    """Apply `date`, `near_date`, and `entity` RRF signals to `scores`."""
    if date_scores:
        for fact_id, rank in _competition_ranks(date_scores).items():
            delta = DATE_WEIGHT / (RRF_K + rank)
            scores[fact_id] += delta
            record_fn(fact_id, "date", rank, date_scores[fact_id], DATE_WEIGHT, delta)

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
                record_fn(
                    fact_id, "near_date", rank, near_date_scores[fact_id], NEAR_DATE_WEIGHT, delta
                )

    total_valid = _valid_fact_count(ctx, validity_sql, time_param) if pool else 0
    generic_ents = (
        frozenset(_generic_entities(ctx, total_valid, time_param)) if pool else frozenset()
    )
    expanded_query = f"{query} {' '.join(alias_phrases)}" if alias_phrases else query
    lowered_expanded = _fold(expanded_query)
    entity_counts_map: dict[str, float] = {}
    for fact_id, cand in pool.items():
        count = _entity_count(
            cand.entities, expanded_query, exclude=generic_ents, lowered_query=lowered_expanded
        )
        if count:
            entity_counts_map[fact_id] = float(count)
    for fact_id, rank in _competition_ranks(entity_counts_map).items():
        delta = 1.0 / (RRF_K + rank)
        scores[fact_id] += delta
        record_fn(fact_id, "entity", rank, entity_counts_map[fact_id], 1.0, delta)

    return near_date_scores, entity_counts_map, total_valid


def _turn_of(cand: _Candidate) -> int:
    """Where the fact stands in its conversation: its turn number, else its order of saving."""
    for name in ("source_seq", "seq"):
        if name in cand.keys and cand.row[name] is not None:
            return int(cand.row[name])
    return 0


def _faded_mentions(
    turns: Sequence[tuple[int, str]], term_hits: Mapping[str, Mapping[int, float]]
) -> dict[str, dict[int, float]]:
    """For every fact, how often each query word is said near it, its own words included.

    A mention `d` turns away counts `exp(-d / CONVERSATION_SPAN)`. That product form lets one
    pass forward and one backward add up all pairs, so a long conversation stays linear.
    """
    near: dict[str, dict[int, float]] = {fid: dict(term_hits[fid]) for _turn, fid in turns}
    for direction in (turns, turns[::-1]):
        carried: dict[int, float] = {}
        previous: int | None = None
        for turn, fid in direction:
            if previous is not None:
                fade = math.exp(-abs(turn - previous) / CONVERSATION_SPAN)
                carried = {idx: n * fade for idx, n in carried.items()}
            for idx, n in carried.items():
                near[fid][idx] = near[fid].get(idx, 0.0) + n
            for idx, n in term_hits[fid].items():
                carried[idx] = carried.get(idx, 0.0) + n
            previous = turn
    return near


def _apply_conversation_context(
    pool: Mapping[str, _Candidate],
    term_hits: Mapping[str, Mapping[int, float]],
    term_weights: Mapping[int, float],
    coverage: Mapping[str, float],
    scores: dict[str, float],
    record_fn: Callable[[str, str, int | None, float, float, float], None] | None,
) -> None:
    """Credit a fact for query words that nearby candidates of its conversation contain.

    People do not repeat the subject in every turn: "how is the new puppy?" is answered by
    "she is learning commands", whose own words match nothing. The share of the question that
    the turns around it cover together is what tells that turn from a stray one.

    A fact saved on its own has no conversation to look at, so its own coverage stands in for
    it: a stand-alone fact that matches the whole question can never lose to talk around a
    subject. When no two candidates share a conversation there is no evidence to weigh and
    nothing is added.
    """
    conversations: dict[tuple[int, str], list[tuple[int, str]]] = {}
    context: dict[str, float] = {}
    for fid, cand in pool.items():
        session = _session_of(cand.row, keys=cand.keys, cand=cand)
        if session:
            conversations.setdefault((id(cand.conn), session), []).append((_turn_of(cand), fid))
        else:
            context[fid] = coverage[fid]
    if all(len(turns) < 2 for turns in conversations.values()):
        return
    total_weight = sum(term_weights.values())
    for turns in conversations.values():
        for fid, mentions in _faded_mentions(sorted(turns), term_hits).items():
            context[fid] = (
                sum(term_weights[idx] * n / (n + CONVERSATION_K) for idx, n in mentions.items())
                / total_weight
            )
    for fid, share in context.items():
        if share <= 0.0:
            continue
        delta = CONVERSATION_WEIGHT * share / (RRF_K + 1)
        scores[fid] += delta
        if record_fn is not None:
            record_fn(fid, "conversation", None, share, CONVERSATION_WEIGHT, delta)


def _apply_coverage_bonus(
    pool: Mapping[str, _Candidate],
    target_terms: Sequence[str],
    blobs: Mapping[str, str],
    word_sets: Mapping[str, set[str]],
    cov_counts: Mapping[str, tuple[int, int]],
    matched_indices_by_fact: Mapping[str, set[int]],
    scores: dict[str, float],
    coverage_bonuses: dict[str, float] | None,
    *,
    corpus_dfs: Mapping[str, int] | None = None,
    total_valid: int = 0,
    record_fn: Callable[[str, str, int | None, float, float, float], None] | None = None,
) -> None:
    if not (pool and target_terms):
        return
    n_docs = max(len(pool), 2)
    term_weights: dict[int, float] = {}
    for idx, tok in enumerate(target_terms):
        df = sum(1 for m in matched_indices_by_fact.values() if idx in m)
        idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
        p_mult = PROPER_NOUN_WEIGHT if _is_proper_noun_token(tok, idx) and df * 2 < n_docs else 1.0
        rare_mult = 1.0
        if corpus_dfs:
            cdf = corpus_dfs.get(_fold(tok), 0)
            if 1 <= cdf <= RARE_TERM_MAX_DF and (total_valid <= 0 or cdf * 20 <= total_valid):
                rare_mult = 1.0 + RARE_TERM_COVERAGE_BOOST
        term_weights[idx] = idf * p_mult * rare_mult
    total_term_weight = sum(term_weights.values())
    if total_term_weight <= 0.0:
        return
    folded_terms = [_fold(t) for t in target_terms]
    term_hits: dict[str, dict[int, float]] = {}
    coverage: dict[str, float] = {}
    for fact_id in pool:
        exact_spec, root_spec = cov_counts[fact_id]
        matched_idx = matched_indices_by_fact[fact_id]
        hits: dict[int, float] = {}
        if not matched_idx:
            cov = (
                (exact_spec + EXPANDED_WEIGHT * root_spec) / len(target_terms) if root_spec else 0.0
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
                hits[idx] = 1.0 if is_exact else EXPANDED_WEIGHT
                weighted_hits += term_weights[idx] * hits[idx]
            cov = weighted_hits / total_term_weight
        term_hits[fact_id] = hits
        coverage[fact_id] = cov
        bonus = COVERAGE_WEIGHT * cov / (RRF_K + 1)
        scores[fact_id] += bonus
        if coverage_bonuses is not None:
            coverage_bonuses[fact_id] = bonus
    _apply_conversation_context(pool, term_hits, term_weights, coverage, scores, record_fn)


def _apply_noise_and_tail_gates(
    ctx: Context,
    pool: dict[str, _Candidate],
    *,
    tokens: Sequence[str],
    non_noise: Sequence[str],
    target_terms: Sequence[str],
    extra: Sequence[str],
    total_valid: int,
    blobs: Mapping[str, str],
    word_sets: Mapping[str, set[str]],
    specific_counts: Mapping[str, int],
    matched_indices_by_fact: Mapping[str, set[int]],
    entity_counts: Mapping[str, float],
    phrase_bm: Mapping[str, float],
    identifier_bm: Mapping[str, float],
    literal_bm: Mapping[str, float],
    sem_scores: Mapping[str, float],
    alias_word_bm: Mapping[str, float],
    alias_tri_bm: Mapping[str, float],
    date_scores: Mapping[str, float],
    near_date_scores: Mapping[str, float],
    lexical_strength: Mapping[str, float],
    window: DateWindow | None,
    between_window: DateWindow | None,
    validity_sql: str,
    time_param: str,
    category: str | None,
    match_tokens: str,
    dropped: dict[str, str] | None,
    lexical_prf_bm: Mapping[str, float] | None = None,
) -> dict[str, _Candidate]:
    """Apply noise, off-topic collision, tail-ratio, between, and category gates."""
    prf_bm: Mapping[str, float] = lexical_prf_bm if lexical_prf_bm is not None else {}
    if pool and len(tokens) >= MIN_NOISE_GATE_QUERY_TOKENS and non_noise:
        kept: dict[str, _Candidate] = {}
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
                or fact_id in prf_bm
            ) or (
                not same_terms
                and _matched_term_count(blobs[fact_id], tokens, extra, words=word_sets[fact_id])
                >= 2
            ):
                kept[fact_id] = cand
        if dropped is not None:
            dropped.update({fid: "noise_gate" for fid in pool if fid not in kept})
        pool = kept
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
                    or fid in prf_bm
                    or (window is not None and (fid in date_scores or fid in near_date_scores))
                    or lexical_strength.get(fid, 0.0) >= LEXICAL_TAIL_RATIO
                )
            }
            if before_tail is not None and dropped is not None:
                dropped.update({fid: "tail_ratio" for fid in before_tail if fid not in pool})

    if between_window is not None and pool:
        pool = {fid: cand for fid, cand in pool.items() if fid in date_scores}
    if between_window is not None and dropped is not None and tokens:
        outside_ids: set[str] = set()
        for conn in ctx.connections():
            for row in _fact_match_ids(
                ctx, conn, "facts_fts", match_tokens, validity_sql, time_param, category
            ):
                outside_ids.add(str(row["id"]))
        dropped.update({fid: "between_filter" for fid in outside_ids if fid not in pool})

    if category is not None:
        before_cat = dict(pool) if dropped is not None else None
        pool = {
            fid: cand
            for fid, cand in pool.items()
            if ("category" in cand.keys and cand.row["category"] == category)
        }
        if before_cat is not None and dropped is not None:
            dropped.update({fid: "category_filter" for fid in before_cat if fid not in pool})

    return pool


def _apply_temporal_and_metadata_factors(
    ctx: Context,
    pool: Mapping[str, _Candidate],
    scores: dict[str, float],
    *,
    live_ends: Mapping[str, tuple[sqlite3.Row, sqlite3.Connection]],
    window: DateWindow | None,
    temporal_hints: TemporalHints,
    reference: datetime,
    time_param: str,
    resolved_as_of: str | None,
    non_stop_tokens: Sequence[str],
    specific_counts: Mapping[str, int],
    entity_counts: Mapping[str, float],
    sem_scores: Mapping[str, float],
    phrase_bm: Mapping[str, float],
    alias_word_bm: Mapping[str, float],
    record_fn: Callable[[str, str, int | None, float, float, float], None],
    explain: bool,
) -> tuple[
    set[str] | None,
    dict[str, Any],
    set[str],
    dict[str, float] | None,
    dict[str, float] | None,
    dict[str, float] | None,
    dict[str, float] | None,
    dict[str, float] | None,
]:
    """Apply soft temporal alignment, role/verified boost, freshness, overdue, usage, feedback."""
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
                record_fn(fact_id, "temporal", None, align, TEMPORAL_SOFT_WEIGHT, delta)

    def _effective_row(fid: str, cand: _Candidate) -> tuple[sqlite3.Row, frozenset[str]]:
        end = live_ends.get(fid)
        if end is not None:
            return end[0], frozenset(end[0].keys())
        return cand.row, cand.keys

    def _effective_id(fid: str) -> str:
        end = live_ends.get(fid)
        return str(end[0]["id"]) if end is not None else fid

    eff_cache = {fid: _effective_row(fid, cand) for fid, cand in pool.items()}

    role_boosts: dict[str, float] | None = {} if explain else None
    for fact_id in pool:
        eff_row, keys = eff_cache[fact_id]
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

    freshness: dict[str, float] | None = {} if explain else None
    overdue_factors: dict[str, float] | None = {} if explain else None
    for fact_id in pool:
        eff_row, eff_keys = eff_cache[fact_id]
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

    doubted = _open_conflict_ids(ctx) if resolved_as_of is None and pool else None
    usage_factors: dict[str, float] | None = {} if explain else None
    if doubted is not None and any(int(eff_cache[fid][0]["use_count"] or 0) > 0 for fid in pool):
        for fact_id in pool:
            eff_id = _effective_id(fact_id)
            if eff_id not in doubted:
                factor = _usage_factor(eff_cache[fact_id][0], reference)
                if usage_factors is not None:
                    usage_factors[fact_id] = factor
                scores[fact_id] *= factor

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

    return (
        doubted,
        feedback_summaries,
        misleading_ids,
        role_boosts,
        freshness,
        overdue_factors,
        usage_factors,
        feedback_factors,
    )


def _score_rrf_signals(
    signal_weights: Sequence[tuple[Mapping[str, float], float, str]],
    sem_scores: Mapping[str, float],
    prf_scores: Mapping[str, float],
    scores: dict[str, float],
    record_fn: Callable[[str, str, int | None, float, float, float], None],
) -> None:
    """Accumulate RRF scores for lexical, semantic, and semantic-PRF signals.

    A fact that another process forgot after a signal found it is no longer in `scores`.
    """
    for bm, weight, name in signal_weights:
        for fact_id, rank in _competition_ranks(bm).items():
            if fact_id not in scores:
                continue
            delta = weight / (RRF_K + rank)
            scores[fact_id] += delta
            record_fn(fact_id, name, rank, bm[fact_id], weight, delta)
    if sem_scores:
        for fact_id, rank in _competition_ranks(sem_scores).items():
            if fact_id not in scores:
                continue
            delta = SEMANTIC_WEIGHT / (RRF_K + rank)
            scores[fact_id] += delta
            record_fn(fact_id, "semantic", rank, sem_scores[fact_id], SEMANTIC_WEIGHT, delta)
    if prf_scores:
        for fact_id, rank in _competition_ranks(prf_scores).items():
            if fact_id not in scores:
                continue
            delta = SEMANTIC_PRF_WEIGHT / (RRF_K + rank)
            scores[fact_id] += delta
            record_fn(
                fact_id, "semantic_prf", rank, prf_scores[fact_id], SEMANTIC_PRF_WEIGHT, delta
            )


def _open_conflict_pairs_for(ctx: Context, fact_ids: Sequence[str]) -> set[tuple[str, str]]:
    """Load unresolved conflict pairs where both sides are in `fact_ids`."""
    ids = list(dict.fromkeys(fact_ids))
    if len(ids) < 2:
        return set()
    rows = ctx.business.execute(
        "SELECT fact_a, fact_b FROM conflicts WHERE resolved_at IS NULL "
        "AND fact_a IN (SELECT value FROM json_each(:ids)) "
        "AND fact_b IN (SELECT value FROM json_each(:ids))",
        {"ids": json.dumps(ids)},
    ).fetchall()
    return {(str(row["fact_a"]), str(row["fact_b"])) for row in rows}


_ISO_DATE_ONLY_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def _effective_stated_at(
    row: sqlite3.Row,
    *,
    keys: AbstractSet[str] | None = None,
    source: Mapping[str, Any] | None = None,
) -> str:
    """Return the earlier of `valid_from` and a valid `source.date` (for out-of-order imports)."""
    valid_from = str(row["valid_from"] or "")
    if source is None:
        row_keys = keys if keys is not None else frozenset(row.keys())
        raw_src = row["source"] if "source" in row_keys else None
        source = _json_dict(raw_src) if raw_src else {}
    raw_date = source.get("date")
    if not isinstance(raw_date, str) or not raw_date.strip():
        return valid_from
    cleaned = raw_date.strip()
    try:
        if _ISO_DATE_ONLY_RE.match(cleaned):
            timeutil.parse(cleaned)
            if valid_from[:10] == cleaned:
                return valid_from
            norm_src = f"{cleaned}T00:00:00Z"
        else:
            norm_src = timeutil.normalize(cleaned)
    except ValidationError:
        return valid_from
    if not valid_from:
        return norm_src
    try:
        norm_vf = timeutil.normalize(valid_from)
    except ValidationError:
        return min(valid_from, norm_src)
    return norm_src if norm_src < norm_vf else valid_from


def _newer_of_a_pair_first(
    ctx: Context,
    ordered: list[str],
    pool: Mapping[str, _Candidate],
    doubted: set[str],
    *,
    reference: datetime | None = None,
    conflict_pairs: AbstractSet[tuple[str, str]] | None = None,
) -> tuple[list[str], set[str]]:
    """`ordered` with the higher-CRT (or newer on near-tie) fact of each open pair first."""
    shown = [fact_id for fact_id in ordered if fact_id in doubted]
    if len(shown) < 2:
        return ordered, set()
    if conflict_pairs is None:
        pairs = list(_open_conflict_pairs_for(ctx, shown))
    else:
        shown_set = set(shown)
        pairs = [(a, b) for a, b in conflict_pairs if a in shown_set and b in shown_set]
    ref = reference if reference is not None else timeutil.now()
    trust_cache: dict[tuple[int, str, str], float] = {}

    def _stated_at(fid: str) -> str:
        cand = pool[fid]
        if cand._source is None and "source" in cand.keys:
            raw_src = cand.row["source"]
            if isinstance(raw_src, str) and '"date"' not in raw_src and "\\u" not in raw_src:
                return str(cand.row["valid_from"] or "")
        return _effective_stated_at(cand.row, keys=cand.keys, source=cand.source)

    def _crt(fid: str) -> float:
        cand = pool[fid]
        row = cand.row
        keys = cand.keys
        agent = str(row["agent"]) if "agent" in keys and row["agent"] else ""
        category = str(row["category"]) if "category" in keys and row["category"] else "fact"
        evidence = str(row["evidence"]) if "evidence" in keys and row["evidence"] else "unverified"
        cache_key = (id(cand.conn), agent, category)
        tr = trust_cache.get(cache_key)
        if tr is None:
            tr = trust.load_trust(cand.conn, agent, category)
            trust_cache[cache_key] = tr
        try:
            written = timeutil.parse(_stated_at(fid))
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
        written_a = _stated_at(a)
        written_b = _stated_at(b)
        if written_a != written_b:
            newer_older.append((a, b) if written_a > written_b else (b, a))
    order = list(ordered)
    pos = {fact_id: idx for idx, fact_id in enumerate(order)}
    moved_ids: set[str] = set()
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
