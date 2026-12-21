"""1-2 hop hub-penalized bridge-entity SQL expansion via `fact_entities`."""

from __future__ import annotations

import math
import re
import sqlite3
from collections.abc import Sequence
from typing import Any

from ingatan.scope import Context
from ingatan.search import _cache
from ingatan.search._cache import (
    GENERIC_ENTITY_MIN_FACTS,
    _valid_fact_count,
    entity_doc_freqs,
    is_valid_sql,
)
from ingatan.search.dates import DateWindow
from ingatan.search.lexical import _IN_WINDOW_SQL, _WORD, _Candidate, _fold
from ingatan.search.stopwords import STOPWORDS

__all__ = [
    "BRIDGE_MAX_DF",
    "BRIDGE_MAX_DF_RATIO",
    "BRIDGE_MAX_IN_POOL_TEXT_CHARS",
    "BRIDGE_SEED_SCORE_FLOOR",
    "BRIDGE_SEED_TOP_K",
    "ENTITY_BRIDGE_IN_POOL_WEIGHT",
    "ENTITY_BRIDGE_WEIGHT",
    "HUB_PENALTY_C",
    "MAX_BRIDGE_ENTITIES",
    "PER_ENTITY_FANOUT_CAP",
    "SUPER_HUB_MIN_DF",
    "TARGETED_DF_MAX_ENTITIES",
    "expand_bridge_entities",
]

BRIDGE_SEED_TOP_K = 3
BRIDGE_SEED_SCORE_FLOOR = 0.55
MAX_BRIDGE_ENTITIES = 12
TARGETED_DF_MAX_ENTITIES = 32
PER_ENTITY_FANOUT_CAP = 64
SUPER_HUB_MIN_DF = 50
BRIDGE_MAX_DF = 20
BRIDGE_MAX_DF_RATIO = 0.20
HUB_PENALTY_C = 0.002
ENTITY_BRIDGE_WEIGHT = 0.65
ENTITY_BRIDGE_IN_POOL_WEIGHT = 0.08
BRIDGE_MAX_IN_POOL_TEXT_CHARS = 1200


def _entity_mentioned_in_query(
    entity_norm: str, query_folded: str, folded_query_tokens: set[str]
) -> bool:
    ent_folded = _fold(entity_norm)
    if not ent_folded:
        return True
    if ent_folded in query_folded and re.search(
        rf"(?<!\w){re.escape(ent_folded)}(?!\w)", query_folded
    ):
        return True
    ent_tokens = [t for t in _WORD.findall(ent_folded) if t not in STOPWORDS]
    return bool(ent_tokens) and all(t in folded_query_tokens for t in ent_tokens)


def _seed_entities(
    seeds: Sequence[tuple[str, _Candidate, float]],
) -> dict[str, float] | None:
    """Return `{entity_norm: max_seed_weight}` for `seeds`, or `None` on pre-0023 DBs."""
    by_conn: dict[int, tuple[sqlite3.Connection, dict[int, float]]] = {}
    for idx, (_fid, cand, _score) in enumerate(seeds):
        if "seq" not in cand.keys or cand.row["seq"] is None:
            continue
        seq = int(cand.row["seq"])
        weight = 1.0 / (idx + 1)
        bucket = by_conn.setdefault(id(cand.conn), (cand.conn, {}))[1]
        bucket[seq] = max(bucket.get(seq, 0.0), weight)

    seed_weight_by_entity: dict[str, float] = {}
    for conn, seq_weights in by_conn.values():
        seqs = list(seq_weights)
        marks = ",".join("?" for _ in seqs)
        try:
            rows = conn.execute(
                f"SELECT fact_seq, entity_norm FROM fact_entities WHERE fact_seq IN ({marks})",
                seqs,
            ).fetchall()
        except sqlite3.OperationalError:
            return None
        for row in rows:
            ent = str(row["entity_norm"]).strip()
            if not ent:
                continue
            sw = seq_weights.get(int(row["fact_seq"]), 0.0)
            seed_weight_by_entity[ent] = max(seed_weight_by_entity.get(ent, 0.0), sw)
    return seed_weight_by_entity


def _peek_entity_df_cache(ctx: Context, time_param: str) -> dict[str, int] | None:
    """Return cached full `entity_doc_freqs` map if warm and valid, without triggering a scan."""
    conns = tuple(ctx.connections())
    key = (
        tuple(id(conn) for conn in conns),
        tuple(_cache._change_marker(conn) for conn in conns),
        ctx.scope.agent,
    )
    with _cache._cache_lock:
        cached = _cache._entity_df_cache.get(key)
        bounds = _cache._entity_df_bounds.get(key)
        if (
            cached is not None
            and bounds is not None
            and bounds[0] <= time_param < bounds[1]
            and all(a is b for a, b in zip(cached[0], conns, strict=True))
        ):
            _cache._entity_df_cache.move_to_end(key)
            return cached[1]
    return None


def _filtered_df_map(
    ctx: Context,
    entities: Sequence[str],
    *,
    validity_sql: str,
    time_param: str,
) -> dict[str, int] | None:
    """Compute `{entity_norm: df}` under `validity_sql` (for `as_of` / `include_closed`)."""
    if not entities:
        return {}
    marks = ",".join(f":e{i}" for i in range(len(entities)))
    params: dict[str, Any] = {f"e{i}": ent for i, ent in enumerate(entities)}
    params["now"] = time_param
    params.update(ctx.params)
    df_map: dict[str, int] = {}
    for conn in ctx.connections():
        try:
            # Uses `fact_entities_norm (entity_norm, fact_seq)` PK/index; (fact_seq, entity_norm)
            # is unique so COUNT(*) equals document frequency without a DISTINCT sort.
            rows = conn.execute(
                "SELECT fe.entity_norm AS entity_norm, COUNT(*) AS df "
                "FROM fact_entities fe "
                "JOIN facts f ON f.seq = fe.fact_seq "
                f"WHERE fe.entity_norm IN ({marks}) "
                f"AND {validity_sql} AND {ctx.visible_sql(conn, alias='f')} "
                "GROUP BY fe.entity_norm",
                params,
            ).fetchall()
        except sqlite3.OperationalError:
            return None
        for row in rows:
            ent = str(row["entity_norm"])
            df_map[ent] = df_map.get(ent, 0) + int(row["df"])
    return df_map


def expand_bridge_entities(
    ctx: Context,
    *,
    seed_candidates: Sequence[tuple[str, _Candidate, float]],
    query: str,
    query_tokens: set[str],
    validity_sql: str,
    time_param: str,
    category: str | None = None,
    between_window: DateWindow | None = None,
    total_valid: int = 0,
    seed_top_k: int = BRIDGE_SEED_TOP_K,
    max_df: int = BRIDGE_MAX_DF,
    max_bridge_entities: int = MAX_BRIDGE_ENTITIES,
) -> tuple[dict[str, float], dict[str, _Candidate]]:
    """Expand top seed facts through 1-2 hop hub-penalized bridge entities in `fact_entities`."""
    if not seed_candidates:
        return {}, {}

    raw_seeds = list(seed_candidates[:seed_top_k])
    top_seed_score = max((score for _fid, _cand, score in raw_seeds), default=0.0)
    if top_seed_score > 0.0:
        floor = BRIDGE_SEED_SCORE_FLOOR * top_seed_score
        seeds = [(fid, cand, score) for fid, cand, score in raw_seeds if score >= floor]
    else:
        seeds = raw_seeds
    if not seeds:
        return {}, {}
    seed_ids = {fid for fid, _cand, _score in seeds}

    seed_weight_by_entity = _seed_entities(seeds)
    if not seed_weight_by_entity:
        return {}, {}

    if validity_sql == is_valid_sql("f"):
        warm_df = _peek_entity_df_cache(ctx, time_param)
        if warm_df is not None:
            df_map = warm_df
        elif len(seed_weight_by_entity) > TARGETED_DF_MAX_ENTITIES:
            df_map = entity_doc_freqs(ctx, time_param)
        else:
            loaded = _filtered_df_map(
                ctx,
                list(seed_weight_by_entity),
                validity_sql=validity_sql,
                time_param=time_param,
            )
            if loaded is None:
                return {}, {}
            df_map = loaded
    else:
        loaded = _filtered_df_map(
            ctx,
            list(seed_weight_by_entity),
            validity_sql=validity_sql,
            time_param=time_param,
        )
        if loaded is None:
            return {}, {}
        df_map = loaded

    effective_total = (
        total_valid if total_valid > 0 else _valid_fact_count(ctx, validity_sql, time_param)
    )
    scope_excluded = {ctx.scope.business.casefold(), ctx.scope.agent.casefold()}
    query_folded = _fold(query or "")
    folded_query_tokens = {_fold(t) for t in query_tokens}

    bridge_entities: list[tuple[int, str]] = []
    for ent_norm in seed_weight_by_entity:
        if ent_norm.casefold() in scope_excluded:
            continue
        if _entity_mentioned_in_query(ent_norm, query_folded, folded_query_tokens):
            continue
        df = df_map.get(ent_norm, 0)
        if df <= 1:
            continue
        if (
            df >= SUPER_HUB_MIN_DF
            or df >= max_df
            or (effective_total >= 3 and df >= effective_total)
            or (
                df > 3
                and effective_total >= GENERIC_ENTITY_MIN_FACTS
                and df >= effective_total * BRIDGE_MAX_DF_RATIO
            )
        ):
            continue
        bridge_entities.append((df, ent_norm))

    if not bridge_entities:
        return {}, {}

    bridge_entities.sort(key=lambda item: (item[0], item[1]))
    chosen = [ent for _df, ent in bridge_entities[:max_bridge_entities]]

    marks = ",".join(f":e{i}" for i in range(len(chosen)))
    in_category = " AND f.category = :category" if category is not None else ""
    in_window = f" AND {_IN_WINDOW_SQL}" if between_window is not None else ""
    base_params: dict[str, Any] = {f"e{i}": ent for i, ent in enumerate(chosen)}
    base_params["now"] = time_param
    base_params["cap"] = PER_ENTITY_FANOUT_CAP
    if category is not None:
        base_params["category"] = category
    if between_window is not None:
        base_params.update(
            w_start=between_window.start,
            w_end=between_window.end,
            d_start=between_window.start_date,
            d_end=between_window.end_date,
        )
    base_params.update(ctx.params)

    sum_w: dict[str, float] = {}
    seed_share: dict[str, float] = {}
    new_candidates: dict[str, _Candidate] = {}

    for conn in ctx.connections():
        sql = (
            "SELECT * FROM ("
            "  SELECT fe.entity_norm AS entity_norm, f.*, "
            "         ROW_NUMBER() OVER (PARTITION BY fe.entity_norm ORDER BY f.seq DESC) AS rn "
            "  FROM fact_entities fe "
            "  JOIN facts f ON f.seq = fe.fact_seq "
            f"  WHERE fe.entity_norm IN ({marks}) "
            f"  AND {validity_sql} AND {ctx.visible_sql(conn, alias='f')}"
            f"  {in_category}{in_window}"
            ") WHERE rn <= :cap"
        )
        try:
            rows = conn.execute(sql, base_params).fetchall()
        except sqlite3.OperationalError:
            return {}, {}

        for row in rows:
            fid = str(row["id"])
            if fid in seed_ids:
                continue
            ent_norm = str(row["entity_norm"])
            df_e = df_map.get(ent_norm, 2)
            w_e = 1.0 / (1.0 + HUB_PENALTY_C * (max(0, df_e - 1) ** 2))
            sum_w[fid] = sum_w.get(fid, 0.0) + w_e
            seed_share[fid] = max(seed_share.get(fid, 0.0), seed_weight_by_entity[ent_norm])
            new_candidates.setdefault(fid, _Candidate(row, conn))

    if not sum_w:
        return {}, {}

    bridge_scores = {
        fid: math.tanh(0.65 * w_total + 0.25 * seed_share[fid]) for fid, w_total in sum_w.items()
    }
    return bridge_scores, new_candidates
