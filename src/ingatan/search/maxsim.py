"""MaxSim pooling from atomic fact/chunk hits onto parent sessions or documents.

Ported from `EverOS/src/everos/memory/search/recall/maxsim.py`: a long session
whose aggregate vector dilutes a specific detail can be recovered via the highest
score among its atomic facts or chunks. When no hit carries a non-empty parent
key, an optional `fallback` sequence is returned instead of an empty list.

Zero LLM, zero network, zero optional dependencies.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Generic, TypeVar

__all__ = ["PooledHit", "maxsim_pool_by_parent"]

T = TypeVar("T")


@dataclass(frozen=True)
class PooledHit(Generic[T]):
    """One parent session/document represented by its highest-scoring child hit."""

    parent_id: str
    score: float
    best_hit: T
    hit_count: int


def _default_score(item: object) -> float:
    if isinstance(item, Mapping) and "score" in item:
        return float(item["score"])
    if hasattr(item, "score"):
        return float(item.score)  # type: ignore[attr-defined]
    raise TypeError(f"Cannot read score from {type(item).__name__}; pass score_fn explicitly.")


def _fallback_parent_id(
    item: T,
    parent_fn: Callable[[T], str | None],
    index: int,
) -> str:
    raw = parent_fn(item)
    if raw is not None:
        cleaned = raw.strip()
        if cleaned:
            return cleaned
    if isinstance(item, Mapping) and item.get("id") is not None:
        return str(item["id"]).strip() or str(index)
    if hasattr(item, "id"):
        ident = str(item.id).strip()  # type: ignore[attr-defined]
        if ident:
            return ident
    return str(index)


def _finite_score(value: float) -> float:
    val = float(value)
    return float("-inf") if math.isnan(val) else val


def maxsim_pool_by_parent(
    hits: Sequence[T],
    *,
    parent_fn: Callable[[T], str | None],
    top_k: int | None = None,
    score_fn: Callable[[T], float] | None = None,
    fallback: Sequence[T] | None = None,
    fallback_limit: int | None = None,
) -> list[PooledHit[T]]:
    """Max-pool atomic hit scores onto their parent session/document identifier.

    - Within each parent, strictly higher scores replace the representative hit;
      ties keep the earliest hit seen in `hits`.
    - Across parents, output is deterministically ordered by `(-score, parent_id)`
      so equal scores never depend on pool iteration order.
    - When no hit produces a non-empty parent key, `fallback` items (if given)
      are ranked by `(-score, parent_id)` and sliced to `fallback_limit` (or `top_k`).
    """
    if top_k is not None and top_k <= 0:
        return []
    scorer = score_fn if score_fn is not None else _default_score

    best: dict[str, tuple[float, T, int]] = {}
    for hit in hits:
        raw_parent = parent_fn(hit)
        if raw_parent is None:
            continue
        parent_id = raw_parent.strip()
        if not parent_id:
            continue
        score = _finite_score(scorer(hit))
        existing = best.get(parent_id)
        if existing is None:
            best[parent_id] = (score, hit, 1)
        else:
            prev_score, prev_hit, count = existing
            if score > prev_score:
                best[parent_id] = (score, hit, count + 1)
            else:
                best[parent_id] = (prev_score, prev_hit, count + 1)

    if not best:
        if not fallback:
            return []
        limit = fallback_limit if fallback_limit is not None else top_k
        if limit is not None and limit <= 0:
            return []
        pooled_fallback: list[PooledHit[T]] = [
            PooledHit(
                parent_id=_fallback_parent_id(item, parent_fn, idx),
                score=_finite_score(scorer(item)),
                best_hit=item,
                hit_count=1,
            )
            for idx, item in enumerate(fallback)
        ]
        pooled_fallback.sort(key=lambda p: (-p.score, p.parent_id))
        return pooled_fallback if limit is None else pooled_fallback[:limit]

    pooled = [
        PooledHit(parent_id=pid, score=entry[0], best_hit=entry[1], hit_count=entry[2])
        for pid, entry in best.items()
    ]
    pooled.sort(key=lambda p: (-p.score, p.parent_id))
    return pooled if top_k is None else pooled[:top_k]
