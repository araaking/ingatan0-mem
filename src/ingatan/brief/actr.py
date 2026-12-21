"""ACT-R base-level activation ranking for session-start brief selection.

Ported from `claude-mem/src/services/reinforcement/rank.ts` and `strength.ts`:
with no query at session start, a fact's creation is its first presentation and
each distinct reinforcement day is another:

    score = ln(1 + age_created^-d + alpha * sum(age_reinf^-d))

The newest `recency_head_size(count)` items are always kept untouched so fresh
context is never displaced by older reinforced entries; only the older tail is
re-ranked. With `alpha == 0.0`, selection is identical to pure recency order.

Zero LLM, zero network, zero optional dependencies.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Mapping, Sequence
from datetime import date, datetime, timezone
from typing import TypeVar

from ingatan import timeutil
from ingatan.errors import ValidationError

__all__ = [
    "ACT_R_DECAY",
    "MAX_REINFORCEMENT_HISTORY",
    "POOL_CAP",
    "POOL_MULTIPLIER",
    "actr_score",
    "append_reinforcement_date",
    "pool_size",
    "recency_head_size",
    "select_by_actr",
]

ACT_R_DECAY = 0.5
POOL_MULTIPLIER = 5
POOL_CAP = 500
MAX_REINFORCEMENT_HISTORY = 10

T = TypeVar("T")


def _to_utc(value: datetime | date | str) -> datetime:
    if isinstance(value, datetime):
        if value.tzinfo is None:
            return value.replace(tzinfo=timezone.utc)
        return value.astimezone(timezone.utc)
    if isinstance(value, date):
        return datetime(value.year, value.month, value.day, tzinfo=timezone.utc)
    return timeutil.parse(value)


def _iso_day(dt: datetime) -> str:
    return dt.strftime("%Y-%m-%d")


def _age_days(when: datetime, reference: datetime) -> int:
    diff = math.floor((reference - when).total_seconds() / 86_400.0)
    return diff if diff >= 1 else 1


def pool_size(count: int, alpha: float) -> int:
    """Candidate pool size to fetch before ACT-R ranking (`count` when disabled)."""
    if not (alpha > 0.0) or count >= POOL_CAP:
        return count
    return min(POOL_CAP, max(count, count * POOL_MULTIPLIER))


def recency_head_size(count: int) -> int:
    """Number of newest items always kept ahead of ACT-R tail re-ranking."""
    if count <= 0:
        return 0
    return max(1, math.ceil(count / 4))


def append_reinforcement_date(
    dates: Sequence[str],
    today: datetime | date | str | None = None,
    *,
    max_history: int = MAX_REINFORCEMENT_HISTORY,
) -> list[str]:
    """Append `today`'s UTC `YYYY-MM-DD` idempotently, FIFO-trimmed to `max_history`."""
    ref = timeutil.now() if today is None else _to_utc(today)
    day = _iso_day(ref)
    if day in dates:
        return list(dates)
    updated = [*dates, day]
    if max_history <= 0:
        return []
    return updated[-max_history:] if len(updated) > max_history else updated


def actr_score(
    created_at: datetime | date | str,
    reinforcement_dates: Sequence[str | date | datetime] | str | None = (),
    reference: datetime | date | str | None = None,
    *,
    alpha: float = 1.0,
    decay: float = ACT_R_DECAY,
) -> float:
    """Compute `ln(1 + age_created^-d + alpha * sum(age_reinf^-d))`.

    The creation day itself is excluded from `reinforcement_dates` (and duplicate
    reinforcement days are counted once) so seeding the creation date never
    double-counts the first presentation.
    """
    ref = timeutil.now() if reference is None else _to_utc(reference)
    created_dt = _to_utc(created_at)
    created_weight = float(_age_days(created_dt, ref)) ** (-decay)

    reinf_items = _parse_reinforcement_dates(reinforcement_dates)
    reinf_sum = 0.0
    if alpha > 0.0 and reinf_items:
        seen_days: set[str] = {_iso_day(created_dt)}
        for raw_day in reinf_items:
            try:
                day_dt = _to_utc(raw_day)
            except (ValidationError, TypeError, ValueError):
                continue
            day_key = _iso_day(day_dt)
            if day_key in seen_days:
                continue
            seen_days.add(day_key)
            reinf_sum += float(_age_days(day_dt, ref)) ** (-decay)

    return math.log(1.0 + created_weight + (alpha * reinf_sum if alpha > 0.0 else 0.0))


def _default_created_at(item: object) -> datetime | date | str:
    if isinstance(item, Mapping) and "created_at" in item:
        return item["created_at"]
    if hasattr(item, "created_at"):
        return item.created_at  # type: ignore[attr-defined]
    raise TypeError(
        f"Cannot read created_at from {type(item).__name__}; pass created_at_fn explicitly."
    )


def _parse_reinforcement_dates(
    raw: Sequence[str | date | datetime] | str | None,
) -> Sequence[str | date | datetime]:
    """Normalize a reinforcement-date list or JSON-encoded array string."""
    if raw is None or raw == "":
        return ()
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
        except ValueError:
            return ()
        if not isinstance(parsed, list):
            return ()
        return [item for item in parsed if isinstance(item, str) and item]
    return raw


def _default_reinforcement(item: object) -> Sequence[str | date | datetime]:
    if isinstance(item, Mapping):
        return _parse_reinforcement_dates(item.get("reinforcement_dates"))
    return _parse_reinforcement_dates(getattr(item, "reinforcement_dates", None))


def select_by_actr(
    items: Sequence[T],
    count: int,
    *,
    alpha: float = 0.0,
    decay: float = ACT_R_DECAY,
    reference: datetime | date | str | None = None,
    created_at_fn: Callable[[T], datetime | date | str] | None = None,
    reinforcement_fn: Callable[[T], Sequence[str | date | datetime]] | None = None,
) -> list[T]:
    """Select `count` items from a newest-first sequence using ACT-R tail ranking.

    - With `alpha <= 0.0`, returns `list(items[:count])` untouched (pure recency).
    - With `alpha > 0.0`, preserves the newest `recency_head_size(count)` items and
      fills remaining slots with the highest-scoring tail items, breaking ties by
      recency then original pool index. The final list is returned newest first.
    """
    if count <= 0 or not items:
        return []
    if len(items) <= count:
        return list(items)
    if not (alpha > 0.0):
        return list(items[:count])

    get_created = created_at_fn if created_at_fn is not None else _default_created_at
    get_reinf = reinforcement_fn if reinforcement_fn is not None else _default_reinforcement
    ref = timeutil.now() if reference is None else _to_utc(reference)

    head_len = min(count, recency_head_size(count))
    head = list(items[:head_len])
    tail = items[head_len:]

    scored: list[tuple[float, float, int, T]] = []
    for idx, item in enumerate(tail):
        created_val = get_created(item)
        created_dt = _to_utc(created_val)
        score = actr_score(
            created_dt,
            get_reinf(item),
            ref,
            alpha=alpha,
            decay=decay,
        )
        scored.append((score, created_dt.timestamp(), idx, item))

    scored.sort(key=lambda t: (-t[0], -t[1], t[2]))
    kept = head + [entry[3] for entry in scored[: count - head_len]]

    indexed_kept = [
        (_to_utc(get_created(item)).timestamp(), idx, item) for idx, item in enumerate(kept)
    ]
    indexed_kept.sort(key=lambda t: (-t[0], t[1]))
    return [entry[2] for entry in indexed_kept]
