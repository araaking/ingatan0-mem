from __future__ import annotations

import json
import math
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

import pytest

from ingatan.brief.actr import (
    ACT_R_DECAY,
    MAX_REINFORCEMENT_HISTORY,
    POOL_CAP,
    actr_score,
    append_reinforcement_date,
    pool_size,
    recency_head_size,
    select_by_actr,
)

REF = datetime(2026, 11, 11, 12, 0, 0, tzinfo=timezone.utc)


@dataclass(frozen=True)
class _Note:
    name: str
    created_at: str
    reinforcement_dates: tuple[str, ...] = ()


def _days_ago(days: int) -> str:
    return (REF - timedelta(days=days)).strftime("%Y-%m-%dT%H:%M:%SZ")


def test_actr_score_matches_reference_formula_and_dedups_seed_day() -> None:
    created = _days_ago(16)
    reinf = [
        (REF - timedelta(days=16)).strftime("%Y-%m-%d"),  # seed day: ignored
        (REF - timedelta(days=4)).strftime("%Y-%m-%d"),
        (REF - timedelta(days=4)).strftime("%Y-%m-%d"),  # duplicate day: counted once
        "not-a-date",  # malformed: skipped
    ]
    expected = math.log(1.0 + (16**-ACT_R_DECAY) + 1.0 * (4**-ACT_R_DECAY))
    assert actr_score(created, reinf, REF, alpha=1.0, decay=ACT_R_DECAY) == pytest.approx(expected)

    # JSON-encoded string column form is accepted directly.
    assert actr_score(created, json.dumps(reinf), REF, alpha=1.0) == pytest.approx(expected)

    # alpha=0 drops reinforcement completely.
    no_reinf = math.log(1.0 + (16**-ACT_R_DECAY))
    assert actr_score(created, reinf, REF, alpha=0.0) == pytest.approx(no_reinf)
    assert actr_score(created, reinf, REF, alpha=-2.0) == pytest.approx(no_reinf)


def test_select_by_actr_alpha_zero_matches_pure_recency() -> None:
    items = [
        _Note(f"n{i}", _days_ago(i), ((REF - timedelta(days=1)).strftime("%Y-%m-%d"),))
        for i in range(1, 10)
    ]
    assert select_by_actr(items, 4, alpha=0.0, reference=REF) == items[:4]
    assert select_by_actr(items, 20, alpha=1.5, reference=REF) == items
    assert select_by_actr(items, 0, alpha=1.5, reference=REF) == []
    assert select_by_actr([], 4, alpha=1.5, reference=REF) == []


def test_select_by_actr_preserves_recency_head_and_promotes_reinforced_tail() -> None:
    # count = 4 -> recency_head_size(4) == 1 (newest item "n0" cannot be displaced).
    assert recency_head_size(0) == 0
    assert recency_head_size(1) == 1
    assert recency_head_size(4) == 1
    assert recency_head_size(5) == 2

    recent_day = (REF - timedelta(days=1)).strftime("%Y-%m-%d")
    old_reinforced = _Note("durable", _days_ago(90), (recent_day,))
    items = [
        _Note("n0", _days_ago(1)),
        _Note("n1", _days_ago(5)),
        _Note("n2", _days_ago(6)),
        _Note("n3", _days_ago(7)),
        old_reinforced,
    ]
    selected = select_by_actr(items, 4, alpha=2.0, reference=REF)
    # Kept newest-first, head untouched, and durable promoted into the top 4.
    assert [n.name for n in selected] == ["n0", "n1", "n2", "durable"]

    # Works with plain dict records too.
    dict_items = [
        {"name": n.name, "created_at": n.created_at, "reinforcement_dates": n.reinforcement_dates}
        for n in items
    ]
    dict_selected = select_by_actr(dict_items, 4, alpha=2.0, reference=REF)
    assert [d["name"] for d in dict_selected] == ["n0", "n1", "n2", "durable"]


def test_select_by_actr_tie_breaks_by_recency_then_pool_index() -> None:
    # Two tail items at identical timestamp break ties by pool position.
    same_ts = _days_ago(10)
    items = [
        _Note("head", _days_ago(1)),
        _Note("first", same_ts),
        _Note("second", same_ts),
    ]
    selected = select_by_actr(items, 2, alpha=1.0, reference=REF)
    assert [n.name for n in selected] == ["head", "first"]


def test_pool_size_and_append_reinforcement_date() -> None:
    assert pool_size(10, 0.0) == 10
    assert pool_size(10, 1.0) == 50
    assert pool_size(200, 1.0) == POOL_CAP
    assert pool_size(600, 1.0) == 600

    dates = [f"2026-11-{d:02d}" for d in range(1, MAX_REINFORCEMENT_HISTORY + 1)]
    # Idempotent when day already present.
    assert append_reinforcement_date(dates, "2026-11-05") == dates
    # FIFO-trimmed when adding a new day past MAX_REINFORCEMENT_HISTORY.
    appended = append_reinforcement_date(dates, "2026-11-11")
    assert len(appended) == MAX_REINFORCEMENT_HISTORY
    assert appended[0] == "2026-11-02"
    assert appended[-1] == "2026-11-11"
    assert append_reinforcement_date(dates, "2026-11-11", max_history=0) == []


def test_select_by_actr_missing_created_at_raises() -> None:
    with pytest.raises(TypeError, match="Cannot read created_at"):
        select_by_actr([{"name": "x"}, {"name": "y"}], 1, alpha=1.0, reference=REF)
