from __future__ import annotations

import math

import pytest

from benchmarks import metrics as m

GOLD = ["a", "b"]
RANKED = ["x", "a", "y", "b"]


def test_recall_any_and_all() -> None:
    assert m.recall_any_at(GOLD, RANKED, 1) == 0.0
    assert m.recall_any_at(GOLD, RANKED, 2) == 1.0
    assert m.recall_all_at(GOLD, RANKED, 3) == 0.0
    assert m.recall_all_at(GOLD, RANKED, 4) == 1.0


def test_coverage() -> None:
    assert m.coverage_at(GOLD, RANKED, 1) == 0.0
    assert m.coverage_at(GOLD, RANKED, 3) == 0.5
    assert m.coverage_at(GOLD, RANKED, 4) == 1.0


def test_k_larger_than_the_list() -> None:
    assert m.recall_all_at(GOLD, RANKED, 50) == 1.0
    assert m.coverage_at(GOLD, RANKED, 50) == 1.0
    assert m.ndcg_any_at(GOLD, RANKED, 50) == pytest.approx(m.ndcg_any_at(GOLD, RANKED, 4))


def test_ndcg_two_gold_sessions() -> None:
    # DCG at 4 = 1/log2(3) + 1/log2(5); the ideal for two gold sessions = 1 + 1/log2(3).
    expected = (1 / math.log2(3) + 1 / math.log2(5)) / (1 + 1 / math.log2(3))
    assert expected == pytest.approx(0.6509, abs=1e-3)
    assert m.ndcg_any_at(GOLD, RANKED, 4) == pytest.approx(expected)
    assert m.ndcg_any_at(GOLD, RANKED, 1) == 0.0
    # At k=2 the ideal is capped at two places, the DCG has one hit at rank 2.
    assert m.ndcg_any_at(GOLD, RANKED, 2) == pytest.approx(
        (1 / math.log2(3)) / (1 + 1 / math.log2(3))
    )


def test_ndcg_one_gold_session_first_is_perfect() -> None:
    assert m.ndcg_any_at(["a"], ["a", "x"], 5) == 1.0
    # The ideal for one gold session is 1 whatever k is, so a hit at rank 3 scores 1/log2(4).
    assert m.ndcg_any_at(["a"], ["x", "y", "a"], 10) == pytest.approx(0.5)


def test_mrr() -> None:
    assert m.mrr(GOLD, RANKED) == 0.5
    assert m.mrr(["a"], ["a"]) == 1.0
    assert m.mrr(["z"], RANKED) == 0.0


def test_nothing_ranked() -> None:
    for fn in (m.recall_any_at, m.recall_all_at, m.coverage_at, m.ndcg_any_at):
        assert fn(["a"], [], 5) == 0.0
    assert m.mrr(["a"], []) == 0.0


def _row(
    qid: str, qtype: str, gold: list[str], ranked: list[str], answerable: bool = True
) -> dict[str, object]:
    return {
        "id": qid,
        "type": qtype,
        "answerable": answerable,
        "gold_sessions": gold,
        "ranked_sessions": ranked,
    }


def test_score_groups_and_left_out() -> None:
    rows = [
        _row("1", "t1", ["a"], ["a"]),
        _row("2", "t1", ["a", "b"], ["x", "a"]),
        _row("3", "t2", ["a"], ["x"]),
        _row("4", "t2", ["a"], ["a"], answerable=False),
        _row("5", "t2", [], ["a"]),
    ]
    result = m.score(rows, [1, 2])
    assert result["questions"] == 5
    assert result["left_out"] == 1
    assert {n: g["n"] for n, g in result["aggregates"].items()} == {
        "answerable": 3,
        "not answerable": 1,
        "all": 4,
    }
    assert set(result["types"]) == {"t1", "t2"}
    t1 = result["types"]["t1"]
    assert t1["n"] == 2
    assert t1["recall_any"] == {"1": 0.5, "2": 1.0}
    assert t1["recall_all"] == {"1": 0.5, "2": 0.5}
    assert t1["coverage"]["2"] == pytest.approx(0.75)
    assert t1["mrr"] == pytest.approx(0.75)
    answerable = result["aggregates"]["answerable"]
    assert answerable["recall_any"]["1"] == pytest.approx(1 / 3)
    assert result["aggregates"]["not answerable"]["recall_any"]["1"] == 1.0

    text = m.format_report(result)
    assert "answerable" in text
    assert "t1" in text
    assert "@2" in text
    assert "1 left out" in text


def test_score_of_nothing() -> None:
    result = m.score([])
    assert result["aggregates"]["all"]["n"] == 0
    assert result["aggregates"]["all"]["mrr"] == 0.0


def test_percentile_nearest_rank() -> None:
    assert m.percentile([7.0], 50) == 7.0
    assert m.percentile([7.0], 99) == 7.0
    assert m.percentile([2.0, 1.0], 50) == 1.0  # ceil(0.5 * 2) - 1 = 0
    assert m.percentile([2.0, 1.0], 95) == 2.0
    values = [float(i) for i in range(100, 0, -1)]  # 1..100, unsorted
    assert m.percentile(values, 50) == 50.0
    assert m.percentile(values, 95) == 95.0
    assert m.percentile(values, 99) == 99.0
    assert m.percentile(values, 100) == 100.0
    with pytest.raises(ValueError, match="empty"):
        m.percentile([], 50)


def test_latency_in_score_and_report() -> None:
    rows = [{**_row(str(i), "t", ["a"], ["a"]), "recall_ms": float(i)} for i in range(1, 101)]
    rows.append(_row("none", "t", ["a"], ["a"]))  # no recall_ms: skipped
    result = m.score(rows, [1])
    assert result["latency_ms"] == {
        "count": 100,
        "p50": 50.0,
        "p95": 95.0,
        "p99": 99.0,
        "mean": 50.5,
        "max": 100.0,
    }
    text = m.format_report(result)
    assert "recall latency in ms" in text
    assert "p99" in text


def test_no_latency_section_without_recall_ms() -> None:
    result = m.score([_row("1", "t", ["a"], ["a"])], [1])
    assert "latency_ms" not in result
    assert "latency" not in m.format_report(result)
