"""A fact that another process forgets while a recall runs must not break the recall."""

from __future__ import annotations

from ingatan.search._ranking import _score_rrf_signals


def test_a_ranked_fact_that_is_gone_is_skipped() -> None:
    scores = {"f_ada": 0.0}
    seen: list[str] = []
    found = {"f_ada": 2.0, "f_hilang": 3.0}
    _score_rrf_signals(
        [(found, 1.0, "bm25")], found, found, scores, lambda fid, *_rest: seen.append(fid)
    )
    assert set(scores) == {"f_ada"} and scores["f_ada"] > 0
    assert seen == ["f_ada"] * 3
