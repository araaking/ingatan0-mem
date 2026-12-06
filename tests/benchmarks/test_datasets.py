from __future__ import annotations

from pathlib import Path

import pytest
from benchmarks.datasets import (
    LoadStats,
    load,
    parse_locomo_date,
    parse_longmemeval_date,
)


def test_date_formats() -> None:
    assert parse_longmemeval_date("2023/04/10 (Mon) 17:50") == "2023-04-10T17:50:00Z"
    assert parse_locomo_date("1:56 pm on 8 May, 2023") == "2023-05-08T13:56:00Z"
    assert parse_locomo_date("12:05 am on 1 January, 2024") == "2024-01-01T00:05:00Z"
    assert parse_locomo_date("12:05 pm on 1 January, 2024") == "2024-01-01T12:05:00Z"
    for bad in ("sometime", "", None, 5, "2023/13/45 (Mon) 10:00"):
        assert parse_longmemeval_date(bad) is None
    for bad in ("sometime", "", None, "25:00 pm on 1 May, 2023", "1:00 pm on 31 Febtober, 2023"):
        assert parse_locomo_date(bad) is None


def test_longmemeval(lme_file: Path) -> None:
    stats = LoadStats()
    haystacks = list(load("longmemeval", lme_file, stats))
    assert [h.id for h in haystacks] == ["lme-1", "lme-2_abs", "lme-3"]
    first = haystacks[0]
    assert [s.id for s in first.sessions] == ["sess-beans", "sess-run", "sess-weather"]
    assert first.sessions[0].date == "2023-05-20T10:00:00Z"
    assert first.sessions[0].turns[0].speaker == "user"
    assert first.sessions[0].turns[0].turn_id == "sess-beans:0"
    (question,) = first.questions
    assert question.type == "knowledge-update"
    assert question.date == "2023-06-01T12:00:00Z"
    assert question.gold_sessions == ("sess-beans",)
    assert question.answerable

    abstention = haystacks[1].questions[0]
    assert not abstention.answerable
    assert abstention.gold_sessions == ("sess-run",)

    # An unparseable session date and question date become None and are counted.
    assert haystacks[2].sessions[0].date is None
    assert haystacks[2].questions[0].date is None
    assert haystacks[2].questions[0].gold_sessions == ()
    assert stats.date_failures == 2


def test_longmemeval_marks_answer_turns(tmp_path: Path) -> None:
    path = tmp_path / "marked.json"
    path.write_text(
        '[{"question_id": "q", "question_type": "t", "question": "?", "answer": 3,'
        ' "question_date": "2023/01/02 (Mon) 10:00", "haystack_session_ids": ["s"],'
        ' "haystack_dates": ["2023/01/01 (Sun) 10:00"],'
        ' "haystack_sessions": [[{"role": "user", "content": "a"},'
        ' {"role": "assistant", "content": "b", "has_answer": true}]],'
        ' "answer_session_ids": ["s"]}]',
        encoding="utf-8",
    )
    (haystack,) = load("longmemeval", path)
    assert haystack.questions[0].gold_turns == ("s:1",)
    assert haystack.questions[0].answer == "3"


def test_locomo(locomo_file: Path) -> None:
    stats = LoadStats()
    (haystack,) = list(load("locomo", locomo_file, stats))
    assert haystack.id == "conv-x"
    assert [s.id for s in haystack.sessions] == ["session_1", "session_2", "session_3"]
    assert haystack.sessions[0].date == "2023-05-08T13:56:00Z"
    assert haystack.sessions[2].date is None
    assert stats.date_failures == 1
    assert haystack.sessions[0].turns[0].turn_id == "D1:1"
    assert haystack.sessions[0].turns[0].speaker == "Budi"

    by_type = {q.type: q for q in haystack.questions}
    assert set(by_type) == {"single-hop", "temporal", "adversarial", "multi-hop", "open-domain"}
    assert by_type["single-hop"].gold_sessions == ("session_1",)
    assert by_type["single-hop"].gold_turns == ("D1:1",)
    # One item holding two ids: both are picked out, in order, once per session.
    assert by_type["temporal"].gold_sessions == ("session_2", "session_1")
    assert by_type["temporal"].gold_turns == ("D2:1", "D1:2")
    assert by_type["temporal"].answer == "2023"
    assert not by_type["adversarial"].answerable
    assert by_type["adversarial"].answer == ""
    # No evidence: no gold sessions, and the question stays in the list.
    assert by_type["multi-hop"].gold_sessions == ()
    assert by_type["multi-hop"].answerable
    # The reference time is the day after the last session that has a date.
    assert {q.date for q in haystack.questions} == {"2023-05-21T09:30:00Z"}


def test_unknown_dataset(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="unknown dataset"):
        load("nope", tmp_path / "x.json")
