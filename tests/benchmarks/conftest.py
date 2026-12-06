"""Tiny synthetic data files in the shapes of LongMemEval and LoCoMo."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

Writer = Callable[[], Path]


def _lme_item(
    qid: str,
    question: str,
    sessions: dict[str, tuple[str, list[tuple[str, str]]]],
    gold: list[str],
    asked: str,
    qtype: str = "single-session-user",
) -> dict[str, Any]:
    return {
        "question_id": qid,
        "question_type": qtype,
        "question": question,
        "answer": "synthetic",
        "question_date": asked,
        "haystack_session_ids": list(sessions),
        "haystack_dates": [date for date, _ in sessions.values()],
        "haystack_sessions": [
            [{"role": role, "content": text} for role, text in turns]
            for _, turns in sessions.values()
        ],
        "answer_session_ids": gold,
    }


BEANS = [
    ("user", "I ordered arabica beans from the toko-a supplier yesterday."),
    ("assistant", "Good, tokoku needs fresh beans for the weekend."),
]
RUNNING = [
    ("user", "My marathon training starts on Monday at the stadium."),
    ("assistant", "Remember to stretch before each run."),
]
WEATHER = [("user", "The weather in Surabaya is hot this month.")]


@pytest.fixture
def lme_file(tmp_path: Path) -> Path:
    """Three questions: an answerable one, an abstention one, and one with bad dates and
    no gold session."""
    items = [
        _lme_item(
            "lme-1",
            "Which supplier delivers the arabica beans for tokoku?",
            {
                "sess-beans": ("2023/05/20 (Sat) 10:00", BEANS),
                "sess-run": ("2023/05/21 (Sun) 08:30", RUNNING),
                "sess-weather": ("2023/05/22 (Mon) 09:15", WEATHER),
            },
            ["sess-beans"],
            "2023/06/01 (Thu) 12:00",
            "knowledge-update",
        ),
        _lme_item(
            "lme-2_abs",
            "When does the marathon training start at the stadium?",
            {
                "sess-run": ("2023/05/21 (Sun) 08:30", RUNNING),
                "sess-beans": ("2023/05/20 (Sat) 10:00", BEANS),
            },
            ["sess-run"],
            "2023/06/02 (Fri) 12:00",
            "single-session-user",
        ),
        _lme_item(
            "lme-3",
            "Is Surabaya hot this month?",
            {"sess-weather": ("someday", WEATHER)},
            [],
            "not a date",
        ),
    ]
    path = tmp_path / "lme.json"
    path.write_text(json.dumps(items), encoding="utf-8")
    return path


@pytest.fixture
def locomo_file(tmp_path: Path) -> Path:
    """One conversation with three sessions and five questions (one per case that matters)."""

    def turns(session: int, lines: list[tuple[str, str]]) -> list[dict[str, str]]:
        return [
            {"speaker": who, "dia_id": f"D{session}:{i + 1}", "text": text}
            for i, (who, text) in enumerate(lines)
        ]

    conversation: dict[str, Any] = {
        "speaker_a": "Budi",
        "speaker_b": "Sari",
        "session_1_date_time": "1:56 pm on 8 May, 2023",
        "session_1": turns(1, [("Budi", BEANS[0][1]), ("Sari", BEANS[1][1])]),
        "session_2_date_time": "9:30 am on 20 May, 2023",
        "session_2": turns(2, [("Budi", RUNNING[0][1]), ("Sari", RUNNING[1][1])]),
        "session_3_date_time": "sometime in June",
        "session_3": turns(3, [("Budi", WEATHER[0][1])]),
    }
    qa = [
        {
            "question": "Which supplier delivers the arabica beans for tokoku?",
            "answer": "toko-a",
            "evidence": ["D1:1"],
            "category": 4,
        },
        {
            "question": "When does the marathon training start at the stadium?",
            "answer": 2023,
            "evidence": ["D2:1; D1:2"],
            "category": 2,
        },
        {
            "question": "What does Sari think of the coffee machine?",
            "adversarial_answer": "nothing",
            "evidence": [],
            "category": 5,
        },
        {
            "question": "Who is Sari?",
            "answer": "a friend",
            "evidence": [],
            "category": 1,
        },
        {
            "question": "Is Surabaya hot this month?",
            "answer": "yes",
            "evidence": ["D3:1"],
            "category": 3,
        },
    ]
    path = tmp_path / "locomo.json"
    path.write_text(
        json.dumps([{"sample_id": "conv-x", "conversation": conversation, "qa": qa}]),
        encoding="utf-8",
    )
    return path
