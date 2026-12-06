"""Read LongMemEval and LoCoMo files into one small model.

Nothing here touches Ingatan. A date that cannot be parsed becomes None and is counted in
`LoadStats`, never guessed.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

__all__ = [
    "DATASETS",
    "Haystack",
    "LoadStats",
    "Question",
    "Session",
    "Turn",
    "load",
    "parse_locomo_date",
    "parse_longmemeval_date",
]

DATASETS = ("longmemeval", "locomo")


@dataclass(frozen=True)
class Turn:
    session_id: str
    turn_id: str
    speaker: str
    text: str


@dataclass(frozen=True)
class Session:
    id: str
    date: str | None  # ISO timestamp, UTC, or None
    turns: tuple[Turn, ...]


@dataclass(frozen=True)
class Question:
    id: str
    type: str
    text: str
    answer: str
    date: str | None
    gold_sessions: tuple[str, ...]
    gold_turns: tuple[str, ...]
    answerable: bool


@dataclass(frozen=True)
class Haystack:
    id: str
    sessions: tuple[Session, ...]
    questions: tuple[Question, ...]


@dataclass
class LoadStats:
    """Filled while `load` is iterated."""

    date_failures: int = 0  # dates that were missing or could not be parsed


# -- dates ---------------------------------------------------------------------------------

_LME_DATE = re.compile(
    r"^\s*(\d{4})/(\d{1,2})/(\d{1,2})(?:\s*\([A-Za-z]+\))?\s*(?:(\d{1,2}):(\d{2}))?\s*$"
)
_LOCOMO_DATE = re.compile(
    r"^\s*(\d{1,2}):(\d{2})\s*(am|pm)\s+on\s+(\d{1,2})\s+([A-Za-z]+),?\s+(\d{4})\s*$", re.IGNORECASE
)
_MONTHS = {
    name: number
    for number, name in enumerate(
        (
            "january",
            "february",
            "march",
            "april",
            "may",
            "june",
            "july",
            "august",
            "september",
            "october",
            "november",
            "december",
        ),
        start=1,
    )
}


def _iso(moment: datetime) -> str:
    return moment.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_longmemeval_date(raw: object) -> str | None:
    """`2023/04/10 (Mon) 17:50` as an ISO UTC timestamp (the file gives no zone: UTC)."""
    if not isinstance(raw, str):
        return None
    found = _LME_DATE.match(raw)
    if found is None:
        return None
    year, month, day, hour, minute = found.groups()
    try:
        moment = datetime(
            int(year), int(month), int(day), int(hour or 0), int(minute or 0), tzinfo=timezone.utc
        )
    except ValueError:
        return None
    return _iso(moment)


def parse_locomo_date(raw: object) -> str | None:
    """`1:56 pm on 8 May, 2023` as an ISO UTC timestamp (the file gives no zone: UTC)."""
    if not isinstance(raw, str):
        return None
    found = _LOCOMO_DATE.match(raw)
    if found is None:
        return None
    hour_text, minute, meridiem, day, month_name, year = found.groups()
    month = _MONTHS.get(month_name.lower())
    hour = int(hour_text)
    if month is None or not 1 <= hour <= 12:
        return None
    hour = hour % 12 + (12 if meridiem.lower() == "pm" else 0)
    try:
        moment = datetime(int(year), month, int(day), hour, int(minute), tzinfo=timezone.utc)
    except ValueError:
        return None
    return _iso(moment)


# -- LongMemEval ---------------------------------------------------------------------------


def _as_text(value: object) -> str:
    return "" if value is None else str(value)


def _longmemeval(items: list[Any], stats: LoadStats) -> Iterator[Haystack]:
    """One haystack per question. The oracle, S and M files share this shape."""
    for item in items:
        session_ids = [str(s) for s in item.get("haystack_session_ids", [])]
        dates = list(item.get("haystack_dates", []))
        raw_sessions = list(item.get("haystack_sessions", []))
        sessions: list[Session] = []
        gold_turns: list[str] = []
        for index, raw_turns in enumerate(raw_sessions):
            session_id = session_ids[index] if index < len(session_ids) else f"session_{index}"
            when = parse_longmemeval_date(dates[index] if index < len(dates) else None)
            if when is None:
                stats.date_failures += 1
            turns: list[Turn] = []
            for turn_index, raw_turn in enumerate(raw_turns):
                turn_id = f"{session_id}:{turn_index}"
                turns.append(
                    Turn(
                        session_id,
                        turn_id,
                        _as_text(raw_turn.get("role")),
                        _as_text(raw_turn.get("content")),
                    )
                )
                if raw_turn.get("has_answer"):
                    gold_turns.append(turn_id)
            sessions.append(Session(session_id, when, tuple(turns)))
        question_id = str(item["question_id"])
        asked = parse_longmemeval_date(item.get("question_date"))
        if asked is None:
            stats.date_failures += 1
        question = Question(
            id=question_id,
            type=_as_text(item.get("question_type")),
            text=_as_text(item.get("question")),
            answer=_as_text(item.get("answer")),
            date=asked,
            gold_sessions=tuple(dict.fromkeys(str(s) for s in item.get("answer_session_ids", []))),
            gold_turns=tuple(gold_turns),
            answerable=not question_id.endswith("_abs"),
        )
        yield Haystack(question_id, tuple(sessions), (question,))


# -- LoCoMo --------------------------------------------------------------------------------

# Category numbers follow EverOS benchmarks/adapters/locomo.py (read, not copied). It notes
# that the paper's order is easy to misread: 1 is multi-hop and 4 is single-hop.
LOCOMO_CATEGORIES = {
    1: "multi-hop",
    2: "temporal",
    3: "open-domain",
    4: "single-hop",
    5: "adversarial",
}
_ADVERSARIAL = 5
_DIA_ID = re.compile(r"D(\d+):(\d+)")
_SESSION_KEY = re.compile(r"^session_(\d+)$")


def _locomo(items: list[Any], stats: LoadStats) -> Iterator[Haystack]:
    """One haystack per conversation, with all of its questions."""
    for item in items:
        conversation = item.get("conversation", {})
        numbers = sorted(
            int(m.group(1)) for key in conversation if (m := _SESSION_KEY.match(key)) is not None
        )
        sessions: list[Session] = []
        last_date: str | None = None
        for number in numbers:
            session_id = f"session_{number}"
            when = parse_locomo_date(conversation.get(f"{session_id}_date_time"))
            if when is None:
                stats.date_failures += 1
            else:
                last_date = when
            turns = tuple(
                Turn(
                    session_id,
                    _as_text(raw.get("dia_id")) or f"D{number}:{index + 1}",
                    _as_text(raw.get("speaker")),
                    _as_text(raw.get("text")),
                )
                for index, raw in enumerate(conversation[session_id])
            )
            sessions.append(Session(session_id, when, turns))
        # The conversation's own present: the day after its last session.
        asked: str | None = None
        if last_date is not None:
            moment = datetime.strptime(last_date, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
            asked = _iso(moment + timedelta(days=1))
        sample_id = _as_text(item.get("sample_id")) or f"conversation-{len(sessions)}"
        questions: list[Question] = []
        for index, qa in enumerate(item.get("qa", [])):
            category = int(qa.get("category", 0))
            raw_evidence = qa.get("evidence") or []
            if not isinstance(raw_evidence, list):
                raw_evidence = [raw_evidence]
            # An item may hold several ids ("D1:3; D2:4"), so every id is picked out.
            evidence = [(int(s), int(t)) for e in raw_evidence for s, t in _DIA_ID.findall(str(e))]
            questions.append(
                Question(
                    id=f"{sample_id}-q{index}",
                    type=LOCOMO_CATEGORIES.get(category, f"category-{category}"),
                    text=_as_text(qa.get("question")),
                    answer=_as_text(qa.get("answer")),
                    date=asked,
                    gold_sessions=tuple(dict.fromkeys(f"session_{s}" for s, _ in evidence)),
                    gold_turns=tuple(dict.fromkeys(f"D{s}:{t}" for s, t in evidence)),
                    answerable=category != _ADVERSARIAL,
                )
            )
        yield Haystack(sample_id, tuple(sessions), tuple(questions))


def load(dataset: str, path: Path, stats: LoadStats | None = None) -> Iterator[Haystack]:
    """The haystacks of a data file. `dataset` is "longmemeval" or "locomo".

    The whole file is read into memory first (the S variant of LongMemEval is large).
    """
    if dataset not in DATASETS:
        raise ValueError(f"unknown dataset {dataset!r}; use one of: {', '.join(DATASETS)}")
    counter = stats if stats is not None else LoadStats()
    with Path(path).open(encoding="utf-8") as handle:
        items = json.load(handle)
    if not isinstance(items, list):
        raise ValueError(f"{path}: expected a JSON list at the top level")
    reader = _longmemeval if dataset == "longmemeval" else _locomo
    return reader(items, counter)
