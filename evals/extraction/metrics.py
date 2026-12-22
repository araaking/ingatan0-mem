"""Cases with a known answer, and the judging of what was extracted against them.

A case is a few captured exchanges, the facts a careful reader would take from them, and
things that must not come out. Judging uses no model and is strict: every extracted fact
gets one verdict.

- correct: it matches a listed fact: every word of `all_of` and of `must`, every value of
  `values`, and no word of `never`.
- wrong detail: it names a listed fact (every word of `all_of`) but does not match it:
  another value, a lost "not" or "maybe", a word of `never`.
- invented: it matches and names no listed fact, or it holds a forbidden word or value.
  `forbidden` counts the second kind on its own as well.

A listed fact with `optional` may be extracted (and is judged like any other) but is not
missed when it is not. A required fact is `found` when at least one extracted fact matches
it and `missed` otherwise. A word may be given as alternatives, "a|b".
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ingatan.extract import numbers as extract_numbers

__all__ = [
    "Case",
    "CaseResult",
    "Expected",
    "Totals",
    "judge",
    "load_cases",
    "numbers",
    "parse_case",
    "totals",
]

_ID = re.compile(r"^[a-z0-9][a-z0-9-]*$")
_FIELDS = {"id", "title", "category", "holdout", "episodes", "expected", "forbidden"}


def numbers(text: str) -> set[str]:
    """Every number in `text`, read the way `ingatan.extract` reads them (the same function)."""
    return extract_numbers(text)


def _holds(low: str, word: str) -> bool:
    return any(option in low for option in word.casefold().split("|"))


@dataclass(frozen=True)
class Expected:
    """One fact the episodes state: the words and the values a statement of it must hold."""

    name: str
    all_of: tuple[str, ...]
    values: tuple[str, ...]
    must: tuple[str, ...] = ()
    never: tuple[str, ...] = ()
    optional: bool = False

    def names(self, text: str) -> bool:
        """Whether `text` is about this fact: it holds every word of `all_of` (and there
        is one)."""
        low = text.casefold()
        return bool(self.all_of) and all(_holds(low, word) for word in self.all_of)

    def matches(self, text: str) -> bool:
        low = text.casefold()
        stated = numbers(text)
        return (
            all(_holds(low, word) for word in (*self.all_of, *self.must))
            and not any(_holds(low, word) for word in self.never)
            and all(numbers(value) <= stated for value in self.values)
        )


@dataclass(frozen=True)
class Case:
    id: str
    title: str
    episodes: tuple[tuple[str, str], ...]
    expected: tuple[Expected, ...]
    forbidden: tuple[str, ...]
    category: str = "other"
    holdout: bool = False


@dataclass(frozen=True)
class CaseResult:
    """`dropped` are items of the model that Ingatan refused before the queue; `errors` are
    episodes the model could not be read for. `expected` and `found` count required facts;
    `verdicts` pairs each extracted text with "correct", "wrong detail", "invented" or
    "forbidden" (invented, and it holds a forbidden word or value)."""

    case_id: str
    extracted: tuple[str, ...]
    correct: int
    wrong_detail: int
    invented: int
    found: int
    expected: int
    forbidden: int = 0
    dropped: int = 0
    errors: int = 0
    category: str = "other"
    holdout: bool = False
    verdicts: tuple[tuple[str, str], ...] = ()
    missed: tuple[str, ...] = ()


@dataclass(frozen=True)
class Totals:
    extracted: int
    correct: int
    wrong_detail: int
    invented: int
    forbidden: int
    expected: int
    found: int
    dropped: int
    errors: int

    @property
    def missed(self) -> int:
        return self.expected - self.found


def _strings(where: str, name: str, value: Any) -> tuple[str, ...]:
    if not isinstance(value, list) or not all(isinstance(v, str) and v.strip() for v in value):  # pyright: ignore[reportUnknownVariableType]
        raise ValueError(f"{where}: '{name}' must be a list of non-empty strings")
    return tuple(str(v) for v in value)  # pyright: ignore[reportUnknownVariableType, reportUnknownArgumentType]


def parse_case(raw: Any) -> Case:
    """Validate one case. Raises `ValueError` that names the case and the field."""
    if not isinstance(raw, dict):
        raise ValueError("a case must be one JSON object")
    data: dict[str, Any] = raw  # pyright: ignore[reportUnknownVariableType]
    where = str(data.get("id") or "<case without id>")
    unknown = set(data) - _FIELDS
    if unknown:
        raise ValueError(f"{where}: unknown field(s): {', '.join(sorted(unknown))}")
    if not isinstance(data.get("id"), str) or not _ID.match(data["id"]):
        raise ValueError(f"{where}: 'id' must be lowercase letters, digits and dashes")
    episodes_raw = data.get("episodes")
    if not isinstance(episodes_raw, list) or not episodes_raw:
        raise ValueError(f"{where}: 'episodes' must be a non-empty list")
    episodes: list[tuple[str, str]] = []
    for item in episodes_raw:  # pyright: ignore[reportUnknownVariableType]
        if (
            not isinstance(item, dict)
            or set(item) != {"user", "assistant"}  # pyright: ignore[reportUnknownArgumentType]
            or not all(isinstance(v, str) for v in item.values())  # pyright: ignore[reportUnknownVariableType, reportUnknownMemberType]
        ):
            raise ValueError(f"{where}: an episode needs exactly 'user' and 'assistant' texts")
        episodes.append((str(item["user"]), str(item["assistant"])))
    expected: list[Expected] = []
    expected_raw = data.get("expected", [])
    if not isinstance(expected_raw, list):
        raise ValueError(f"{where}: 'expected' must be a list")
    for item in expected_raw:  # pyright: ignore[reportUnknownVariableType]
        if not isinstance(item, dict) or not isinstance(item.get("name"), str):  # pyright: ignore[reportUnknownMemberType]
            raise ValueError(f"{where}: an expected fact needs a 'name'")
        all_of = _strings(where, "all_of", item.get("all_of", []))  # pyright: ignore[reportUnknownMemberType]
        values = _strings(where, "values", item.get("values", []))  # pyright: ignore[reportUnknownMemberType]
        if not all_of and not values:
            raise ValueError(f"{where}: expected fact '{item['name']}' needs 'all_of' or 'values'")
        must = _strings(where, "must", item.get("must", []))  # pyright: ignore[reportUnknownMemberType]
        never = _strings(where, "never", item.get("never", []))  # pyright: ignore[reportUnknownMemberType]
        optional = bool(item.get("optional", False))  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]
        expected.append(Expected(str(item["name"]), all_of, values, must, never, optional))
    return Case(
        id=str(data["id"]),
        title=str(data.get("title") or ""),
        episodes=tuple(episodes),
        expected=tuple(expected),
        forbidden=_strings(where, "forbidden", data.get("forbidden", [])),
        category=str(data.get("category") or "other"),
        holdout=bool(data.get("holdout", False)),
    )


def load_cases(directory: Path) -> list[Case]:
    cases = [
        parse_case(json.loads(path.read_text(encoding="utf-8")))
        for path in sorted(directory.glob("*.json"))
    ]
    seen: set[str] = set()
    for case in cases:
        if case.id in seen:
            raise ValueError(f"case id '{case.id}' is used twice")
        seen.add(case.id)
    return cases


def judge(
    case: Case, extracted: list[str] | tuple[str, ...], *, dropped: int = 0, errors: int = 0
) -> CaseResult:
    """Give every extracted text its verdict, and count the required facts that were found."""
    verdicts: list[tuple[str, str]] = []
    found: set[str] = set()
    required = [e.name for e in case.expected if not e.optional]
    for text in extracted:
        low = text.casefold()
        stated = numbers(text)
        barred = any(
            (numbers(item) and numbers(item) <= stated)
            or (not numbers(item) and item.casefold() in low)
            for item in case.forbidden
        )
        matched = [] if barred else [e.name for e in case.expected if e.matches(text)]
        if barred:
            verdict = "forbidden"
        elif matched:
            verdict = "correct"
            found.update(matched)
        elif any(e.names(text) for e in case.expected):
            verdict = "wrong detail"
        else:
            verdict = "invented"
        verdicts.append((text, verdict))
    kinds = [verdict for _, verdict in verdicts]
    return CaseResult(
        case_id=case.id,
        extracted=tuple(extracted),
        correct=kinds.count("correct"),
        wrong_detail=kinds.count("wrong detail"),
        invented=kinds.count("invented") + kinds.count("forbidden"),
        forbidden=kinds.count("forbidden"),
        found=len(found & set(required)),
        expected=len(required),
        dropped=dropped,
        errors=errors,
        category=case.category,
        holdout=case.holdout,
        verdicts=tuple(verdicts),
        missed=tuple(name for name in required if name not in found),
    )


def totals(results: list[CaseResult]) -> Totals:
    return Totals(
        extracted=sum(len(r.extracted) for r in results),
        correct=sum(r.correct for r in results),
        wrong_detail=sum(r.wrong_detail for r in results),
        invented=sum(r.invented for r in results),
        forbidden=sum(r.forbidden for r in results),
        expected=sum(r.expected for r in results),
        found=sum(r.found for r in results),
        dropped=sum(r.dropped for r in results),
        errors=sum(r.errors for r in results),
    )
