"""Accuracy of a question-answering result file (`benchmarks qa --out`)."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

__all__ = ["OUTCOMES", "format_report", "read_rows", "score"]

OUTCOMES = ("CORRECT", "WRONG", "REFUSED", "TRUNCATED", "ERROR")
Row = dict[str, Any]


def read_rows(path: Path) -> list[Row]:
    """The rows of a result file; when an id appears twice, the last row wins."""
    latest: dict[str, Row] = {}
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                row = json.loads(line)
                latest[str(row["id"])] = row
    return list(latest.values())


def _group(rows: list[Row]) -> dict[str, Any]:
    counts = Counter(str(r.get("outcome", "ERROR")) for r in rows)
    total = len(rows)
    correct = counts.get("CORRECT", 0)
    result: dict[str, Any] = {
        "n": total,
        "correct": correct,
        "accuracy": (correct / total) if total else None,
    }
    for outcome in OUTCOMES[1:]:
        result[outcome.lower()] = counts.get(outcome, 0)
    return result


def score(rows: list[Row]) -> dict[str, Any]:
    """Accuracy is CORRECT over every row of the group: a refused, truncated or failed
    question is not correct, and is counted in its own field."""
    answerable = [r for r in rows if r.get("answerable", True)]
    unanswerable = [r for r in rows if not r.get("answerable", True)]
    by_type: dict[str, list[Row]] = {}
    for row in answerable:
        by_type.setdefault(str(row.get("type", "")), []).append(row)
    not_correct = Counter(
        str(r.get("outcome", "ERROR")) for r in rows if r.get("outcome") != "CORRECT"
    )
    return {
        "answerable": _group(answerable),
        "by_type": {name: _group(items) for name, items in sorted(by_type.items())},
        "not_answerable": _group(unanswerable),
        "all": _group(rows),
        "not_correct": {name: not_correct.get(name, 0) for name in OUTCOMES[1:]},
    }


def _line(label: str, group: dict[str, Any]) -> str:
    accuracy = group["accuracy"]
    shown = "n/a" if accuracy is None else f"{accuracy * 100:.1f}%"
    extra = [f"{name} {group[name]}" for name in ("refused", "truncated", "error") if group[name]]
    suffix = f"  ({', '.join(extra)})" if extra else ""
    return f"{label:<28}{shown:>8}  {group['correct']}/{group['n']}{suffix}"


def format_report(result: dict[str, Any]) -> str:
    lines = [
        "Accuracy = CORRECT / all questions of the group; REFUSED, TRUNCATED and ERROR are "
        "not correct.",
        "",
        _line("answerable", result["answerable"]),
    ]
    lines += [_line(f"  {name}", group) for name, group in result["by_type"].items()]
    lines.append(_line("not answerable (abstain)", result["not_answerable"]))
    lines.append(_line("all", result["all"]))
    counts = result["not_correct"]
    lines += [
        "",
        "not correct by outcome: " + ", ".join(f"{name} {count}" for name, count in counts.items()),
    ]
    return "\n".join(lines)
