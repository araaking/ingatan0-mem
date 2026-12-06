"""Score a result file: how often the gold evidence sessions are among the top k."""

from __future__ import annotations

import json
import math
from collections import defaultdict
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

__all__ = [
    "DEFAULT_KS",
    "coverage_at",
    "format_report",
    "mrr",
    "ndcg_any_at",
    "read_rows",
    "recall_all_at",
    "recall_any_at",
    "score",
]

DEFAULT_KS = (1, 3, 5, 10)
FAMILIES = ("recall_any", "recall_all", "coverage", "ndcg_any")


def recall_any_at(gold: Sequence[str], ranked: Sequence[str], k: int) -> float:
    """1 when at least one gold session is in the top k."""
    top = set(ranked[:k])
    return 1.0 if any(g in top for g in gold) else 0.0


def recall_all_at(gold: Sequence[str], ranked: Sequence[str], k: int) -> float:
    """1 when every gold session is in the top k (strict)."""
    top = set(ranked[:k])
    return 1.0 if all(g in top for g in gold) else 0.0


def coverage_at(gold: Sequence[str], ranked: Sequence[str], k: int) -> float:
    """The share of the gold sessions that are in the top k."""
    top = set(ranked[:k])
    return sum(1 for g in gold if g in top) / len(gold)


def ndcg_any_at(gold: Sequence[str], ranked: Sequence[str], k: int) -> float:
    """Binary relevance: DCG over the top k divided by the ideal DCG for min(gold, k)."""
    wanted = set(gold)
    dcg = sum(1.0 / math.log2(i + 2) for i, s in enumerate(ranked[:k]) if s in wanted)
    ideal = sum(1.0 / math.log2(i + 2) for i in range(min(len(wanted), k)))
    return dcg / ideal if ideal else 0.0


def mrr(gold: Sequence[str], ranked: Sequence[str]) -> float:
    """1 / rank of the first gold session; 0 when none is ranked."""
    wanted = set(gold)
    for i, session in enumerate(ranked):
        if session in wanted:
            return 1.0 / (i + 1)
    return 0.0


_FUNCTIONS = {
    "recall_any": recall_any_at,
    "recall_all": recall_all_at,
    "coverage": coverage_at,
    "ndcg_any": ndcg_any_at,
}


def read_rows(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _group(rows: Iterable[dict[str, Any]], ks: Sequence[int]) -> dict[str, Any]:
    members = list(rows)
    out: dict[str, Any] = {"n": len(members)}
    for family, fn in _FUNCTIONS.items():
        out[family] = {
            str(k): _mean([fn(r["gold_sessions"], r["ranked_sessions"], k) for r in members])
            for k in ks
        }
    out["mrr"] = _mean([mrr(r["gold_sessions"], r["ranked_sessions"]) for r in members])
    return out


def score(rows: Sequence[dict[str, Any]], ks: Sequence[int] = DEFAULT_KS) -> dict[str, Any]:
    """The numbers: aggregates and per-type groups (answerable questions only), plus the
    questions that were left out because they have no gold session."""
    scored = [r for r in rows if r["gold_sessions"]]
    answerable = [r for r in scored if r["answerable"]]
    unanswerable = [r for r in scored if not r["answerable"]]
    by_type: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in answerable:
        by_type[str(row["type"])].append(row)
    left_out = [r for r in rows if not r["gold_sessions"]]
    return {
        "ks": list(ks),
        "questions": len(rows),
        "left_out": len(left_out),
        "aggregates": {
            "answerable": _group(answerable, ks),
            "not answerable": _group(unanswerable, ks),
            "all": _group(scored, ks),
        },
        "types": {name: _group(by_type[name], ks) for name in sorted(by_type)},
    }


def _table(
    title: str, groups: dict[str, dict[str, Any]], family: str, ks: Sequence[int]
) -> list[str]:
    header = ["group", "n", *[f"@{k}" for k in ks]]
    body = [
        [name, str(g["n"]), *[f"{g[family][str(k)]:.3f}" for k in ks]] for name, g in groups.items()
    ]
    return [title, *_align([header, *body]), ""]


def _align(table: list[list[str]]) -> list[str]:
    widths = [max(len(row[i]) for row in table) for i in range(len(table[0]))]
    return [
        "  ".join(
            cell.ljust(widths[i]) if i == 0 else cell.rjust(widths[i]) for i, cell in enumerate(row)
        )
        for row in table
    ]


def format_report(result: dict[str, Any]) -> str:
    ks: list[int] = result["ks"]
    groups: dict[str, dict[str, Any]] = {**result["aggregates"], **result["types"]}
    lines = [
        f"{result['questions']} questions; {result['left_out']} left out (no gold session)",
        "per-type rows are answerable questions only",
        "",
    ]
    for family in FAMILIES:
        lines += _table(family, groups, family, ks)
    mrr_rows = [["group", "n", "mrr"]] + [
        [n, str(g["n"]), f"{g['mrr']:.3f}"] for n, g in groups.items()
    ]
    lines += ["mrr", *_align(mrr_rows)]
    return "\n".join(lines)
