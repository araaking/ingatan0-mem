"""Eval metrics: recall@5, hit@1, MRR@10, stale rate, leak rate, tokens, latency, compare."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

__all__ = [
    "CategoryMetrics",
    "CheckRecord",
    "Metrics",
    "by_category",
    "compare_metrics",
    "compute",
    "hit_at_1",
    "leak_rate",
    "mrr_at_10",
    "recall_at_5",
    "recall_latency_ms",
    "shown_at_5",
    "stale_rate",
    "tokens_per_brief",
    "tokens_per_recall",
]


@dataclass(frozen=True)
class CheckRecord:
    """What one recall or brief check observed."""

    scenario: str
    kind: str  # "recall" or "brief"
    label: str = ""  # the query, or the actor for a brief
    top5_ok: bool | None = None  # None: the check had no expect_top5
    stale: bool = False
    items: int = 0  # results returned
    leaked: int = 0  # of which outside the caller's scope
    tokens: int | None = None  # brief only; None when not measured
    budget: int | None = None  # brief only
    expected_ranks: tuple[int | None, ...] = ()  # 1-based ranks in hits[:10] for expect_top5
    recall_tokens: int | None = None  # estimated tokens returned by recall
    elapsed_ms: float | None = None  # recall duration in milliseconds
    category: str = ""  # scenario category
    shown_ok: bool | None = None  # every expected fact can be read in the printed answer


@dataclass(frozen=True)
class CategoryMetrics:
    category: str
    checks: int
    recall_at_5: float | None
    hit_at_1: float | None
    mrr_at_10: float | None


@dataclass(frozen=True)
class Metrics:
    recall_at_5: float | None
    recall_checks: int
    stale_rate: float | None
    stale_checks: int
    leak_rate: float | None
    leaked_items: int
    total_items: int
    tokens_mean: float | None
    tokens_max: int | None
    briefs: int
    hit_at_1: float | None = None
    mrr_at_10: float | None = None
    recall_tokens_mean: float | None = None
    recall_ms_p50: float | None = None
    recall_ms_p95: float | None = None
    shown_at_5: float | None = None


def _ratio(hits: int, total: int) -> float | None:
    return hits / total if total else None


def recall_at_5(records: list[CheckRecord]) -> float | None:
    scored = [r for r in records if r.kind == "recall" and r.top5_ok is not None]
    return _ratio(sum(1 for r in scored if r.top5_ok), len(scored))


def shown_at_5(records: list[CheckRecord]) -> float | None:
    """`recall_at_5`, counting a check only when the agent can also read the expected facts."""
    scored = [r for r in records if r.kind == "recall" and r.shown_ok is not None]
    return _ratio(sum(1 for r in scored if r.shown_ok), len(scored))


def hit_at_1(records: list[CheckRecord]) -> float | None:
    scored = [r for r in records if r.kind == "recall" and r.expected_ranks]
    if not scored:
        return None
    hits = sum(1 for r in scored if any(rank == 1 for rank in r.expected_ranks))
    return hits / len(scored)


def mrr_at_10(records: list[CheckRecord]) -> float | None:
    reciprocals: list[float] = []
    for r in records:
        if r.kind != "recall" or not r.expected_ranks:
            continue
        for rank in r.expected_ranks:
            if rank is not None and 1 <= rank <= 10:
                reciprocals.append(1.0 / rank)
            else:
                reciprocals.append(0.0)
    if not reciprocals:
        return None
    return sum(reciprocals) / len(reciprocals)


def stale_rate(records: list[CheckRecord]) -> float | None:
    recalls = [r for r in records if r.kind == "recall"]
    return _ratio(sum(1 for r in recalls if r.stale), len(recalls))


def leak_rate(records: list[CheckRecord]) -> float | None:
    return _ratio(sum(r.leaked for r in records), sum(r.items for r in records))


def tokens_per_brief(records: list[CheckRecord]) -> tuple[float, int] | None:
    measured = [r.tokens for r in records if r.kind == "brief" and r.tokens is not None]
    if not measured:
        return None
    return sum(measured) / len(measured), max(measured)


def tokens_per_recall(records: list[CheckRecord]) -> float | None:
    measured = [
        r.recall_tokens for r in records if r.kind == "recall" and r.recall_tokens is not None
    ]
    if not measured:
        return None
    return sum(measured) / len(measured)


def _percentile(values: list[float], pct: float) -> float:
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, math.ceil(pct * len(ordered)) - 1))
    return ordered[idx]


def recall_latency_ms(records: list[CheckRecord]) -> tuple[float, float] | None:
    times = [r.elapsed_ms for r in records if r.kind == "recall" and r.elapsed_ms is not None]
    if not times:
        return None
    return _percentile(times, 0.50), _percentile(times, 0.95)


def by_category(records: list[CheckRecord]) -> dict[str, CategoryMetrics]:
    grouped: dict[str, list[CheckRecord]] = {}
    for rec in records:
        if rec.kind == "recall" and rec.top5_ok is not None and rec.category:
            grouped.setdefault(rec.category, []).append(rec)
    out: dict[str, CategoryMetrics] = {}
    for cat in sorted(grouped):
        recs = grouped[cat]
        out[cat] = CategoryMetrics(
            category=cat,
            checks=len(recs),
            recall_at_5=recall_at_5(recs),
            hit_at_1=hit_at_1(recs),
            mrr_at_10=mrr_at_10(recs),
        )
    return out


def compute(records: list[CheckRecord]) -> Metrics:
    tokens = tokens_per_brief(records)
    latency = recall_latency_ms(records)
    return Metrics(
        recall_at_5=recall_at_5(records),
        recall_checks=sum(1 for r in records if r.kind == "recall" and r.top5_ok is not None),
        stale_rate=stale_rate(records),
        stale_checks=sum(1 for r in records if r.kind == "recall"),
        leak_rate=leak_rate(records),
        leaked_items=sum(r.leaked for r in records),
        total_items=sum(r.items for r in records),
        tokens_mean=tokens[0] if tokens else None,
        tokens_max=tokens[1] if tokens else None,
        briefs=sum(1 for r in records if r.kind == "brief" and r.tokens is not None),
        hit_at_1=hit_at_1(records),
        mrr_at_10=mrr_at_10(records),
        recall_tokens_mean=tokens_per_recall(records),
        recall_ms_p50=latency[0] if latency else None,
        recall_ms_p95=latency[1] if latency else None,
        shown_at_5=shown_at_5(records),
    )


def compare_metrics(
    old: dict[str, Any], new: dict[str, Any], *, margin: float = 0.02
) -> tuple[list[str], list[str]]:
    """Compare two `--json` metric snapshots. Returns `(lines, regressions)`.

    Higher is better for `recall_at_5`, `shown_at_5`, `hit_at_1`, `mrr_at_10`.
    Lower is better for `stale_rate`, `leak_rate` (any leak > 0 regresses).
    Latency (`recall_ms_p50`, `recall_ms_p95`) and token counts are reported and never gate.
    """
    specs: tuple[tuple[str, str, str, bool], ...] = (
        ("recall_at_5", "recall@5", "higher", True),
        ("shown_at_5", "shown@5", "higher", True),
        ("hit_at_1", "hit@1", "higher", True),
        ("mrr_at_10", "MRR@10", "higher", True),
        ("stale_rate", "stale rate", "lower", True),
        ("leak_rate", "leak rate", "lower", True),
        ("recall_tokens_mean", "tokens/recall", "lower", False),
        ("tokens_mean", "tokens/brief", "lower", False),
        ("recall_ms_p50", "recall p50 (ms)", "lower", False),
        ("recall_ms_p95", "recall p95 (ms)", "lower", False),
    )
    old_m = old.get("metrics", old)
    new_m = new.get("metrics", new)
    lines: list[str] = []
    regressions: list[str] = []
    for key, label, direction, gated in specs:
        a = old_m.get(key)
        b = new_m.get(key)
        if a is None and b is None:
            continue
        if a is None or b is None:
            lines.append(f"{label:<16} {a} -> {b}")
            continue
        delta = float(b) - float(a)
        sign = "+" if delta > 0 else ""
        if key in ("recall_at_5", "shown_at_5", "hit_at_1", "mrr_at_10", "stale_rate", "leak_rate"):
            arrow = "=" if abs(delta) < 1e-9 else ("up" if delta > 0 else "down")
            lines.append(
                f"{label:<16} {a * 100:5.1f}% -> {b * 100:5.1f}% "
                f"({sign}{delta * 100:.1f}pp, {arrow})"
            )
            if gated:
                if direction == "higher" and delta < -margin:
                    regressions.append(
                        f"{label} dropped by {-delta * 100:.1f}pp (margin {margin * 100:.1f}pp)"
                    )
                elif direction == "lower" and (
                    delta > margin or (key == "leak_rate" and float(b) > 0)
                ):
                    regressions.append(
                        f"{label} rose by {delta * 100:.1f}pp (margin {margin * 100:.1f}pp)"
                    )
        else:
            lines.append(f"{label:<16} {a:6.1f} -> {b:6.1f} ({sign}{delta:.1f})")
    return lines, regressions
