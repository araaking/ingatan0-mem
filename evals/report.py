"""Console table, markdown report and the exit-code rule."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .metrics import Metrics, by_category, compute
from .runner import FAIL, PASS, SKIP, XFAIL, XPASS, RunResult

__all__ = ["exit_reasons", "format_metrics", "format_table", "metrics_to_json", "write_report"]

BRIEF_UNAVAILABLE = "n/a (brief not available)"


def _pct(value: float | None, checks: str) -> str:
    return "n/a" if value is None else f"{value * 100:.1f}% ({checks})"


def _brief_missing(run: RunResult) -> bool:
    return any("brief not available" in n for r in run.results for n in r.notes)


def _brief_tokens(metrics: Metrics, run: RunResult) -> str:
    if metrics.tokens_mean is not None:
        return f"mean {metrics.tokens_mean:.0f}, max {metrics.tokens_max} ({metrics.briefs} briefs)"
    return BRIEF_UNAVAILABLE if _brief_missing(run) else "n/a (no brief was built)"


def _rows(run: RunResult) -> list[tuple[str, str]]:
    m = compute(run.records)
    rows: list[tuple[str, str]] = [
        ("recall@5", _pct(m.recall_at_5, f"{m.recall_checks} checks")),
        ("shown@5", _pct(m.shown_at_5, f"{m.recall_checks} checks")),
        ("hit@1", _pct(m.hit_at_1, f"{m.recall_checks} checks")),
        (
            "MRR@10",
            "n/a" if m.mrr_at_10 is None else f"{m.mrr_at_10:.3f} ({m.recall_checks} checks)",
        ),
        ("stale rate", _pct(m.stale_rate, f"{m.stale_checks} recall checks")),
        ("leak rate", _pct(m.leak_rate, f"{m.leaked_items} of {m.total_items} results")),
        ("tokens per brief", _brief_tokens(m, run)),
    ]
    if m.recall_tokens_mean is not None:
        rows.append(
            ("tokens per recall", f"mean {m.recall_tokens_mean:.0f} ({m.stale_checks} recalls)")
        )
    if m.recall_ms_p50 is not None and m.recall_ms_p95 is not None:
        rows.append(("recall time", f"p50 {m.recall_ms_p50:.1f} ms, p95 {m.recall_ms_p95:.1f} ms"))
    return rows


def metrics_to_json(run: RunResult, *, embeddings: str = "none (FTS5 only)") -> dict[str, Any]:
    """Serializable metrics snapshot for `--json` and `--compare`."""
    m = compute(run.records)
    cats = by_category(run.records)
    return {
        "embeddings": embeddings,
        "scenarios": {
            "total": len(run.results),
            "pass": run.count(PASS),
            "fail": run.count(FAIL),
            "xfail": run.count(XFAIL),
            "xpass": run.count(XPASS),
            "skip": run.count(SKIP),
        },
        "metrics": {
            "recall_at_5": m.recall_at_5,
            "recall_checks": m.recall_checks,
            "shown_at_5": m.shown_at_5,
            "hit_at_1": m.hit_at_1,
            "mrr_at_10": m.mrr_at_10,
            "stale_rate": m.stale_rate,
            "stale_checks": m.stale_checks,
            "leak_rate": m.leak_rate,
            "leaked_items": m.leaked_items,
            "total_items": m.total_items,
            "tokens_mean": m.tokens_mean,
            "tokens_max": m.tokens_max,
            "briefs": m.briefs,
            "recall_tokens_mean": m.recall_tokens_mean,
            "recall_ms_p50": m.recall_ms_p50,
            "recall_ms_p95": m.recall_ms_p95,
        },
        "by_category": {
            name: {
                "checks": cm.checks,
                "recall_at_5": cm.recall_at_5,
                "hit_at_1": cm.hit_at_1,
                "mrr_at_10": cm.mrr_at_10,
            }
            for name, cm in cats.items()
        },
    }


def format_metrics(run: RunResult) -> list[str]:
    return [f"{name:<18}{value}" for name, value in _rows(run)]


def _summary(run: RunResult) -> str:
    return (
        f"{len(run.results)} scenarios: {run.count(PASS)} pass, {run.count(FAIL)} fail, "
        f"{run.count(XFAIL)} xfail, {run.count(XPASS)} xpass, {run.count(SKIP)} skipped"
    )


def _first_problem(failures: list[str], notes: list[str], width: int) -> str:
    if failures:
        text = failures[0] if len(failures) == 1 else f"{failures[0]} (+{len(failures) - 1})"
    elif notes:
        text = notes[0]
    else:
        return ""
    return text if len(text) <= width else text[: width - 1] + "…"


def format_table(run: RunResult) -> list[str]:
    width = max((len(r.scenario.id) for r in run.results), default=8)
    lines = [f"{'scenario':<{width}}  {'category':<13} {'status':<6}  detail"]
    for r in run.results:
        detail = _first_problem(r.failures, r.notes, 90)
        lines.append(f"{r.scenario.id:<{width}}  {r.scenario.category:<13} {r.status:<6}  {detail}")
    lines.append("")
    lines.append(_summary(run))
    return lines


def exit_reasons(run: RunResult) -> list[str]:
    """Why the run must exit non-zero. Empty means success."""
    reasons: list[str] = []
    m = compute(run.records)
    if m.leak_rate:
        reasons.append(f"leak rate is {m.leak_rate * 100:.1f}% ({m.leaked_items} leaked results)")
    failed = [r.scenario.id for r in run.results if r.status == FAIL]
    if failed:
        reasons.append(f"{len(failed)} scenario(s) failed: {', '.join(failed)}")
    if run.network_attempts:
        reasons.append(f"network access was attempted: {', '.join(run.network_attempts)}")
    return reasons


def write_report(path: Path, run: RunResult, *, embeddings: str = "none (FTS5 only)") -> None:
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    targets = {
        "recall@5": "over 80%",
        "shown@5": "equal to recall@5",
        "hit@1": "higher is better",
        "MRR@10": "higher is better",
        "stale rate": "under 5%",
        "leak rate": "0",
        "tokens per brief": "about 1,000",
        "tokens per recall": "reported",
        "recall time": "reported (machine-dependent)",
    }
    out: list[str] = [
        "# Ingatan eval report",
        "",
        f"Date: {today}  ",
        f"Result: {_summary(run)}  ",
        f"Embeddings: {embeddings}  ",
        f"Network attempts during the run: {len(run.network_attempts)}",
        "",
        "## Metrics",
        "",
        "| Metric | Value | Target |",
        "|---|---|---|",
    ]
    for name, value in _rows(run):
        out.append(f"| {name} | {value} | {targets.get(name, 'reported')} |")
    cats = by_category(run.records)
    if cats:
        out += [
            "",
            "## Per-category metrics",
            "",
            "| Category | Checks | recall@5 | hit@1 | MRR@10 |",
            "|---|---|---|---|---|",
        ]
        for cm in cats.values():
            r5 = "n/a" if cm.recall_at_5 is None else f"{cm.recall_at_5 * 100:.1f}%"
            h1 = "n/a" if cm.hit_at_1 is None else f"{cm.hit_at_1 * 100:.1f}%"
            mrr = "n/a" if cm.mrr_at_10 is None else f"{cm.mrr_at_10:.3f}"
            out.append(f"| {cm.category} | {cm.checks} | {r5} | {h1} | {mrr} |")
    out += [
        "",
        "Definitions are in `evals/README.md`.",
        "",
        "## Scenarios",
        "",
        "| Scenario | Category | Source | Status | First problem |",
        "|---|---|---|---|---|",
    ]
    for r in run.results:
        first = _first_problem(r.failures, r.notes, 200).replace("|", "\\|")
        sc = r.scenario
        out.append(f"| {sc.id} | {sc.category} | {sc.source} | {r.status} | {first} |")

    out += ["", "## Expected failures (xfail)", ""]
    expected = [r for r in run.results if r.xfail_reason]
    if not expected:
        out.append("None.")
    for r in expected:
        marker = "xfail" if r.scenario.xfail else "xfail_embeddings"
        out += [f"### {r.scenario.id} ({r.status})", "", f"Reason: {r.xfail_reason}", ""]
        out += [f"- {f}" for f in r.failures] or [f"- (it passes now: remove its `{marker}`)"]
        out.append("")

    unexpected = [r for r in run.results if r.status == FAIL]
    if unexpected:
        out += ["## Unexpected failures", ""]
        for r in unexpected:
            out += [f"### {r.scenario.id}", ""] + [f"- {f}" for f in r.failures] + [""]

    out += ["## Briefs measured", ""]
    briefs = [rec for rec in run.records if rec.kind == "brief" and rec.tokens is not None]
    if briefs:
        out += ["| Scenario | Caller | Tokens | Budget |", "|---|---|---|---|"]
        out += [f"| {b.scenario} | {b.label} | {b.tokens} | {b.budget} |" for b in briefs]
    else:
        out.append(BRIEF_UNAVAILABLE if _brief_missing(run) else "No brief was built.")
    notes = sorted({n for r in run.results for n in r.notes})
    if notes:
        out += ["", "## Notes", ""] + [f"- {n}" for n in notes]
    out.append("")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(out), encoding="utf-8", newline="\n")
