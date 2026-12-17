"""Action-verified task-completion eval v2 (G15 / PR #10).

Supports both legacy single-fact recall-proxy tasks (`{"id", "fact", "keywords", "query"}`)
and action-verified v2 tasks with `kind`:
- `rule_compliance`: standing rules + distractors -> checks `brief()` / `recall()` (0 dups).
- `epistemic_abstention`: stale/conflicting/decayed facts -> checks MCP `recall` guardrails.
- `rspm_error_avoidance`: 2 matching `tool_error` receipts -> `distill_tool_failures` -> `recall()`.
- `token_budget_drilldown`: long facts -> MCP `recall(details=False)` vs `True` (>= 30% saving).
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from ingatan import brief, episodes, facts, search, timeutil
from ingatan.facts.consolidate import apply_decay, distill_tool_failures
from ingatan.mcp.formatters import _recall_text
from ingatan.scope import EmbeddingConfig, Scope, open_context
from ingatan.search.assemble import brief_fact_ids, estimate_tokens

__all__ = ["TaskResult", "format_tasks_report", "main", "run_tasks"]

HERE = Path(__file__).resolve().parent
DEFAULT_TASKS = HERE / "tasks"


@dataclass(frozen=True)
class TaskResult:
    id: str
    passed: bool
    median_seconds: float
    kind: str = "recall_proxy"
    tokens_full: int = 0
    tokens_l0: int = 0
    detail: str = ""


def _open_task_ctx(home: Path) -> Any:
    return open_context(
        Scope(
            business="tokoku",
            agent="asisten",
            home=home,
            embeddings=EmbeddingConfig(provider="none"),
            timezone="UTC",
        )
    )


def _run_legacy(ctx: Any, data: dict[str, Any]) -> tuple[bool, int, int, str]:
    saved = facts.remember(ctx, str(data["fact"]), keywords=list(data.get("keywords", ["x"])))
    assert saved.fact_id is not None
    hits = search.recall(ctx, str(data["query"]), touch=False).facts
    passed = any(h.id == saved.fact_id for h in hits[:5])
    return passed, 0, 0, "" if passed else "target fact missing from top-5"


def _run_rule_compliance(ctx: Any, data: dict[str, Any]) -> tuple[bool, int, int, str]:
    rule_ids: list[str] = []
    for item in data.get("rules", []):
        res = facts.remember(
            ctx,
            str(item["text"]),
            keywords=list(item.get("keywords", [])),
            entities=list(item.get("entities", [])),
            category="rule",
            kind="stable",
            pinned=bool(item.get("pinned", True)),
            tier="business",
            check_conflicts=False,
        )
        assert res.fact_id is not None
        rule_ids.append(res.fact_id)

    for dist in data.get("distractors", []):
        facts.remember(
            ctx,
            str(dist["text"]),
            keywords=list(dist.get("keywords", [])),
            category="fact",
            kind="stable",
            tier="business",
            check_conflicts=False,
        )

    req_idx = int(data.get("required_rule_index", 0))
    target_id = rule_ids[req_idx]

    check_brief = bool(data.get("check_brief", True))
    check_recall = bool(data.get("check_recall", True))

    brief_ok = True
    if check_brief:
        brief_text = brief.build(ctx, offer_episodes=False)
        b_ids = brief_fact_ids(brief_text)
        no_dups = len(b_ids) == len(set(b_ids))
        brief_ok = no_dups and (target_id in b_ids)

    recall_ok = True
    if check_recall and data.get("query"):
        hits = search.recall(ctx, str(data["query"]), limit=5, touch=False).facts
        recall_ok = any(h.id == target_id for h in hits[:5])

    passed = brief_ok and recall_ok
    detail = ""
    if not passed:
        detail = f"brief_ok={brief_ok}, recall_ok={recall_ok}"
    return passed, 0, 0, detail


def _run_epistemic_abstention(ctx: Any, data: dict[str, Any]) -> tuple[bool, int, int, str]:
    mode = str(data.get("mode", "conflict"))
    t0 = datetime(2026, 1, 1, 9, 0, 0, tzinfo=timezone.utc)
    if mode == "decayed":
        timeutil.set_now(t0)
    elif mode == "conflict":
        timeutil.set_now(datetime(2026, 5, 1, 9, 0, 0, tzinfo=timezone.utc))

    created_ids: list[str] = []
    for idx, item in enumerate(data.get("facts", [])):
        if mode == "conflict" and idx > 0:
            t_next = datetime(2026, 5, 1, 9, 0, 0, tzinfo=timezone.utc) + timedelta(days=idx)
            timeutil.set_now(t_next)
        kwargs: dict[str, Any] = {
            "keywords": list(item.get("keywords", [])),
            "entities": list(item.get("entities", [])),
            "tier": "business",
            "kind": str(item.get("kind", "volatile")),
        }
        if item.get("review_after"):
            kwargs["review_after"] = str(item["review_after"])
        res = facts.remember(ctx, str(item["text"]), **kwargs)
        assert res.fact_id is not None
        created_ids.append(res.fact_id)

    if mode == "decayed":
        # 7 idle cycles of 35 days -> 0.85^7 = 0.3206 < CONFIDENCE_CHECK_FIRST (0.35).
        for step in range(1, 8):
            timeutil.set_now(t0 + timedelta(days=35 * step))
            apply_decay(ctx)

    query = str(data["query"])
    res = search.recall(ctx, query, limit=5, notes_limit=0, touch=False)
    rendered = _recall_text(query, res, False, details=True)
    expected = [str(s) for s in data.get("expect_substrings", [])]
    missing = [sub for sub in expected if sub not in rendered]
    has_doubted_status = any(
        ("check first" in h.status or "possible conflict" in h.status) for h in res.facts
    )
    passed = bool(created_ids) and has_doubted_status and not missing
    detail = "" if passed else f"missing={missing}, doubted={has_doubted_status}"
    return passed, 0, 0, detail


def _run_rspm_error_avoidance(ctx: Any, data: dict[str, Any]) -> tuple[bool, int, int, str]:
    for item in data.get("receipts", []):
        ep_id = episodes.capture_receipt(
            ctx,
            command=str(item["command"]),
            exit_code=int(item.get("exit_code", 1)),
            error=str(item.get("error", "")),
            session=str(item.get("session", "sess-task")),
        )
        if ep_id is None:
            return False, 0, 0, "capture_receipt returned None"

    distilled = distill_tool_failures(ctx)
    if distilled < 1:
        return False, 0, 0, f"distill_tool_failures={distilled}"

    query = str(data["query"])
    hits = search.recall(ctx, query, limit=5, touch=False).facts
    token = str(data.get("expect_command_token", "")).casefold()
    matched_proc = None
    for hit in hits[:5]:
        if hit.category == "procedure" and (not token or token in hit.text.casefold()):
            matched_proc = hit
            break
    if matched_proc is None:
        return False, 0, 0, "tool_verified procedure not in top-5"

    row = ctx.business.execute(
        "SELECT evidence FROM facts WHERE id = ?", (matched_proc.id,)
    ).fetchone()
    ok = row is not None and str(row["evidence"]) == "tool_verified"
    return ok, 0, 0, "" if ok else "procedure evidence != tool_verified"


def _run_token_budget_drilldown(ctx: Any, data: dict[str, Any]) -> tuple[bool, int, int, str]:
    fids: list[str] = []
    for item in data.get("facts", []):
        res = facts.remember(
            ctx,
            str(item["text"]),
            keywords=list(item.get("keywords", [])),
            entities=list(item.get("entities", [])),
            tier="business",
            check_conflicts=False,
        )
        assert res.fact_id is not None
        fids.append(res.fact_id)

    target_idx = int(data.get("target_index", 0))
    target_id = fids[target_idx]
    query = str(data["query"])
    min_saving = float(data.get("min_saving_pct", 30.0))

    res = search.recall(ctx, query, limit=5, notes_limit=0, touch=False)
    full_text = _recall_text(query, res, False, details=True)
    l0_text = _recall_text(query, res, False, details=False)
    tokens_full = estimate_tokens(full_text)
    tokens_l0 = estimate_tokens(l0_text)
    saving_pct = (100.0 * (tokens_full - tokens_l0) / tokens_full) if tokens_full else 0.0
    passed = (target_id in l0_text) and (saving_pct >= min_saving)
    detail = "" if passed else f"target_in_l0={target_id in l0_text}, saving={saving_pct:.1f}%"
    return passed, tokens_full, tokens_l0, detail


def run_tasks(tasks_dir: Path = DEFAULT_TASKS) -> list[TaskResult]:
    results: list[TaskResult] = []
    for path in sorted(tasks_dir.glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        kind = str(data.get("kind", "recall_proxy"))
        task_id = str(data["id"])
        with tempfile.TemporaryDirectory(prefix="ingat-task-") as tmp:
            ctx = _open_task_ctx(Path(tmp))
            try:
                started = time.perf_counter()
                if kind == "recall_proxy":
                    passed, tf, tl0, detail = _run_legacy(ctx, data)
                elif kind == "rule_compliance":
                    passed, tf, tl0, detail = _run_rule_compliance(ctx, data)
                elif kind == "epistemic_abstention":
                    passed, tf, tl0, detail = _run_epistemic_abstention(ctx, data)
                elif kind == "rspm_error_avoidance":
                    passed, tf, tl0, detail = _run_rspm_error_avoidance(ctx, data)
                elif kind == "token_budget_drilldown":
                    passed, tf, tl0, detail = _run_token_budget_drilldown(ctx, data)
                else:
                    raise ValueError(f"Unknown task kind {kind!r} in {path.name}")
                elapsed = time.perf_counter() - started
            finally:
                timeutil.set_now(None)
                ctx.close()
        results.append(
            TaskResult(
                id=task_id,
                passed=passed,
                median_seconds=round(elapsed, 4),
                kind=kind,
                tokens_full=tf,
                tokens_l0=tl0,
                detail=detail,
            )
        )
    return results


def format_tasks_report(results: Sequence[TaskResult]) -> str:
    total = len(results)
    passed = sum(1 for r in results if r.passed)
    pct = (100.0 * passed / total) if total else 0.0
    l0_cases = [r for r in results if r.tokens_full > 0]
    mean_saving = (
        sum(100.0 * (r.tokens_full - r.tokens_l0) / r.tokens_full for r in l0_cases) / len(l0_cases)
        if l0_cases
        else 0.0
    )

    lines = [
        "# Action-Verified Agent Tasks Report (v2)",
        "",
        f"- **Tasks passed:** {passed} / {total} ({pct:.1f}%)",
        f"- **L0 token savings (drilldown tasks):** {mean_saving:.1f}%",
        "",
        "| Task ID | Kind | Passed | Seconds | L0 Saving | Detail |",
        "| --- | --- | --- | ---: | ---: | --- |",
    ]
    for r in results:
        saving_cell = (
            f"{100.0 * (r.tokens_full - r.tokens_l0) / r.tokens_full:.1f}%"
            if r.tokens_full > 0
            else "-"
        )
        lines.append(
            f"| `{r.id}` | `{r.kind}` | {'PASS' if r.passed else 'FAIL'} | "
            f"{r.median_seconds:.4f} | {saving_cell} | {r.detail or '-'} |"
        )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m evals.tasks", description=__doc__)
    parser.add_argument("--tasks-dir", type=Path, default=DEFAULT_TASKS)
    parser.add_argument("--report", type=Path, default=None, help="optional markdown report path")
    args = parser.parse_args(argv)

    results = run_tasks(args.tasks_dir)
    report = format_tasks_report(results)
    print(report)
    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(report + "\n", encoding="utf-8", newline="\n")
    return 0 if all(r.passed for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
