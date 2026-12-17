"""Tests for action-verified agent task suite v2 (`evals/tasks.py`)."""

from __future__ import annotations

from pathlib import Path

from evals.tasks import main as tasks_main
from evals.tasks import run_tasks


def test_tasks_v2_all_20_pass_and_l0_savings(tmp_path: Path) -> None:
    results = run_tasks()
    assert len(results) == 20
    assert all(r.passed for r in results), [r for r in results if not r.passed]

    kinds = {r.kind for r in results}
    assert kinds == {
        "recall_proxy",
        "rule_compliance",
        "epistemic_abstention",
        "rspm_error_avoidance",
        "token_budget_drilldown",
    }

    l0_results = [r for r in results if r.kind == "token_budget_drilldown"]
    assert len(l0_results) == 4
    savings = [
        100.0 * (r.tokens_full - r.tokens_l0) / r.tokens_full for r in l0_results if r.tokens_full
    ]
    assert len(savings) == 4
    assert sum(savings) / len(savings) >= 30.0

    report_path = tmp_path / "latest-tasks.md"
    assert tasks_main(["--report", str(report_path)]) == 0
    assert report_path.is_file()
    report_text = report_path.read_text(encoding="utf-8")
    assert "20 / 20" in report_text
