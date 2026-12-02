"""The README's eval charts are drawn from the committed eval report and stay in step with it."""

from __future__ import annotations

import runpy
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "render_eval_charts.py"
REPORT = ROOT / "evals" / "reports" / "latest.md"

SAMPLE = """# Ingatan eval report

## Scenarios

| Scenario | Category | Source | Status | First problem |
|---|---|---|---|---|
| stale-01-a | stale | pattern | PASS |  |
| stale-incident-01-b | stale | incident | PASS |  |
| leak-agent-01-c | leak-agent | pattern | FAIL | leaked |
| semantic-01-d | semantic | pattern | SKIP | needs a model |

## Expected failures (xfail)

None.
## Briefs measured

| Scenario | Caller | Tokens | Budget |
|---|---|---|---|
| brief-01-a | tokoku/asisten | 150 | 300 |
| brief-01-a | tokoku/asisten | 400 | 300 |
"""


def _module() -> dict[str, Any]:
    return runpy.run_path(str(SCRIPT), run_name="render_eval_charts")


def test_committed_charts_match_the_committed_report() -> None:
    charts = _module()["render"](REPORT.read_text(encoding="utf-8"))
    for name, svg in charts.items():
        committed = ROOT / "assets" / name
        assert committed.exists(), f"missing {name}: run python scripts/render_eval_charts.py"
        assert committed.read_text(encoding="utf-8") == svg, (
            f"{name} is out of date: run python scripts/render_eval_charts.py"
        )


def test_charts_count_every_status_and_flag_a_brief_over_budget() -> None:
    charts = _module()["render"](SAMPLE)
    assert set(charts) == {
        "eval-scenarios-light.svg",
        "eval-scenarios-dark.svg",
        "eval-briefs-light.svg",
        "eval-briefs-dark.svg",
    }
    scenarios = charts["eval-scenarios-light.svg"]
    assert "4 scenarios (1 from anonymized incidents): 2 pass, 1 skipped, 1 fail or xfail" in (
        scenarios
    )
    assert "4 skenario (1 dari insiden teranonimisasi): 2 lulus, 1 dilewati" in scenarios
    briefs = charts["eval-briefs-dark.svg"]
    assert "2 briefs, mean 275 tokens, max 400; 1 over budget" in briefs
    assert "brief-01 · tokoku/asisten (#2)" in briefs
    assert "400 / 300" in briefs


def test_check_mode_reports_stale_charts_and_writes_nothing(tmp_path: Path) -> None:
    report = tmp_path / "latest.md"
    report.write_text(SAMPLE, encoding="utf-8")
    main = _module()["main"]
    args = ["--report", str(report), "--out", str(tmp_path)]
    assert main([*args, "--check"]) == 1
    assert not list(tmp_path.glob("*.svg"))
    assert main(args) == 0
    assert len(list(tmp_path.glob("*.svg"))) == 4
    assert main([*args, "--check"]) == 0
