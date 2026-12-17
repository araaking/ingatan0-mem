"""Tests for the 60-case bilingual multi-axis epistemic benchmark suite."""

from __future__ import annotations

import json
from pathlib import Path

from benchmarks.__main__ import main as benchmarks_main
from benchmarks.epistemic_suite import run_epistemic_suite
from benchmarks.run import manifest_path


def test_epistemic_suite_passes_all_60_cases_and_invariants() -> None:
    report = run_epistemic_suite()
    assert report.total == 60
    assert report.passed == 60, [c for c in report.cases if not c.passed]
    assert report.failed == 0
    assert len(report.axis_summary) == 6
    for stats in report.axis_summary.values():
        assert stats["total"] == 10
        assert stats["passed"] == 10
    assert report.leak_rate == 0.0
    assert report.forget_byte_leaks == 0
    assert report.mean_token_saving_pct >= 30.0


def test_epistemic_cli_writes_json_and_manifest_without_dataset_text(
    tmp_path: Path, capsys: object
) -> None:
    out_path = tmp_path / "epistemic.json"
    code = benchmarks_main(["epistemic", "--out", str(out_path), "--json"])
    assert code == 0

    stdout = capsys.readouterr().out  # type: ignore[attr-defined]
    parsed_stdout = json.loads(stdout)
    assert parsed_stdout["total"] == 60
    assert parsed_stdout["passed"] == 60

    assert out_path.is_file()
    report_data = json.loads(out_path.read_text(encoding="utf-8"))
    assert report_data["total"] == 60
    assert report_data["passed"] == 60
    assert len(report_data["cases"]) == 60
    for case in report_data["cases"]:
        assert not ({"text", "question", "answer"} & set(case))

    mpath = manifest_path(out_path)
    assert mpath.is_file()
    manifest = json.loads(mpath.read_text(encoding="utf-8"))
    assert manifest["cases"] == 60
    assert manifest["passed"] == 60
    assert manifest["leak_rate"] == 0.0
    assert manifest["forget_byte_leaks"] == 0
    for key in ("git_commit", "ingatan_version", "python", "platform", "started", "ended"):
        assert key in manifest
