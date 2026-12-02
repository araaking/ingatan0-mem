"""`xfail_embeddings`: a failure expected only in a run with an embedding model."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest
from evals.driver import InProcessDriver, MemoryDriver
from evals.report import exit_reasons, write_report
from evals.runner import FAIL, PASS, XFAIL, XPASS, RunResult, run_scenario
from evals.scenarios import Scenario, ScenarioError, parse_scenario

SCENARIO_DIR = Path(__file__).resolve().parents[2] / "evals" / "scenarios"
REASON = "dengan model, fakta lain ikut muncul lewat makna (contoh untuk tes)"

PASSING: dict[str, Any] = {
    "id": "graph-test",
    "title": "fakta ditemukan",
    "category": "graph",
    "source": "pattern",
    "xfail_embeddings": REASON,
    "actors": {"asisten": {"business": "tokoku", "agent": "asisten"}},
    "steps": [
        {
            "op": "remember",
            "key": "k",
            "text": "Harga kaos polos Rp 65.000 per pcs.",
            "keywords": ["tarif"],
        },
        {"op": "recall", "query": "harga kaos polos", "expect_top5": ["k"]},
    ],
}
FAILING: dict[str, Any] = copy.deepcopy(PASSING)
FAILING["steps"][1] = {"op": "recall", "query": "harga kaos polos", "expect_absent": ["k"]}


class _WithModel(InProcessDriver):
    """Reports a model, as an `--embeddings` run does; the memory itself stays word-only."""

    @property
    def embeddings_enabled(self) -> bool:
        return True


def _with_model(home: Path, scenario: Scenario) -> MemoryDriver:
    return _WithModel(home, token_budget=scenario.token_budget)


def test_the_field_is_parsed_and_must_give_a_reason() -> None:
    assert parse_scenario(PASSING).xfail_embeddings == REASON
    with pytest.raises(ScenarioError, match="'xfail_embeddings' must be a non-empty reason"):
        parse_scenario({**PASSING, "xfail_embeddings": " "})


def test_without_a_model_the_marker_does_not_apply(tmp_path: Path) -> None:
    failed = run_scenario(parse_scenario(FAILING), tmp_path / "a")
    assert failed.status == FAIL and failed.xfail_reason is None
    passed = run_scenario(parse_scenario(PASSING), tmp_path / "b")
    assert passed.status == PASS  # not XPASS: nothing was expected to fail here


def test_with_a_model_a_failure_is_expected_and_a_pass_is_reported(tmp_path: Path) -> None:
    failed = run_scenario(parse_scenario(FAILING), tmp_path / "a", _with_model)
    assert failed.status == XFAIL and failed.xfail_reason == REASON
    assert exit_reasons(RunResult([failed], [])) == []
    passed = run_scenario(parse_scenario(PASSING), tmp_path / "b", _with_model)
    assert passed.status == XPASS


def test_the_report_gives_the_reason_of_a_failure_expected_with_a_model(tmp_path: Path) -> None:
    failed = run_scenario(parse_scenario(FAILING), tmp_path / "home", _with_model)
    report = tmp_path / "report.md"
    write_report(report, RunResult([failed], []), embeddings="local (test)")
    text = report.read_text(encoding="utf-8")
    assert "### graph-test (XFAIL)" in text and f"Reason: {REASON}" in text


def test_a_plain_xfail_still_applies_in_both_modes(tmp_path: Path) -> None:
    data = {**FAILING, "xfail": "celah yang sudah diketahui (contoh untuk tes)"}
    del data["xfail_embeddings"]
    assert run_scenario(parse_scenario(data), tmp_path / "a").status == XFAIL
    assert run_scenario(parse_scenario(data), tmp_path / "b", _with_model).status == XFAIL


def test_the_shipped_graph_scenario_is_marked_only_for_runs_with_a_model(tmp_path: Path) -> None:
    path = SCENARIO_DIR / "graph-01-dua-lompatan.json"
    scenario = parse_scenario(json.loads(path.read_text(encoding="utf-8")))
    assert scenario.xfail is None and scenario.xfail_embeddings
    assert run_scenario(scenario, tmp_path / "home").status == PASS
