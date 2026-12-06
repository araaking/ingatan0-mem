"""The optional `category` of a `remember` step (the fact's own) and of a `recall` step.

On `recall` it is a filter, sent through the driver's optional `recall_in_category`.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest
from evals.driver import Hit, InProcessDriver, MemoryDriver
from evals.runner import FAIL, PASS, run_scenario
from evals.scenarios import FACT_CATEGORIES, Actor, Scenario, ScenarioError, parse_scenario

SCENARIO_DIR = Path(__file__).resolve().parents[2] / "evals" / "scenarios"
FILTER = "filter-01-aturan-ongkir-di-bawah-banyak-tarif"

RULE_AND_FACT: dict[str, Any] = {
    "id": "filter-test",
    "title": "aturan dan fakta dengan kata yang sama",
    "category": "filter",
    "source": "pattern",
    "actors": {"asisten": {"business": "tokoku", "agent": "asisten"}},
    "steps": [
        {
            "op": "remember",
            "key": "tarif",
            "text": "Ongkir ke Bandung Rp 12.000 per kilo.",
            "keywords": ["ongkir", "tarif kirim"],
            "kind": "stable",
        },
        {
            "op": "remember",
            "key": "aturan",
            "text": "Ongkir selalu dihitung dari berat paket setelah dikemas.",
            "keywords": ["berat", "kemasan"],
            "kind": "stable",
            "category": "rule",
        },
        {
            "op": "recall",
            "query": "ongkir",
            "category": "rule",
            "expect_first": "aturan",
            "expect_absent": ["tarif"],
        },
        {
            "op": "recall",
            "query": "ongkir",
            "category": "fact",
            "expect_first": "tarif",
            "expect_absent": ["aturan"],
        },
        {"op": "recall", "query": "ongkir", "expect_top5": ["tarif", "aturan"]},
    ],
}


def test_category_is_accepted_on_remember_and_recall() -> None:
    scenario = parse_scenario(RULE_AND_FACT)
    assert scenario.steps[1].data["category"] == "rule"
    assert scenario.steps[2].data["category"] == "rule"
    assert set(FACT_CATEGORIES) == {"fact", "rule", "procedure", "preference"}


@pytest.mark.parametrize("step", [1, 2])
def test_an_unknown_category_is_refused(step: int) -> None:
    data = copy.deepcopy(RULE_AND_FACT)
    data["steps"][step]["category"] = "aturan"
    with pytest.raises(ScenarioError, match="'category' must be one of"):
        parse_scenario(data)


def test_the_category_of_a_fact_and_of_a_recall_reach_the_memory(tmp_path: Path) -> None:
    result = run_scenario(parse_scenario(RULE_AND_FACT), tmp_path / "home")
    assert result.status == PASS, result.failures


class _Plain:
    """A driver written before the option existed: `recall` only, no `recall_in_category`."""

    def __init__(self, home: Path, scenario: Scenario) -> None:
        self._inner = InProcessDriver(home, token_budget=scenario.token_budget)
        self.last_related: list[Hit] = []

    def __getattr__(self, name: str) -> Any:
        if name == "recall_in_category":
            raise AttributeError(name)
        return getattr(self._inner, name)


def test_a_driver_without_the_option_runs_the_other_steps_and_fails_the_filtered_one(
    tmp_path: Path,
) -> None:
    def plain(home: Path, scenario: Scenario) -> MemoryDriver:
        return _Plain(home, scenario)  # pyright: ignore[reportReturnType]

    data = copy.deepcopy(RULE_AND_FACT)
    data["steps"] = [data["steps"][0], data["steps"][1], data["steps"][4]]
    assert run_scenario(parse_scenario(data), tmp_path / "plain", plain).status == PASS
    result = run_scenario(parse_scenario(RULE_AND_FACT), tmp_path / "filtered", plain)
    assert result.status == FAIL
    assert "cannot filter recall by category" in result.failures[0]


def test_the_filter_scenario_fails_when_the_category_is_not_applied(tmp_path: Path) -> None:
    """The shipped scenario depends on the filter itself, not on the query words."""

    class Ignoring(InProcessDriver):
        def recall_in_category(
            self,
            actor: Actor,
            query: str,
            *,
            limit: int,
            include_closed: bool,
            category: str | None,
            between: tuple[str, str] | None = None,
        ) -> list[Hit]:
            return super().recall_in_category(
                actor,
                query,
                limit=limit,
                include_closed=include_closed,
                category=None,
                between=between,
            )

    def ignoring(home: Path, scenario: Scenario) -> MemoryDriver:
        return Ignoring(home, token_budget=scenario.token_budget)

    data = json.loads((SCENARIO_DIR / f"{FILTER}.json").read_text(encoding="utf-8"))
    assert run_scenario(parse_scenario(data), tmp_path / "with").status == PASS
    without = run_scenario(parse_scenario(data), tmp_path / "without", ignoring)
    assert without.status == FAIL
    assert "aturan_berat" in without.failures[0]
