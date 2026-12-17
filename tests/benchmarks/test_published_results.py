"""The published benchmark figures must match the committed result files."""

from __future__ import annotations

import json
import re
import runpy
from pathlib import Path

import pytest

from benchmarks import metrics, qa_score

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "benchmarks" / "results"
RETRIEVAL = sorted((RESULTS / "retrieval").glob("*.jsonl"))
QA = sorted((RESULTS / "qa").glob("*.jsonl"))
RESULTS_TEXT = (ROOT / "benchmarks" / "RESULTS.md").read_text(encoding="utf-8")
README_TEXT = (ROOT / "README.md").read_text(encoding="utf-8")
FORBIDDEN_KEYS = {"text", "question", "answer"}


def first_row(stem: str) -> list[str]:
    """The cells of the first table row of RESULTS.md that starts with `stem`."""
    prefix = "| `" + stem + "` |"
    for line in RESULTS_TEXT.splitlines():
        if line.startswith(prefix):
            return [cell.strip() for cell in line.strip().strip("|").split("|")]
    raise AssertionError("no row for " + stem + " in benchmarks/RESULTS.md")


def test_result_files_are_present() -> None:
    assert len(RETRIEVAL) == 8
    assert len(QA) == 13


@pytest.mark.parametrize("path", RETRIEVAL, ids=lambda p: p.stem)
def test_retrieval_row_matches_file(path: Path) -> None:
    answerable = metrics.score(metrics.read_rows(path))["aggregates"]["answerable"]
    cells = first_row(path.stem)
    # file | n | recall_any@5 | recall_all@5
    assert cells[1] == str(answerable["n"])
    assert cells[2] == f"{answerable['recall_any']['5']:.3f}"
    assert cells[3] == f"{answerable['recall_all']['5']:.3f}"


@pytest.mark.parametrize("path", QA, ids=lambda p: p.stem)
def test_qa_row_matches_file(path: Path) -> None:
    scored = qa_score.score(qa_score.read_rows(path))
    answerable, abstention = scored["answerable"], scored["not_answerable"]
    cells = first_row(path.stem)
    # file | context | answerer | judge | answerable correct | accuracy | abstention declined
    assert cells[4] == f"{answerable['correct']}/{answerable['n']}"
    assert cells[5] == f"{answerable['accuracy'] * 100:.1f}%"
    assert cells[6] == f"{abstention['correct']}/{abstention['n']}"


@pytest.mark.parametrize("path", RETRIEVAL + QA, ids=lambda p: p.stem)
def test_result_file_has_manifest_and_no_dataset_text(path: Path) -> None:
    assert path.with_suffix(".manifest.json").is_file()
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                assert not FORBIDDEN_KEYS & set(json.loads(line))


def readme_halves() -> dict[str, str]:
    """The benchmark section of each language half of README.md."""
    halves = {}
    for name, heading in (("id", "### Benchmark publik"), ("en", "### Public benchmarks")):
        start = README_TEXT.index(heading)
        end = README_TEXT.index("\n### ", start + len(heading))
        halves[name] = README_TEXT[start:end]
    return halves


@pytest.mark.parametrize("half", ["id", "en"])
def test_readme_table_figures_are_in_results(half: str) -> None:
    table_lines = [line for line in readme_halves()[half].splitlines() if line.startswith("|")]
    figures = re.findall(r"(?<![A-Za-z0-9-])\d+[.,]\d+%?", "\n".join(table_lines))
    assert len(figures) == 16  # 8 retrieval figures and 8 accuracy figures
    for figure in figures:
        assert figure.replace(",", ".") in RESULTS_TEXT


def test_benchmark_charts_match_results() -> None:
    mod = runpy.run_path(
        str(ROOT / "scripts" / "render_benchmark_charts.py"),
        run_name="render_benchmark_charts",
    )
    charts: dict[str, str] = mod["render_all"](RESULTS)
    assets = ROOT / "assets"
    for name, expected in charts.items():
        path = assets / name
        assert path.is_file(), f"missing chart {name}; run scripts/render_benchmark_charts.py"
        assert path.read_text(encoding="utf-8") == expected, (
            f"stale chart {name}; run scripts/render_benchmark_charts.py"
        )
