"""The release workflow builds GitHub Release notes from CHANGELOG.md with this script."""

from __future__ import annotations

import runpy
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "changelog_section.py"

SAMPLE = """# Changelog

## [Unreleased]

### Added
- not released yet

## [0.2.0] - 2026-01-02

### Added
- new thing

### Fixed
- old bug

## [0.1.0] - 2026-01-01

### Added
- first release
"""


def _module() -> dict[str, Any]:
    return runpy.run_path(str(SCRIPT), run_name="changelog_section")


def test_section_is_found_without_its_heading() -> None:
    body = _module()["section"](SAMPLE, "0.2.0")
    assert body.startswith("### Added\n- new thing")
    assert body.endswith("- old bug")
    assert "## [" not in body
    assert "first release" not in body


def test_last_section_reaches_the_end_of_the_file() -> None:
    assert _module()["section"](SAMPLE, "0.1.0") == "### Added\n- first release"


def test_missing_version_exits_non_zero(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    changelog = tmp_path / "CHANGELOG.md"
    changelog.write_text(SAMPLE, encoding="utf-8")
    assert _module()["main"](["9.9.9", "--file", str(changelog)]) == 1
    assert "9.9.9" in capsys.readouterr().err


def test_main_prints_the_body(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    changelog = tmp_path / "CHANGELOG.md"
    changelog.write_text(SAMPLE, encoding="utf-8")
    assert _module()["main"](["v0.1.0", "--file", str(changelog)]) == 0
    assert capsys.readouterr().out.strip() == "### Added\n- first release"
