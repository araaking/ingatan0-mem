"""`doctor` with no business pinned skips only for the missing business, not a broken config."""

from __future__ import annotations

from pathlib import Path

import pytest

from ingatan.cli import doctor as doctor_checks


def _config_check(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> doctor_checks.Check:
    for name in ("INGATAN_BUSINESS", "INGATAN_AGENT"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.chdir(tmp_path)
    checks = doctor_checks.run_checks(probe_embeddings=False, require_business=False)
    return next(c for c in checks if c.name == "config")


def test_no_business_is_a_skip(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, ingatan_home: Path
) -> None:
    assert _config_check(monkeypatch, tmp_path).status == "skip"


def test_a_malformed_home_config_is_a_failure(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, ingatan_home: Path
) -> None:
    ingatan_home.mkdir(parents=True, exist_ok=True)
    (ingatan_home / "config.toml").write_text("this is = = not toml\n", encoding="utf-8")
    assert _config_check(monkeypatch, tmp_path).status == "FAIL"
