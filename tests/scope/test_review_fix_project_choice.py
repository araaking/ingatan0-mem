from __future__ import annotations

from pathlib import Path

import pytest

from ingatan.errors import ConfigError
from ingatan.scope import resolve_allowed_businesses, resolve_scope


def _project(tmp_path: Path, text: str) -> Path:
    folder = tmp_path / "proyekku"
    folder.mkdir()
    (folder / ".ingatan.toml").write_text(text, encoding="utf-8")
    return folder


def _home_with_list(ingatan_home: Path) -> dict[str, str]:
    ingatan_home.mkdir(parents=True, exist_ok=True)
    (ingatan_home / "config.toml").write_text(
        'allowed_businesses = ["toko-a", "toko-b"]\n', encoding="utf-8"
    )
    return {"INGATAN_HOME": str(ingatan_home)}


def test_multi_business_refuses_an_unconfirmed_project_agent(
    tmp_path: Path, ingatan_home: Path
) -> None:
    env = _home_with_list(ingatan_home)
    folder = _project(tmp_path, 'agent = "asisten-lain"\n')
    with pytest.raises(ConfigError, match="ingatan status"):
        resolve_allowed_businesses(folder, env, report_project_choice=False)
    assert not (ingatan_home / "projects.json").exists()


def test_multi_business_accepts_a_confirmed_project_agent(
    tmp_path: Path, ingatan_home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    env = _home_with_list(ingatan_home)
    folder = _project(tmp_path, 'agent = "asisten"\n')
    first = resolve_allowed_businesses(folder, env)  # CLI-style: warns and records
    assert first is not None
    assert "agent 'asisten'" in capsys.readouterr().err
    again = resolve_allowed_businesses(folder, env, report_project_choice=False)
    assert again is not None and again[1] == "asisten"


def test_multi_business_env_agent_needs_no_confirmation(tmp_path: Path, ingatan_home: Path) -> None:
    env = {**_home_with_list(ingatan_home), "INGATAN_AGENT": "asisten"}
    folder = _project(tmp_path, 'agent = "asisten-lain"\n')
    result = resolve_allowed_businesses(folder, env, report_project_choice=False)
    assert result is not None and result[1] == "asisten"


def test_multi_business_home_agent_needs_no_confirmation(
    tmp_path: Path, ingatan_home: Path
) -> None:
    env = _home_with_list(ingatan_home)
    with (ingatan_home / "config.toml").open("a", encoding="utf-8") as handle:
        handle.write('default_agent = "asisten"\n')
    folder = _project(tmp_path, "")
    result = resolve_allowed_businesses(folder, env, report_project_choice=False)
    assert result is not None and result[1] == "asisten"


def test_read_only_scope_does_not_write_projects_json(
    tmp_path: Path, ingatan_home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    ingatan_home.mkdir(parents=True, exist_ok=True)
    folder = _project(tmp_path, 'business = "tokoku"\nagent = "asisten"\n')
    env = {"INGATAN_HOME": str(ingatan_home), "INGATAN_READ_ONLY": "1"}
    scope = resolve_scope(folder, env)
    assert scope.read_only
    assert not (ingatan_home / "projects.json").exists()
    assert "not recorded" in capsys.readouterr().err
