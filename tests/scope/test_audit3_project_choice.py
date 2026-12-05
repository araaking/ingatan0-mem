from __future__ import annotations

import json
from pathlib import Path

import pytest

from ingatan.errors import ConfigError
from ingatan.scope import remember_project_choice, resolve_scope


def _project(tmp_path: Path, text: str = 'business = "tokoku"\nagent = "asisten"\n') -> Path:
    folder = tmp_path / "proyekku"
    folder.mkdir()
    (folder / ".ingatan.toml").write_text(text, encoding="utf-8")
    return folder


def _env(ingatan_home: Path, **extra: str) -> dict[str, str]:
    ingatan_home.mkdir(parents=True, exist_ok=True)
    return {"INGATAN_HOME": str(ingatan_home), **extra}


def test_silent_caller_refuses_an_unconfirmed_project_file(
    tmp_path: Path, ingatan_home: Path
) -> None:
    folder = _project(tmp_path)
    env = _env(ingatan_home)
    with pytest.raises(ConfigError, match="ingatan status"):
        resolve_scope(folder, env, report_project_choice=False)
    assert not (ingatan_home / "projects.json").exists()


def test_silent_caller_accepts_a_confirmed_project_file(
    tmp_path: Path, ingatan_home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    folder = _project(tmp_path)
    env = _env(ingatan_home)
    resolve_scope(folder, env)  # reporting caller: warns and records
    capsys.readouterr()
    scope = resolve_scope(folder, env, report_project_choice=False)
    assert (scope.business, scope.agent) == ("tokoku", "asisten")


def test_silent_caller_with_scope_from_the_environment_is_unaffected(
    tmp_path: Path, ingatan_home: Path
) -> None:
    folder = _project(tmp_path)
    env = _env(ingatan_home, INGATAN_BUSINESS="toko-b", INGATAN_AGENT="asisten")
    scope = resolve_scope(folder, env, report_project_choice=False)
    assert scope.business == "toko-b"


def test_missing_data_folder_keeps_the_old_behaviour(tmp_path: Path, ingatan_home: Path) -> None:
    folder = _project(tmp_path)
    assert not ingatan_home.exists()
    scope = resolve_scope(folder, {"INGATAN_HOME": str(ingatan_home)}, report_project_choice=False)
    assert scope.business == "tokoku"


def test_business_override_does_not_flip_the_record_or_warn(
    tmp_path: Path, ingatan_home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    folder = _project(tmp_path)
    env = _env(ingatan_home)
    resolve_scope(folder, env)
    capsys.readouterr()
    resolve_scope(folder, {**env, "INGATAN_BUSINESS": "toko-b"})
    resolve_scope(folder, env)
    assert capsys.readouterr().err == ""
    recorded = json.loads((ingatan_home / "projects.json").read_text(encoding="utf-8"))
    assert list(recorded.values()) == [{"business": "tokoku", "agent": "asisten"}]


def test_override_run_keeps_the_recorded_business_when_the_agent_changes(
    tmp_path: Path, ingatan_home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    folder = _project(tmp_path)
    env = _env(ingatan_home)
    resolve_scope(folder, env)
    capsys.readouterr()
    (folder / ".ingatan.toml").write_text('business = "tokoku"\nagent = "lain"\n', encoding="utf-8")
    resolve_scope(folder, {**env, "INGATAN_BUSINESS": "toko-b"})
    err = capsys.readouterr().err
    assert "now chooses agent 'lain'" in err
    assert "it chose business 'tokoku' and agent 'asisten'" in err
    assert "{" not in err
    recorded = json.loads((ingatan_home / "projects.json").read_text(encoding="utf-8"))
    assert list(recorded.values()) == [{"business": "tokoku", "agent": "lain"}]


def test_changed_choice_is_refused_for_a_silent_caller(tmp_path: Path, ingatan_home: Path) -> None:
    folder = _project(tmp_path)
    env = _env(ingatan_home)
    remember_project_choice(
        ingatan_home, folder / ".ingatan.toml", business="tokoku", agent="asisten"
    )
    (folder / ".ingatan.toml").write_text(
        'business = "toko-a"\nagent = "asisten"\n', encoding="utf-8"
    )
    with pytest.raises(ConfigError, match="not been confirmed"):
        resolve_scope(folder, env, report_project_choice=False)
