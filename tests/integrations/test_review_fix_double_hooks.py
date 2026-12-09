from __future__ import annotations

from pathlib import Path

import pytest

from ingatan.integrations.claude_code import install, status


def _project(tmp_path: Path) -> Path:
    folder = tmp_path / "proyekku"
    folder.mkdir()
    return folder / install.SETTINGS_FILE


def test_project_install_skips_events_the_user_level_file_already_runs(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    user_change = install.global_hooks_change(Path.home())
    assert user_change is not None
    install.write_change(user_change)

    assert install.hooks_change(_project(tmp_path)) is None
    err = capsys.readouterr().err
    assert "twice" in err
    assert str(Path.home() / install.SETTINGS_FILE) in err


def test_project_install_still_adds_events_the_user_file_lacks(tmp_path: Path) -> None:
    user_file = Path.home() / install.SETTINGS_FILE
    user_file.parent.mkdir(parents=True, exist_ok=True)
    user_file.write_text(
        '{"hooks": {"Stop": [{"hooks": [{"type": "command", "command": "ingatan",'
        ' "args": ["hook", "stop"]}]}]}}\n',
        encoding="utf-8",
    )
    change = install.hooks_change(_project(tmp_path))
    assert change is not None
    assert "SessionStart" in change.after
    assert "UserPromptSubmit" in change.after
    assert 'hook", "stop' not in change.after.replace("\n", "").replace(" ", "")


def test_status_warns_when_both_levels_run_the_hooks(tmp_path: Path, ingatan_home: Path) -> None:
    project = tmp_path / "proyekku"
    project.mkdir()
    user_change = install.global_hooks_change(Path.home())
    assert user_change is not None
    install.write_change(user_change)
    (project / ".claude").mkdir()
    (project / ".claude" / "settings.json").write_text(user_change.after, encoding="utf-8")
    health = status.inspect_capture_health(None, ingatan_home, project_dir=project)
    assert any("twice" in w for w in health.warnings)
