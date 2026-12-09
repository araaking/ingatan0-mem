"""`[hooks] directives` / `INGATAN_HOOK_DIRECTIVES`: on by default, set like `inject_recall`."""

from __future__ import annotations

from pathlib import Path

import pytest

from ingatan.errors import ConfigError
from ingatan.scope import Scope, resolve_scope


def _project(tmp_path: Path, extra: str = "") -> Path:
    proj = tmp_path / "repo"
    proj.mkdir(exist_ok=True)
    (proj / ".ingatan.toml").write_text(
        'business = "tokoku"\nagent = "claude-a"\n' + extra, encoding="utf-8"
    )
    return proj


def _resolve(proj: Path, home: Path, **env: str) -> Scope:
    return resolve_scope(proj, {"INGATAN_HOME": str(home), **env}, report_project_choice=True)


def test_directives_are_on_by_default(ingatan_home: Path, tmp_path: Path) -> None:
    assert Scope("tokoku", "claude-a", ingatan_home).directives is True
    assert _resolve(_project(tmp_path), ingatan_home).directives is True


def test_home_config_and_env_turn_directives_off_and_env_wins(
    ingatan_home: Path, tmp_path: Path
) -> None:
    proj = _project(tmp_path)
    ingatan_home.mkdir(parents=True, exist_ok=True)
    (ingatan_home / "config.toml").write_text("[hooks]\ndirectives = false\n", encoding="utf-8")
    assert _resolve(proj, ingatan_home).directives is False
    assert _resolve(proj, ingatan_home, INGATAN_HOOK_DIRECTIVES="1").directives is True
    (ingatan_home / "config.toml").write_text("[hooks]\ndirectives = true\n", encoding="utf-8")
    assert _resolve(proj, ingatan_home, INGATAN_HOOK_DIRECTIVES="0").directives is False


def test_project_file_may_turn_directives_off_but_not_back_on(
    ingatan_home: Path, tmp_path: Path
) -> None:
    proj = _project(tmp_path, "[hooks]\ndirectives = false\n")
    assert _resolve(proj, ingatan_home).directives is False

    proj = _project(tmp_path, "[hooks]\ndirectives = true\n")
    ingatan_home.mkdir(parents=True, exist_ok=True)
    (ingatan_home / "config.toml").write_text("[hooks]\ndirectives = false\n", encoding="utf-8")
    assert _resolve(proj, ingatan_home).directives is False


def test_invalid_directives_value_is_a_config_error(ingatan_home: Path, tmp_path: Path) -> None:
    proj = _project(tmp_path, '[hooks]\ndirectives = "maybe"\n')
    with pytest.raises(ConfigError, match=r"\[hooks\] directives"):
        _resolve(proj, ingatan_home)
    with pytest.raises(ConfigError, match="INGATAN_HOOK_DIRECTIVES"):
        _resolve(_project(tmp_path), ingatan_home, INGATAN_HOOK_DIRECTIVES="kadang")
