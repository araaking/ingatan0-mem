"""A linked git worktree shares the memory of its main checkout; a forged one does not."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

from ingatan.errors import ConfigError
from ingatan.scope import _main_checkout, find_config, remember_project_choice, resolve_scope

pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
CONFIG = 'business = "tokoku"\nagent = "asisten"\n'


def _git(cwd: Path, *args: str) -> None:
    identity = ("-c", "user.name=x", "-c", "user.email=x@example.com")
    subprocess.run(["git", *identity, *args], cwd=cwd, check=True, capture_output=True)


@pytest.fixture
def home(tmp_path: Path) -> Path:
    folder = tmp_path / "data"
    folder.mkdir()
    return folder


@pytest.fixture
def project(tmp_path: Path) -> Path:
    folder = tmp_path / "proyekku"
    folder.mkdir()
    _git(folder, "init", "-q", "-b", "main")
    (folder / ".ingatan.toml").write_text(CONFIG, encoding="utf-8")
    return folder


def _worktree(project: Path, *, commit_config: bool) -> Path:
    if commit_config:
        _git(project, "add", ".ingatan.toml")
    _git(project, "commit", "-q", "--allow-empty", "-m", "awal")
    target = project.parent / "wt"
    _git(project, "worktree", "add", "-q", str(target), "-b", "fitur")
    return target


def _business(folder: Path, home: Path) -> str:
    env = {"INGATAN_HOME": str(home)}
    return resolve_scope(folder, env, report_project_choice=False).business


def test_a_worktree_of_a_confirmed_project_is_confirmed(project: Path, home: Path) -> None:
    worktree = _worktree(project, commit_config=True)
    with pytest.raises(ConfigError, match="not been confirmed"):
        _business(worktree, home)
    remember_project_choice(home, project / ".ingatan.toml", business="tokoku", agent="asisten")
    assert _business(worktree, home) == "tokoku"
    (worktree / "sub").mkdir()
    assert _business(worktree / "sub", home) == "tokoku"


def test_another_choice_in_the_worktree_is_not_confirmed(project: Path, home: Path) -> None:
    worktree = _worktree(project, commit_config=True)
    remember_project_choice(home, project / ".ingatan.toml", business="tokoku", agent="asisten")
    (worktree / ".ingatan.toml").write_text(CONFIG.replace("tokoku", "toko-b"), encoding="utf-8")
    with pytest.raises(ConfigError, match="not been confirmed"):
        _business(worktree, home)


def test_a_file_that_is_not_committed_is_taken_from_the_main_checkout(
    project: Path, home: Path
) -> None:
    worktree = _worktree(project, commit_config=False)
    (project.parent / ".ingatan.toml").write_text(CONFIG.replace("tokoku", "lain"))
    remember_project_choice(home, project / ".ingatan.toml", business="tokoku", agent="asisten")
    assert find_config(worktree) == project / ".ingatan.toml"
    assert _business(worktree, home) == "tokoku"


def test_a_forged_worktree_gets_nothing(project: Path, home: Path, tmp_path: Path) -> None:
    _worktree(project, commit_config=True)
    remember_project_choice(home, project / ".ingatan.toml", business="tokoku", agent="asisten")
    forged = tmp_path / "arsip"
    fake = forged / ".fake" / ".git" / "worktrees" / "wt"
    fake.mkdir(parents=True)
    (forged / ".ingatan.toml").write_text(CONFIG, encoding="utf-8")
    link = forged / ".git"
    real = project / ".git" / "worktrees" / "wt"

    link.write_text(f"gitdir: {real}\n")  # the repository names another folder
    assert _main_checkout(forged) is None
    (fake / "gitdir").write_text(f"{link}\n")  # its own repository, which claims the real one
    (fake / "commondir").write_text(f"{project / '.git'}\n")
    link.write_text(f"gitdir: {fake}\n")
    assert _main_checkout(forged) is None
    (fake / "commondir").write_text("../..\n")  # a complete repository of its own
    assert _main_checkout(forged) == forged / ".fake"
    with pytest.raises(ConfigError, match="not been confirmed"):
        _business(forged, home)


@pytest.mark.parametrize("content", ["", "gitdir:", "gitdir: ../tidak-ada", "\x00\xff", "x" * 9000])
def test_a_broken_git_file_is_ignored(tmp_path: Path, content: str) -> None:
    (tmp_path / ".git").write_text(content, encoding="utf-8")
    assert _main_checkout(tmp_path) is None


def test_a_main_checkout_and_a_submodule_are_not_worktrees(project: Path, tmp_path: Path) -> None:
    assert _main_checkout(project) is None
    module = tmp_path / "modul"
    module.mkdir()
    (project / ".git" / "modules" / "modul").mkdir(parents=True)
    (module / ".git").write_text(f"gitdir: {project / '.git' / 'modules' / 'modul'}\n")
    assert _main_checkout(module) is None
