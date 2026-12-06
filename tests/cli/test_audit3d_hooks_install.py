from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from typer.testing import Result

from ingatan.integrations.claude_code import install

Invoke = Callable[..., Result]

OLD: dict[str, Any] = {
    "hooks": {
        event: [json.loads(json.dumps(entry))] for event, entry in install.HOOK_ENTRIES.items()
    }
}
OLD["hooks"]["Stop"][0]["hooks"][0]["async"] = True
OLD["env"] = {"KEEP": "1"}


@pytest.mark.parametrize("user", [False, True])
def test_hooks_install_migrates_an_async_stop_hook(
    invoke: Invoke, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, user: bool
) -> None:
    project = tmp_path / "proyekku"
    project.mkdir()
    monkeypatch.chdir(project)
    base = Path.home() if user else project
    settings = base / ".claude" / "settings.json"
    settings.parent.mkdir(parents=True, exist_ok=True)
    settings.write_text(json.dumps(OLD, indent=2), encoding="utf-8")
    args = ["hooks", "install", "--yes"] + (["--user"] if user else [])
    result = invoke(*args)
    assert result.exit_code == 0, result.output
    assert "no longer run in the background" in result.stdout
    assert "headless" in result.stdout
    data = json.loads(settings.read_text(encoding="utf-8"))
    assert "async" not in data["hooks"]["Stop"][0]["hooks"][0]
    assert data["env"] == {"KEEP": "1"}
    again = invoke(*args)
    assert again.exit_code == 0 and "Nothing to change" in again.stdout


def test_a_plain_install_does_not_print_the_migration_line(
    invoke: Invoke, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    result = invoke("hooks", "install", "--yes")
    assert result.exit_code == 0, result.output
    assert "background" not in result.stdout
    data = json.loads((tmp_path / ".claude" / "settings.json").read_text(encoding="utf-8"))
    assert "async" not in data["hooks"]["Stop"][0]["hooks"][0]
