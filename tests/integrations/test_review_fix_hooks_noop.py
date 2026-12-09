from __future__ import annotations

import io
import json
import sys
from pathlib import Path
from typing import Any

import pytest

from ingatan.integrations.claude_code import hooks


def _run(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    event: str,
    payload: dict[str, Any],
    harness: str,
) -> str:
    data = json.dumps(payload).encode("utf-8")
    monkeypatch.setattr(sys, "stdin", io.TextIOWrapper(io.BytesIO(data), encoding="utf-8"))
    assert hooks.run(event, harness=harness) == 0
    return capsys.readouterr().out


def test_antigravity_unscoped_folder_still_gets_the_noop_reply(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
    ingatan_home: Path,
) -> None:
    ingatan_home.mkdir(parents=True, exist_ok=True)
    folder = tmp_path / "kosong"
    folder.mkdir()
    out = _run(monkeypatch, capsys, "session-start", {"cwd": str(folder)}, "antigravity")
    assert json.loads(out) == {}
    # Claude Code stays silent on the same path.
    out = _run(monkeypatch, capsys, "session-start", {"cwd": str(folder)}, "claude-code")
    assert out == ""


def test_antigravity_handler_exception_still_gets_the_noop_reply(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
    ingatan_home: Path,
) -> None:
    ingatan_home.mkdir(parents=True, exist_ok=True)
    folder = tmp_path / "proyek"
    folder.mkdir()
    (folder / ".ingatan.toml").write_text('business = "tokoku"\nagent = "x"\n', encoding="utf-8")

    def boom(*_a: object, **_k: object) -> str:
        raise RuntimeError("kaboom")

    monkeypatch.setattr(hooks, "_call_handler", boom)
    out = _run(monkeypatch, capsys, "user-prompt", {"cwd": str(folder)}, "antigravity")
    assert json.loads(out) == {"injectSteps": [], "terminationBehavior": ""}
