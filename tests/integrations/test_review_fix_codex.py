from __future__ import annotations

import json
from pathlib import Path

from ingatan.integrations._shared import write_change
from ingatan.integrations.codex import install, status


def test_hooks_json_uses_the_nested_codex_shape(tmp_path: Path) -> None:
    change = install.hooks_json_change(tmp_path)
    assert change is not None
    data = json.loads(change.after)
    for event in ("SessionStart", "UserPromptSubmit", "Stop"):
        group = data["hooks"][event][0]
        assert group["hooks"][0]["type"] == "command"
        assert "ingatan" in group["hooks"][0]["command"]


def test_old_flat_entries_are_wrapped_not_duplicated(tmp_path: Path) -> None:
    path = tmp_path / ".codex" / "hooks.json"
    path.parent.mkdir()
    flat = {"type": "command", "command": "ingatan hook --harness codex stop"}
    other = {"type": "command", "command": "echo hi"}
    path.write_text(json.dumps({"hooks": {"Stop": [flat, other]}}), encoding="utf-8")
    change = install.hooks_json_change(tmp_path)
    assert change is not None
    write_change(change)
    stop = json.loads(path.read_text(encoding="utf-8"))["hooks"]["Stop"]
    assert stop == [{"hooks": [flat]}, other]
    assert install.hooks_json_change(tmp_path) is None


def test_status_accepts_both_shapes_and_default_enabled(tmp_path: Path) -> None:
    for change in install.install_changes(tmp_path):
        write_change(change)
    result = status.inspect_status(tmp_path)
    assert result.hooks_installed and result.hooks_enabled
    assert not result.warnings
    path = tmp_path / ".codex" / "hooks.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    data["hooks"]["Stop"] = [data["hooks"]["Stop"][0]["hooks"][0]]
    path.write_text(json.dumps(data), encoding="utf-8")
    flat = status.inspect_status(tmp_path)
    assert flat.hooks_installed
    assert any("flat" in w for w in flat.warnings)
