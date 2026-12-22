from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ingatan.integrations.claude_code import install

OLD_STOP = {
    "hooks": [
        {
            "type": "command",
            "command": "ingatan",
            "args": ["hook", "stop"],
            "timeout": 30,
            "async": True,
        }
    ]
}


def _entries() -> dict[str, Any]:
    return {event: [json.loads(json.dumps(e))] for event, e in install.HOOK_ENTRIES.items()}


def test_a_fresh_install_writes_stop_without_async(tmp_path: Path) -> None:
    change = install.hooks_change(tmp_path / ".claude" / "settings.json")
    assert change is not None
    [handler] = json.loads(change.after)["hooks"]["Stop"][0]["hooks"]
    assert "async" not in handler
    assert handler["timeout"] == 30
    assert change.note == ""
    # Only PostToolUse, which never returns context for a successful call, may run async.
    assert [
        event
        for event, e in install.HOOK_ENTRIES.items()
        if any(h.get("async") for h in e["hooks"])
    ] == ["PostToolUse"]


def test_an_old_stop_entry_loses_only_the_async_key(tmp_path: Path) -> None:
    settings = tmp_path / "settings.json"
    hooks = _entries()
    hooks["Stop"] = [
        {"hooks": [{"type": "command", "command": "notify-lain", "async": True}]},
        json.loads(json.dumps(OLD_STOP)),
    ]
    hooks["Stop"][1]["matcher"] = "*"
    original = {"model": "opus", "permissions": {"allow": ["Bash(ls)"]}, "hooks": hooks}
    settings.write_bytes(json.dumps(original, indent=4).encode("utf-8"))
    change = install.hooks_change(settings)
    assert change is not None
    assert "background" in change.note and "headless" in change.note
    after = json.loads(change.after)
    expected = json.loads(json.dumps(original))
    del expected["hooks"]["Stop"][1]["hooks"][0]["async"]
    assert after == expected
    assert after["hooks"]["Stop"][0]["hooks"][0]["async"] is True  # someone else's hook
    assert change.after.startswith('{\n    "')  # formatting kept
    lines = install.diff_lines(change)
    assert any(ln.startswith("-") and '"async": true' in ln for ln in lines)
    assert not any(ln.startswith("+") and "async" in ln for ln in lines)


def test_the_second_run_reports_nothing_to_change(tmp_path: Path) -> None:
    settings = tmp_path / "settings.json"
    hooks = _entries()
    hooks["Stop"] = [json.loads(json.dumps(OLD_STOP))]
    settings.write_text(json.dumps({"hooks": hooks}), encoding="utf-8")
    change = install.hooks_change(settings)
    assert change is not None
    install.write_change(change)
    assert install.hooks_change(settings) is None


def test_someone_elses_async_hook_alone_needs_no_migration(tmp_path: Path) -> None:
    settings = tmp_path / "settings.json"
    hooks = _entries()
    hooks["Notification"] = [{"hooks": [{"type": "command", "command": "lint", "async": True}]}]
    settings.write_text(json.dumps({"hooks": hooks}), encoding="utf-8")
    assert install.hooks_change(settings) is None


def test_async_false_is_left_alone(tmp_path: Path) -> None:
    settings = tmp_path / "settings.json"
    hooks = _entries()
    hooks["Stop"][0]["hooks"][0]["async"] = False
    settings.write_text(json.dumps({"hooks": hooks}), encoding="utf-8")
    assert install.hooks_change(settings) is None


def test_a_missing_event_is_added_and_the_old_stop_is_still_migrated(tmp_path: Path) -> None:
    settings = tmp_path / "settings.json"
    settings.write_text(json.dumps({"hooks": {"Stop": [OLD_STOP]}}), encoding="utf-8")
    change = install.hooks_change(settings)
    assert change is not None and change.note
    after = json.loads(change.after)["hooks"]
    assert set(after) == set(install.HOOK_ENTRIES)
    assert "async" not in after["Stop"][0]["hooks"][0]
    assert len(after["Stop"]) == 1
