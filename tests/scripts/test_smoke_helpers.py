"""The pure helpers of the maintainer smoke-test scripts (the scripts themselves start servers)."""

from __future__ import annotations

import json
import runpy
from pathlib import Path
from typing import Any

import pytest

SCRIPTS = Path(__file__).resolve().parent.parent.parent / "scripts"


def load(name: str) -> dict[str, Any]:
    return runpy.run_path(str(SCRIPTS / name), run_name=name)


@pytest.fixture(scope="module")
def http() -> dict[str, Any]:
    return load("smoke_http.py")


@pytest.fixture(scope="module")
def hooks() -> dict[str, Any]:
    return load("smoke_claude_hooks.py")


def test_token_is_the_last_line(http: dict[str, Any]) -> None:
    out = "Created token t_1 for business tokoku.\nCopy it now. It cannot be shown again:\nabc123\n"
    assert http["token_from_output"](out) == "abc123"
    with pytest.raises(ValueError, match="token"):
        http["token_from_output"]("Created token t_1 for business tokoku.\n")


def test_parse_body_reads_json_and_event_streams(http: dict[str, Any]) -> None:
    assert http["parse_body"]('{"id": 1}') == {"id": 1}
    assert http["parse_body"]('event: message\ndata: {"id": 2}\n\n') == {"id": 2}
    with pytest.raises(ValueError, match="event stream"):
        http["parse_body"]("nothing")


def test_tool_answer_helpers(http: dict[str, Any]) -> None:
    listed = {"result": {"tools": [{"name": "recall"}, {"name": "brief"}]}}
    assert http["tool_names"](listed) == {"recall", "brief"}
    ok = {"result": {"content": [{"type": "text", "text": "hi"}]}}
    assert http["call_text"](ok) == "hi"
    assert not http["call_failed"](ok)
    assert http["call_failed"]({"error": {"code": -1}})
    assert http["call_failed"]({"result": {"isError": True, "content": []}})


def test_child_env_drops_ingatan_variables(
    http: dict[str, Any], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("INGATAN_READ_ONLY", "1")
    env = http["child_env"](tmp_path, {"X": "1"})
    assert "INGATAN_READ_ONLY" not in env
    assert env["INGATAN_HOME"] == str(tmp_path)
    assert env["X"] == "1"


def test_render_table_counts_failures(http: dict[str, Any]) -> None:
    check = http["Check"]
    table = http["render_table"]([check("a", True), check("b", False, "why")])
    assert table.splitlines()[0].startswith("PASS")
    assert "FAIL  b  why" in table
    assert table.endswith("1/2 passed, 1 FAILED")


def test_launchers_run_the_checkout(hooks: dict[str, Any]) -> None:
    sh = hooks["launcher_text"]("sh", "/usr/bin/py'thon", "/src:/lib")
    assert sh.startswith("#!/bin/sh\n")
    assert "PYTHONPATH='/src:/lib'; export PYTHONPATH" in sh
    assert r"'/usr/bin/py'\''thon'" in sh
    assert sh.rstrip().endswith('"$@"')
    cmd = hooks["launcher_text"]("cmd", r"C:\Py\python.exe", r"C:\src")
    assert r'set "PYTHONPATH=C:\src"' in cmd
    assert 'from ingatan.cli import main; main()" %*' in cmd
    assert "PYTHONPATH" not in hooks["launcher_text"]("sh", "py")
    with pytest.raises(ValueError, match="launcher"):
        hooks["launcher_text"]("zsh", "py")


def test_payloads_carry_what_the_hooks_read(hooks: dict[str, Any]) -> None:
    start = hooks["session_start_payload"]("s1", "/p")
    assert start["session_id"] == "s1" and start["cwd"] == "/p" and start["source"] == "startup"
    assert hooks["user_prompt_payload"]("s1", "/p", "halo")["prompt"] == "halo"
    assert hooks["stop_payload"]("s1", "/p", "jawab")["last_assistant_message"] == "jawab"


def test_hook_context_and_claude_answer(hooks: dict[str, Any]) -> None:
    out = json.dumps(
        {"hookSpecificOutput": {"hookEventName": "SessionStart", "additionalContext": "x"}}
    )
    assert hooks["hook_context"](out, "SessionStart") == "x"
    assert hooks["hook_context"](out, "UserPromptSubmit") == ""
    assert hooks["hook_context"]("not json", "SessionStart") == ""
    assert hooks["claude_answer"]('{"result": "ok", "session_id": "abc"}') == ("ok", "abc")
    assert hooks["claude_answer"]("plain") == ("plain", "")


def test_mentions_ignores_separators_and_case(hooks: dict[str, Any]) -> None:
    assert hooks["mentions"]("Ongkirnya Rp 23,000 per kg", "23.000")
    assert hooks["mentions"]("Kodenya KEMUNING-42", "kemuning-42")
    assert not hooks["mentions"]("tidak tahu", "kemuning-42")


def test_claude_command_uses_headless_mode(hooks: dict[str, Any]) -> None:
    cmd = hooks["claude_command"]("claude", "halo")
    assert cmd[:3] == ["claude", "-p", "halo"]
    assert "--output-format" in cmd
