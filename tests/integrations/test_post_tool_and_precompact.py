"""Tests for PostToolUse, PreCompact, and opt-in detached auto_sleep hooks."""

from __future__ import annotations

import io
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from ingatan.cli.commands import app
from ingatan.episodes.sleep import try_acquire_lease
from ingatan.integrations.claude_code import hooks
from ingatan.redact import MARKER
from ingatan.scope import Context, open_context, remember_project_choice, resolve_scope

SESSION = "sess-pr9"
SECRET = "sk-Ab12Cd34Ef56Gh78Ij90Kl12Mn34"


@pytest.fixture
def project(tmp_path: Path, ingatan_home: Path) -> Path:
    folder = tmp_path / "proyekku"
    folder.mkdir(parents=True)
    cfg = folder / ".ingatan.toml"
    cfg.write_text('business = "tokoku"\nagent = "claude-code"\n', encoding="utf-8")
    ingatan_home.mkdir(parents=True, exist_ok=True)
    remember_project_choice(ingatan_home, cfg, business="tokoku", agent="claude-code")
    return folder


def _call_hook(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    event: str,
    payload: dict[str, Any],
    *,
    harness: str = "claude-code",
) -> tuple[int, str, str]:
    raw = json.dumps(payload).encode("utf-8")
    monkeypatch.setattr(sys, "stdin", io.TextIOWrapper(io.BytesIO(raw), encoding="utf-8"))
    code = hooks.run(event, harness=harness)
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def test_post_tool_use_early_exits_without_opening_sqlite(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    project: Path,
) -> None:
    def fail_open(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("open_context should not be called on early exit")

    monkeypatch.setattr(hooks, "open_context", fail_open)

    # Non-Bash tool -> early exit.
    code, out, err = _call_hook(
        monkeypatch,
        capsys,
        "post-tool-use",
        {
            "session_id": SESSION,
            "cwd": str(project),
            "tool_name": "Read",
            "tool_input": {"command": "pytest -q"},
            "tool_response": {"exit_code": 1, "stderr": "fail"},
        },
    )
    assert (code, out, err) == (0, "", "")

    # Non-verification command with exit_code == 0 -> early exit.
    code, out, err = _call_hook(
        monkeypatch,
        capsys,
        "PostToolUse",
        {
            "session_id": SESSION,
            "cwd": str(project),
            "tool_name": "Bash",
            "tool_input": {"command": "ls -la"},
            "tool_response": {"stdout": "README.md\n", "stderr": ""},
        },
    )
    assert (code, out, err) == (0, "", "")

    # Disabled via INGATAN_TOOL_RECEIPTS=0 -> early exit even on failure.
    monkeypatch.setenv("INGATAN_TOOL_RECEIPTS", "0")
    code, out, err = _call_hook(
        monkeypatch,
        capsys,
        "post-tool-use",
        {
            "session_id": SESSION,
            "cwd": str(project),
            "tool_name": "Bash",
            "tool_input": {"command": "pytest -q"},
            "tool_response": {"exit_code": 1, "stderr": "AssertionError"},
        },
    )
    assert (code, out, err) == (0, "", "")


def test_post_tool_use_captures_receipts_never_stores_full_stdout_and_redacts(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    project: Path,
    ctx: Context,
) -> None:
    huge_stdout = "STDOUT_HEAD_" + ("A" * 2000) + "_STDOUT_TAIL_MARKER"

    # Successful verification command -> actor_role='tool'.
    code, out, err = _call_hook(
        monkeypatch,
        capsys,
        "post-tool-use",
        {
            "session_id": SESSION,
            "cwd": str(project),
            "tool_name": "Bash",
            "tool_input": {"command": "pytest -q"},
            "tool_response": {"stdout": huge_stdout, "stderr": "", "exit_code": 0},
        },
    )
    assert (code, out, err) == (0, "", "")

    # Failing command with secret in stderr and huge stdout -> actor_role='tool_error', redacted.
    code, out, err = _call_hook(
        monkeypatch,
        capsys,
        "post-tool-use",
        {
            "session_id": SESSION,
            "cwd": str(project),
            "tool_name": "Bash",
            "tool_input": {"command": "python sync_report.py"},
            "tool_response": {
                "stdout": huge_stdout,
                "stderr": f"AuthError token={SECRET}",
                "exit_code": 1,
            },
        },
    )
    assert (code, out, err) == (0, "", "")

    # Failure with no stderr falls back to first <=256/160 chars of stdout (never full stdout).
    code, out, err = _call_hook(
        monkeypatch,
        capsys,
        "post-tool-use",
        {
            "session_id": SESSION,
            "cwd": str(project),
            "tool_name": "Bash",
            "tool_input": {"command": "ruff check ."},
            "tool_response": {"stdout": huge_stdout, "stderr": "", "exit_code": 1},
        },
    )
    assert (code, out, err) == (0, "", "")

    # Antigravity harness returns '{}' and exit 0.
    code, out, err = _call_hook(
        monkeypatch,
        capsys,
        "post-tool-use",
        {
            "conversationId": SESSION,
            "workingDirectory": str(project),
            "toolName": "run_command",
            "toolInput": {"command": "pyright"},
            "toolResponse": {"exitCode": 0},
        },
        harness="antigravity",
    )
    assert (code, err) == (0, "")
    assert json.loads(out) == {}

    rows = ctx.business.execute(
        "SELECT actor_role, verified, receipt, user_text, assistant_text FROM episodes ORDER BY id"
    ).fetchall()
    assert len(rows) == 4
    assert rows[0]["actor_role"] == "tool"
    assert rows[0]["verified"] == 1
    assert "STDOUT_TAIL_MARKER" not in (rows[0]["receipt"] or "")
    assert rows[1]["actor_role"] == "tool_error"
    assert SECRET not in (rows[1]["receipt"] or "")
    assert MARKER in (rows[1]["receipt"] or "")
    assert rows[2]["actor_role"] == "tool_error"
    assert "STDOUT_TAIL_MARKER" not in (rows[2]["receipt"] or "")
    assert len(json.loads(rows[2]["receipt"])["error"]) <= 160
    assert rows[3]["actor_role"] == "tool"


def test_pre_compact_saves_pending_prompt_and_transcript_delta_as_checkpoint(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    project: Path,
    ctx: Context,
    ingatan_home: Path,
) -> None:
    transcript = project / "transcript.jsonl"
    transcript.write_text(
        json.dumps(
            {
                "type": "assistant",
                "message": {
                    "role": "assistant",
                    "content": [{"type": "text", "text": "Langkah checkpoint tersimpan."}],
                },
            }
        )
        + "\n",
        encoding="utf-8",
    )
    code, out, err = _call_hook(
        monkeypatch,
        capsys,
        "user-prompt",
        {"session_id": SESSION, "cwd": str(project), "prompt": "Tolong rapikan laporan tokoku."},
    )
    assert (code, out, err) == (0, "", "")
    pending_file = ingatan_home / "pending" / f"{SESSION}.json"
    assert pending_file.exists()

    code, out, err = _call_hook(
        monkeypatch,
        capsys,
        "PreCompact",
        {"session_id": SESSION, "cwd": str(project), "transcript_path": str(transcript)},
    )
    assert (code, out, err) == (0, "", "")
    # The prompt stays for Stop, which completes the same episode.
    assert pending_file.exists()

    rows = ctx.business.execute(
        "SELECT user_text, assistant_text, signal, status FROM episodes ORDER BY id"
    ).fetchall()
    assert len(rows) == 1
    assert rows[0]["user_text"] == "Tolong rapikan laporan tokoku."
    assert rows[0]["assistant_text"] == "Langkah checkpoint tersimpan."
    assert rows[0]["signal"] == "checkpoint"
    assert rows[0]["status"] == "pending"


def test_stop_auto_sleep_spawns_detached_when_free_and_skips_when_busy_or_disabled(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    project: Path,
    ingatan_home: Path,
) -> None:
    spawned: list[tuple[list[str], dict[str, Any]]] = []

    class DummyProc:
        pid = 99999

    def fake_popen(cmd: list[str], **kwargs: Any) -> DummyProc:
        spawned.append((cmd, kwargs))
        return DummyProc()

    monkeypatch.setattr(subprocess, "Popen", fake_popen)

    # 1. Default auto_sleep=False -> does not spawn.
    code, out, err = _call_hook(
        monkeypatch,
        capsys,
        "stop",
        {"session_id": SESSION, "cwd": str(project), "last_assistant_message": "Selesai."},
    )
    assert (code, out, err) == (0, "", "")
    assert spawned == []

    # 2. Enable [consolidate] auto_sleep = true in home config -> spawns detached when lease free.
    (ingatan_home / "config.toml").write_text(
        "[consolidate]\nauto_sleep = true\n", encoding="utf-8"
    )
    code, out, err = _call_hook(
        monkeypatch,
        capsys,
        "stop",
        {"session_id": SESSION, "cwd": str(project), "last_assistant_message": "Selesai."},
    )
    assert (code, out, err) == (0, "", "")
    assert len(spawned) == 1
    cmd, kwargs = spawned[0]
    assert cmd == [
        sys.executable,
        "-m",
        "ingatan",
        "sleep",
        "--quiet",
        "--business",
        "tokoku",
        "--agent",
        "claude-code",
    ]
    assert kwargs["stdin"] is subprocess.DEVNULL
    assert kwargs["stdout"] is subprocess.DEVNULL
    assert kwargs["stderr"] is subprocess.DEVNULL
    assert kwargs["env"]["INGATAN_HOME"] == str(ingatan_home)
    if os.name == "nt":
        assert kwargs["creationflags"] != 0
    else:
        assert kwargs["start_new_session"] is True

    # 3. When lease is live -> skips spawning.
    spawned.clear()
    scope = resolve_scope(project)
    assert scope.consolidate.auto_sleep is True
    ctx = open_context(scope)
    try:
        assert try_acquire_lease(ctx) is True
    finally:
        ctx.close()

    code, out, err = _call_hook(
        monkeypatch,
        capsys,
        "stop",
        {"session_id": SESSION, "cwd": str(project), "last_assistant_message": "Selesai."},
    )
    assert (code, out, err) == (0, "", "")
    assert spawned == []


def test_sleep_cli_quiet_flag_suppresses_stdout(
    project: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(project)
    runner = CliRunner()
    res_quiet = runner.invoke(
        app, ["sleep", "--quiet", "--business", "tokoku", "--agent", "claude-code"]
    )
    assert res_quiet.exit_code == 0, res_quiet.output
    assert res_quiet.stdout == ""

    res_loud = runner.invoke(app, ["sleep", "--business", "tokoku", "--agent", "claude-code"])
    assert res_loud.exit_code == 0, res_loud.output
    assert "distilled" in res_loud.stdout
