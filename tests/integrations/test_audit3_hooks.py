from __future__ import annotations

import io
import json
import os
import sqlite3
import sys
import time
from pathlib import Path
from typing import Any

import pytest

from ingatan import episodes
from ingatan.integrations.claude_code import hooks
from ingatan.scope import Context, remember_project_choice

SESSION = "sess-audit3"


@pytest.fixture
def project(tmp_path: Path, ingatan_home: Path) -> Path:
    folder = tmp_path / "proyek"
    folder.mkdir()
    (folder / ".ingatan.toml").write_text(
        'business = "tokoku"\nagent = "claude-code"\n', encoding="utf-8"
    )
    ingatan_home.mkdir(parents=True, exist_ok=True)
    return folder


def call(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    event: str,
    payload: dict[str, Any],
) -> str:
    data = json.dumps(payload).encode("utf-8")
    monkeypatch.setattr(sys, "stdin", io.TextIOWrapper(io.BytesIO(data), encoding="utf-8"))
    assert hooks.run(event) == 0
    return capsys.readouterr().out


def rows(ctx: Context) -> list[sqlite3.Row]:
    return ctx.business.execute("SELECT * FROM episodes ORDER BY id").fetchall()


# ------------------------------------------------------------------ E1


def test_hook_ignores_a_project_file_nobody_confirmed(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    project: Path,
    ingatan_home: Path,
    ctx: Context,
) -> None:
    payload = {"session_id": SESSION, "cwd": str(project)}
    out = call(monkeypatch, capsys, "session-start", payload)
    assert out == ""
    call(monkeypatch, capsys, "user-prompt", {**payload, "prompt": "halo"})
    call(monkeypatch, capsys, "stop", {**payload, "last_assistant_message": "hai"})
    assert rows(ctx) == []
    assert not (ingatan_home / "pending").exists()
    log = (ingatan_home / "capture-errors.log").read_text(encoding="utf-8")
    assert "has not been confirmed" in log and "ingatan status" in log
    assert not (ingatan_home / "projects.json").exists()


def test_hook_works_once_the_project_file_is_recorded(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    project: Path,
    ingatan_home: Path,
    ctx: Context,
) -> None:
    remember_project_choice(
        ingatan_home, project / ".ingatan.toml", business="tokoku", agent="claude-code"
    )
    payload = {"session_id": SESSION, "cwd": str(project)}
    call(monkeypatch, capsys, "user-prompt", {**payload, "prompt": "halo"})
    call(monkeypatch, capsys, "stop", {**payload, "last_assistant_message": "hai"})
    assert [r["user_text"] for r in rows(ctx)] == ["halo"]


# ------------------------------------------------------------------ E3


@pytest.fixture
def confirmed(project: Path, ingatan_home: Path) -> Path:
    remember_project_choice(
        ingatan_home, project / ".ingatan.toml", business="tokoku", agent="claude-code"
    )
    return project


def test_stop_does_not_delete_a_prompt_written_while_it_runs(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    confirmed: Path,
    ingatan_home: Path,
    ctx: Context,
) -> None:
    payload = {"session_id": SESSION, "cwd": str(confirmed)}
    call(monkeypatch, capsys, "user-prompt", {**payload, "prompt": "pertanyaan 1"})
    real_capture = episodes.capture

    def capture_while_next_prompt_arrives(*args: Any, **kwargs: Any) -> bool:
        # Prompt N+1 lands between Stop's read and its clean-up.
        call(monkeypatch, capsys, "user-prompt", {**payload, "prompt": "pertanyaan 2"})
        return real_capture(*args, **kwargs)

    monkeypatch.setattr(episodes, "capture", capture_while_next_prompt_arrives)
    call(monkeypatch, capsys, "stop", {**payload, "last_assistant_message": "jawaban 1"})
    monkeypatch.setattr(episodes, "capture", real_capture)

    pending = ingatan_home / "pending"
    [kept] = list(pending.iterdir())
    assert json.loads(kept.read_text(encoding="utf-8"))["prompt"] == "pertanyaan 2"
    call(monkeypatch, capsys, "stop", {**payload, "last_assistant_message": "jawaban 2"})
    assert [(r["user_text"], r["assistant_text"]) for r in rows(ctx)] == [
        ("pertanyaan 1", "jawaban 1"),
        ("pertanyaan 2", "jawaban 2"),
    ]
    assert list(pending.iterdir()) == []


def test_stop_keeps_its_claimed_file_when_capture_fails(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    confirmed: Path,
    ingatan_home: Path,
) -> None:
    payload = {"session_id": SESSION, "cwd": str(confirmed)}
    call(monkeypatch, capsys, "user-prompt", {**payload, "prompt": "halo"})

    def boom(*args: Any, **kwargs: Any) -> bool:
        raise RuntimeError("boom")

    monkeypatch.setattr(episodes, "capture", boom)
    call(monkeypatch, capsys, "stop", {**payload, "last_assistant_message": "hai"})
    [kept] = list((ingatan_home / "pending").iterdir())
    assert kept.name.endswith(".claimed")


def test_prune_removes_stale_claimed_files(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    confirmed: Path,
    ingatan_home: Path,
) -> None:
    pending = ingatan_home / "pending"
    pending.mkdir()
    stale = pending / "old-session.abcdef.claimed"
    fresh = pending / "new-session.123456.claimed"
    stale.write_text("{}", encoding="utf-8")
    fresh.write_text("{}", encoding="utf-8")
    long_ago = time.time() - 8 * 24 * 3600
    os.utime(stale, (long_ago, long_ago))
    payload = {"session_id": SESSION, "cwd": str(confirmed), "prompt": "halo"}
    call(monkeypatch, capsys, "user-prompt", payload)
    assert not stale.exists()
    assert fresh.exists()


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX permission bits")
def test_claimed_prompt_keeps_private_permissions(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    confirmed: Path,
    ingatan_home: Path,
) -> None:
    payload = {"session_id": SESSION, "cwd": str(confirmed)}
    call(monkeypatch, capsys, "user-prompt", {**payload, "prompt": "halo"})
    seen: list[int] = []

    def spy(*args: Any, **kwargs: Any) -> bool:
        [claimed] = list((ingatan_home / "pending").iterdir())
        seen.append(claimed.stat().st_mode & 0o777)
        return True

    monkeypatch.setattr(episodes, "capture", spy)
    call(monkeypatch, capsys, "stop", {**payload, "last_assistant_message": "hai"})
    assert seen == [0o600]


# ------------------------------------------------------------------ E8


def _write_transcript(path: Path, entries: list[dict[str, Any]]) -> None:
    path.write_text("\n".join(json.dumps(e) for e in entries) + "\n", encoding="utf-8")


def _text_entry(role: str, text: str) -> dict[str, Any]:
    return {"type": role, "message": {"role": role, "content": [{"type": "text", "text": text}]}}


def test_transcript_fallback_does_not_borrow_the_previous_turns_reply(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    confirmed: Path,
    ctx: Context,
    tmp_path: Path,
) -> None:
    transcript = tmp_path / "t.jsonl"
    _write_transcript(
        transcript,
        [
            _text_entry("user", "tanya 1"),
            _text_entry("assistant", "jawaban turn 1"),
            _text_entry("user", "tanya 2"),
            {
                "type": "assistant",
                "message": {"content": [{"type": "tool_use", "id": "t", "name": "Bash"}]},
            },
        ],
    )
    payload = {"session_id": SESSION, "cwd": str(confirmed)}
    call(monkeypatch, capsys, "user-prompt", {**payload, "prompt": "tanya 2"})
    call(monkeypatch, capsys, "stop", {**payload, "transcript_path": str(transcript)})
    [row] = rows(ctx)
    assert (row["user_text"], row["assistant_text"]) == ("tanya 2", "")


def test_transcript_fallback_reads_past_tool_results_of_the_same_turn(tmp_path: Path) -> None:
    transcript = tmp_path / "t.jsonl"
    _write_transcript(
        transcript,
        [
            _text_entry("user", "tanya"),
            _text_entry("assistant", "jawaban akhir"),
            {
                "type": "user",
                "message": {
                    "content": [{"type": "tool_result", "tool_use_id": "t", "content": "x"}]
                },
            },
        ],
    )
    assert hooks._last_assistant_text(str(transcript)) == "jawaban akhir"  # pyright: ignore[reportPrivateUsage]
