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

from ingatan.integrations.claude_code import hooks
from ingatan.scope import Context, remember_project_choice

SESSION = "sess-audit3c"


@pytest.fixture
def project(tmp_path: Path, ingatan_home: Path) -> Path:
    folder = tmp_path / "proyek"
    folder.mkdir()
    config = folder / ".ingatan.toml"
    config.write_text('business = "tokoku"\nagent = "claude-code"\n', encoding="utf-8")
    ingatan_home.mkdir(parents=True, exist_ok=True)
    remember_project_choice(ingatan_home, config, business="tokoku", agent="claude-code")
    return folder


def call(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    event: str,
    payload: dict[str, Any],
) -> None:
    data = json.dumps(payload).encode("utf-8")
    monkeypatch.setattr(sys, "stdin", io.TextIOWrapper(io.BytesIO(data), encoding="utf-8"))
    assert hooks.run(event) == 0
    capsys.readouterr()


def pairs(ctx: Context) -> list[tuple[str, str]]:
    rows: list[sqlite3.Row] = ctx.business.execute("SELECT * FROM episodes ORDER BY id").fetchall()
    return [(r["user_text"], r["assistant_text"]) for r in rows]


def test_prompts_with_ids_are_paired_with_their_own_replies(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    project: Path,
    ctx: Context,
    ingatan_home: Path,
) -> None:
    base = {"session_id": SESSION, "cwd": str(project)}
    call(monkeypatch, capsys, "user-prompt", {**base, "prompt": "tanya 1", "prompt_id": "p1"})
    # Prompt 2 is stored before the (async) Stop of turn 1 has run.
    call(monkeypatch, capsys, "user-prompt", {**base, "prompt": "tanya 2", "prompt_id": "p2"})
    call(monkeypatch, capsys, "stop", {**base, "prompt_id": "p1", "last_assistant_message": "j1"})
    call(monkeypatch, capsys, "stop", {**base, "prompt_id": "p2", "last_assistant_message": "j2"})
    assert pairs(ctx) == [("tanya 1", "j1"), ("tanya 2", "j2")]
    assert list((ingatan_home / "pending").iterdir()) == []


def test_without_ids_the_single_file_is_used_as_before(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    project: Path,
    ctx: Context,
    ingatan_home: Path,
) -> None:
    base = {"session_id": SESSION, "cwd": str(project)}
    call(monkeypatch, capsys, "user-prompt", {**base, "prompt": "tanya"})
    assert [p.name for p in (ingatan_home / "pending").iterdir()] == [f"{SESSION}.json"]
    call(monkeypatch, capsys, "stop", {**base, "last_assistant_message": "jawab"})
    assert pairs(ctx) == [("tanya", "jawab")]


def test_stop_with_an_unknown_id_falls_back_to_the_session_file(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    project: Path,
    ctx: Context,
) -> None:
    base = {"session_id": SESSION, "cwd": str(project)}
    call(monkeypatch, capsys, "user-prompt", {**base, "prompt": "tanya"})
    call(monkeypatch, capsys, "stop", {**base, "prompt_id": "lain", "last_assistant_message": "j"})
    assert pairs(ctx) == [("tanya", "j")]


def test_stop_with_an_id_and_no_file_does_nothing(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    project: Path,
    ctx: Context,
) -> None:
    base = {"session_id": SESSION, "cwd": str(project)}
    call(monkeypatch, capsys, "stop", {**base, "prompt_id": "p9", "last_assistant_message": "j"})
    assert pairs(ctx) == []


def test_an_interrupted_turns_older_file_goes_and_a_newer_one_stays(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    project: Path,
    ctx: Context,
    ingatan_home: Path,
) -> None:
    base = {"session_id": SESSION, "cwd": str(project)}
    pending = ingatan_home / "pending"
    grace = hooks.ORPHAN_GRACE_SECONDS
    now = time.time()
    # Age of each file relative to p2, the one whose Stop runs: p0 is beyond the grace
    # period (an interrupted turn), p1 inside it (its Stop may only be slow), p3 is newer.
    ages = {"p0": -(grace + 300), "p1": -(grace - 300), "p2": 0, "p3": 100}
    for name, offset in ages.items():
        call(monkeypatch, capsys, "user-prompt", {**base, "prompt": name, "prompt_id": name})
        stamp = now - 1000 + offset
        os.utime(pending / f"{SESSION}.{name}.json", (stamp, stamp))
    other = pending / "sesi-lain.p1.json"
    other.write_text("{}", encoding="utf-8")
    old = now - 5000
    os.utime(other, (old, old))
    call(monkeypatch, capsys, "stop", {**base, "prompt_id": "p2", "last_assistant_message": "j2"})
    assert pairs(ctx) == [("p2", "j2")]
    assert sorted(p.name for p in pending.iterdir()) == sorted(
        [f"{SESSION}.p1.json", f"{SESSION}.p3.json", other.name]
    )


def test_stops_that_finish_out_of_order_still_capture_both_turns(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    project: Path,
    ctx: Context,
    ingatan_home: Path,
) -> None:
    base = {"session_id": SESSION, "cwd": str(project)}
    call(monkeypatch, capsys, "user-prompt", {**base, "prompt": "tanya 1", "prompt_id": "p1"})
    call(monkeypatch, capsys, "user-prompt", {**base, "prompt": "tanya 2", "prompt_id": "p2"})
    os.utime(
        ingatan_home / "pending" / f"{SESSION}.p1.json",
        (time.time() - 30, time.time() - 30),
    )
    call(monkeypatch, capsys, "stop", {**base, "prompt_id": "p2", "last_assistant_message": "j2"})
    call(monkeypatch, capsys, "stop", {**base, "prompt_id": "p1", "last_assistant_message": "j1"})
    assert pairs(ctx) == [("tanya 2", "j2"), ("tanya 1", "j1")]


@pytest.mark.parametrize(
    "hostile", ["../../evil", "..\\..\\evil", "a/b/c", "....", "x" * 500, "p1.json", "é\x00"]
)
def test_a_hostile_prompt_id_cannot_escape_the_pending_folder(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    project: Path,
    ingatan_home: Path,
    hostile: str,
) -> None:
    base = {"session_id": SESSION, "cwd": str(project)}
    call(monkeypatch, capsys, "user-prompt", {**base, "prompt": "x", "prompt_id": hostile})
    written = [
        p
        for p in ingatan_home.rglob("*")
        if p.is_file() and p.name not in {"projects.json", ".projects.lock"}
    ]
    assert len(written) == 1
    assert written[0].parent == ingatan_home / "pending"
    assert len(written[0].name) < 220
    assert not (ingatan_home.parent / "evil.json").exists()
