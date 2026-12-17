from __future__ import annotations

import io
import json
import os
import sqlite3
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import pytest

from ingatan import db
from ingatan.integrations._deadline import (
    DEFAULT_HOOK_DEADLINE_MS,
    MAX_HOOK_DEADLINE_MS,
    MIN_HOOK_DEADLINE_MS,
    resolve_deadline_ms,
)
from ingatan.integrations.claude_code import hooks
from ingatan.scope import parse_hook_deadline_ms, remember_project_choice, resolve_scope

SESSION = "sess-pr3"


def _make_v18_db(path: Path) -> None:
    """Create a SQLite DB stopped at PRAGMA user_version = 18."""
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), isolation_level=None)
    try:
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode = WAL")
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute("PRAGMA secure_delete = ON")
        migrations_18 = db.load_migrations()[:18]
        applied = db.migrate(conn, migrations=migrations_18)
        assert applied == list(range(1, 19))
        assert conn.execute("PRAGMA user_version").fetchone()[0] == 18
    finally:
        conn.close()


def _user_version(path: Path) -> int:
    conn = sqlite3.connect(str(path))
    try:
        return int(conn.execute("PRAGMA user_version").fetchone()[0])
    finally:
        conn.close()


def _setup_confirmed_project(tmp_path: Path, ingatan_home: Path) -> Path:
    folder = tmp_path / "proyekku"
    folder.mkdir(parents=True, exist_ok=True)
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


def test_borrowed_db_keeps_v18_unmigrated_across_session_start_and_stop(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
    ingatan_home: Path,
) -> None:
    project = _setup_confirmed_project(tmp_path, ingatan_home)
    biz_db = ingatan_home / "tokoku.db"
    glob_db = ingatan_home / "global.db"
    _make_v18_db(biz_db)
    _make_v18_db(glob_db)

    # Seed one valid fact into the v18 business DB so brief produces SessionStart output.
    conn = sqlite3.connect(str(biz_db), isolation_level=None)
    try:
        conn.execute(
            "INSERT INTO facts "
            "(id, text, entities, keywords, tier, agent, kind, category, pinned, "
            "valid_from, source, created_at, text_key) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                "f_v18fact00001",
                "Tokoku buka jam 08:00 WIB setiap hari.",
                '["tokoku"]',
                '["buka"]',
                "business",
                "claude-code",
                "stable",
                "fact",
                1,
                "2026-01-01T00:00:00Z",
                '{"agent": "claude-code", "date": "2026-01-01"}',
                "2026-01-01T00:00:00Z",
                db.fact_text_key("Tokoku buka jam 08:00 WIB setiap hari."),
            ),
        )
    finally:
        conn.close()

    code, out, err = _call_hook(
        monkeypatch,
        capsys,
        "session-start",
        {"session_id": SESSION, "cwd": str(project), "source": "startup"},
    )
    assert (code, err) == (0, "")
    parsed = json.loads(out)
    assert "Tokoku buka jam 08:00 WIB" in parsed["hookSpecificOutput"]["additionalContext"]
    assert _user_version(biz_db) == 18
    assert _user_version(glob_db) == 18

    code, out, err = _call_hook(
        monkeypatch,
        capsys,
        "user-prompt",
        {"session_id": SESSION, "cwd": str(project), "prompt": "Kapan toko buka?"},
    )
    assert (code, out, err) == (0, "", "")

    code, out, err = _call_hook(
        monkeypatch,
        capsys,
        "stop",
        {
            "session_id": SESSION,
            "cwd": str(project),
            "last_assistant_message": "Tokoku buka jam 08:00 WIB.",
        },
    )
    assert (code, out, err) == (0, "", "")
    assert _user_version(biz_db) == 18
    assert _user_version(glob_db) == 18

    check = sqlite3.connect(str(biz_db))
    try:
        rows = check.execute("SELECT user_text, assistant_text FROM episodes").fetchall()
        assert rows == [("Kapan toko buka?", "Tokoku buka jam 08:00 WIB.")]
    finally:
        check.close()


def test_borrowed_db_future_schema_version_fails_open_and_logs(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
    ingatan_home: Path,
) -> None:
    project = _setup_confirmed_project(tmp_path, ingatan_home)
    (ingatan_home / "config.toml").write_text("[hooks]\ninject_recall = true\n", encoding="utf-8")

    # Start with real DBs, then bump PRAGMA user_version to 999.
    db.connect(ingatan_home / "tokoku.db").close()
    db.connect(ingatan_home / "global.db").close()
    conn = sqlite3.connect(str(ingatan_home / "tokoku.db"), isolation_level=None)
    try:
        conn.execute("PRAGMA user_version = 999")
    finally:
        conn.close()

    code, out, err = _call_hook(
        monkeypatch,
        capsys,
        "user-prompt",
        {
            "session_id": SESSION,
            "cwd": str(project),
            "prompt": "Berapa ongkos kirim paket ke kota sebelah hari ini?",
        },
    )
    assert (code, out, err) == (0, "", "")
    log = (ingatan_home / "capture-errors.log").read_text(encoding="utf-8")
    assert "999" in log
    assert "SchemaError" in log

    # Antigravity receives valid noop JSON on SchemaError.
    code, out, err = _call_hook(
        monkeypatch,
        capsys,
        "session-start",
        {"sessionId": SESSION, "workingDirectory": str(project)},
        harness="antigravity",
    )
    assert (code, err) == (0, "")
    assert json.loads(out) == {}


def test_deadline_resolution_clamping_and_invalid_env_fallback(
    tmp_path: Path,
    ingatan_home: Path,
) -> None:
    assert DEFAULT_HOOK_DEADLINE_MS == 1800
    assert MIN_HOOK_DEADLINE_MS == 100
    assert MAX_HOOK_DEADLINE_MS == 10_000

    # Clamping valid positive values.
    assert resolve_deadline_ms(env={"INGATAN_HOOK_DEADLINE_MS": "1"}) == 100
    assert resolve_deadline_ms(env={"INGATAN_HOOK_DEADLINE_MS": "99"}) == 100
    assert resolve_deadline_ms(env={"INGATAN_HOOK_DEADLINE_MS": "100"}) == 100
    assert resolve_deadline_ms(env={"INGATAN_HOOK_DEADLINE_MS": "2500"}) == 2500
    assert resolve_deadline_ms(env={"INGATAN_HOOK_DEADLINE_MS": "10000"}) == 10_000
    assert resolve_deadline_ms(env={"INGATAN_HOOK_DEADLINE_MS": "99999"}) == 10_000

    # Invalid / non-integer / empty / zero / negative fall back to default 1800, NEVER 100.
    for bad in ("abc", "", "   ", "0", "-5", "12.5"):
        assert resolve_deadline_ms(env={"INGATAN_HOOK_DEADLINE_MS": bad}) == 1800
        assert parse_hook_deadline_ms(bad) == 1800

    # Configured value is honored when env is missing or invalid.
    assert resolve_deadline_ms(configured_ms=3200, env={}) == 3200
    assert resolve_deadline_ms(configured_ms=3200, env={"INGATAN_HOOK_DEADLINE_MS": "abc"}) == 3200
    assert resolve_deadline_ms(configured_ms=50, env={}) == 100
    assert resolve_deadline_ms(configured_ms=0, env={}) == 1800

    # Scope parsing from [hooks] deadline_ms and INGATAN_HOOK_DEADLINE_MS.
    project = _setup_confirmed_project(tmp_path, ingatan_home)
    (ingatan_home / "config.toml").write_text("[hooks]\ndeadline_ms = 2400\n", encoding="utf-8")
    scope = resolve_scope(project, env={"INGATAN_HOME": str(ingatan_home)})
    assert scope.hook_deadline_ms == 2400

    scope_bad_env = resolve_scope(
        project,
        env={"INGATAN_HOME": str(ingatan_home), "INGATAN_HOOK_DEADLINE_MS": "-5"},
    )
    assert scope_bad_env.hook_deadline_ms == 2400

    scope_good_env = resolve_scope(
        project,
        env={"INGATAN_HOME": str(ingatan_home), "INGATAN_HOOK_DEADLINE_MS": "50"},
    )
    assert scope_good_env.hook_deadline_ms == 100


def test_subprocess_hook_deadline_exits_zero_with_empty_stdout_and_breadcrumb(
    tmp_path: Path,
    ingatan_home: Path,
) -> None:
    project = _setup_confirmed_project(tmp_path, ingatan_home)
    repo_root = Path(__file__).resolve().parents[2]
    env = dict(os.environ)
    env["INGATAN_HOME"] = str(ingatan_home)
    env["INGATAN_HOOK_DEADLINE_MS"] = "150"
    env["PYTHONPATH"] = str(repo_root / "src")

    script = (
        "import io, json, sys, time; "
        "from ingatan.integrations.claude_code import hooks; "
        "hooks.EVENTS['session-start'] = lambda payload, scope, harness='claude-code': "
        "(time.sleep(1.5), '{\"should_not_appear\": true}')[1]; "
        f"payload = json.dumps({{'session_id': {SESSION!r}, 'cwd': {str(project)!r}}}).encode(); "
        "sys.stdin = io.TextIOWrapper(io.BytesIO(payload), encoding='utf-8'); "
        "raise SystemExit(hooks.run('session-start'))"
    )

    t0 = time.monotonic()
    proc = subprocess.run(
        [sys.executable, "-c", script],
        env=env,
        capture_output=True,
        timeout=5,
        check=False,
    )
    elapsed = time.monotonic() - t0

    assert proc.returncode == 0
    assert proc.stdout == b""
    assert elapsed < 1.1
    log = (ingatan_home / "capture-errors.log").read_text(encoding="utf-8")
    assert "hook-timeout\tsession-start\t150ms" in log


def test_borrowed_db_migrates_brand_new_empty_db_on_first_hook_run(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
    ingatan_home: Path,
) -> None:
    project = _setup_confirmed_project(tmp_path, ingatan_home)
    biz_db = ingatan_home / "tokoku.db"
    glob_db = ingatan_home / "global.db"
    biz_db.touch()
    glob_db.touch()
    assert _user_version(biz_db) == 0
    assert _user_version(glob_db) == 0

    code, out, err = _call_hook(
        monkeypatch,
        capsys,
        "session-start",
        {"session_id": SESSION, "cwd": str(project), "source": "startup"},
    )
    assert (code, err) == (0, "")
    assert json.loads(out)["hookSpecificOutput"]["hookEventName"] == "SessionStart"
    assert _user_version(biz_db) == db.LATEST_VERSION
    assert _user_version(glob_db) == db.LATEST_VERSION

    # Direct db.connect(..., borrowed=True) on an empty file also migrates cleanly.
    empty_db = tmp_path / "empty.db"
    empty_db.touch()
    conn = db.connect(empty_db, borrowed=True)
    try:
        assert conn.execute("PRAGMA user_version").fetchone()[0] == db.LATEST_VERSION
    finally:
        conn.close()
