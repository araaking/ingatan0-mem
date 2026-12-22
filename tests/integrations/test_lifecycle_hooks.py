"""The wired lifecycle hooks: receipts, checkpoints, subagent brief, failure recall."""

from __future__ import annotations

import io
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from ingatan import episodes, facts
from ingatan.integrations._hooks import normalize_hook_payload
from ingatan.integrations.antigravity.status import inspect_status as inspect_antigravity
from ingatan.integrations.claude_code import hooks, install
from ingatan.integrations.claude_code.status import inspect_capture_health
from ingatan.integrations.codex import install as codex_install
from ingatan.integrations.codex.status import inspect_status as inspect_codex
from ingatan.redact import MARKER
from ingatan.scope import Context, open_context, remember_project_choice, resolve_scope

SESSION = "sess-life"
SECRET = "sk-Ab12Cd34Ef56Gh78Ij90Kl12Mn34"
ERROR = "Exit code 1\nTraceback\nConnectionError: spreadsheet quota exceeded in sync_report.py"
FIX = "If sync_report.py reports a spreadsheet quota error, wait a minute and rerun in batches."


@pytest.fixture
def project(tmp_path: Path, ingatan_home: Path) -> Path:
    folder = tmp_path / "proyekku"
    folder.mkdir()
    cfg = folder / ".ingatan.toml"
    cfg.write_text('business = "tokoku"\nagent = "claude-code"\n', encoding="utf-8")
    ingatan_home.mkdir(parents=True, exist_ok=True)
    remember_project_choice(ingatan_home, cfg, business="tokoku", agent="claude-code")
    return folder


@pytest.fixture
def store(project: Path) -> Any:
    ctx = open_context(resolve_scope(project))
    yield ctx
    ctx.close()


def _hook(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    project: Path,
    event: str,
    **payload: Any,
) -> str:
    body = {"session_id": SESSION, "cwd": str(project), **payload}
    raw = io.BytesIO(json.dumps(body).encode("utf-8"))
    monkeypatch.setattr(sys, "stdin", io.TextIOWrapper(raw, encoding="utf-8"))
    assert hooks.run(event) == 0
    return capsys.readouterr().out


def _context(out: str) -> str:
    return json.loads(out)["hookSpecificOutput"]["additionalContext"] if out else ""


def _bash(command: str) -> dict[str, Any]:
    return {"tool_name": "Bash", "tool_input": {"command": command}}


def _ok(command: str) -> dict[str, Any]:
    return {**_bash(command), "tool_response": {"stdout": "ok", "stderr": "warning: slow"}}


def test_stderr_alone_is_not_a_failure() -> None:
    assert normalize_hook_payload(_ok("pytest")).tool_exit_code == 0
    failed = normalize_hook_payload({**_bash("pytest"), "error": "Exit code 2\nboom"})
    assert (failed.tool_exit_code, failed.tool_error.startswith("Exit code 2")) == (2, True)
    unknown = normalize_hook_payload({**_bash("pytest"), "tool_response": {"stdout": "x"}}, "codex")
    assert unknown.tool_exit_code is None
    agy = normalize_hook_payload(
        {
            "toolCall": {"name": "run_command", "args": {"CommandLine": "pytest"}},
            "result": "Command exited with code 3.\nboom",
            "error": "",
        },
        "antigravity",
    )
    assert (agy.tool_name, agy.tool_command, agy.tool_exit_code) == ("run_command", "pytest", 3)


def test_a_failed_call_keeps_the_redacted_end_of_its_error(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    project: Path,
    store: Context,
) -> None:
    error = f"Exit code 1\n{'noise ' * 200}\n<private>hidden-zone</private> token={SECRET}\nLAST"
    _hook(
        monkeypatch,
        capsys,
        project,
        "PostToolUseFailure",
        **_bash("python x.py"),
        error=error,
    )
    _hook(
        monkeypatch,
        capsys,
        project,
        "post-tool-use-failure",
        **_bash("pytest"),
        error="Exit code 1",
        is_interrupt=True,
    )
    [row] = store.business.execute("SELECT actor_role, receipt FROM episodes").fetchall()
    assert row["actor_role"] == "tool_error"
    stored = json.loads(row["receipt"])["error"]
    assert stored.endswith("LAST") and MARKER in stored and len(stored) <= 160
    assert SECRET not in row["receipt"] and "hidden-zone" not in row["receipt"]


def test_receipts_do_not_push_turns_out_or_get_offered(
    monkeypatch: pytest.MonkeyPatch, store: Context
) -> None:
    monkeypatch.setattr(episodes, "MAX_PENDING_EPISODES", 3)
    monkeypatch.setattr(episodes, "MAX_PENDING_RECEIPTS", 3)
    monkeypatch.setattr(episodes, "PRUNE_SLACK", 1)
    for n in range(3):
        episodes.record(store, f"pertanyaan {n}", "jawaban")
    for n in range(8):
        episodes.capture_receipt(store, command=f"pytest t{n}.py", exit_code=1)
    roles = [r[0] for r in store.business.execute("SELECT actor_role FROM episodes").fetchall()]
    assert roles.count("user") == 3
    assert roles.count("tool_error") <= 3
    assert [e.actor_role for e in episodes.offer(store, limit=10)] == ["user"] * 3
    assert all(e.actor_role == "user" for e in episodes.pending(store, 10))


def test_a_turn_saved_before_compaction_is_completed_by_stop(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    project: Path,
    store: Context,
) -> None:
    _hook(monkeypatch, capsys, project, "user-prompt", prompt="Rapikan laporan toko-a.")
    assert _hook(monkeypatch, capsys, project, "PreCompact", trigger="auto") == ""
    assert _hook(monkeypatch, capsys, project, "PreCompact", trigger="auto") == ""
    _hook(monkeypatch, capsys, project, "stop", last_assistant_message="Sudah rapi.")
    # A compaction between turns has nothing left to save.
    _hook(monkeypatch, capsys, project, "PreCompact", trigger="manual")
    rows = store.business.execute("SELECT user_text, assistant_text FROM episodes").fetchall()
    assert [tuple(r) for r in rows] == [("Rapikan laporan toko-a.", "Sudah rapi.")]


def test_a_forgotten_checkpoint_stays_gone(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    project: Path,
    store: Context,
) -> None:
    _hook(monkeypatch, capsys, project, "user-prompt", prompt="Catatan sementara toko-b.")
    _hook(monkeypatch, capsys, project, "PreCompact")
    [row] = store.business.execute("SELECT id FROM episodes").fetchall()
    episodes.forget(store, row["id"])
    _hook(monkeypatch, capsys, project, "stop", last_assistant_message="Selesai.")
    assert store.business.execute("SELECT count(*) FROM episodes").fetchone()[0] == 0


@pytest.mark.parametrize("source", ["compact", "clear"])
def test_session_start_after_compaction_restarts_the_served_ledger(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    project: Path,
    store: Context,
    source: str,
) -> None:
    shown = facts.remember(store, "Tokoku menutup buku tiap Jumat.", tier="business").fact_id
    scope = resolve_scope(project)
    hooks._save_served(scope, SESSION, ["f_gone00000000"])  # pyright: ignore[reportPrivateUsage]
    _hook(monkeypatch, capsys, project, "session-start", source=source)
    assert hooks._load_served(scope, SESSION) == [shown]  # pyright: ignore[reportPrivateUsage]


def test_subagent_gets_rules_and_pins_only_and_counts_nothing(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    project: Path,
    store: Context,
) -> None:
    facts.remember(store, "Selalu jalankan lint sebelum commit.", category="rule")
    facts.remember(store, "Toko buka jam delapan.")
    for n in range(60):
        facts.remember(store, f"Aturan cabang {n}: " + "rinci " * 40, category="procedure")
    episodes.record(store, "halo", "hai")
    out = _hook(monkeypatch, capsys, project, "SubagentStart", agent_type="Explore", agent_id="a1")
    assert json.loads(out)["hookSpecificOutput"]["hookEventName"] == "SubagentStart"
    text = _context(out)
    assert len(text) <= hooks.SUBAGENT_MAX_CHARS
    assert "Aturan cabang" in text and "Toko buka" not in text and "halo" not in text
    row = store.business.execute("SELECT max(use_count), max(last_used) FROM facts").fetchone()
    assert tuple(row) == (0, None)
    assert store.business.execute("SELECT offered FROM episodes").fetchone()[0] == 0
    assert _hook(monkeypatch, capsys, project, "subagent-start", agent_type="fork") == ""
    monkeypatch.setenv("INGATAN_SUBAGENT_BRIEF", "0")
    assert _hook(monkeypatch, capsys, project, "subagent-start") == ""


def _fail(
    mp: Any, cap: Any, project: Path, command: str = "python sync_report.py", error: str = ERROR
) -> str:
    out = _hook(mp, cap, project, "post-tool-use-failure", **_bash(command), error=error)
    return _context(out)


def test_third_failure_recalls_the_fix_once(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    project: Path,
    store: Context,
    ingatan_home: Path,
) -> None:
    fid = facts.remember(store, FIX, category="procedure").fact_id
    facts.remember(store, "Toko buka jam delapan.")
    args = (monkeypatch, capsys, project)
    assert _fail(*args) == ""
    assert _fail(*args) == ""
    third = _fail(*args)
    assert fid is not None and fid in third and "jam delapan" not in third
    window = (ingatan_home / "pending" / f"{SESSION}.failures").read_text(encoding="utf-8")
    assert "sync_report" not in window and "quota" not in window
    # Already served: the next burst does not repeat it.
    assert [_fail(*args) for _ in range(3)] == ["", "", ""]


def test_success_of_the_command_or_spread_out_failures_do_not_trigger(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    project: Path,
    store: Context,
) -> None:
    facts.remember(store, FIX, category="procedure")
    args = (monkeypatch, capsys, project)
    _fail(*args)
    _fail(*args)
    _hook(*args, "post-tool-use", **_ok("python sync_report.py"))
    assert _fail(*args) == ""
    for _ in range(3):  # five other calls between two failures
        for _ in range(5):
            _hook(*args, "post-tool-use", **_ok("ls"))
        assert _fail(*args) == ""
    monkeypatch.setenv("INGATAN_FAILURE_RECALL", "0")
    assert [_fail(*args) for _ in range(4)] == [""] * 4


def test_unrelated_error_recalls_nothing(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    project: Path,
    store: Context,
) -> None:
    facts.remember(store, FIX, category="procedure")
    args = (monkeypatch, capsys, project)
    out = [
        _fail(*args, command="npm run build", error="Exit code 1\nCannot find module 'express'")
        for _ in range(3)
    ]
    assert out == ["", "", ""]


@pytest.mark.parametrize(
    ("event", "extra"),
    [
        ("post-tool-use", _ok("ls -la")),
        ("post-tool-use-failure", {**_bash("pytest"), "error": ERROR}),
    ],
)
def test_one_call_does_not_import_search(
    project: Path, ingatan_home: Path, event: str, extra: dict[str, Any]
) -> None:
    code = (
        "import sys; from ingatan.integrations.claude_code import hooks; "
        f"hooks.run({event!r}); "
        "assert 'ingatan.search' not in sys.modules"
    )
    body = json.dumps({"session_id": SESSION, "cwd": str(project), **extra})
    done = subprocess.run(
        [sys.executable, "-c", code], input=body.encode(), capture_output=True, timeout=30
    )
    assert done.returncode == 0, done.stderr


def test_rerunning_setup_adds_only_the_missing_events(tmp_path: Path, ingatan_home: Path) -> None:
    settings = tmp_path / ".claude" / "settings.json"
    settings.parent.mkdir()
    old = {e: [install.HOOK_ENTRIES[e]] for e in ("SessionStart", "UserPromptSubmit", "Stop")}
    old["PostToolUse"] = [{"matcher": "Edit", "hooks": [{"type": "command", "command": "fmt"}]}]
    settings.write_text(json.dumps({"hooks": old}), encoding="utf-8")
    before = inspect_capture_health(
        None, ingatan_home, project_dir=tmp_path, user_home=tmp_path / "h"
    )
    assert any("PostToolUseFailure" in w and "hooks install" in w for w in before.warnings)
    change = install.hooks_change(settings)
    assert change is not None
    install.write_change(change)
    after = json.loads(settings.read_text(encoding="utf-8"))["hooks"]
    assert set(after) == set(install.HOOK_ENTRIES)
    assert after["PostToolUse"][0] == old["PostToolUse"][0]
    assert after["Stop"] == old["Stop"]
    health = inspect_capture_health(
        None, ingatan_home, project_dir=tmp_path, user_home=tmp_path / "h"
    )
    assert not any("No Ingatan hook" in w for w in health.warnings)


def test_codex_upgrade_and_status(tmp_path: Path) -> None:
    hooks_file = tmp_path / ".codex" / "hooks.json"
    hooks_file.parent.mkdir()
    old = {
        event: [{"hooks": [{"type": "command", "command": f"ingatan hook {event}"}]}]
        for event in ("SessionStart", "UserPromptSubmit", "Stop")
    }
    hooks_file.write_text(json.dumps({"hooks": old}), encoding="utf-8")
    status = inspect_codex(tmp_path, env={})
    assert status.hooks_installed and any("PreCompact" in w for w in status.warnings)
    change = codex_install.hooks_json_change(tmp_path, env={})
    assert change is not None
    after = json.loads(change.after)["hooks"]
    assert set(after) == set(codex_install.HOOK_EVENTS)
    assert after["PostToolUse"][0]["matcher"] == codex_install.HOOK_EVENTS["PostToolUse"][1]
    assert after["Stop"] == old["Stop"]


def test_antigravity_status_names_a_missing_event(tmp_path: Path) -> None:
    plugin = tmp_path / ".gemini" / "config" / "plugins" / "ingatan"
    plugin.mkdir(parents=True)
    (plugin / "hooks.json").write_text('{"ingatan-memory": {"Stop": []}}', encoding="utf-8")
    assert any("PostToolUse" in w for w in inspect_antigravity(tmp_path).warnings)


@pytest.mark.parametrize(
    ("command", "key"),
    [
        ("pytest -q tests", "pytest"),
        ("cd /tmp/x && TZ=UTC npm run build", "npm run"),
        ("python -m pytest", "python pytest"),
    ],
)
def test_command_key(command: str, key: str) -> None:
    assert hooks._command_key(command) == key  # pyright: ignore[reportPrivateUsage]
