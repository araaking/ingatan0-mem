"""Prompts that no Stop saved, the usage reminder, and facts shown before an edit."""

from __future__ import annotations

import io
import json
import os
import sqlite3
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from ingatan import episodes, facts
from ingatan.db._filenames import file_mentions, names_file
from ingatan.integrations import _rescue
from ingatan.integrations.claude_code import hooks, install
from ingatan.integrations.claude_code.status import inspect_capture_health
from ingatan.integrations.codex import install as codex_install
from ingatan.scope import Context, Scope, open_context

SESSION = "sess-rescue"


@pytest.fixture
def scope(ingatan_home: Path) -> Scope:
    return Scope(business="tokoku", agent="claude-code", home=ingatan_home)


@pytest.fixture
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    folder = tmp_path / "proyek"
    folder.mkdir()
    (folder / ".ingatan.toml").write_text(
        'business = "tokoku"\nagent = "claude-code"\n', encoding="utf-8"
    )
    monkeypatch.setenv("INGATAN_BUSINESS", "tokoku")
    monkeypatch.setenv("INGATAN_AGENT", "claude-code")
    return folder


@pytest.fixture
def ctx(scope: Scope) -> Iterator[Context]:
    opened = open_context(scope)
    yield opened
    opened.close()


class Harness:
    def __init__(
        self,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
        project: Path,
        home: Path,
    ) -> None:
        self.monkeypatch, self.capsys, self.project = monkeypatch, capsys, project
        self.pending = home / "pending"

    def __call__(self, event: str, session: str = SESSION, **payload: Any) -> str:
        body = {"session_id": session, "cwd": str(self.project), **payload}
        stdin = io.TextIOWrapper(io.BytesIO(json.dumps(body).encode()), encoding="utf-8")
        self.monkeypatch.setattr("sys.stdin", stdin)
        assert hooks.run(event) == 0
        out = self.capsys.readouterr().out
        return json.loads(out)["hookSpecificOutput"]["additionalContext"] if out else ""

    def age(self, *paths: Path, seconds: float = 7200) -> None:
        then = time.time() - seconds
        for path in [*self.pending.glob("*"), *paths]:
            os.utime(path, (then, then))


@pytest.fixture
def hook(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    project: Path,
    ingatan_home: Path,
) -> Harness:
    return Harness(monkeypatch, capsys, project, ingatan_home)


def rows(ctx: Context) -> list[tuple[str, str, str]]:
    return [
        (r["agent"], r["user_text"], r["assistant_text"])
        for r in ctx.business.execute("SELECT * FROM episodes ORDER BY id")
    ]


def transcript(path: Path, *turns: tuple[str, str]) -> Path:
    lines: list[dict[str, Any]] = []
    for prompt, reply in turns:
        lines.append({"type": "user", "message": {"content": prompt}})
        lines.append(
            {"type": "assistant", "message": {"content": [{"type": "text", "text": reply}]}}
        )
    path.write_text("".join(json.dumps(x) + "\n" for x in lines), encoding="utf-8")
    return path


# ---- rescue -----------------------------------------------------------------------------


def test_a_crashed_session_is_saved_with_its_reply_once(
    hook: Harness, ctx: Context, tmp_path: Path, ingatan_home: Path
) -> None:
    log = transcript(tmp_path / "t.jsonl", ("tanya stok", "jawab stok"), ("lain", "bukan ini"))
    hook("user-prompt", prompt="tanya stok", prompt_id="p1", transcript_path=str(log))
    hook("session-start", session="sess-other", source="startup")
    assert rows(ctx) == []  # the session may still be running
    hook.age(log)
    assert inspect_capture_health(None, ingatan_home).warnings

    hook("session-start", session="sess-other", source="startup")
    hook("session-start", session="sess-third", source="startup")

    assert rows(ctx) == [("claude-code", "tanya stok", "jawab stok")]
    health = inspect_capture_health(None, ingatan_home)
    assert health.pending_prompt_files == 0


def test_a_late_stop_completes_the_rescued_episode(hook: Harness, ctx: Context) -> None:
    hook("user-prompt", prompt="tanya lama", prompt_id="p1")
    hook.age()
    hook("session-start", session="sess-other", source="startup")
    assert rows(ctx) == [("claude-code", "tanya lama", _rescue.NO_REPLY)]

    hook("stop", prompt_id="p1", last_assistant_message="akhirnya")

    assert rows(ctx) == [("claude-code", "tanya lama", "akhirnya")]
    assert not list(hook.pending.glob("*.rescued"))


def test_a_stop_that_cannot_write_keeps_prompt_and_reply(
    hook: Harness, ctx: Context, monkeypatch: pytest.MonkeyPatch
) -> None:
    hook("user-prompt", prompt="tanya", prompt_id="p1")
    real = episodes.record

    def locked(*args: Any, **kwargs: Any) -> int:
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(episodes, "record", locked)
    hook("stop", prompt_id="p1", last_assistant_message="jawab token=abc123456789")
    monkeypatch.setattr(episodes, "record", real)
    [kept] = hook.pending.glob("*.claimed")
    assert "abc123456789" not in kept.read_text(encoding="utf-8")
    hook.age(seconds=120)

    hook("stop", session="sess-other")

    assert rows(ctx) == [("claude-code", "tanya", "jawab token=[redacted]")]
    assert not list(hook.pending.glob("*.claimed"))


def test_the_original_agent_keeps_the_turn(
    hook: Harness, ctx: Context, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("INGATAN_AGENT", "codex")
    hook("user-prompt", prompt="punya codex")
    hook.age()
    monkeypatch.setenv("INGATAN_AGENT", "claude-code")
    hook("session-start", session="sess-other", source="startup")
    assert [r[0] for r in rows(ctx)] == ["codex"]


def test_another_business_leaves_the_file_alone(
    hook: Harness, monkeypatch: pytest.MonkeyPatch, project: Path
) -> None:
    hook("user-prompt", prompt="rahasia toko a")
    hook.age()
    monkeypatch.setenv("INGATAN_BUSINESS", "toko-b")
    hook("session-start", session="sess-other", source="startup")
    assert len(list(hook.pending.glob("*.json"))) == 1


def test_a_turn_already_saved_is_not_saved_again(hook: Harness, ctx: Context) -> None:
    hook("user-prompt", prompt="sekali saja", prompt_id="p1")
    [waiting] = hook.pending.glob("*.json")
    episodes.record(ctx, "sekali saja", "sudah", session=SESSION)
    hook.age()
    hook("session-start", session="sess-other", source="startup")
    assert rows(ctx) == [("claude-code", "sekali saja", "sudah")]
    assert not waiting.exists()


def test_a_private_prompt_and_its_reply_stay_unsaved(
    hook: Harness, ctx: Context, tmp_path: Path
) -> None:
    log = transcript(tmp_path / "t.jsonl", ("<private>pin</private>", "jawaban rahasia"))
    hook("user-prompt", prompt="<private>pin</private>", transcript_path=str(log))
    hook("stop", last_assistant_message="jawaban rahasia")
    hook.age(log)
    hook("session-start", session="sess-other", source="startup")
    assert rows(ctx) == []


def test_a_private_prompt_does_not_pair_with_an_earlier_one(hook: Harness, ctx: Context) -> None:
    hook("user-prompt", prompt="terputus", prompt_id="p1")
    hook("user-prompt", prompt="<private>pin</private>", prompt_id="p2")
    hook("pre-compact", prompt_id="p2", last_assistant_message="jawaban rahasia")
    hook("stop", prompt_id="p2", last_assistant_message="jawaban rahasia")
    assert rows(ctx) == []
    hook.age(seconds=120)
    hook("stop", session="sess-other")
    assert rows(ctx) == [("claude-code", "terputus", _rescue.NO_REPLY)]


def test_a_file_of_an_older_version(hook: Harness, ctx: Context) -> None:
    hook.pending.mkdir(parents=True, exist_ok=True)
    body = json.dumps({"prompt": "format lama", "ts": "2026-01-01T00:00:00Z"})
    (hook.pending / "sess-old.json").write_text(body, encoding="utf-8")
    (hook.pending / "sess-unknown.json").write_text(body, encoding="utf-8")
    episodes.record(ctx, "sebelumnya", "ya", session="sess-old")
    hook.age()

    hook("session-start", session="sess-other", source="startup")

    assert ("claude-code", "format lama", _rescue.NO_REPLY) in rows(ctx)
    assert [p.name for p in hook.pending.glob("*.json")] == ["sess-unknown.json"]


def test_rescue_is_bounded(hook: Harness, ctx: Context) -> None:
    for number in range(_rescue.MAX_FILES + 2):
        hook("user-prompt", session=f"sess-{number}", prompt=f"tanya {number}")
    hook.age()
    hook("session-start", session="sess-other", source="startup")
    assert 0 < len(rows(ctx)) <= _rescue.MAX_FILES


def test_forget_removes_a_waiting_turn(hook: Harness, ctx: Context) -> None:
    text = "Sandi gudang tokoku ada di laci kiri"
    fact = facts.remember(ctx, text).fact_id
    assert fact
    hook("user-prompt", prompt=f"catatan: {text}, ya")
    facts.forget(ctx, fact, by_user=True)
    assert not list(hook.pending.glob("*.json"))


# ---- usage reminder ---------------------------------------------------------------------


def test_reminder_twice_at_most_and_never_after_use(
    hook: Harness, ctx: Context, monkeypatch: pytest.MonkeyPatch, ingatan_home: Path
) -> None:
    (ingatan_home / "config.toml").write_text("[hooks]\nusage_reminder = true\n", "utf-8")
    facts.remember(ctx, "Kurir tokoku memakai layanan reguler")
    seen = [bool(hook("user-prompt", prompt=f"tugas {n}")) for n in range(1, 40)]
    assert [n for n, shown in enumerate(seen, 1) if shown] == [8, 24]

    hook("post-tool-use", session="s2", tool_name="mcp__ingatan__recall", tool_response={})
    assert not any(hook("user-prompt", session="s2", prompt=f"t {n}") for n in range(30))


def test_reminder_is_off_by_default_and_silent_on_an_empty_store(
    hook: Harness, ingatan_home: Path
) -> None:
    assert not any(hook("user-prompt", prompt=f"tugas {n}") for n in range(30))
    (ingatan_home / "config.toml").write_text("[hooks]\nusage_reminder = true\n", "utf-8")
    assert not any(hook("user-prompt", session="s2", prompt=f"t {n}") for n in range(30))


# ---- facts about the edited file --------------------------------------------------------


@pytest.mark.parametrize(
    ("mention", "path", "expected"),
    [
        ("sync_report.py", "/p/src/sync_report.py", True),
        ("sync_report.py", "/p/src/old_sync_report.py", False),
        ("api/client.py", "/p/api/client.py", True),
        ("api/client.py", "/p/web/client.py", False),
        ("index.ts", "/p/web/index.ts", False),
        ("web/index.ts", "/p/web/index.ts", True),
        ("__init__.py", "/p/a/__init__.py", False),
        ("config.json", "/p/config.json", False),
    ],
)
def test_names_file(mention: str, path: str, expected: bool) -> None:
    assert names_file(mention, path) is expected


def test_file_mentions_ignore_sentence_ends() -> None:
    text = "Ubah src/sync_report.py. Lalu `data.csv`, versi 1.5 tidak."
    assert file_mentions(text) == ["src/sync_report.py", "data.csv"]


def test_facts_shown_before_an_edit(
    hook: Harness, ctx: Context, monkeypatch: pytest.MonkeyPatch
) -> None:
    facts.remember(ctx, "Sebelum mengubah sync_report.py jalankan uji stok", category="rule")
    facts.remember(ctx, "Kolom sync_report.py memakai tanggal lokal")
    facts.remember(ctx, "Keluaran sync_report.py dikirim tiap Senin pagi")
    facts.remember(ctx, "Halaman utama ada di index.ts")

    def edit(tool: str, path: str, **extra: Any) -> str:
        key = "notebook_path" if tool == "NotebookEdit" else "file_path"
        return hook("pre-tool-use", tool_name=tool, tool_input={key: path}, **extra)

    assert edit("Edit", "/p/sync_report.py") == ""  # off by default
    monkeypatch.setenv("INGATAN_FILE_RECALL", "1")
    first = edit("Edit", "/p/sync_report.py")
    assert first.count("- [f_") == 2 and "uji stok" in first.splitlines()[2]
    second = edit("Write", "/p/sync_report.py")
    assert second.count("- [f_") == 1
    assert edit("MultiEdit", "/p/sync_report.py") == ""
    assert edit("Edit", "/p/web/index.ts") == ""
    patch = "*** Begin Patch\n*** Update File: sync_report.py\n*** End Patch"
    assert hook(
        "pre-tool-use", session="s2", tool_name="apply_patch", tool_input={"command": patch}
    )


# ---- installers -------------------------------------------------------------------------


def test_hooks_of_features_that_are_off_are_not_installed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = tmp_path / "settings.json"

    def install_claude() -> dict[str, Any]:
        change = install.hooks_change(settings)
        assert change is not None
        settings.write_text(change.after, encoding="utf-8")
        return json.loads(change.after)["hooks"]

    def install_codex(env: dict[str, str]) -> dict[str, Any]:
        change = codex_install.hooks_json_change(tmp_path, env=env)
        assert change is not None
        path = codex_install.codex_home(tmp_path, env) / "hooks.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(change.after, encoding="utf-8")
        return json.loads(change.after)["hooks"]

    plain = install_claude()
    assert plain["PostToolUse"][0]["matcher"] == "Bash|PowerShell"
    assert "PreToolUse" not in plain
    assert install.hooks_change(settings) is None  # nothing left to do while they are off
    assert install_codex({})["PostToolUse"][0]["matcher"] == "Bash"

    monkeypatch.setenv("INGATAN_USAGE_REMINDER", "1")
    monkeypatch.setenv("INGATAN_FILE_RECALL", "1")
    on = install_claude()
    assert "mcp__ingatan__.*" in on["PostToolUse"][0]["matcher"]
    assert len(on["PostToolUse"]) == 1 and "PreToolUse" in on
    codex = install_codex({"INGATAN_USAGE_REMINDER": "1", "INGATAN_FILE_RECALL": "1"})
    assert codex["PostToolUse"][0]["matcher"] == "Bash|mcp__ingatan__.*"
    assert len(codex["PostToolUse"]) == 1 and "PreToolUse" in codex
