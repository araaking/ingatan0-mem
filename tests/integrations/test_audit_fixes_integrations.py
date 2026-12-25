"""Regression tests for multi-harness integration security and bug fixes."""

from __future__ import annotations

import json
import os
import stat
import sys
from pathlib import Path

import pytest

from ingatan.integrations import _shared, status
from ingatan.integrations.antigravity import status as agy_status
from ingatan.integrations.antigravity import templates as agy_templates
from ingatan.integrations.claude_code import install as cc_install
from ingatan.integrations.claude_code import status as cc_status
from ingatan.integrations.codex import install as codex_install
from ingatan.integrations.hermes import IngatanProvider
from ingatan.integrations.hermes.install import mcp_block
from ingatan.integrations.opencode.plugin_ts import render_opencode_plugin
from ingatan.integrations.pi.extension_ts import render_pi_extension

posix_only = pytest.mark.skipif(sys.platform == "win32", reason="POSIX file modes")


def test_ts_plugins_neutralize_context_tags_before_wrapping() -> None:
    oc = render_opencode_plugin("ingatan", {"INGATAN_AGENT": "opencode"})
    pi = render_pi_extension("ingatan", {"INGATAN_AGENT": "pi"})
    for src in (oc, pi):
        assert "neutralizeContextTags" in src
        assert r"/<\s*\/?\s*ingatan-context\s*>/gi" in src
        wrapped = r"`<ingatan-context>\n${neutralizeContextTags(brief)}\n</ingatan-context>`"
        assert src.count("</ingatan-context>") == src.count(wrapped) == 1


def test_opencode_plugin_guards_async_race_and_bounds_collections() -> None:
    src = render_opencode_plugin("ingatan", {"INGATAN_AGENT": "opencode"})
    assert "briefCache" not in src
    assert "briefPromises" in src
    assert "setBounded" in src and "addBounded" in src
    transform = src.split('"experimental.chat.system.transform"', 1)[1].split("event:", 1)[0]
    # Two requests at once share one fetch; each adds the brief to its own system prompt
    # (behaviour: test_typescript_plugins.py).
    assert "injectedSessions" not in src
    assert transform.index("await fetchBrief(") < transform.index("output.system.push(")
    idle = src.split('kind === "session.idle"', 1)[1]
    assert "assistantMessageIds.delete(msgId)" in idle


def test_windows_shell_command_quotes_metacharacters_and_args() -> None:
    cmd = _shared.shell_command(
        r"C:\Tools\R&D\ingatan.exe",
        "hook",
        "--agent",
        "a&b",
        "arg with space",
        'quote"here',
        is_windows=True,
    )
    assert cmd.startswith(r'"C:\Tools\R&D\ingatan.exe" hook --agent "a&b" "arg with space"')
    assert r'"quote\"here"' in cmd
    # Plain safe tokens stay unquoted.
    plain = _shared.shell_command("ingatan", "hook", "--harness", "codex", "stop", is_windows=True)
    assert plain == "ingatan hook --harness codex stop"
    # Antigravity and Codex reuse the shared helper.
    assert agy_templates._shell_command is _shared.shell_command  # pyright: ignore[reportPrivateUsage]
    assert codex_install._shell_command is _shared.shell_command  # pyright: ignore[reportPrivateUsage]


def test_status_honors_hermes_home_env_and_ignores_comments(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_home = tmp_path / "home"
    fake_home.mkdir()
    hermes_dir = tmp_path / "custom-hermes"
    hermes_dir.mkdir()
    cfg = hermes_dir / "config.yaml"
    cfg.write_text("# ingatan comment only\nmodel: test\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(hermes_dir))

    st1 = {s.name: s for s in status.inspect_all_integrations(home_dir=fake_home)}
    assert st1["hermes"].detected is True
    assert st1["hermes"].configured is False

    cfg.write_text("mcp_servers:\n  ingatan:\n    enabled: true\n", encoding="utf-8")
    st2 = {s.name: s for s in status.inspect_all_integrations(home_dir=fake_home)}
    assert st2["hermes"].configured is True


@posix_only
def test_status_handles_unreadable_config_and_gemini_md_without_crashing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    geteuid = getattr(os, "geteuid", None)
    if callable(geteuid) and geteuid() == 0:
        pytest.skip("root bypasses chmod 0o000")
    fake_home = tmp_path / "home"
    gemini_md = fake_home / ".gemini" / "GEMINI.md"
    gemini_md.parent.mkdir(parents=True)
    gemini_md.write_text("<!-- ingatan:start -->\n<!-- ingatan:end -->\n", encoding="utf-8")
    gemini_md.chmod(0o000)

    hermes_cfg = fake_home / ".hermes" / "config.yaml"
    hermes_cfg.parent.mkdir(parents=True)
    hermes_cfg.write_text("ingatan: true\n", encoding="utf-8")
    hermes_cfg.chmod(0o000)

    claude_json = fake_home / ".claude.json"
    claude_json.write_text("{broken json", encoding="utf-8")

    monkeypatch.delenv("HERMES_HOME", raising=False)
    try:
        agy = agy_status.inspect_status(fake_home)
        assert agy.gemini_md_configured is False
        assert any("GEMINI.md" in w for w in agy.warnings)

        all_st = {s.name: s for s in status.inspect_all_integrations(home_dir=fake_home)}
        assert all_st["hermes"].configured is False
        assert any("config.yaml" in w for w in all_st["hermes"].warnings)
        assert any(".claude.json" in w for w in all_st["claude-code"].warnings)
    finally:
        gemini_md.chmod(0o600)
        hermes_cfg.chmod(0o600)


def test_runs_stop_hook_handles_non_list_args_and_reordered_flags() -> None:
    # Malformed non-list args must not raise TypeError.
    assert cc_install._runs_stop_hook({"command": "ingatan hook stop", "args": 123}) is True  # pyright: ignore[reportPrivateUsage]
    assert cc_install._runs_stop_hook({"command": "ingatan", "args": True}) is False  # pyright: ignore[reportPrivateUsage]
    # Flags placed before `stop` still match.
    assert (
        cc_install._runs_stop_hook(  # pyright: ignore[reportPrivateUsage]
            {
                "command": "/usr/local/bin/ingatan",
                "args": ["hook", "--harness", "claude-code", "stop"],
            }
        )
        is True
    )


def test_global_hooks_migration_note_ignores_other_async_hooks(tmp_path: Path) -> None:
    settings = tmp_path / ".claude" / "settings.json"
    settings.parent.mkdir(parents=True)
    ss_handler = {"type": "command", "command": "ingatan", "args": ["hook", "session-start"]}
    up_handler = {"type": "command", "command": "ingatan", "args": ["hook", "user-prompt"]}
    stop_handler = {
        "type": "command",
        "command": "ingatan",
        "args": ["hook", "stop"],
        "async": True,
    }
    settings.write_text(
        json.dumps(
            {
                "hooks": {
                    "SessionStart": [{"hooks": [ss_handler]}],
                    "UserPromptSubmit": [{"hooks": [up_handler]}],
                    "Stop": [
                        {
                            "hooks": [
                                stop_handler,
                                {"type": "command", "command": "other-tool", "async": True},
                            ]
                        }
                    ],
                }
            },
            separators=(",", ":"),
        ),
        encoding="utf-8",
    )
    change = cc_install.global_hooks_change(tmp_path)
    assert change is not None
    assert "background" in change.note
    parsed = json.loads(change.after)
    stop_handlers = parsed["hooks"]["Stop"][0]["hooks"]
    assert "async" not in stop_handlers[0]
    assert stop_handlers[1]["async"] is True


def test_capture_health_skips_path_warning_for_existing_absolute_hook_command(
    tmp_path: Path, ingatan_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_bin = tmp_path / "bin" / "ingatan"
    fake_bin.parent.mkdir(parents=True)
    fake_bin.write_text("#!/bin/sh\n", encoding="utf-8")
    fake_home = tmp_path / "user-home"
    settings = fake_home / ".claude" / "settings.json"
    settings.parent.mkdir(parents=True)
    cmd_str = str(fake_bin)
    ss_h = {"type": "command", "command": cmd_str, "args": ["hook", "session-start"]}
    up_h = {"type": "command", "command": cmd_str, "args": ["hook", "user-prompt"]}
    st_h = {"type": "command", "command": cmd_str, "args": ["hook", "stop"]}
    settings.write_text(
        json.dumps(
            {
                "hooks": {
                    "SessionStart": [{"hooks": [ss_h]}],
                    "UserPromptSubmit": [{"hooks": [up_h]}],
                    "Stop": [{"hooks": [st_h]}],
                }
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(cc_status.shutil, "which", lambda _name: None)
    health = cc_status.inspect_capture_health(
        None, ingatan_home, project_dir=tmp_path / "empty-proj", user_home=fake_home
    )
    assert not any("PATH" in w for w in health.warnings)


def test_hermes_save_config_atomic_and_capped_log(tmp_path: Path, ingatan_home: Path) -> None:
    provider = IngatanProvider()
    hermes_home = tmp_path / "hermes"
    provider.save_config({"business": "tokoku", "agent": "hermes"}, str(hermes_home))
    saved = hermes_home / "ingatan.json"
    assert saved.is_file()
    assert not (hermes_home / "ingatan.tmp").exists()
    if sys.platform != "win32":
        assert stat.S_IMODE(saved.stat().st_mode) == 0o600

    # Error log is capped at ERROR_LOG_MAX_BYTES and strips CR/LF.
    ingatan_home.mkdir(parents=True, exist_ok=True)
    log_path = ingatan_home / _shared.ERROR_LOG_NAME
    seed = "2026-01-01T00:00:00Z\told " + ("x" * 200) + "\n"
    log_path.write_text(seed * 1500, encoding="utf-8")
    assert log_path.stat().st_size > _shared.ERROR_LOG_MAX_BYTES

    class _FakeScope:
        home = ingatan_home

    provider._log(_FakeScope(), RuntimeError("boom\r\nsecond line"), "sync_turn")  # pyright: ignore[reportPrivateUsage]
    assert log_path.stat().st_size <= _shared.ERROR_LOG_MAX_BYTES
    last_line = log_path.read_text(encoding="utf-8").splitlines()[-1]
    assert "boom  second line" in last_line and "\r" not in last_line


def test_hermes_mcp_block_rejects_newlines_and_quotes_command() -> None:
    with pytest.raises(ValueError, match="newline"):
        mcp_block("tokoku", "hermes", home="/tmp/a\n    evil: true")
    with pytest.raises(ValueError, match="newline"):
        mcp_block("tokoku\n", "hermes")
    with pytest.raises(ValueError, match="newline"):
        mcp_block("tokoku", "hermes", command="ingatan\nevil")

    block = mcp_block("tokoku", "hermes", command=r"C:\Program Files\ingatan.exe")
    assert r"    command: 'C:\Program Files\ingatan.exe'" in block
