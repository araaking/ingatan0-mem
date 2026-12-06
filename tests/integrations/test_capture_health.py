"""F4: capture health in `doctor` / `hooks status`, hook output limit, and error log cap."""

from __future__ import annotations

import io
import json
import os
import sys
import time
from pathlib import Path

import pytest

from ingatan import facts
from ingatan.cli import doctor as doctor_checks
from ingatan.integrations.claude_code import hooks
from ingatan.integrations.claude_code.status import (
    inspect_capture_health,
    one_line_summary,
    render_status,
)
from ingatan.scope import Scope, open_context, remember_project_choice


def test_capture_health_flags_010_failure_state_in_doctor_and_hooks_status(
    tmp_path: Path, ingatan_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = tmp_path / "proj"
    project.mkdir()
    (project / ".ingatan.toml").write_text(
        'business = "tokoku"\nagent = "claude-code"\n', encoding="utf-8"
    )
    scope = Scope("tokoku", "claude-code", ingatan_home)
    with open_context(scope):
        pass
    remember_project_choice(
        ingatan_home, project / ".ingatan.toml", business="tokoku", agent="claude-code"
    )

    # Simulate the 0.1.0 failure: async Stop hook + pending prompts + no episodes + log error.
    settings = project / ".claude" / "settings.json"
    settings.parent.mkdir(parents=True)
    settings.write_text(
        json.dumps(
            {
                "hooks": {
                    "SessionStart": [
                        {
                            "hooks": [
                                {
                                    "type": "command",
                                    "command": "ingatan",
                                    "args": ["hook", "session-start"],
                                }
                            ]
                        }
                    ],
                    "UserPromptSubmit": [
                        {
                            "hooks": [
                                {
                                    "type": "command",
                                    "command": "ingatan",
                                    "args": ["hook", "user-prompt"],
                                }
                            ]
                        }
                    ],
                    "Stop": [
                        {
                            "hooks": [
                                {
                                    "type": "command",
                                    "command": "ingatan",
                                    "args": ["hook", "stop"],
                                    "async": True,
                                }
                            ]
                        }
                    ],
                }
            }
        ),
        encoding="utf-8",
    )
    pending_dir = ingatan_home / "pending"
    pending_dir.mkdir(parents=True)
    for i in range(4):
        p = pending_dir / f"sess-{i}.json"
        p.write_text('{"prompt": "halo"}', encoding="utf-8")
        old_time = time.time() - 600
        os.utime(p, (old_time, old_time))
    (ingatan_home / "capture-errors.log").write_text(
        "2026-11-11T09:00:00Z\thook stop: OperationalError: database is locked\n",
        encoding="utf-8",
    )

    health = inspect_capture_health(scope, ingatan_home, project_dir=project)
    assert health.last_episode_at is None
    assert health.pending_prompt_files == 4
    assert health.project_hooks is not None and health.project_hooks.has_async_stop is True
    assert len(health.recent_errors) == 1

    rendered = render_status(health)
    assert "async=true" in rendered
    assert "ingatan hooks install" in rendered
    assert "Pending prompt files: 4" in rendered

    status, detail, notes = one_line_summary(health)
    assert status == "FAIL"
    assert "4 pending prompt(s)" in detail
    assert any("ingatan hooks install" in n for n in notes)

    # `doctor` runs read-only and reports the exact problem and remedy.
    before_settings = settings.read_bytes()
    monkeypatch.chdir(project)
    checks = doctor_checks.run_checks()
    capture_check = next(c for c in checks if c.name == "capture")
    assert capture_check.status == "FAIL"
    assert any("async" in n for n in capture_check.notes)
    assert settings.read_bytes() == before_settings  # read-only!


def test_session_start_rebuilds_oversized_brief_under_limit_with_whole_lines(
    tmp_path: Path,
    ingatan_home: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    project = tmp_path / "proj"
    project.mkdir()
    cfg = project / ".ingatan.toml"
    # Very large brief token_budget so the initial brief exceeds 9,000 chars (~12,000 chars).
    cfg.write_text(
        'business = "tokoku"\nagent = "claude-code"\n[brief]\ntoken_budget = 4000\n',
        encoding="utf-8",
    )
    ingatan_home.mkdir(parents=True, exist_ok=True)
    remember_project_choice(ingatan_home, cfg, business="tokoku", agent="claude-code")

    scope = Scope("tokoku", "claude-code", ingatan_home, token_budget=4000)
    with open_context(scope) as ctx:
        for i in range(90):
            facts.remember(
                ctx,
                f"Fakta operasional nomor {i:03d}: aturan pengiriman paket ke kota tujuan {i:03d} "
                "dengan catatan lengkap dan detail tarif standar harian.",
                tier="business",
                check_conflicts=False,
            )

    payload = json.dumps({"session_id": "s1", "cwd": str(project), "source": "startup"}).encode()
    monkeypatch.setattr(sys, "stdin", io.TextIOWrapper(io.BytesIO(payload)))
    assert hooks.run("session-start") == 0
    out = capsys.readouterr().out
    context = json.loads(out)["hookSpecificOutput"]["additionalContext"]
    assert len(context) <= hooks.HOOK_OUTPUT_MAX_CHARS
    assert context.startswith("<ingatan-context>\n")
    assert context.endswith("\n</ingatan-context>")
    # Every fact line stays a complete line with its closing parenthesis tag.
    fact_lines = [line for line in context.splitlines() if line.startswith("- [f_")]
    assert len(fact_lines) > 5
    for line in fact_lines:
        assert line.endswith(")")
    # One line logged explaining the rebuild.
    err_log = (ingatan_home / "capture-errors.log").read_text(encoding="utf-8")
    assert "HOOK_OUTPUT_MAX_CHARS" in err_log


def test_capture_error_log_is_capped_at_256kb(ingatan_home: Path) -> None:
    ingatan_home.mkdir(parents=True, exist_ok=True)
    log_path = ingatan_home / hooks.ERROR_LOG_NAME
    # Pre-seed > 256 KB of old lines.
    old_line = "2026-01-01T00:00:00Z\told entry " + ("x" * 200) + "\n"
    log_path.write_text(old_line * 1500, encoding="utf-8")
    assert log_path.stat().st_size > hooks.ERROR_LOG_MAX_BYTES

    hooks._log_failure(ingatan_home, RuntimeError("newest failure marker"), "stop")  # pyright: ignore[reportPrivateUsage]
    assert log_path.stat().st_size <= hooks.ERROR_LOG_MAX_BYTES
    content = log_path.read_text(encoding="utf-8")
    assert "newest failure marker" in content
    # Every remaining line is complete (starts with ISO timestamp).
    first_line = content.splitlines()[0]
    assert first_line.startswith("2026-")
