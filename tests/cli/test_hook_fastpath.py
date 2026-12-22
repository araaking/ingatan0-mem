from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import click
import pytest
import typer

from ingatan import cli
from ingatan.cli import cmd_server
from ingatan.integrations.claude_code import hooks


def _src_env(ingatan_home: Path) -> dict[str, str]:
    env = dict(os.environ)
    env["INGATAN_HOME"] = str(ingatan_home)
    src = str(Path(__file__).resolve().parents[2] / "src")
    env["PYTHONPATH"] = f"{src}{os.pathsep}{env['PYTHONPATH']}" if env.get("PYTHONPATH") else src
    return env


def test_import_ingatan_cli_is_lazy(ingatan_home: Path) -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys, ingatan.cli; "
                "assert 'typer' not in sys.modules, 'typer loaded eagerly'; "
                "assert 'ingatan.cli.commands' not in sys.modules, 'commands loaded eagerly'"
            ),
        ],
        env=_src_env(ingatan_home),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_lazy_app_attribute_returns_typer_app() -> None:
    assert isinstance(cli.app, typer.Typer)
    assert cli.app.info.name == "ingatan"


@pytest.mark.parametrize(
    ("argv", "expected"),
    [
        (["hook", "session-start"], ("session-start", "claude-code", None)),
        (
            ["hook", "--harness", "codex", "--agent", "codex", "user-prompt"],
            ("user-prompt", "codex", "codex"),
        ),
        (
            ["hook", "stop", "--harness=antigravity", "--agent=antigravity"],
            ("stop", "antigravity", "antigravity"),
        ),
        (
            ["hook", "stop", "--harness", "codex", "--harness", "antigravity"],
            ("stop", "antigravity", None),
        ),
        (["hook", "stop", "--harness="], ("stop", "", None)),
        (["hook", ""], ("", "claude-code", None)),
    ],
)
def test_parse_hook_argv_accepts_simple_calls(
    argv: list[str], expected: tuple[str, str, str | None]
) -> None:
    assert cli._parse_hook_argv(argv) == expected  # pyright: ignore[reportPrivateUsage]


@pytest.mark.parametrize(
    "argv",
    [
        [],
        ["brief"],
        ["hook"],
        ["hook", "--help"],
        ["hook", "session-start", "--help"],
        ["hook", "session-start", "-h"],
        ["hook", "--", "session-start"],
        ["hook", "a", "b"],
        ["hook", "--unknown", "session-start"],
        ["hook", "session-start", "--harness"],
        ["hook", "session-start", "--agent"],
        ["hook", "session-start", "--agent", "-bad"],
        ["--business", "tokoku", "hook", "session-start"],
    ],
)
def test_parse_hook_argv_falls_back_to_typer_for_complex_or_invalid_calls(
    argv: list[str],
) -> None:
    assert cli._parse_hook_argv(argv) is None  # pyright: ignore[reportPrivateUsage]


def test_hook_fastpath_runs_in_subprocess_without_importing_typer(ingatan_home: Path) -> None:
    code = (
        "import sys; "
        "sys.argv = ['ingatan', 'hook', 'unknown-event']; "
        "import ingatan.cli; "
        "ingatan.cli.main(); "
        "assert 'typer' not in sys.modules, 'typer loaded during hook fastpath'; "
        "assert 'ingatan.cli.commands' not in sys.modules, 'commands loaded during hook fastpath'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        env=_src_env(ingatan_home),
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout == ""
    assert proc.stderr == ""
    log_path = ingatan_home / "capture-errors.log"
    assert log_path.exists()
    assert "unknown-event" in log_path.read_text(encoding="utf-8")


def test_hook_fastpath_forwards_options_and_logs_failures(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[tuple[str, dict[str, Any]]] = []

    def fake_run(event: str, *, harness: str = "claude-code", agent: str | None = None) -> int:
        seen.append((event, {"harness": harness, "agent": agent}))
        return 0

    monkeypatch.setattr(hooks, "run", fake_run)
    monkeypatch.setattr(
        sys, "argv", ["ingatan", "hook", "--harness", "codex", "--agent", "codex", "stop"]
    )
    cli.main()
    assert seen == [("stop", {"harness": "codex", "agent": "codex"})]

    # Backward compatibility when a test monkeypatches run(event) without optional kwargs.
    bare_seen: list[str] = []

    def bare_run(event: str) -> int:
        bare_seen.append(event)
        return 0

    monkeypatch.setattr(hooks, "run", bare_run)
    monkeypatch.setattr(sys, "argv", ["ingatan", "hook", "session-start"])
    cli.main()
    assert bare_seen == ["session-start"]

    # Errors are logged via cmd_server._log_hook_failure and swallowed (exit 0 semantics).
    logged: list[tuple[str, BaseException]] = []

    def failing_run(event: str, *, harness: str = "claude-code", agent: str | None = None) -> int:
        raise RuntimeError("boom")

    def capture_log(event: str, exc: BaseException) -> None:
        logged.append((event, exc))

    monkeypatch.setattr(hooks, "run", failing_run)
    monkeypatch.setattr(cmd_server, "_log_hook_failure", capture_log)
    monkeypatch.setattr(sys, "argv", ["ingatan", "hook", "user-prompt"])
    cli.main()
    assert len(logged) == 1
    assert logged[0][0] == "user-prompt"
    assert isinstance(logged[0][1], RuntimeError)


def test_hook_help_and_missing_arg_fall_back_to_typer(ingatan_home: Path) -> None:
    help_proc = subprocess.run(
        [sys.executable, "-m", "ingatan.cli", "hook", "--help"],
        env=_src_env(ingatan_home),
        capture_output=True,
        encoding="utf-8",  # not the Windows code page: the help has box-drawing characters
        errors="replace",
        check=False,
    )
    assert help_proc.returncode == 0, help_proc.stderr
    shown = click.unstyle(help_proc.stdout)  # CI makes typer colour its help
    assert "Hook event name." in shown
    assert "--harness" in shown
    assert "--agent" in shown

    missing_proc = subprocess.run(
        [sys.executable, "-m", "ingatan.cli", "hook"],
        env=_src_env(ingatan_home),
        capture_output=True,
        text=True,
        check=False,
    )
    assert missing_proc.returncode == 2
