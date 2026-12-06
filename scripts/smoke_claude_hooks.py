"""Maintainer smoke test: real Claude Code sessions with Ingatan's hooks installed.

    python scripts/smoke_claude_hooks.py                # print the plan, do nothing
    python scripts/smoke_claude_hooks.py --dry-run      # everything except calling `claude`
    python scripts/smoke_claude_hooks.py --yes          # three real `claude -p` sessions

The automated tests call the hooks with synthetic payloads. This script checks the same
things against the real thing: headless Claude Code runs (`claude -p`) in a scratch project,
with the hooks of the current checkout installed, and then looks at what the hooks did.

A real session spends quota, so by default the script only prints its plan. `--dry-run` builds
the scratch folders, a launcher called `ingatan` that runs the current checkout, installs the
hooks, seeds two facts, and feeds the hooks synthetic payloads through the launcher. Only
`--yes` calls `claude` (which must then be on PATH).

Nothing outside a fresh temporary folder is written: INGATAN_HOME, the scratch project and
the launcher folder come from `tempfile` and reach the children through their environment
only. Hooks are installed at project level, never `--user`. Standard library only.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

BUSINESS = "tokoku"
AGENT = "claude-code"
CODEWORD = "kemuning-42"
PINNED_FACT = f"Kode {CODEWORD} adalah kata sandi uji tokoku, dipakai hanya untuk pengujian."
UNPINNED_FACT = (
    "Ongkir ke Surabaya untuk pesanan tokoku Rp 23.000 per kg lewat kurir reguler, "
    "estimasi tiba tiga hari kerja, asuransi pengiriman opsional, dan pesanan di atas "
    "lima kilogram mendapat potongan ongkir sesuai kesepakatan dengan kurir."
)
UNPINNED_FIGURE = "23.000"
PRIVATE_TEXT = "catatan-rahasia-uji"
CONTEXT_TAG = "<ingatan-context>"
LAUNCH = "from ingatan.cli import main; main()"
BRIEF_BUDGET = 85
CLI_TIMEOUT = 120
HOOK_TIMEOUT = 120
CLAUDE_TIMEOUT = 300
# `--setting-sources project` keeps the user's own ~/.claude settings (and their hooks) out of
# the run; `--strict-mcp-config` with no config file keeps their MCP servers out, so the model
# cannot reach a real memory store.
CLAUDE_FLAGS = ("--output-format", "json", "--setting-sources", "project", "--strict-mcp-config")

PROMPT_A = (
    "Dari memori proyek ini: apa kata sandi uji tokoku? Jawab dengan kata sandinya saja. "
    f"<private>{PRIVATE_TEXT}</private>"
)
PROMPT_B = (
    "Berapa ongkos kirim per kg ke Surabaya untuk pesanan tokoku? Jawab singkat dengan angkanya."
)
PROMPT_C = "Dari memori proyek ini: apa kata sandi uji tokoku? Jawab dengan kata sandinya saja."

PLAN = f"""Plan (nothing is run without --yes or --dry-run):
  1. make a scratch INGATAN_HOME, project folder and launcher folder (tempfile)
  2. write an `ingatan` launcher that runs this checkout; put it first on PATH for every child
  3. `ingatan hooks install --yes` in the scratch project (project level, not --user)
  4. seed two facts: a pinned one with a codeword, and an unpinned one about a shipping fee
  --dry-run stops here: it feeds the session-start hook a synthetic payload and checks the output
  5. session A  `claude -p`: asks for the codeword; checks answer, episode row, no private text,
     no {CONTEXT_TAG} in the episode, a .served file, no leftover prompt file, hooks status clean
  6. session B  INGATAN_INJECT_RECALL=1: asks about the unpinned fact; checks answer, 2nd episode
  7. session C  INGATAN_READ_ONLY=1: codeword still answered, no new episode, no new error line
Each `claude -p` call spends quota. Run with --yes to go ahead."""


# --------------------------------------------------------------------------- pure helpers


@dataclass(frozen=True)
class Check:
    name: str
    passed: bool
    detail: str = ""


def _sh_quote(text: str) -> str:
    return "'" + text.replace("'", "'\\''") + "'"


def launcher_text(kind: str, python: str, pythonpath: str = "") -> str:
    """Text of the `ingatan` launcher: `cmd` (ingatan.cmd) or `sh` (an executable script).

    It runs the checkout's CLI with `python`; a non-empty `pythonpath` is set first.
    """
    if kind == "cmd":
        lines = ["@echo off"]
        if pythonpath:
            lines.append(f'set "PYTHONPATH={pythonpath}"')
        lines.append(f'"{python}" -c "{LAUNCH}" %*')
        return "\r\n".join(lines) + "\r\n"
    if kind == "sh":
        lines = ["#!/bin/sh"]
        if pythonpath:
            lines.append(f"PYTHONPATH={_sh_quote(pythonpath)}; export PYTHONPATH")
        lines.append(f'exec {_sh_quote(python)} -c {_sh_quote(LAUNCH)} "$@"')
        return "\n".join(lines) + "\n"
    raise ValueError(f"unknown launcher kind {kind!r}")


def session_start_payload(session_id: str, cwd: str, source: str = "startup") -> dict[str, Any]:
    return {
        "session_id": session_id,
        "cwd": cwd,
        "hook_event_name": "SessionStart",
        "source": source,
    }


def user_prompt_payload(session_id: str, cwd: str, prompt: str) -> dict[str, Any]:
    return {
        "session_id": session_id,
        "cwd": cwd,
        "hook_event_name": "UserPromptSubmit",
        "prompt": prompt,
    }


def stop_payload(session_id: str, cwd: str, reply: str) -> dict[str, Any]:
    return {
        "session_id": session_id,
        "cwd": cwd,
        "hook_event_name": "Stop",
        "last_assistant_message": reply,
    }


def claude_command(claude: str, prompt: str) -> list[str]:
    return [claude, "-p", prompt, *CLAUDE_FLAGS]


def hook_context(stdout: str, event: str) -> str:
    """`additionalContext` of a hook's output for `event`, or "" when it is not that output."""
    try:
        data = json.loads(stdout)
        out = data["hookSpecificOutput"]
        return str(out["additionalContext"]) if out["hookEventName"] == event else ""
    except (ValueError, KeyError, TypeError):
        return ""


def claude_answer(stdout: str) -> tuple[str, str]:
    """(answer text, session id) of `claude -p --output-format json`. Raw text if not JSON."""
    try:
        data = json.loads(stdout)
    except ValueError:
        return stdout, ""
    if isinstance(data, dict):
        return str(data.get("result", "")), str(data.get("session_id", ""))  # pyright: ignore[reportUnknownMemberType]
    return stdout, ""


def normalize(text: str) -> str:
    """Lower case without spaces and number separators, to compare figures like `23.000`."""
    return re.sub(r"[\s.,]", "", text).lower()


def mentions(answer: str, needle: str) -> bool:
    return normalize(needle) in normalize(answer)


def render_table(checks: Sequence[Check]) -> str:
    width = max((len(c.name) for c in checks), default=0)
    lines = [
        f"{'PASS' if c.passed else 'FAIL'}  {c.name.ljust(width)}"
        + (f"  {c.detail}" if c.detail else "")
        for c in checks
    ]
    failed = sum(1 for c in checks if not c.passed)
    lines.append(
        f"{len(checks) - failed}/{len(checks)} passed" + (f", {failed} FAILED" if failed else "")
    )
    return "\n".join(lines)


# --------------------------------------------------------------------------- scratch setup


@dataclass(frozen=True)
class Scratch:
    root: Path
    home: Path
    project: Path
    bin: Path
    user_home: Path  # an empty HOME, for the commands that read ~/.claude (never the real one)

    @property
    def launcher(self) -> Path:
        return self.bin / ("ingatan.cmd" if os.name == "nt" else "ingatan")

    @property
    def business_db(self) -> Path:
        return self.home / f"{BUSINESS}.db"


def make_scratch() -> Scratch:
    root = Path(tempfile.mkdtemp(prefix="ingatan-smoke-hooks-"))
    scratch = Scratch(root, root / "home", root / "project", root / "bin", root / "userhome")
    for folder in (scratch.home, scratch.project, scratch.bin, scratch.user_home):
        folder.mkdir()
    return scratch


def checkout_pythonpath() -> str:
    """The folder that holds the `ingatan` package, then whatever PYTHONPATH already had."""
    import ingatan

    package_parent = str(Path(ingatan.__file__).resolve().parent.parent)
    inherited = [p for p in (os.environ.get("PYTHONPATH") or "").split(os.pathsep) if p]
    return os.pathsep.join([package_parent, *inherited])


def write_launchers(scratch: Scratch) -> None:
    python = sys.executable
    pythonpath = checkout_pythonpath()
    if os.name == "nt":
        scratch.launcher.write_bytes(launcher_text("cmd", python, pythonpath).encode("utf-8"))
        # Claude Code runs hooks through Git Bash on Windows, which wants a plain `ingatan`.
        # The shell script inherits PYTHONPATH from the environment this script sets.
        plain = scratch.bin / "ingatan"
        plain.write_bytes(launcher_text("sh", python.replace("\\", "/")).encode("utf-8"))
    else:
        scratch.launcher.write_text(launcher_text("sh", python, pythonpath), encoding="utf-8")
        scratch.launcher.chmod(0o755)


def scope_env(scratch: Scratch, extra: Mapping[str, str] | None = None) -> dict[str, str]:
    """Environment for every child: the launcher first on PATH, scope and home scratch."""
    env = {k: v for k, v in os.environ.items() if not k.upper().startswith("INGATAN_")}
    env["PATH"] = str(scratch.bin) + os.pathsep + env.get("PATH", "")
    env["PYTHONPATH"] = checkout_pythonpath()
    env["PYTHONIOENCODING"] = "utf-8"
    env["INGATAN_HOME"] = str(scratch.home)
    env["INGATAN_BUSINESS"] = BUSINESS
    env["INGATAN_AGENT"] = AGENT
    env.update(extra or {})
    return env


def run(
    command: Sequence[str],
    env: Mapping[str, str],
    cwd: Path,
    timeout: int,
    stdin: bytes | None = None,
) -> subprocess.CompletedProcess[str]:
    """Run a child to completion with a timeout. `subprocess.run` kills it on timeout."""
    done = subprocess.run(
        list(command),
        env=dict(env),
        cwd=str(cwd),
        input=stdin,
        stdin=None if stdin is not None else subprocess.DEVNULL,
        capture_output=True,
        timeout=timeout,
    )
    return subprocess.CompletedProcess(
        done.args,
        done.returncode,
        done.stdout.decode("utf-8", errors="replace"),
        done.stderr.decode("utf-8", errors="replace"),
    )


def cli(scratch: Scratch, *args: str, extra: Mapping[str, str] | None = None) -> str:
    """Run the checkout's CLI (not through PATH) in the scratch project; return stdout."""
    done = run(
        [sys.executable, "-c", LAUNCH, *args],
        scope_env(scratch, extra),
        scratch.project,
        CLI_TIMEOUT,
    )
    if done.returncode != 0:
        raise RuntimeError(
            f"`ingatan {args[0]} ...` exited {done.returncode}: {done.stderr[-300:]}"
        )
    return done.stdout


def run_hook(
    scratch: Scratch, event: str, payload: Mapping[str, Any], extra: Mapping[str, str] | None = None
) -> subprocess.CompletedProcess[str]:
    """Feed a hook a payload on stdin through the launcher, as Claude Code would."""
    return run(
        [str(scratch.launcher), "hook", event],
        scope_env(scratch, extra),
        scratch.project,
        HOOK_TIMEOUT,
        stdin=json.dumps(payload).encode("utf-8"),
    )


def prepare(scratch: Scratch) -> None:
    write_launchers(scratch)
    cli(scratch, "hooks", "install", "--yes")
    cli(scratch, "remember", PINNED_FACT, "--pin", "--kind", "stable", "-k", "kata sandi")
    cli(scratch, "remember", UNPINNED_FACT, "-k", "ongkir", "-k", "Surabaya")
    # A small brief budget keeps the unpinned fact out of the session-start brief, so that only
    # the per-prompt injection (session B) can put it in front of the model.
    config = f"[brief]\ntoken_budget = {BRIEF_BUDGET}\n"
    (scratch.home / "config.toml").write_text(config, encoding="utf-8")


def hooks_status_clean(scratch: Scratch) -> tuple[bool, str]:
    """`ingatan hooks status` with an empty HOME, so no real ~/.claude is read."""
    env = scope_env(
        scratch, {"HOME": str(scratch.user_home), "USERPROFILE": str(scratch.user_home)}
    )
    done = run([str(scratch.launcher), "hooks", "status"], env, scratch.project, CLI_TIMEOUT)
    clean = done.returncode == 0 and "Warnings:" not in done.stdout
    return clean, "" if clean else (done.stdout + done.stderr).strip()[-200:]


# --------------------------------------------------------------------------- inspecting


def episode_rows(scratch: Scratch) -> list[dict[str, str]]:
    if not scratch.business_db.is_file():
        return []
    uri = scratch.business_db.as_uri() + "?mode=ro"
    with contextlib.closing(sqlite3.connect(uri, uri=True, timeout=10)) as conn:
        rows = conn.execute(
            "SELECT agent, session, user_text FROM episodes WHERE agent = ? ORDER BY id", (AGENT,)
        ).fetchall()
    return [{"agent": r[0], "session": str(r[1]), "user_text": str(r[2])} for r in rows]


def error_log_lines(scratch: Scratch) -> int:
    path = scratch.home / "capture-errors.log"
    if not path.is_file():
        return 0
    return len(path.read_text(encoding="utf-8", errors="replace").splitlines())


def pending_state(scratch: Scratch) -> tuple[list[str], list[str]]:
    """(`.served` file names, leftover prompt files) in `<home>/pending`."""
    folder = scratch.home / "pending"
    if not folder.is_dir():
        return [], []
    served = sorted(p.name for p in folder.glob("*.served"))
    leftover = sorted(p.name for p in folder.iterdir() if p.suffix in (".json", ".claimed"))
    return served, leftover


# --------------------------------------------------------------------------- dry run


def dry_run_checks(scratch: Scratch) -> list[Check]:
    checks: list[Check] = []
    session = "smoke-dry-1"
    cwd = str(scratch.project)

    start = run_hook(scratch, "session-start", session_start_payload(session, cwd))
    context = hook_context(start.stdout, "SessionStart")
    wrapped = context.startswith(CONTEXT_TAG) and context.rstrip().endswith("</ingatan-context>")
    checks.append(
        Check(
            "session-start prints SessionStart JSON wrapped in <ingatan-context>",
            wrapped,
            ""
            if wrapped
            else f"exit {start.returncode}, {start.stdout[:80]!r}, {start.stderr[:80]!r}",
        )
    )
    checks.append(Check("the brief holds the codeword", CODEWORD in context))
    checks.append(
        Check(
            "the unpinned fact is not in the brief (so session B proves injection)",
            UNPINNED_FIGURE not in context,
            "" if UNPINNED_FIGURE not in context else "session B would be inconclusive",
        )
    )

    inject = {"INGATAN_INJECT_RECALL": "1"}
    other = "smoke-dry-2"
    prompt = run_hook(scratch, "user-prompt", user_prompt_payload(other, cwd, PROMPT_B), inject)
    injected = hook_context(prompt.stdout, "UserPromptSubmit")
    checks.append(
        Check(
            "user-prompt with INGATAN_INJECT_RECALL=1 injects the unpinned fact",
            CONTEXT_TAG in injected and UNPINNED_FIGURE in injected,
            "" if injected else f"stdout {prompt.stdout[:120]!r}",
        )
    )
    run_hook(scratch, "stop", stop_payload(other, cwd, "Rp 23.000 per kg."), inject)
    rows = episode_rows(scratch)
    checks.append(Check("stop writes one episode row", len(rows) == 1, f"{len(rows)} rows"))
    ok, detail = hooks_status_clean(scratch)
    checks.append(Check("hooks status reports no warning", ok, detail))
    return checks


# --------------------------------------------------------------------------- real sessions


def ask(
    scratch: Scratch, claude: str, prompt: str, extra: Mapping[str, str] | None = None
) -> tuple[str, str, str]:
    """One `claude -p` session. Returns (answer, session id, problem or "")."""
    try:
        done = run(
            claude_command(claude, prompt),
            scope_env(scratch, extra),
            scratch.project,
            CLAUDE_TIMEOUT,
        )
    except subprocess.TimeoutExpired:
        return "", "", f"claude did not finish within {CLAUDE_TIMEOUT}s"
    answer, session = claude_answer(done.stdout)
    problem = (
        ""
        if done.returncode == 0
        else f"claude exited {done.returncode}: {done.stderr.strip()[-200:]}"
    )
    return answer, session, problem


def session_checks(scratch: Scratch, claude: str) -> list[Check]:
    checks: list[Check] = []

    answer, session, problem = ask(scratch, claude, PROMPT_A)
    checks.append(
        Check(
            "A answer holds the codeword (SessionStart brief reached the model)",
            mentions(answer, CODEWORD),
            problem or answer[:80],
        )
    )
    rows = episode_rows(scratch)
    first = rows[0]["user_text"] if rows else ""
    clean = PRIVATE_TEXT not in first and CONTEXT_TAG not in first
    checks.append(
        Check(
            "A one episode row; user_text has no private text and no <ingatan-context>",
            len(rows) == 1 and clean,
            f"{len(rows)} rows",
        )
    )
    served, leftover = pending_state(scratch)
    named = [name for name in served if not session or name.startswith(session)]
    checks.append(
        Check(
            "A pending/ has a .served file and no leftover prompt file",
            bool(named) and not leftover,
            f"served={served} leftover={leftover}",
        )
    )
    ok, detail = hooks_status_clean(scratch)
    checks.append(Check("A hooks status reports no warning", ok, detail))

    answer, _, problem = ask(scratch, claude, PROMPT_B, {"INGATAN_INJECT_RECALL": "1"})
    checks.append(
        Check(
            "B answer holds the figure (per-prompt injection reached the model)",
            mentions(answer, UNPINNED_FIGURE),
            problem or answer[:80],
        )
    )
    count = len(episode_rows(scratch))
    checks.append(Check("B a second episode row exists", count == 2, f"{count} rows"))

    before_rows, before_log = len(episode_rows(scratch)), error_log_lines(scratch)
    answer, _, problem = ask(scratch, claude, PROMPT_C, {"INGATAN_READ_ONLY": "1"})
    checks.append(
        Check(
            "C read-only: the brief still arrives (codeword answered)",
            mentions(answer, CODEWORD),
            problem or answer[:80],
        )
    )
    after_rows = len(episode_rows(scratch))
    checks.append(
        Check(
            "C read-only: no new episode row",
            after_rows == before_rows,
            f"{before_rows} -> {after_rows}",
        )
    )
    after_log = error_log_lines(scratch)
    checks.append(
        Check(
            "C read-only: capture-errors.log has no new line",
            after_log == before_log,
            f"{before_log} -> {after_log}",
        )
    )
    return checks


# --------------------------------------------------------------------------- main


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Smoke test of Ingatan's Claude Code hooks.")
    parser.add_argument(
        "--yes", action="store_true", help="Run three real `claude -p` sessions (spends quota)."
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="Everything except calling `claude`."
    )
    parser.add_argument(
        "--keep", action="store_true", help="Keep the scratch folders and print their path."
    )
    args = parser.parse_args(argv)

    if not (args.yes or args.dry_run):
        print(PLAN)
        return 0
    claude = shutil.which("claude")
    if args.yes and not args.dry_run and claude is None:
        print(
            "`claude` (the Claude Code CLI) is not on PATH. --yes needs it; --dry-run does not.",
            file=sys.stderr,
        )
        return 2

    scratch = make_scratch()
    try:
        prepare(scratch)
        if args.dry_run:
            checks = dry_run_checks(scratch)
        else:
            assert claude is not None
            checks = session_checks(scratch, claude)
    except Exception as exc:
        print(f"setup failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        checks = [Check("setup", False, str(exc))]
    finally:
        if args.keep:
            print(f"kept: {scratch.root}")
        else:
            shutil.rmtree(scratch.root, ignore_errors=True)
    print(render_table(checks))
    return 0 if all(c.passed for c in checks) else 1


if __name__ == "__main__":
    raise SystemExit(main())
