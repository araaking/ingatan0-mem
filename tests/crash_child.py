"""Run one operation on a store and die at a chosen point, the way a killed process does.

Usage: python crash_child.py <home> <operation> <kill> [<json argument>]

`kill` says where `os._exit` happens:

- ``none``       never: the operation runs to the end and the process leaves normally;
- ``count``      never: the SQL statements of the operation are printed as a JSON list;
- ``sql:N``      before the Nth SQL statement (N-1 have run). One past the last statement
                 means: after the operation returned, before anything is closed;
- ``call:F:K``   before the Kth call of the function F (``os.replace``, ``Path.unlink`` ...);
- ``backup:N``   after N pages were copied by SQLite's backup API.

The hooks are installed here, in the child, so the product carries no failpoint code.
`os._exit` runs no `finally`, no rollback and no `close`: what is on disk is what a crash
of the process leaves (not a power cut: the operating system still has every write).
"""

from __future__ import annotations

import json
import os
import shutil
import sqlite3
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ingatan import db, facts, timeutil
from ingatan.scope import Context, Scope, open_context

KILLED = 77
NOW = datetime(2026, 11, 11, 12, 0, 0, tzinfo=timezone.utc)

_armed = False
_kill: tuple[str, ...] = ("none",)
_statements: list[str] = []
_calls: dict[str, int] = {}
_pages = 0


def _die() -> None:
    os._exit(KILLED)


def _trace(statement: str) -> None:
    if not _armed:
        return
    _statements.append(" ".join(statement.split())[:120])
    if _kill[0] == "sql" and len(_statements) == int(_kill[1]):
        _die()


def _backup_step(_status: int, _remaining: int, _total: int) -> None:
    global _pages
    _pages += 1
    if _armed and _kill[0] == "backup" and _pages == int(_kill[1]):
        _die()


def _hook_sqlite() -> None:
    connect = sqlite3.connect

    def traced(*args: Any, **kwargs: Any) -> sqlite3.Connection:
        base: type[sqlite3.Connection] = kwargs.get("factory") or sqlite3.Connection

        class Traced(base):  # type: ignore[valid-type, misc]
            def backup(self, target: sqlite3.Connection, **more: Any) -> None:
                if _kill[0] == "backup":
                    more.update(pages=1, progress=_backup_step)
                super().backup(target, **more)

        kwargs["factory"] = Traced
        conn = connect(*args, **kwargs)
        conn.set_trace_callback(_trace)
        return conn

    sqlite3.connect = traced  # type: ignore[assignment]


def _hook_calls() -> None:
    for owner, name in ((os, "replace"), (Path, "unlink"), (shutil, "copyfile")):
        label = f"{owner.__name__}.{name}"
        original = getattr(owner, name)

        def wrapper(*args: Any, _original: Any = original, _label: str = label, **kw: Any) -> Any:
            if _armed and _kill[0] == "call" and _kill[1] == _label:
                _calls[_label] = _calls.get(_label, 0) + 1
                if _calls[_label] == int(_kill[2]):
                    _die()
            return _original(*args, **kw)

        setattr(owner, name, wrapper)


def arm() -> None:
    global _armed
    _armed = True


def _open(home: Path, agent: str = "claude-code") -> Context:
    return open_context(Scope(business="tokoku", agent=agent, home=home))


def _cli(home: Path, *args: str) -> None:
    from typer.testing import CliRunner

    from ingatan.cli import app

    os.environ["INGATAN_HOME"] = str(home)
    os.environ["INGATAN_BUSINESS"] = "tokoku"
    os.environ["INGATAN_AGENT"] = "claude-code"
    arm()
    result = CliRunner().invoke(app, list(args))
    if result.exit_code not in (0, 3):
        print(result.output, result.exception, file=sys.stderr)
        sys.exit(1)


def run(home: Path, operation: str, argument: Any) -> None:
    if operation == "open":
        arm()
        db.connect(home / argument).close()
        return
    if operation == "repair":
        _cli(home, "repair", "--apply")
        return
    if operation == "restore":
        _cli(home, "restore", argument, "--yes")
        return
    ctx = _open(home, agent="writer" if operation == "write" else "claude-code")
    arm()
    if operation == "forget":
        facts.forget(ctx, argument, by_user=True)
    elif operation == "undo":
        from ingatan import audit

        audit.undo(ctx, argument)
    elif operation == "sleep":
        from ingatan.episodes import sleep

        sleep.run_once(ctx)
    elif operation == "consolidate":
        from ingatan.facts import consolidate

        work = consolidate.start_pass(ctx)
        consolidate.finish_pass(ctx, work.pass_id)
    elif operation == "write":
        for n in range(argument):
            result = facts.remember(ctx, f"catatan {n} dari penulis yang mati", kind="stable")
            print(result.fact_id, flush=True)  # acknowledged: it must survive
    else:
        raise SystemExit(f"unknown operation {operation}")
    if _kill[0] == "sql":
        _die()  # past the last statement: done, but nothing closed
    ctx.close()


def main(args: list[str]) -> None:
    global _kill
    home, operation, kill = Path(args[0]), args[1], args[2]
    argument = json.loads(args[3]) if len(args) > 3 else None
    _kill = tuple(kill.split(":"))
    timeutil.set_now(NOW)
    _hook_sqlite()
    _hook_calls()
    run(home, operation, argument)
    if _kill[0] == "count":
        print(json.dumps(_statements))
    if _kill[0] == "sql":
        _die()  # the same, for `repair` and `restore`
    if _kill[0] in ("call", "backup"):
        sys.exit(2)  # the chosen point was never reached: the test is wrong


def _forked(args: list[str], out: str, err: str) -> int:
    """`main` in a fork of the server: the same process boundary, without the imports."""
    pid = os.fork()  # type: ignore[attr-defined]
    if pid:
        return pid
    code = 1
    try:
        for fd, path in ((1, out), (2, err)):
            os.dup2(os.open(path, os.O_CREAT | os.O_WRONLY | os.O_TRUNC, 0o600), fd)
        sys.stdout = open(1, "w", encoding="utf-8", closefd=False)  # noqa: SIM115
        sys.stderr = open(2, "w", encoding="utf-8", closefd=False)  # noqa: SIM115
        main(args)
        code = 0
    except SystemExit as exc:
        code = exc.code if isinstance(exc.code, int) else 1
    except BaseException:
        traceback.print_exc()
    finally:
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(code)


def serve(parallel: int) -> None:
    """For each line of jobs on stdin, run them in forks and answer with their exit codes."""
    import ingatan.cli  # noqa: F401  # imported once, for every fork

    for line in sys.stdin:
        waiting = list(enumerate(json.loads(line)))
        codes = [0] * len(waiting)
        running: dict[int, int] = {}
        while waiting or running:
            while waiting and len(running) < parallel:
                index, job = waiting.pop(0)
                running[_forked(job["args"], job["out"], job["err"])] = index
            pid, status = os.wait()  # type: ignore[attr-defined]  # never run on Windows
            codes[running.pop(pid)] = os.waitstatus_to_exitcode(status)
        print(json.dumps(codes), flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "serve":
        serve(int(sys.argv[2]))
    else:
        main(sys.argv[1:])
