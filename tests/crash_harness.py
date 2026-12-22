"""Run `crash_child.py` against copies of a store, and check what a killed process left behind."""

from __future__ import annotations

import json
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from typing import Any

from ingatan import facts
from ingatan.db import lock
from ingatan.scope import Scope, open_context

CHILD = Path(__file__).with_name("crash_child.py")
KILLED = 77
PARALLEL = 4
# Statements that start, end or finish off a step: a kill on each side of them is always tried.
BOUNDARIES = ("BEGIN", "COMMIT", "PRAGMA wal_checkpoint", "PRAGMA user_version =")
_FTS = ("facts_fts", "facts_tri", "notes_fts", "notes_tri")
_TABLES = ("facts", "log", "conflicts", "edges", "episodes", "proposals")


def scope(home: Path) -> Scope:
    return Scope(business="tokoku", agent="claude-code", home=home)


def _env() -> dict[str, str]:
    return {**os.environ, "INGATAN_EMBED_PROVIDER": "none"}


_server: subprocess.Popen[str] | None = None


def _fork_server() -> subprocess.Popen[str]:
    """One process per test worker that forks the children, where the system can fork."""
    global _server
    if _server is None or _server.poll() is not None:
        _server = subprocess.Popen(
            [sys.executable, str(CHILD), "serve", str(PARALLEL)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            env=_env(),
        )
    return _server


def _run(jobs: Sequence[list[str]]) -> list[tuple[int, str, str]]:
    """Run each argument list in its own process. Returns (exit code, stdout, stderr)."""
    if not hasattr(os, "fork"):  # Windows

        def spawn(args: list[str]) -> tuple[int, str, str]:
            done = subprocess.run(
                [sys.executable, str(CHILD), *args],
                capture_output=True,
                text=True,
                encoding="utf-8",
                env=_env(),
                timeout=60,
            )
            return done.returncode, done.stdout, done.stderr

        with ThreadPoolExecutor(PARALLEL) as pool:
            return list(pool.map(spawn, jobs))
    server = _fork_server()
    assert server.stdin and server.stdout
    with tempfile.TemporaryDirectory() as folder:
        paths = [(Path(folder, f"{n}.out"), Path(folder, f"{n}.err")) for n in range(len(jobs))]
        request = [
            {"args": args, "out": str(out), "err": str(err)}
            for args, (out, err) in zip(jobs, paths, strict=True)
        ]
        server.stdin.write(json.dumps(request) + "\n")
        server.stdin.flush()
        codes = json.loads(server.stdout.readline())
        return [
            (code, out.read_text(encoding="utf-8"), err.read_text(encoding="utf-8"))
            for code, (out, err) in zip(codes, paths, strict=True)
        ]


def _job(home: Path, operation: str, kill: str, argument: Any) -> list[str]:
    extra = [] if argument is None else [json.dumps(argument)]
    return [str(home), operation, kill, *extra]


def _checked(kill: str, done: tuple[int, str, str]) -> str:
    code, out, err = done
    assert code == (0 if kill in ("none", "count") else KILLED), f"{kill}: {code}\n{err[-2000:]}"
    return out


def child(home: Path, operation: str, kill: str, argument: Any = None) -> str:
    return _checked(kill, _run([_job(home, operation, kill, argument)])[0])


def children(home: Path, operation: str, kills: Sequence[str], argument: Any = None) -> list[str]:
    """Several processes on one store at the same time."""
    done = _run([_job(home, operation, kill, argument) for kill in kills])
    return [_checked(kill, result) for kill, result in zip(kills, done, strict=True)]


def statements(template: Path, work: Path, operation: str, argument: Any = None) -> list[str]:
    home = copy(template, work / "count")
    return json_statements(child(home, operation, "count", argument))


def json_statements(output: str) -> list[str]:
    return json.loads(output.splitlines()[-1])


def points(found: Sequence[str], sample: int) -> list[int]:
    """The kill points: both sides of every boundary and `sample` more spread evenly, plus
    one past the end. A long run of boundaries (one commit per item) is thinned the same way."""
    edges = [i for i, text in enumerate(found) if text.startswith(BOUNDARIES)]
    if len(edges) > sample:
        edges = edges[:: len(edges) // sample + 1] + edges[-3:]
    chosen = {i + 1 for i in edges} | {i + 2 for i in edges}
    step = max(1, len(found) // sample)
    chosen |= set(range(1, len(found) + 1, step))
    return sorted(n for n in chosen | {len(found) + 1} if n <= len(found) + 1)


def copy(template: Path, home: Path) -> Path:
    shutil.rmtree(home, ignore_errors=True)
    shutil.copytree(template, home)
    return home


def kill_each(
    template: Path,
    work: Path,
    operation: str,
    kills: Sequence[str],
    check: Callable[[Path, str], None],
    argument: Callable[[Path], Any] = lambda home: None,
) -> None:
    """For every kill: a fresh copy of the store, the child that dies there, then `check`.

    The children run side by side; the checks run here, one at a time.
    """
    homes = [copy(template, work / f"k{n}") for n in range(len(kills))]
    jobs = [_job(h, operation, k, argument(h)) for h, k in zip(homes, kills, strict=True)]
    for kill, done in zip(kills, _run(jobs), strict=True):
        _checked(kill, done)
    for home, kill in zip(homes, kills, strict=True):
        try:
            check(home, kill)
        except AssertionError as exc:
            raise AssertionError(f"killed at {kill}: {exc}") from exc
        shutil.rmtree(home, ignore_errors=True)


def assert_sound(home: Path, *, business: str = "tokoku") -> None:
    """Open the store the way the next process would, then check that nothing is broken,
    nothing is left over and the store can be written and locked again."""
    with open_context(Scope(business=business, agent="claude-code", home=home)) as ctx:
        for conn in ctx.connections():
            assert [r[0] for r in conn.execute("PRAGMA integrity_check")] == ["ok"]
            for table in _FTS:  # rank 1: compare the index with the content table
                conn.execute(f"INSERT INTO {table} ({table}, rank) VALUES ('integrity-check', 1)")
        saved = facts.remember(ctx, "stok galon air tinggal tiga", kind="stable")
        assert saved.fact_id
    assert not list(home.glob(".*.scrub")), "a scrub marker is left"
    left = _copies(home)
    if left and all(lock.process_alive(pid) for pid in left.values()):
        # The system gave the id of the killed process to another one (soon on Windows): the
        # copy then goes once it is older than any migration or repair takes.
        long_ago = time.time() - 7200
        for path in left:
            os.utime(path, (long_ago, long_ago))
        open_context(Scope(business=business, agent="claude-code", home=home)).close()
        left = _copies(home)
    assert not left, f"copies of the store are left: {sorted(p.name for p in left)}"
    with lock.exclusive(home, sorted(home.glob("*.db")), wait=0.2):
        pass


def _copies(home: Path) -> dict[Path, int]:
    """Copies of the store that carry the id of the process that made them, with that id."""
    found: dict[Path, int] = {}
    for path in (*home.glob(".repair-*"), *home.glob("backups/pre-migrate-*")):
        match = re.search(r"\.repair-(\d+)-|\.(\d+)\.db", path.name)
        if match is not None:
            found[path] = int(match.group(1) or match.group(2))
    return found


def state(home: Path) -> dict[str, list[tuple[Any, ...]]]:
    """Every row that matters, in both files. Read with no connection of ours left open."""
    found: dict[str, list[tuple[Any, ...]]] = {}
    for name in ("tokoku", "global"):
        with closing(sqlite3.connect(home / f"{name}.db")) as conn:
            for table in _TABLES:
                names = [r[1] for r in conn.execute(f"PRAGMA table_info({table})")]
                keep = ", ".join(n for n in names if n != "ord")  # a wall-clock tiebreaker
                rows = conn.execute(f"SELECT {keep} FROM {table} ORDER BY rowid").fetchall()
                found[f"{name}.{table}"] = [tuple(row) for row in rows]
    return found


def bytes_present(home: Path, text: str) -> list[str]:
    """Names of the files under `home` that still hold `text`."""
    needle = text.encode("utf-8")
    return sorted(
        p.relative_to(home).as_posix()
        for p in home.rglob("*")
        if p.is_file() and needle in p.read_bytes()
    )
