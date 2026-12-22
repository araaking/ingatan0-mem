"""Recognise a damaged or lost memory file, and remember it until it is fine again.

A damaged store is recorded in `damaged.json` in the data home (file name, time, error), so
that a later session can say so although nothing failed in it yet. A database that was
created once leaves `.<name>.db.init` beside it, so that a file that is later missing or
empty is reported instead of being replaced by a new, empty memory.

Database files are only ever read through SQLite here: closing a descriptor opened any other
way would drop the locks this process holds on the file.
"""

from __future__ import annotations

import contextlib
import json
import os
import sqlite3
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from ingatan import timeutil
from ingatan.errors import StoreDamagedError

__all__ = [
    "MARKER_NAME",
    "agent_message",
    "check_not_lost",
    "clear",
    "is_busy",
    "is_damage",
    "lost_reason",
    "mark_initialised",
    "note",
    "note_failure",
    "notice",
    "problem",
    "read",
    "recheck",
    "record",
]

MARKER_NAME = "damaged.json"
# An empty file without any sign of earlier use may be one another process is creating now.
_NEW_FILE_SECONDS = 60.0
_DAMAGE_TEXT = ("malformed", "not a database", "database corruption", "fts5: corrupt")


def is_busy(exc: BaseException) -> bool:
    text = str(exc).lower()
    return isinstance(exc, sqlite3.OperationalError) and ("locked" in text or "busy" in text)


def is_damage(exc: BaseException) -> bool:
    """Whether `exc` says a memory file is damaged or lost, as opposed to busy or misused."""
    if isinstance(exc, StoreDamagedError):
        return True
    if not isinstance(exc, sqlite3.DatabaseError) or is_busy(exc):
        return False
    code = str(getattr(exc, "sqlite_errorname", "") or "")  # Python 3.11+
    if code.startswith(("SQLITE_CORRUPT", "SQLITE_NOTADB")):
        return True
    text = str(exc).lower()
    return any(part in text for part in _DAMAGE_TEXT)


def _initialised_marker(path: Path) -> Path:
    return path.with_name(f".{path.name}.init")


def mark_initialised(path: Path) -> None:
    """Remember that the database `path` exists and holds a schema."""
    folder, name = os.path.split(path)
    if os.path.exists(os.path.join(folder, f".{name}.init")):
        return
    with contextlib.suppress(OSError):
        _initialised_marker(path).touch(mode=0o600)


def lost_reason(path: Path) -> str | None:
    """Why `path` must not be created anew: it held a memory that is gone. None if it may."""
    with contextlib.suppress(OSError):
        if os.stat(path).st_size > 0:
            return None  # the usual case, on every open: one system call
    # The marker is read first: it is written only after the file has content.
    known = _initialised_marker(path).exists()
    wal = path.with_name(path.name + "-wal")
    with contextlib.suppress(OSError):
        known = known or wal.stat().st_size > 0
    try:
        state = path.stat()
    except FileNotFoundError:
        return "missing" if known else None
    except OSError:
        return None
    if state.st_size == 0 and (known or time.time() - state.st_mtime > _NEW_FILE_SECONDS):
        return "empty (0 bytes)"
    return None


def check_not_lost(path: Path) -> None:
    """Raise `StoreDamagedError` instead of letting an empty memory replace a lost one."""
    reason = lost_reason(path)
    if reason is None:
        return
    record(path, f"the file is {reason}")
    raise StoreDamagedError(
        f"The memory file {path.name} is {reason}. It was not replaced by an empty one. "
        "Restore it with `ingatan restore <backup folder>` (`ingatan doctor` names the newest "
        f"one). To start over with an empty memory instead, delete {path} and "
        f"{_initialised_marker(path)}.",
        file=path.name,
        lost=True,
    )


def problem(path: Path, *, full: bool = False) -> str | None:
    """What SQLite finds wrong with `path` on a read-only connection, or None when clean.

    `quick_check` by default, `integrity_check` with `full`. Raises
    `sqlite3.OperationalError` when the file is busy: that says nothing either way.
    """
    reason = lost_reason(path)
    if reason is not None:
        return f"the file is {reason}"
    pragma = "integrity_check" if full else "quick_check"
    try:
        conn = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)
        try:
            conn.execute("PRAGMA busy_timeout = 2000")
            found = [str(row[0]) for row in conn.execute(f"PRAGMA {pragma}").fetchmany(3)]
        finally:
            conn.close()
    except sqlite3.Error as exc:
        if is_busy(exc):
            raise
        return str(exc)
    return None if found == ["ok"] else "; ".join(found)


def read(home: Path) -> dict[str, dict[str, str]]:
    """The recorded damage: `{file name: {"first_seen": ..., "error": ...}}`."""
    try:
        data: Any = json.loads((home / MARKER_NAME).read_text(encoding="utf-8"))
        return {str(name): dict(entry) for name, entry in data.items()}
    except (OSError, ValueError, TypeError, AttributeError):
        return {}


def _write(home: Path, entries: dict[str, dict[str, str]]) -> None:
    path = home / MARKER_NAME
    with contextlib.suppress(OSError):
        if not entries:
            path.unlink(missing_ok=True)
            return
        temporary = home / f".{MARKER_NAME}.{os.getpid()}"
        temporary.write_text(json.dumps(entries, indent=1) + "\n", encoding="utf-8")
        temporary.chmod(0o600)
        os.replace(temporary, path)


def record(path: Path, error: str) -> None:
    """Note that the database `path` is damaged. The first time seen is kept."""
    entries = read(path.parent)
    old = entries.get(path.name, {})
    first = old.get("first_seen") or timeutil.iso(timeutil.now())
    entry = {"first_seen": first, "error": error[:300]}
    if entry != old:
        entries[path.name] = entry
        _write(path.parent, entries)


def clear(path: Path) -> None:
    entries = read(path.parent)
    if entries.pop(path.name, None) is not None:
        _write(path.parent, entries)


def note(path: Path, exc: BaseException) -> bool:
    """Record `exc` against `path` if it is damage. Returns whether it is."""
    if not is_damage(exc):
        return False
    try:
        found = problem(path)
    except sqlite3.Error:
        found = None
    record(path, found or str(exc))
    return True


def note_failure(paths: Sequence[Path], exc: BaseException) -> str | None:
    """For a damage error from a connection over several files: record the ones that fail
    a check (the first one when none does) and return the first one's name."""
    if not is_damage(exc) or not paths:
        return None
    if isinstance(exc, StoreDamagedError):
        return exc.file
    bad: list[tuple[Path, str]] = []
    for full in (False, True):
        for path in paths:
            with contextlib.suppress(sqlite3.Error):
                found = problem(path, full=full)
                if found is not None:
                    bad.append((path, found))
        if bad:
            break
    for path, found in bad or [(paths[0], str(exc))]:
        record(path, found)
    return (bad[0][0] if bad else paths[0]).name


def agent_message(file: str | None, *, lost: bool = False) -> str:
    """What a tool tells the agent. File names only: it may go to a remote client."""
    name = f" {file}" if file else ""
    state = "is missing or empty" if lost else "is damaged"
    fix = "`ingatan restore` (see `ingatan doctor`)" if lost else "`ingatan repair`"
    return (
        f"The memory file{name} {state}: nothing is being saved. Tell the user to run "
        f"`ingatan doctor` and then {fix}."
    )


def recheck(home: Path) -> list[str]:
    """Check the recorded files again, forget the ones that are fine, return the rest."""
    still: list[str] = []
    for name in read(home):
        path = home / name
        try:
            found = problem(path, full=True) if path.exists() else lost_reason(path)
        except sqlite3.Error:
            found = "busy"
        if found is None:
            clear(path)
        else:
            still.append(name)
    return still


def notice(home: Path, names: Sequence[str]) -> str:
    """One line for the start of a session while one of `names` is damaged, else ""."""
    if not (home / MARKER_NAME).exists():
        return ""
    bad = [name for name in recheck(home) if name in {f"{n}.db" for n in names}]
    if not bad:
        return ""
    return (
        f"Warning: the Ingatan memory file {', '.join(bad)} is damaged or missing, and new "
        "memories are not being saved. Tell the user to run `ingatan doctor`, then "
        "`ingatan repair`."
    )
