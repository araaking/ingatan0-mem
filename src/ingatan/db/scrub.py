"""Finish erasing deleted bytes: optimise the full-text indexes and empty the WAL.

The WAL can only be truncated while nobody reads an older snapshot. The wait for that is
short; a scrub that does not get through, or whose process dies first, leaves
`.<name>.db.scrub` beside the database (`mark`) and is completed by the next delete, or the
next time the file is opened by a server or command.
"""

from __future__ import annotations

import contextlib
import json
import sqlite3
import time
import unicodedata
from collections.abc import Sequence
from pathlib import Path

from ingatan.errors import ScrubPendingError

__all__ = [
    "BUDGET_SECONDS",
    "complete_pending",
    "drop_waiting_turns",
    "mark",
    "pending_error",
    "quotes_sql",
    "scrub",
]

BUDGET_SECONDS = 4.0
_ALL_TABLES = ("facts_fts", "facts_tri", "notes_fts", "notes_tri")
_BUSY_MS = 100


def _marker(conn: sqlite3.Connection) -> Path | None:
    file = str(conn.execute("PRAGMA database_list").fetchone()[2] or "")
    if not file:
        return None
    path = Path(file)
    return path.with_name(f".{path.name}.scrub")


def mark(conn: sqlite3.Connection) -> None:
    """Note that `conn`'s file is owed a scrub. Call it before the deleting transaction
    commits: a process that dies right after the commit then leaves the marker, and the next
    open finishes the job. A marker left by a rolled back delete costs one idle scrub."""
    marker = _marker(conn)
    if marker is not None:
        with contextlib.suppress(OSError):
            marker.touch(mode=0o600)


def scrub(conn: sqlite3.Connection, tables: Sequence[str], *, deadline: float) -> bool:
    """Optimise `tables` and truncate the WAL, retrying until `deadline` (`time.monotonic`).

    True only when the WAL is empty, so nothing deleted before the call is left in it.
    """
    marker = _marker(conn)
    if marker is not None:
        if marker.exists():
            tables = _ALL_TABLES  # an earlier scrub may have been for other tables
        mark(conn)
    previous = int(conn.execute("PRAGMA busy_timeout").fetchone()[0])
    conn.execute(f"PRAGMA busy_timeout = {_BUSY_MS}")
    optimised = False
    delay = 0.05
    try:
        while True:
            try:
                if not optimised:
                    for table in tables:
                        conn.execute(f"INSERT INTO {table} ({table}) VALUES ('optimize')")
                    optimised = True
                if not conn.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()[0]:
                    if marker is not None:
                        marker.unlink(missing_ok=True)
                    return True
            except sqlite3.OperationalError as exc:
                text = str(exc).lower()
                if "locked" not in text and "busy" not in text:
                    raise
            if time.monotonic() >= deadline:
                return False
            time.sleep(delay)
            delay = min(delay * 2, 0.25)
    finally:
        conn.execute(f"PRAGMA busy_timeout = {previous}")


def complete_pending(conn: sqlite3.Connection, *, wait: float = 0.5) -> bool:
    """Finish a scrub an earlier delete left behind. True when none is left."""
    marker = _marker(conn)
    if marker is None or not marker.exists():
        return True
    return scrub(conn, _ALL_TABLES, deadline=time.monotonic() + wait)


def pending_error(what: str) -> ScrubPendingError:
    return ScrubPendingError(
        f"{what} was deleted, but another process kept the database busy (it is still "
        "reading it), so the scrub is pending: the old bytes may still be in the write-ahead "
        "log. It is completed by the next forget, by the next server start or `ingatan` "
        "command (`ingatan gc`), once that process has finished."
    )


def _spellings(text: str) -> list[str]:
    """`text` as it is and in both Unicode forms: turns and facts saved before letters were
    composed at write time hold what the client sent."""
    forms = (text, unicodedata.normalize("NFC", text), unicodedata.normalize("NFD", text))
    return list(dict.fromkeys(forms))


def quotes_sql(text: str) -> tuple[str, dict[str, str]]:
    """SQL (and its parameters) for the rows of `episodes` that quote `text` word for word."""
    params = {f"quote{n}": form for n, form in enumerate(_spellings(text))}
    tests = [
        f"instr({column}, :{name}) > 0"
        for name in params
        for column in ("user_text", "assistant_text")
    ]
    return " OR ".join(tests), params


def drop_waiting_turns(home: Path, text: str, *, agent: str | None = None) -> None:
    """Delete the hooks' waiting turns (`<home>/pending/`) that quote `text` word for word.

    A turn waiting there may later become an episode, so what `forget` removes must go from it
    too. `agent` limits this to that agent's turns (and those that name no agent).
    """
    folder = home / "pending"
    for pattern in ("*.json", "*.claimed"):
        for path in folder.glob(pattern):
            try:
                body = json.loads(path.read_text(encoding="utf-8"))
                if agent is not None and body.get("agent") not in (None, agent):
                    continue
                turn = [str(body.get(key) or "") for key in ("prompt", "reply")]
                if any(form in part for form in _spellings(text) for part in turn):
                    path.unlink()
            except (OSError, ValueError, AttributeError):
                continue
