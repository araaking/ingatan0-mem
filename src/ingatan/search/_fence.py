"""In-process monotonic delete fence preventing async vector resurrection after `forget`."""

from __future__ import annotations

import contextlib
import os
import sqlite3
import threading
from collections.abc import Iterator

__all__ = [
    "DELETE_FENCE",
    "DeleteFence",
    "conn_fence_key",
]


def conn_fence_key(conn: sqlite3.Connection) -> str:
    """Return a normalized DB identifier shared across connections to the same SQLite file."""
    try:
        for row in conn.execute("PRAGMA database_list").fetchall():
            name = row[1]
            file_path = row[2]
            if name == "main" and file_path:
                return os.path.normcase(os.path.realpath(str(file_path)))
    except sqlite3.Error:
        pass
    return f"mem:{id(conn)}"


class DeleteFence:
    """Monotonic generation fence blocking stale vector writes after a concurrent `forget`.

    A background embedder registers a `token` before reading/embedding facts. Any concurrent
    `forget` records `(db_key, item_id)` at a strictly higher generation `seq`. Before writing
    vectors inside the write transaction, the writer checks `is_blocked(token, db_key, item_id)`.
    Tombstones older than every active run are pruned automatically on `end_run`.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._seq = 0
        self._active_runs: set[int] = set()
        self._deleted: dict[tuple[str, str], int] = {}

    def register_run(self) -> int:
        """Start an async embed/store pass and return its monotonic fence token."""
        with self._lock:
            self._seq += 1
            token = self._seq
            self._active_runs.add(token)
            return token

    def end_run(self, token: int) -> None:
        """Finish an async embed/store pass and prune obsolete tombstones."""
        with self._lock:
            self._active_runs.discard(token)
            if not self._active_runs:
                self._deleted.clear()
                return
            oldest = min(self._active_runs)
            stale = [key for key, del_seq in self._deleted.items() if del_seq <= oldest]
            for key in stale:
                del self._deleted[key]

    def mark_deleted(self, db_key: str, item_id: str) -> None:
        """Record deletion of `(db_key, item_id)` at a generation strictly above active runs."""
        with self._lock:
            self._seq += 1
            if self._active_runs:
                self._deleted[(db_key, item_id)] = self._seq

    def is_blocked(self, token: int, db_key: str, item_id: str) -> bool:
        """True if `(db_key, item_id)` was deleted after `token` was registered."""
        with self._lock:
            del_seq = self._deleted.get((db_key, item_id))
            return del_seq is not None and del_seq > token

    @contextlib.contextmanager
    def guard_run(self) -> Iterator[int]:
        """Context manager registering a fence token and releasing it on exit."""
        token = self.register_run()
        try:
            yield token
        finally:
            self.end_run(token)


DELETE_FENCE = DeleteFence()
