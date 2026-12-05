"""Copy Ingatan database files safely while they may be in use, and put copies back.

A database in WAL mode cannot be copied with `cp` while a server writes to it: the copy may
hold half a write, or miss what is still in the write-ahead log. SQLite's online backup API
reads through the database itself and yields a consistent copy, so `backup_database` uses
it. `restore_database` does the same the other way round, writing into the live file
through SQLite (the WAL and the other connections stay consistent), after
`check_database` has made sure the copy is an intact Ingatan database.

This module knows paths only. Which files make up a business, and where they live, is
decided by the caller (`ingatan backup` / `ingatan restore`).
"""

from __future__ import annotations

import contextlib
import json
import os
import sqlite3
from dataclasses import dataclass
from pathlib import Path

from ingatan.errors import ValidationError

__all__ = [
    "MANIFEST_NAME",
    "BackupManifest",
    "backup_database",
    "check_database",
    "read_manifest",
    "restore_database",
    "write_manifest",
]

MANIFEST_NAME = "ingatan-backup.json"
# Tables every Ingatan database has (`0001_initial.sql`).
_REQUIRED_TABLES = frozenset({"facts", "log", "proposals"})


@dataclass(frozen=True)
class BackupManifest:
    """What a backup folder holds: when it was made, by which version, and its files."""

    created_at: str
    version: str
    databases: list[str]
    other_files: list[str]


def _private_file(path: Path) -> None:
    with contextlib.suppress(OSError):
        path.chmod(0o600)


def _open_read_only(path: Path) -> sqlite3.Connection:
    return sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)


def backup_database(source: Path, target: Path) -> None:
    """Write a consistent copy of the database `source` to the new file `target`."""
    if target.exists():
        raise ValidationError(f"{target} already exists.")
    src = _open_read_only(source)
    try:
        dst = sqlite3.connect(target)
        try:
            src.backup(dst)
            # One self-contained file: no -wal or -shm beside it.
            dst.execute("PRAGMA journal_mode = DELETE")
        finally:
            dst.close()
    finally:
        src.close()
    _private_file(target)


def check_database(path: Path) -> None:
    """Raise `ValidationError` unless `path` is an intact SQLite file of Ingatan."""
    try:
        conn = _open_read_only(path)
    except sqlite3.Error as exc:
        raise ValidationError(f"{path} cannot be opened: {exc}") from exc
    try:
        result = conn.execute("PRAGMA integrity_check").fetchone()
        tables = {
            str(row[0])
            for row in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")
        }
    except sqlite3.Error as exc:
        raise ValidationError(f"{path} is not a readable SQLite database: {exc}") from exc
    finally:
        conn.close()
    if result is None or result[0] != "ok":
        raise ValidationError(f"{path} failed SQLite's integrity check.")
    missing = _REQUIRED_TABLES - tables
    if missing:
        raise ValidationError(
            f"{path} is not an Ingatan database (no {', '.join(sorted(missing))} table)."
        )


def restore_database(source: Path, target: Path) -> None:
    """Replace the content of the database `target` with the copy `source`.

    Written through SQLite, so an open write-ahead log of `target` is handled. The caller
    stops every Ingatan process first: a server that keeps the file open would go on with
    caches of what it read before.
    """
    check_database(source)
    src = _open_read_only(source)
    try:
        dst = sqlite3.connect(target)
        try:
            src.backup(dst)
            with contextlib.suppress(sqlite3.Error):
                dst.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()
        finally:
            dst.close()
    finally:
        src.close()
    _private_file(target)


def write_manifest(folder: Path, manifest: BackupManifest) -> None:
    path = folder / MANIFEST_NAME
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        json.dump(manifest.__dict__, handle, indent=1, ensure_ascii=False)
        handle.write("\n")


def read_manifest(folder: Path) -> BackupManifest:
    """The manifest of a backup folder. Raises `ValidationError` when it is not one."""
    path = folder / MANIFEST_NAME
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise ValidationError(
            f"{folder} is not an Ingatan backup (no {MANIFEST_NAME}). Make one with "
            "`ingatan backup`."
        ) from exc
    except (OSError, ValueError) as exc:
        raise ValidationError(f"Cannot read {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ValidationError(f"{path} does not hold a JSON object.")
    databases = data.get("databases")  # pyright: ignore[reportUnknownMemberType,reportUnknownVariableType]
    others = data.get("other_files", [])  # pyright: ignore[reportUnknownMemberType,reportUnknownVariableType]
    if not isinstance(databases, list) or not isinstance(others, list):
        raise ValidationError(f"{path} does not list its files.")
    names = [str(n) for n in databases]  # pyright: ignore[reportUnknownVariableType,reportUnknownArgumentType]
    other_names = [str(n) for n in others]  # pyright: ignore[reportUnknownVariableType,reportUnknownArgumentType]
    for name in [*names, *other_names]:
        if Path(name).name != name or name in ("", ".", ".."):
            raise ValidationError(f"{path} names a file outside the backup: {name!r}.")
    return BackupManifest(
        created_at=str(data.get("created_at", "")),  # pyright: ignore[reportUnknownMemberType,reportUnknownArgumentType]
        version=str(data.get("version", "")),  # pyright: ignore[reportUnknownMemberType,reportUnknownArgumentType]
        databases=names,
        other_files=other_names,
    )
