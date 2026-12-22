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
import shutil
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path

from ingatan.db import LATEST_VERSION
from ingatan.errors import ValidationError

__all__ = [
    "MANIFEST_NAME",
    "BackupManifest",
    "backup_database",
    "check_database",
    "newest_clean_backup",
    "preserve_database",
    "read_manifest",
    "remove_database_files",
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
    # Databases SQLite could not read, kept as raw file copies (with their -wal and -shm):
    # `databases` does not list them, and a restore never puts them back as they are.
    unreadable: list[str] = field(default_factory=lambda: [])
    note: str = ""


def _private_file(path: Path) -> None:
    if path.exists():
        with contextlib.suppress(OSError):
            path.chmod(0o600)


def _private_db_files(path: Path) -> None:
    for suffix in _SUFFIXES:
        _private_file(_with_suffix(path, suffix))


def _precreate_private(path: Path, *, exclusive: bool) -> None:
    """Create `path` with mode 0600 before SQLite writes to it, avoiding a 0644 window.

    A file that is already there is left unopened: closing a descriptor of a live database
    would drop this process's SQLite locks on it (see `ingatan.db._ensure_private_file`).
    """
    if os.name == "nt":
        if exclusive and path.exists():
            raise ValidationError(f"{path} already exists.")
        return
    target = path if exclusive else os.path.realpath(path)
    try:
        os.close(os.open(target, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600))
    except FileExistsError as exc:
        if exclusive:
            raise ValidationError(f"{path} already exists.") from exc
    _private_file(path)


def _open_read_only(path: Path) -> sqlite3.Connection:
    return sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)


_SUFFIXES = ("", "-wal", "-shm")


def _with_suffix(path: Path, suffix: str) -> Path:
    return path.with_name(path.name + suffix)


def preserve_database(source: Path, target: Path) -> bool:
    """Keep a copy of the current database `source` as `target`. True when it is a raw copy.

    A readable database is copied through SQLite (`backup_database`). When SQLite refuses
    because the file is damaged (`malformed`, `not a database`), the file and its -wal and
    -shm are copied byte for byte instead: they are all that is left to salvage from, and
    the caller can then replace the file. Anything else (a locked file, no permission) is
    raised as it is: that is not damage.
    """
    try:
        backup_database(source, target)
    except sqlite3.OperationalError:
        target.unlink(missing_ok=True)
        raise
    except sqlite3.DatabaseError:
        for suffix in _SUFFIXES:
            _with_suffix(target, suffix).unlink(missing_ok=True)  # the failed copy's leftovers
        for suffix in _SUFFIXES:
            original = _with_suffix(source, suffix)
            if original.is_file():
                shutil.copyfile(original, _with_suffix(target, suffix))
                _private_file(_with_suffix(target, suffix))
        return True
    return False


def remove_database_files(path: Path) -> None:
    """Delete the database `path` with its -wal and -shm, so a fresh file can take its place."""
    for suffix in _SUFFIXES:
        _with_suffix(path, suffix).unlink(missing_ok=True)


def backup_database(source: Path, target: Path) -> None:
    """Write a consistent copy of the database `source` to the new file `target`."""
    _precreate_private(target, exclusive=True)
    try:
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
    except BaseException:
        remove_database_files(target)
        raise
    _private_db_files(target)


def check_database(path: Path) -> None:
    """Raise `ValidationError` unless `path` is an intact SQLite file of Ingatan."""
    try:
        conn = _open_read_only(path)
    except sqlite3.Error as exc:
        raise ValidationError(f"{path} cannot be opened: {exc}") from exc
    try:
        version = int(conn.execute("PRAGMA user_version").fetchone()[0])
        if version > LATEST_VERSION:
            # Checked first: a newer schema may hold what this version cannot judge.
            raise ValidationError(
                f"{path} was made by a newer Ingatan (schema version {version}; this one "
                f"knows up to {LATEST_VERSION}). Upgrade Ingatan, then restore it. "
                "Nothing was changed."
            )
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


def newest_clean_backup(backups: Path, name: str) -> Path | None:
    """The most recent backup folder under `backups` whose copy of `name` checks clean."""
    copies = sorted(backups.glob(f"*/{name}"), key=lambda p: p.stat().st_mtime, reverse=True)
    for copy in copies:
        if copy.parent.name.startswith("pre-repair-"):
            continue
        try:
            read_manifest(copy.parent)
            check_database(copy)
        except (OSError, ValidationError):
            continue
        return copy.parent
    return None


def restore_database(source: Path, target: Path) -> None:
    """Replace the content of the database `target` with the copy `source`.

    Written through SQLite, so an open write-ahead log of `target` is handled. The caller
    stops every Ingatan process first: a server that keeps the file open would go on with
    caches of what it read before.
    """
    check_database(source)
    _precreate_private(target, exclusive=False)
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
    _private_db_files(target)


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
    raw = data.get("unreadable", [])  # pyright: ignore[reportUnknownMemberType,reportUnknownVariableType]
    if not isinstance(databases, list) or not isinstance(others, list) or not isinstance(raw, list):
        raise ValidationError(f"{path} does not list its files.")
    names = [str(n) for n in databases]  # pyright: ignore[reportUnknownVariableType,reportUnknownArgumentType]
    other_names = [str(n) for n in others]  # pyright: ignore[reportUnknownVariableType,reportUnknownArgumentType]
    raw_names = [str(n) for n in raw]  # pyright: ignore[reportUnknownVariableType,reportUnknownArgumentType]
    for name in [*names, *other_names, *raw_names]:
        if Path(name).name != name or name in ("", ".", ".."):
            raise ValidationError(f"{path} names a file outside the backup: {name!r}.")
    return BackupManifest(
        created_at=str(data.get("created_at", "")),  # pyright: ignore[reportUnknownMemberType,reportUnknownArgumentType]
        version=str(data.get("version", "")),  # pyright: ignore[reportUnknownMemberType,reportUnknownArgumentType]
        databases=names,
        other_files=other_names,
        unreadable=raw_names,
        note=str(data.get("note", "")),  # pyright: ignore[reportUnknownMemberType,reportUnknownArgumentType]
    )
