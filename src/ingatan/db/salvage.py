"""Find out what is damaged in a database file, and get the rows back.

Everything here works on copies, except `rebuild_in_place` and `swap`, which the caller
runs holding the store exclusively (`db.lock`) after keeping a raw copy. Damage to indexes
only is rebuilt in the file. Anything else is copied row by row into a fresh file: only
rows a `SELECT` returns, so nothing that was deleted comes back from a free page.
"""

from __future__ import annotations

import os
import shutil
import sqlite3
import struct
import tempfile
from dataclasses import dataclass
from pathlib import Path

from ingatan import db
from ingatan.db import health

__all__ = [
    "Plan",
    "SalvageError",
    "TableReport",
    "copy_raw",
    "damaged_objects",
    "diagnose",
    "plan",
    "problems",
    "rebuild_in_place",
    "salvage",
    "swap",
]

_MAX_ROWID = 2**63 - 1
# A bound on the bad regions probed in one table, so a hopeless file ends.
_MAX_BAD_REGIONS = 5000
_TABLES_FIRST = ("facts", "notes")  # parents of the foreign keys
_DERIVED = frozenset({"fact_entities"})  # filled again by the triggers on `facts`
_ORPHANS = (
    ("fact_dates", "fact_seq NOT IN (SELECT seq FROM facts)"),
    ("fact_embeddings", "fact_id NOT IN (SELECT id FROM facts)"),
    ("note_embeddings", "note_id NOT IN (SELECT id FROM notes)"),
    ("note_links", "note_id NOT IN (SELECT id FROM notes)"),
)


class SalvageError(Exception):
    """Nothing can be read from the file; a backup is the only way back."""


@dataclass(frozen=True)
class TableReport:
    table: str
    kept: int
    lost: int | None  # None: rows are missing and their number cannot be told


def _quoted(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def _fts_tables(conn: sqlite3.Connection) -> list[str]:
    rows = conn.execute(
        "SELECT name, sql FROM sqlite_master WHERE type = 'table' AND sql IS NOT NULL"
    )
    return [
        str(name)
        for name, sql in rows
        if "using fts5(" in str(sql).lower().replace("using fts5 (", "using fts5(")
    ]


def problems(conn: sqlite3.Connection) -> list[str]:
    """`integrity_check` plus the FTS5 check. `conn` must be on a copy: the latter writes."""
    try:
        found = [str(row[0]) for row in conn.execute("PRAGMA integrity_check")]
    except sqlite3.DatabaseError as exc:
        return [str(exc)]
    found = [] if found == ["ok"] else found
    try:
        tables = _fts_tables(conn)
    except sqlite3.DatabaseError as exc:
        return [*found, str(exc)]
    for table in tables:
        quoted = _quoted(table)
        try:
            conn.execute(f"INSERT INTO {quoted} ({quoted}) VALUES ('integrity-check')")
        except sqlite3.DatabaseError as exc:
            found.append(f"full-text index {table}: {exc}")
    conn.rollback()
    return found


def damaged_objects(conn: sqlite3.Connection, found: list[str]) -> list[str]:
    """Names of the tables and indexes the messages of `problems` point at."""
    try:
        rows = conn.execute("SELECT name, rootpage FROM sqlite_master").fetchall()
    except sqlite3.DatabaseError:
        return []
    text = "\n".join(found)
    words = set(text.replace(",", " ").replace(":", " ").replace(".", " ").split())
    named = {str(name) for name, _ in rows if str(name) in words}
    for name, root in rows:
        if root and f"Tree {root} page" in text:
            named.add(str(name))
    return sorted(named)


def rebuild_in_place(path: Path) -> bool:
    """Rebuild the full-text and ordinary indexes of `path`. True when it then checks clean."""
    try:
        conn = sqlite3.connect(str(path), isolation_level=None)
        try:
            conn.execute("PRAGMA busy_timeout = 10000")
            conn.execute("PRAGMA secure_delete = ON")
            for table in _fts_tables(conn):
                quoted = _quoted(table)
                conn.execute(f"INSERT INTO {quoted} ({quoted}) VALUES ('rebuild')")
            conn.execute("REINDEX")
            if problems(conn):
                return False
            # An index that lost entries of its own would search less than the table holds.
            for index, table in (
                ("facts_fts", "facts"),
                ("facts_tri", "facts"),
                ("notes_fts", "notes"),
                ("notes_tri", "notes"),
            ):
                counts = [
                    conn.execute(f"SELECT count(*) FROM {name}").fetchone()[0]
                    for name in (index, table)
                ]
                if counts[0] != counts[1]:
                    return False
            return True
        finally:
            conn.close()
    except sqlite3.DatabaseError:
        return False


def _pad_truncated(path: Path) -> None:
    """Give a cut-off copy back the length its header names, so the pages before the cut
    can be read. Plain file access: `path` is a copy nothing has open."""
    with path.open("rb") as handle:
        header = handle.read(100)
    if len(header) < 100 or not header.startswith(b"SQLite format 3\x00"):
        return
    page_size = struct.unpack(">H", header[16:18])[0]
    page_size = 65536 if page_size == 1 else page_size
    expected = page_size * struct.unpack(">I", header[28:32])[0]
    if path.stat().st_size < expected:
        os.truncate(path, expected)


def _columns(conn: sqlite3.Connection, table: str) -> list[sqlite3.Row]:
    return conn.execute(f"PRAGMA table_info({_quoted(table)})").fetchall()


def _expected_rows(src: sqlite3.Connection, dst: sqlite3.Connection, table: str) -> int | None:
    """The row count an intact index of `table` still tells, if any."""
    counts: list[int] = []
    for row in dst.execute(f"PRAGMA index_list({_quoted(table)})").fetchall():
        if row[4]:  # a partial index counts only some rows
            continue
        try:
            counts.append(
                src.execute(
                    f"SELECT count(*) FROM {_quoted(table)} INDEXED BY {_quoted(str(row[1]))}"
                ).fetchone()[0]
            )
        except sqlite3.DatabaseError:
            continue
    return max(counts, default=None)


def _next_readable(src: sqlite3.Connection, table: str, bad: int) -> int | None:
    """The lowest rowid above `bad` at which a seek works again."""
    probe = f"SELECT rowid FROM {_quoted(table)} NOT INDEXED WHERE rowid >= ? LIMIT 1"

    def works(start: int) -> bool:
        try:
            src.execute(probe, (start,)).fetchall()
        except sqlite3.DatabaseError:
            return False
        return True

    step = 1
    while True:
        start = min(bad + step, _MAX_ROWID)
        if works(start):
            break
        if start == _MAX_ROWID:
            return None
        step *= 2
    low, high = bad + step // 2, start
    while high - low > 1:
        middle = (low + high) // 2
        low, high = (low, middle) if works(middle) else (middle, high)
    return high


def _read_rowid_table(
    src: sqlite3.Connection, table: str, names: list[str]
) -> tuple[dict[int, tuple[object, ...]], bool]:
    """Every readable row of `table` by rowid, and whether anything could not be read."""
    select = f"SELECT rowid, {', '.join(map(_quoted, names))} FROM {_quoted(table)} NOT INDEXED"
    rows: dict[int, tuple[object, ...]] = {}
    damaged = False
    start = -_MAX_ROWID - 1
    for _ in range(_MAX_BAD_REGIONS):
        try:
            for row in src.execute(f"{select} WHERE rowid >= ? ORDER BY rowid", (start,)):
                rows[row[0]] = tuple(row[1:])
                start = row[0] + 1
            return rows, damaged
        except sqlite3.DatabaseError:
            damaged = True
        # The row at `start` may be fine: the error can come from the one after it.
        try:
            one = src.execute(f"{select} WHERE rowid >= ? ORDER BY rowid LIMIT 1", (start,))
            row = one.fetchone()
        except sqlite3.DatabaseError:
            row = None
        if row is not None and row[0] < _MAX_ROWID:
            rows[row[0]] = tuple(row[1:])
            start = row[0] + 1
            continue
        found = _next_readable(src, table, start)
        if found is None:
            break
        start = found
    # What lies beyond a region that cannot be passed may still be reached from the end.
    try:
        for row in src.execute(f"{select} WHERE rowid >= ? ORDER BY rowid DESC", (start,)):
            rows[row[0]] = tuple(row[1:])
    except sqlite3.DatabaseError:
        damaged = True
    return rows, damaged


def _read_keyed_table(
    src: sqlite3.Connection, table: str, names: list[str], key: list[str]
) -> tuple[list[tuple[object, ...]], bool]:
    """A `WITHOUT ROWID` table, read from both ends of its primary key."""
    select = f"SELECT {', '.join(map(_quoted, names))} FROM {_quoted(table)}"
    at = [names.index(name) for name in key]
    rows: dict[tuple[object, ...], tuple[object, ...]] = {}
    for direction in ("ASC", "DESC"):
        order = ", ".join(f"{_quoted(name)} {direction}" for name in key)
        try:
            for row in src.execute(f"{select} ORDER BY {order}"):
                rows[tuple(row[i] for i in at)] = tuple(row)
        except sqlite3.DatabaseError:
            continue
        return list(rows.values()), direction == "DESC"
    return list(rows.values()), True


def _copy_table(src: sqlite3.Connection, dst: sqlite3.Connection, table: str) -> TableReport:
    info = _columns(dst, table)
    try:
        there = {str(row[1]) for row in _columns(src, table)}
        if not there:
            return TableReport(table, 0, None)
    except sqlite3.DatabaseError:
        return TableReport(table, 0, None)
    names = [str(row[1]) for row in info if str(row[1]) in there]
    key = [str(row[1]) for row in sorted(info, key=lambda r: r[5]) if row[5]]
    sql = str(
        dst.execute("SELECT sql FROM sqlite_master WHERE name = ?", (table,)).fetchone()[0]
    ).upper()
    if "WITHOUT ROWID" in sql:
        rows, damaged = _read_keyed_table(src, table, names, key)
        columns = names
    else:
        by_rowid, damaged = _read_rowid_table(src, table, names)
        aliased = len(key) == 1 and any(
            str(row[1]) == key[0] and str(row[2]).upper() == "INTEGER" for row in info
        )
        columns = names if aliased else ["rowid", *names]
        rows = [
            values if aliased else (rowid, *values) for rowid, values in sorted(by_rowid.items())
        ]
    insert = (
        f"INSERT OR IGNORE INTO {_quoted(table)} ({', '.join(map(_quoted, columns))}) "
        f"VALUES ({', '.join('?' * len(columns))})"
    )
    kept = refused = 0
    dst.execute("BEGIN")
    for values in rows:
        try:
            added = dst.execute(insert, values).rowcount > 0
        except (sqlite3.DatabaseError, UnicodeError, OverflowError):
            added = False  # a value that no longer fits its column
        kept += added
        refused += not added
    dst.execute("COMMIT")
    if not damaged:
        return TableReport(table, kept, refused)
    expected = _expected_rows(src, dst, table)
    return TableReport(table, kept, None if expected is None else max(expected - kept, refused))


def _tables_to_copy(dst: sqlite3.Connection) -> list[str]:
    rows = dst.execute("SELECT name, sql FROM sqlite_master WHERE type = 'table'").fetchall()
    virtual = [str(n) for n, sql in rows if str(sql).upper().startswith("CREATE VIRTUAL")]
    names = [
        str(n)
        for n, _ in rows
        if str(n) not in virtual
        and str(n) not in _DERIVED
        and not str(n).startswith(("sqlite_", *(f"{v}_" for v in virtual)))
    ]
    return sorted(names, key=lambda n: (n not in _TABLES_FIRST, n))


def _restore_sequences(src: sqlite3.Connection, dst: sqlite3.Connection) -> None:
    """Keep ids of deleted or lost rows from being handed out again."""
    try:
        old = {str(n): int(s) for n, s in src.execute("SELECT name, seq FROM sqlite_sequence")}
    except (sqlite3.DatabaseError, TypeError, ValueError):
        return
    for name, seq in old.items():
        current = dst.execute("SELECT seq FROM sqlite_sequence WHERE name = ?", (name,)).fetchone()
        if current is None:
            dst.execute("INSERT INTO sqlite_sequence (name, seq) VALUES (?, ?)", (name, seq))
        elif int(current[0]) < seq:
            dst.execute("UPDATE sqlite_sequence SET seq = ? WHERE name = ?", (seq, name))


def salvage(source: Path, target: Path) -> list[TableReport]:
    """Copy the live rows of `source` (a copy, never the live file) into the new `target`.

    `target` ends up at the current schema, checked, as one file without a WAL. Raises
    `SalvageError` when `source` cannot be read at all or the result does not check clean.
    """
    _pad_truncated(source)
    try:
        src = sqlite3.connect(str(source), isolation_level=None)
    except sqlite3.Error as exc:
        raise SalvageError(str(exc)) from exc
    try:
        src.text_factory = lambda raw: raw.decode("utf-8", "replace")
        try:
            version = int(src.execute("PRAGMA user_version").fetchone()[0])
            application = int(src.execute("PRAGMA application_id").fetchone()[0])
            src.execute("SELECT count(*) FROM sqlite_master").fetchone()
        except sqlite3.DatabaseError as exc:
            raise SalvageError(str(exc)) from exc
        if not 0 < version <= db.LATEST_VERSION:
            raise SalvageError(f"schema version {version} is not one this Ingatan can rebuild")
        dst = sqlite3.connect(str(target), isolation_level=None)
        try:
            dst.row_factory = sqlite3.Row
            dst.execute("PRAGMA secure_delete = ON")
            # Built at the version of the source, so later migrations transform the rows.
            db.migrate(dst, [m for m in db.load_migrations() if m.version <= version])
            reports = [_copy_table(src, dst, table) for table in _tables_to_copy(dst)]
            _restore_sequences(src, dst)
            present = {str(r[0]) for r in dst.execute("SELECT name FROM sqlite_master")}
            for table, orphan in _ORPHANS:
                if table in present:
                    gone = dst.execute(f"DELETE FROM {table} WHERE {orphan}").rowcount
                    reports = [
                        TableReport(
                            r.table,
                            r.kept - gone,
                            None if r.lost is None else r.lost + gone,
                        )
                        if r.table == table and gone > 0
                        else r
                        for r in reports
                    ]
            if any(r.table == "fact_dates" and r.lost != 0 for r in reports):
                application = 0  # dates are derived from the text: have them filled again
            dst.execute(f"PRAGMA application_id = {application}")
            db.migrate(dst)
        finally:
            dst.close()
    except sqlite3.DatabaseError as exc:
        raise SalvageError(str(exc)) from exc
    finally:
        src.close()
    done = db.connect(target, track=False)  # backfills and the global log id floor
    try:
        done.execute("PRAGMA journal_mode = DELETE")
        left = problems(done)
    finally:
        done.close()
    if left:
        raise SalvageError(f"the rebuilt file does not check clean: {'; '.join(left[:3])}")
    return reports


def swap(candidate: Path, live: Path) -> None:
    """Put `candidate` where `live` is. The caller holds the store exclusively and has kept
    a raw copy of `live` with its -wal."""
    # First: a WAL left beside the new file would be replayed into it.
    for suffix in ("-wal", "-shm", "-journal"):
        live.with_name(live.name + suffix).unlink(missing_ok=True)
    os.replace(candidate, live)
    live.with_name(f".{live.name}.scrub").unlink(missing_ok=True)


def copy_raw(path: Path, folder: Path) -> Path:
    """Byte copy of a database with its -wal and -shm. Only for a process that has no
    connection to `path` and holds the store exclusively."""
    folder.mkdir(parents=True, exist_ok=True, mode=0o700)
    for suffix in ("", "-wal", "-shm"):
        original = path.with_name(path.name + suffix)
        if original.is_file():
            copied = folder / original.name
            shutil.copyfile(original, copied)
            copied.chmod(0o600)
    return folder / path.name


@dataclass(frozen=True)
class Plan:
    """What `repair` would do with one database."""

    name: str
    action: str  # "healthy", "rebuild", "salvage" or "restore"
    found: str = ""
    objects: tuple[str, ...] = ()
    tables: tuple[TableReport, ...] = ()
    candidate: Path | None = None  # the salvaged file, for `swap`


def _examine(copy: Path) -> tuple[list[str], list[str]]:
    try:
        conn = sqlite3.connect(str(copy))
        try:
            found = problems(conn)
            return found, damaged_objects(conn, found)
        finally:
            conn.close()
    except sqlite3.DatabaseError as exc:
        return [str(exc)], []


def plan(path: Path, work: Path) -> Plan:
    """Try the repair of `path` on copies under `work`. The live file is not changed."""
    reason = health.lost_reason(path)
    if reason is not None:
        return Plan(path.name, "restore", f"the file is {reason}")
    found, objects = _examine(copy_raw(path, work / "check"))
    if not found:
        return Plan(path.name, "healthy")
    summary = "; ".join(found[:3])[:300]
    if rebuild_in_place(copy_raw(path, work / "rebuild")):
        return Plan(path.name, "rebuild", summary, tuple(objects))
    (work / "new").mkdir(exist_ok=True, mode=0o700)
    candidate = work / "new" / path.name
    try:
        tables = salvage(copy_raw(path, work / "salvage"), candidate)
    except SalvageError as exc:
        return Plan(path.name, "restore", f"{summary} (cannot be salvaged: {exc})", tuple(objects))
    return Plan(path.name, "salvage", summary, tuple(objects), tuple(tables), candidate)


def diagnose(path: Path) -> tuple[list[str], bool]:
    """For `doctor`, while servers may run: (damaged objects, fixable without losing rows).

    Works on a copy taken through SQLite; a file it cannot copy that way is not fixable in
    place."""
    with tempfile.TemporaryDirectory(prefix=".doctor-", dir=path.parent) as folder:
        copy = Path(folder) / path.name
        try:
            source = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)
            try:
                target = sqlite3.connect(str(copy))
                try:
                    source.backup(target)
                finally:
                    target.close()
            finally:
                source.close()
        except sqlite3.Error:
            return [], False
        copy.chmod(0o600)
        _, objects = _examine(copy)
        return objects, rebuild_in_place(copy)
