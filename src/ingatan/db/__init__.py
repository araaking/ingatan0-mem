"""SQLite connections, transactions and numbered migrations (stdlib `sqlite3` only)."""

from __future__ import annotations

import hashlib
import os
import re
import shutil
import sqlite3
import threading
import time
import unicodedata
import weakref
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from importlib import resources
from pathlib import Path

from ingatan import timeutil
from ingatan.db import health, lock, scrub
from ingatan.db._dates import extract_fact_dates
from ingatan.errors import ConfigError, SchemaError, StoreReplacedError

__all__ = [
    "GLOBAL_LOG_OFFSET",
    "LATEST_VERSION",
    "Migration",
    "backfill_fact_dates",
    "check_capabilities",
    "connect",
    "fact_text_key",
    "load_migrations",
    "migrate",
    "normalize_fact_text",
    "release_replaced",
    "sweep_leftovers",
    "transaction",
    "transaction_group",
    "was_replaced",
]

# Log ids are AUTOINCREMENT per file, and an entry can come from the business file or
# from global.db. Ids in global.db start above this offset so a bare log id names
# exactly one entry (needed by `audit.get`, `diff` and `undo`).
GLOBAL_LOG_OFFSET = 1_000_000_000

_MIGRATION_NAME = re.compile(r"^(\d{4})_[A-Za-z0-9_]+\.sql$")
_WHITESPACE = re.compile(r"\s+")
_TRAILING_CHARS = ".!?,;: "
_CACHE_SIZE_KIB = -16384  # 16 MiB per-connection page cache
_MMAP_SIZE_BYTES = 67_108_864  # 64 MiB read mmap cap (optional per platform)
_CREATE_LOCK = threading.Lock()  # see `_ensure_private_file`
_WINDOWS_IO_PATIENCE = 2.0  # see `_enable_wal`


@dataclass(frozen=True)
class Migration:
    version: int
    name: str
    sql: str


_MIGRATIONS_CACHE: tuple[Migration, ...] | None = None


def load_migrations() -> list[Migration]:
    """Read the numbered `.sql` files shipped inside the package, in order (cached)."""
    global _MIGRATIONS_CACHE
    if _MIGRATIONS_CACHE is not None:
        return list(_MIGRATIONS_CACHE)
    folder = resources.files("ingatan.db").joinpath("migrations")
    found: list[Migration] = []
    for item in folder.iterdir():
        match = _MIGRATION_NAME.match(item.name)
        if match and item.is_file():
            found.append(
                Migration(int(match.group(1)), item.name, item.read_text(encoding="utf-8"))
            )
    found.sort(key=lambda m: m.version)
    versions = [m.version for m in found]
    if versions != list(range(1, len(versions) + 1)):
        raise SchemaError(f"Migration files are not numbered 0001, 0002, ...: {versions}")
    _MIGRATIONS_CACHE = tuple(found)
    return list(_MIGRATIONS_CACHE)


LATEST_VERSION: int = len(load_migrations())

_capabilities_ok = False


def check_capabilities(conn: sqlite3.Connection | None = None) -> None:
    """Raise `SchemaError` if this SQLite build lacks FTS5, the trigram tokenizer,
    FTS5 secure-delete (3.42+) or JSON.

    `conn` exists so tests can probe a fake build; normally it is left out.
    """
    global _capabilities_ok
    if conn is None and _capabilities_ok:
        return
    probe = conn if conn is not None else sqlite3.connect(":memory:")
    try:
        try:
            probe.execute("CREATE VIRTUAL TABLE t_fts USING fts5(x)")
        except sqlite3.Error as exc:
            raise SchemaError(
                "This Python's SQLite was built without FTS5, which Ingatan needs "
                f"(SQLite {sqlite3.sqlite_version}). Use a Python build with FTS5 enabled."
            ) from exc
        try:
            probe.execute("CREATE VIRTUAL TABLE t_tri USING fts5(x, tokenize = 'trigram')")
        except sqlite3.Error as exc:
            raise SchemaError(
                "This Python's SQLite has no FTS5 trigram tokenizer, which Ingatan needs "
                f"(SQLite {sqlite3.sqlite_version}, trigram needs 3.34 or newer). "
                "Use a Python build with a newer SQLite."
            ) from exc
        try:
            probe.execute("INSERT INTO t_fts (t_fts, rank) VALUES ('secure-delete', 1)")
        except sqlite3.Error as exc:
            raise SchemaError(
                "This Python's SQLite does not support the FTS5 secure-delete option, which "
                "Ingatan needs so that a forgotten fact leaves no trace in the search index "
                f"(SQLite {sqlite3.sqlite_version}, secure-delete needs 3.42 or newer). "
                "Use a Python build with a newer SQLite."
            ) from exc
        try:
            probe.execute("SELECT group_concat(value, ' ') FROM json_each('[\"a\"]')").fetchall()
        except sqlite3.Error as exc:
            raise SchemaError(
                "This Python's SQLite was built without the JSON functions Ingatan needs."
            ) from exc
    finally:
        if conn is None:
            probe.close()
    if conn is None:
        _capabilities_ok = True


def _user_version(conn: sqlite3.Connection) -> int:
    return int(conn.execute("PRAGMA user_version").fetchone()[0])


def _statements(sql: str) -> Iterator[str]:
    """Split a script into complete statements (triggers keep their inner semicolons)."""
    buffer = ""
    for line in sql.splitlines(keepends=True):
        buffer += line
        if sqlite3.complete_statement(buffer):
            yield buffer
            buffer = ""
    if buffer.strip() and sqlite3.complete_statement(buffer + ";"):
        yield buffer


def migrate(conn: sqlite3.Connection, migrations: Sequence[Migration] | None = None) -> list[int]:
    """Apply every migration above `PRAGMA user_version`. Returns the versions applied.

    A database newer than the code raises `SchemaError`. `migrations` defaults to the
    files shipped in the package; tests pass their own list.
    """
    plan = list(load_migrations() if migrations is None else migrations)
    newest = plan[-1].version if plan else 0
    current = _user_version(conn)
    if current > newest:
        raise SchemaError(
            f"This database is at schema version {current}, but this Ingatan only knows "
            f"version {newest}. Upgrade Ingatan."
        )
    applied: list[int] = []
    for step in plan:
        if step.version <= current:
            continue
        conn.execute("BEGIN IMMEDIATE")
        try:
            # Another process may have migrated while we waited for the lock.
            if _user_version(conn) >= step.version:
                conn.execute("COMMIT")
                continue
            for statement in _statements(step.sql):
                conn.execute(statement)
            conn.execute(f"PRAGMA user_version = {int(step.version)}")
            conn.execute("COMMIT")
        except BaseException:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise
        applied.append(step.version)
    return applied


def _log_seq(conn: sqlite3.Connection) -> int | None:
    row = conn.execute("SELECT seq FROM sqlite_sequence WHERE name = 'log'").fetchone()
    return None if row is None else int(row[0])


def _seed_global_log_ids(conn: sqlite3.Connection) -> None:
    """Make the log ids of global.db start above `GLOBAL_LOG_OFFSET`.

    Almost every open finds the seed in place, and that is checked with a plain read, so
    opening does not queue on the writer lock of the file every business shares. The write
    lock is taken only when the seed is missing or too low, and the check is made again
    under it. The counter only ever goes up, so a value at or above the offset seen without
    the lock stays true, and two processes seeding at once do the work once.
    """
    seq = _log_seq(conn)
    if seq is not None and seq >= GLOBAL_LOG_OFFSET:
        return
    conn.execute("BEGIN IMMEDIATE")
    try:
        seq = _log_seq(conn)
        if seq is None:
            conn.execute(
                "INSERT INTO sqlite_sequence (name, seq) VALUES ('log', ?)", (GLOBAL_LOG_OFFSET,)
            )
        elif seq < GLOBAL_LOG_OFFSET:
            conn.execute(
                "UPDATE sqlite_sequence SET seq = ? WHERE name = 'log'", (GLOBAL_LOG_OFFSET,)
            )
        conn.execute("COMMIT")
    except BaseException:
        if conn.in_transaction:
            conn.execute("ROLLBACK")
        raise


def _enable_wal(conn: sqlite3.Connection, patience: float = 10.0) -> None:
    """`PRAGMA journal_mode = WAL`, retried while another process holds the new file.

    On a brand-new file this pragma fails at once with "database is locked" when several
    processes open it together: SQLite does not honour `busy_timeout` for it. Once one of
    them has switched the file to WAL the others succeed.

    On Windows it can also fail with "disk I/O error" for a moment, while the `-wal` and
    `-shm` of a process that just ended are being deleted. That is retried too, but briefly:
    a disk that really fails must be reported.
    """
    deadline = time.monotonic() + patience
    delay = 0.01
    while True:
        try:
            conn.execute("PRAGMA journal_mode = WAL")
            return
        except sqlite3.OperationalError as exc:
            text = str(exc).lower()
            passing = "locked" in text or "busy" in text
            if os.name == "nt" and "disk i/o error" in text:
                passing = time.monotonic() < deadline - patience + _WINDOWS_IO_PATIENCE
            if not passing or time.monotonic() >= deadline:
                raise
            time.sleep(delay)
            delay = min(delay * 2, 0.2)


# Session values that name a way of writing, not one conversation: every CLI write carries
# "cli", and "pi-session" is what the pi extension sends when the harness gives no id.
CONSTANT_SESSIONS = frozenset({"cli", "pi-session"})
# The tag an MCP server records as the session of a fact (`mcp.server.new_session_tag`).
_SERVER_SESSION = re.compile(r"mcp-[0-9a-f]{10}")


def is_server_session(session: object) -> bool:
    """Whether `session` is a tag an MCP server made up, which tells a reader nothing."""
    return isinstance(session, str) and _SERVER_SESSION.fullmatch(session) is not None


def conversation_session(session: object) -> str:
    """`session` when its facts are turns of one conversation, else "".

    Ranking and related facts treat facts of one session as neighbouring turns. Neither a
    constant label nor a server tag (everything one agent process saved, whatever the
    subject) says that.
    """
    text = "" if session is None else str(session).strip()
    if text in CONSTANT_SESSIONS or is_server_session(text):
        return ""
    return text


def normalize_fact_text(text: str) -> str:
    """`text` without the differences that do not make it another statement: case, runs of
    whitespace, trailing punctuation, and how Unicode spells a letter ("é" as one character or
    as "e" plus an accent). Nothing else: "<" and ">" or "5" and "-5" still differ, because a
    sign or a comparison is part of what a fact says."""
    # After the collapse the only whitespace left is " ", so `rstrip` with this set removes
    # exactly what the old `[.!?,;:\s]+$` regex did, in one pass (the regex retried from every
    # dot of a long run of punctuation). Stored `text_key` values depend on this result: a
    # change here needs a new step in `_ensure_derived`.
    composed = unicodedata.normalize("NFC", text)
    return _WHITESPACE.sub(" ", composed).strip().rstrip(_TRAILING_CHARS).casefold()


def fact_text_key(text: str) -> str:
    """The value of `facts.text_key` for `text`: a hash of its normalized form.

    Two texts that `normalize_fact_text` maps to the same string get the same key, so an
    exact repeat is one index lookup away, whatever the size of the table.
    """
    return hashlib.sha256(normalize_fact_text(text).encode("utf-8")).hexdigest()[:32]


def _fill_text_keys(conn: sqlite3.Connection, batch: int = 500) -> None:
    """Give `text_key` to the rows that predate schema version 3. Cheap when none do."""
    while True:
        rows = conn.execute(
            "SELECT seq, text FROM facts WHERE text_key IS NULL LIMIT ?", (batch,)
        ).fetchall()
        if not rows:
            return
        conn.execute("BEGIN IMMEDIATE")
        try:
            conn.executemany(
                "UPDATE facts SET text_key = ? WHERE seq = ? AND text_key IS NULL",
                [(fact_text_key(str(row[1])), row[0]) for row in rows],
            )
            conn.execute("COMMIT")
        except BaseException:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise


def backfill_fact_dates(conn: sqlite3.Connection, batch: int = 500) -> int:
    """Populate `fact_dates` for facts predating schema version 11. Returns inserted rows."""
    inserted = 0
    last_seq = 0
    # Mentions are calendar dates; the zone only decides the year of a mention without one.
    tz = timeutil.resolve_timezone("")
    while True:
        # Read and insert inside one write transaction (joining any outer transaction from
        # `_ensure_derived`) so two concurrent openers cannot observe the same unbackfilled
        # rows and insert duplicates into `fact_dates`.
        with transaction(conn):
            rows = conn.execute(
                "SELECT f.seq, f.text, f.valid_from FROM facts f "
                "WHERE f.seq > ? "
                "AND NOT EXISTS (SELECT 1 FROM fact_dates fd WHERE fd.fact_seq = f.seq) "
                "ORDER BY f.seq LIMIT ?",
                (last_seq, batch),
            ).fetchall()
            if not rows:
                return inserted
            last_seq = int(rows[-1][0])
            to_insert: list[tuple[int, str, str]] = []
            for row in rows:
                seq = int(row[0])
                text = str(row[1])
                ref_raw = str(row[2] or "")
                try:
                    ref_dt = timeutil.parse(ref_raw) if ref_raw else timeutil.now()
                except Exception:
                    ref_dt = timeutil.now()
                for d_start, d_end in extract_fact_dates(text, reference=ref_dt, tz=tz):
                    to_insert.append((seq, d_start, d_end))
            if to_insert:
                conn.executemany(
                    "INSERT INTO fact_dates (fact_seq, d_start, d_end) VALUES (?, ?, ?)",
                    to_insert,
                )
                inserted += len(to_insert)


# Markers in the SQLite header (`PRAGMA application_id`, otherwise unused by Ingatan), written
# only after the backfill they name finished, so a process that died halfway retries it.
_FACT_DATES_DONE = 0x49474401
_COMPOSED_KEYS_DONE = 0x49474402  # and the dates


def _rekey_composed(conn: sqlite3.Connection) -> None:
    """Renew the `text_key` of facts stored before the key composed its text (NFC). In a
    transaction. Only a text that is not composed has another key now: almost none is."""
    stale = [
        (fact_text_key(str(row[1])), row[0])
        for row in conn.execute("SELECT seq, text FROM facts")
        if not unicodedata.is_normalized("NFC", str(row[1]))
    ]
    conn.executemany("UPDATE facts SET text_key = ? WHERE seq = ?", stale)


def _ensure_derived(conn: sqlite3.Connection) -> None:
    """Bring what is computed from the fact texts up to date, once per database."""
    if int(conn.execute("PRAGMA application_id").fetchone()[0]) == _COMPOSED_KEYS_DONE:
        return
    with transaction(conn):
        done = int(conn.execute("PRAGMA application_id").fetchone()[0])
        if done == _COMPOSED_KEYS_DONE:
            return
        if done != _FACT_DATES_DONE:
            backfill_fact_dates(conn)
        _rekey_composed(conn)
        conn.execute(f"PRAGMA application_id = {_COMPOSED_KEYS_DONE}")


def _harden_file(path: Path) -> None:
    """Make a database file readable only by its owner (POSIX).

    Memory holds private facts, so the DB must never be world-readable on a
    multi-user host. Windows has no POSIX mode bits; the ACL inherited from
    the user profile applies there (documented in README/data-and-privacy).
    """
    if path.exists():
        with suppress(OSError):
            path.chmod(0o600)


def _ensure_private_file(path: Path) -> None:
    """Create `path` with mode 0600 if missing, and ensure 0600 on existing files (POSIX).

    An existing file is never opened here. On POSIX, closing any descriptor of a file drops
    every `fcntl` lock this process holds on it, SQLite's included: a second `connect` would
    release the lock of the first one, the next short-lived process (a hook) would take itself
    for the last user and delete the `-wal`, and this process would go on writing to a deleted
    file. `O_EXCL` means a descriptor exists only for a file this call created, and the module
    lock keeps another thread from connecting to that file before the descriptor is closed.
    """
    if os.name != "nt":
        with _CREATE_LOCK, suppress(OSError):
            # `O_EXCL` does not follow a symlink, so resolve one first (a linked data folder).
            fd = os.open(os.path.realpath(path), os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600)
            os.close(fd)
    _harden_file(path)


def _harden_db_files(path: Path) -> None:
    """Ensure the database file and any WAL/SHM sidecars are owner-only (0600)."""
    for suffix in ("", "-wal", "-shm"):
        _harden_file(path.with_name(path.name + suffix))


def _tune_connection(conn: sqlite3.Connection, *, read_write: bool) -> None:
    """Apply connection-local SQLite performance pragmas without touching the file header."""
    if read_write:
        # WAL + NORMAL is safe against process crashes and preserves DB integrity.
        # A power cut or OS crash can roll back every commit since the last WAL sync
        # (a checkpoint), not only the newest one. `forget` explicitly runs
        # `PRAGMA wal_checkpoint(TRUNCATE)` for byte-level scrubbing.
        conn.execute("PRAGMA synchronous = NORMAL")
    conn.execute(f"PRAGMA cache_size = {_CACHE_SIZE_KIB}")
    conn.execute("PRAGMA temp_store = MEMORY")
    with suppress(sqlite3.Error):
        conn.execute(f"PRAGMA mmap_size = {_MMAP_SIZE_BYTES}")


_FileId = tuple[int, int]


class _Connection(sqlite3.Connection):
    """A connection that releases its hold on the store lock when closed, and knows which
    file it opened."""

    release: Callable[[], None] | None = None
    # The path given to `connect` and the one of its write-ahead log, each with the file found
    # there when the connection was opened. `wal` is None while there is no log to lose.
    file: tuple[str, _FileId] | None = None
    wal: tuple[str, _FileId] | None = None
    given_up = False  # closed by `release_replaced`

    def close(self) -> None:
        # The last connection to close deletes the `-wal`. A thread that opens the file at that
        # moment must not take the log for lost, so the connection leaves the list first,
        # unless its log is lost indeed: then nobody may open the file beside it.
        intact = _still_there(self.wal)
        if intact:
            self._unlist()
        super().close()
        if not intact:
            self._unlist()
        release, self.release = self.release, None
        if release is not None:
            release()

    def _unlist(self) -> None:
        with _OPEN_GUARD:
            _OPEN_CONNECTIONS.discard(self)


# The connections of this process to files of a store (see `_refuse_lost_wal`).
_OPEN_CONNECTIONS: weakref.WeakSet[_Connection] = weakref.WeakSet()
_OPEN_GUARD = threading.Lock()


def _file_id(path: str) -> _FileId | None:
    """Which file `path` names now, or None when it names none.

    `os.stat` on the path only: opening a database file here would drop SQLite's locks.
    """
    try:
        state = os.stat(path)
    except (FileNotFoundError, NotADirectoryError):
        return None
    return state.st_dev, state.st_ino


def _still_there(seen: tuple[str, _FileId] | None) -> bool:
    if seen is None:
        return True
    try:
        return _file_id(seen[0]) == seen[1]
    except OSError:
        return True  # the folder cannot be read just now: that says nothing about the file


def was_replaced(conn: sqlite3.Connection) -> bool:
    """Whether the path `conn` was opened with names another file now, or none.

    A `mv`, a sync tool or a restore by hand can put another file in place while a server
    runs. SQLite goes on reading and writing the old one: its answers are out of date, and
    what it saves is in a file nobody opens again. The same goes for a deleted `-wal`. Costs
    two `os.stat` calls, so it is asked on every tool call and before every commit.

    Never true on Windows: SQLite opens its files without the right to delete them, so an open
    file can be neither renamed nor removed there. A copy written over the same file (`cp`)
    cannot be told from SQLite's own writes.
    """
    if os.name == "nt" or not isinstance(conn, _Connection):
        return False
    return conn.given_up or not (_still_there(conn.file) and _still_there(conn.wal))


def release_replaced(conn: sqlite3.Connection) -> None:
    """Close a connection for which `was_replaced` holds, after saving what can be saved.

    Commits not yet copied into the database file live in the `-wal`. Two cases are safe to
    settle, because nobody else has written since:

    - The database was moved without its `-wal`, which now lies beside a file it does not belong
      to: SQLite would replay it into that file. It is copied into the old file and emptied.
    - Only the `-wal` was deleted: it is copied into the database, which would lose it.

    When both are new nothing is touched. When another process already started a new log for the
    same database, the two logs cannot be merged: the commits of one of them are lost (the
    other process's, unless it still runs).
    """
    if not isinstance(conn, _Connection) or conn.given_up:
        return
    with suppress(OSError, sqlite3.Error):
        if conn.file is not None and conn.wal is not None:
            same_file = _still_there(conn.file)
            same_wal = _still_there(conn.wal)
            if (same_wal and not same_file) or (same_file and _file_id(conn.wal[0]) is None):
                conn.execute("PRAGMA busy_timeout = 1000")
                conn.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()
    conn.close()
    conn.given_up = True


def _refuse_lost_wal(found: _FileId | None) -> None:
    """Raise while this process holds the file `found` open with a `-wal` that was deleted.

    SQLite keeps one index of the log per file and process. A new connection would share the
    index of the deleted log and use the new log with it: reads fail, and this process and
    another one can both hold the write lock. The old connections have to close first.
    """
    with _OPEN_GUARD:
        mine = list(_OPEN_CONNECTIONS)
    for conn in mine:
        if conn.file is not None and conn.file[1] == found and not _still_there(conn.wal):
            name = Path(conn.file[0]).name
            raise StoreReplacedError(
                f"The write-ahead log of {name} was deleted while this process had the file "
                "open. Try again in a moment. If this stays, restart the Ingatan server."
            )


def _snapshot(conn: sqlite3.Connection, target: Path, version: int) -> Path:
    """Copy `conn` through the backup API before its schema is upgraded."""
    folder = target.parent / "backups"
    folder.mkdir(parents=True, exist_ok=True, mode=0o700)
    snapshot = folder / f"pre-migrate-{target.stem}-v{version}.{os.getpid()}.db"
    snapshot.unlink(missing_ok=True)
    _ensure_private_file(snapshot)
    try:
        copy = sqlite3.connect(str(snapshot))
        try:
            conn.backup(copy)
            copy.execute("PRAGMA journal_mode = DELETE")
        finally:
            copy.close()
    except BaseException:
        snapshot.unlink(missing_ok=True)
        raise
    return snapshot


# `_snapshot`'s name while its process runs (a kept copy has no process id), and `repair`'s
# work folder.
_SNAPSHOT_NAME = re.compile(r"pre-migrate-.+-v\d+\.(\d+)\.db(-journal|-wal|-shm)?")
_REPAIR_NAME = re.compile(r"\.repair-(\d+)-.*")
_LEFTOVER_SECONDS = 3600.0


def sweep_leftovers(folder: Path) -> None:
    """Remove the copies of the store that a killed process left in the data folder.

    A migration snapshot and a repair work folder hold every fact, and `forget` does not
    reach into them. Both carry the id of their process; while it runs they are left alone.
    The system gives ids out again, soon on Windows, so an id in use proves nothing about a
    copy older than any migration or repair takes: that one goes too.
    """
    for directory, pattern in ((folder, _REPAIR_NAME), (folder / "backups", _SNAPSHOT_NAME)):
        names: list[str] = []
        with suppress(OSError):
            names = os.listdir(directory)
        for name in names:
            match = pattern.fullmatch(name)
            if match is None:
                continue
            path = directory / name
            with suppress(OSError):
                recent = time.time() - path.stat().st_mtime < _LEFTOVER_SECONDS
                if not (recent and lock.process_alive(int(match.group(1)))):
                    _discard(path)


def _discard(path: Path) -> None:
    """Delete a file or folder. Windows may refuse for a moment after its process ended."""
    for attempt in range(5 if os.name == "nt" else 1):
        if attempt:
            time.sleep(0.05)
        with suppress(OSError):
            if path.is_dir():
                shutil.rmtree(path)
            else:
                path.unlink(missing_ok=True)
            return


def _upgrade(conn: sqlite3.Connection, target: Path) -> None:
    """`migrate` and the backfills, behind a snapshot when there is something to lose."""
    current = _user_version(conn)
    plan = load_migrations()
    snapshot: Path | None = None
    if plan and 0 < current < plan[-1].version:
        try:
            snapshot = _snapshot(conn, target, current)
        except (OSError, sqlite3.Error) as exc:
            if health.is_busy(exc) or health.is_damage(exc):
                raise
            raise SchemaError(
                f"Could not copy {target.name} before upgrading it: {exc}. Nothing was changed."
            ) from exc
    try:
        migrate(conn)
        _fill_text_keys(conn)
        _ensure_derived(conn)
    except Exception as exc:
        if snapshot is None:
            raise
        if health.is_busy(exc):
            snapshot.unlink(missing_ok=True)
            raise
        kept = snapshot.with_name(f"pre-migrate-{target.stem}-v{current}.db")
        os.replace(snapshot, kept)
        health.note(target, exc)
        raise SchemaError(
            f"Upgrading {target.name} from schema version {current} failed: {exc}. The copy "
            f"taken before the upgrade is kept at {kept}."
        ) from exc
    if snapshot is not None:
        # It holds every fact, including ones forgotten later: not kept.
        snapshot.unlink(missing_ok=True)


def connect(
    path: str | Path, *, read_only: bool = False, borrowed: bool = False, track: bool = True
) -> sqlite3.Connection:
    """Open (and create) a database file, set the pragmas and run `migrate`.

    With `read_only=True`, never creates or migrates the file, sets `PRAGMA query_only = ON`,
    and raises if the file is missing or not at the current schema version.

    With `borrowed=True` (and `not read_only`), short-lived callers (such as hooks) avoid
    bumping `PRAGMA user_version` ahead of a running MCP server: brand-new databases
    (`user_version == 0`) still migrate normally, databases at `1 <= user_version < LATEST_VERSION`
    stay at their existing version without running migrations or backfills, databases at
    `LATEST_VERSION` skip migration and still ensure global log seeding, and databases with
    `user_version > LATEST_VERSION` raise `SchemaError`.

    With `track=True` the file is part of a store: the connection holds the data folder's
    shared lock until closed, a database that went missing or empty raises
    `StoreDamagedError` instead of being created anew, and damage is recorded.
    `repair` passes False for the files it builds.
    """
    check_capabilities()
    target = Path(path)
    if read_only:
        conn = _open(target, track=track)
        try:
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA busy_timeout = 10000")
            conn.execute("PRAGMA query_only = ON")
            _tune_connection(conn, read_write=False)
            current = _user_version(conn)
            if current < LATEST_VERSION:
                raise SchemaError(
                    f"Database {target.name} is at schema version {current} (needs "
                    f"{LATEST_VERSION}) and cannot be migrated in read-only mode. "
                    "Run any `ingatan` command once to migrate it."
                )
            if current > LATEST_VERSION:
                raise SchemaError(
                    f"This database is at schema version {current}, but this Ingatan only knows "
                    f"version {LATEST_VERSION}. Upgrade Ingatan."
                )
            _watch_wal(conn)
        except BaseException as exc:
            conn.close()
            if track:
                health.note(target, exc)
            raise
        return conn
    target.parent.mkdir(parents=True, exist_ok=True)
    with suppress(OSError):
        target.parent.chmod(0o700)
    conn = _open(target, track=track, create=True)
    try:
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA busy_timeout = 10000")
        _enable_wal(conn)
        _tune_connection(conn, read_write=True)
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute("PRAGMA secure_delete = ON")
        if borrowed:
            current = _user_version(conn)
            if current > LATEST_VERSION:
                raise SchemaError(
                    f"This database is at schema version {current}, but this Ingatan only knows "
                    f"version {LATEST_VERSION}. Upgrade Ingatan."
                )
            if current == 0:
                migrate(conn)
                _fill_text_keys(conn)
                _ensure_derived(conn)
                if target.stem == "global":
                    _seed_global_log_ids(conn)
            elif current == LATEST_VERSION and target.stem == "global":
                _seed_global_log_ids(conn)
        else:
            _upgrade(conn, target)
            if target.stem == "global":
                _seed_global_log_ids(conn)
            scrub.complete_pending(conn)
            if track:
                sweep_leftovers(target.parent)
        _harden_db_files(target)
        _watch_wal(conn)
    except BaseException as exc:
        conn.close()
        if track:
            health.note(target, exc)
        raise
    if track:
        health.mark_initialised(target)
    return conn


def _watch_wal(conn: sqlite3.Connection) -> None:
    """Remember which `-wal` this connection uses. SQLite has opened it by now."""
    if isinstance(conn, _Connection) and conn.file is not None:
        path = os.path.realpath(conn.file[0]) + "-wal"  # SQLite follows a link of the file too
        found = _file_id(path)
        conn.wal = None if found is None else (path, found)


def _open(target: Path, *, track: bool, create: bool = False) -> sqlite3.Connection:
    release = lock.hold_shared(target.parent) if track and target.parent.is_dir() else None
    try:
        if track:
            # Under the lock: `restore` and `repair` take the file away for a moment.
            health.check_not_lost(target)
        if create:
            _ensure_private_file(target)
        elif not target.is_file():
            raise ConfigError(
                f"Database {target.name} does not exist yet. Run any `ingatan` command once "
                "before starting in read-only mode."
            )
        # Before the open: a file put in place in between is then noticed, not taken for ours.
        found = _file_id(str(target)) if track else None
        _refuse_lost_wal(found)
        conn = sqlite3.connect(
            str(target), isolation_level=None, check_same_thread=False, factory=_Connection
        )
        conn.release = release
        if found is not None:
            conn.file = (str(target), found)
            with _OPEN_GUARD:
                _OPEN_CONNECTIONS.add(conn)
    except BaseException as exc:
        if release is not None:
            release()
        if track:
            health.note(target, exc)
        raise
    return conn


def _refuse_replaced(conn: sqlite3.Connection) -> None:
    """Raise instead of committing to a file that is no longer the memory (`was_replaced`)."""
    if was_replaced(conn):
        name = Path(conn.file[0]).name if isinstance(conn, _Connection) and conn.file else ""
        raise StoreReplacedError(
            f"The memory file {name} was moved or replaced while it was open, so this was not "
            "saved. Try again: the file that is there now is opened then."
        )


@contextmanager
def transaction(conn: sqlite3.Connection) -> Iterator[sqlite3.Connection]:
    """`BEGIN IMMEDIATE` ... `COMMIT`, rolled back if the block raises.

    If the connection is already inside a transaction, the block joins it and the
    outer `transaction` decides the outcome. Nothing is committed to a database file that was
    replaced meanwhile: that raises `StoreReplacedError`.
    """
    if conn.in_transaction:
        yield conn
        return
    conn.execute("BEGIN IMMEDIATE")
    try:
        yield conn
        _refuse_replaced(conn)
    except BaseException:
        if conn.in_transaction:
            conn.execute("ROLLBACK")
        raise
    else:
        conn.execute("COMMIT")


@contextmanager
def transaction_group(
    conns: Sequence[sqlite3.Connection], *, last: sqlite3.Connection
) -> Iterator[None]:
    """One `transaction` over several files, which commits the file `last` after the others.

    The write locks are taken in the order given (business before global, everywhere). Each
    file commits on its own, so a process that dies between two commits leaves some files
    changed and others not. Name as `last` the file that holds what makes the operation
    repeatable (the fact being forgotten, the log entry of an undo): running it again then
    finishes it. A connection given twice, or already inside a transaction, is left to its
    owner.
    """
    mine: list[sqlite3.Connection] = []
    try:
        for conn in conns:
            if not conn.in_transaction:
                conn.execute("BEGIN IMMEDIATE")
                mine.append(conn)
        yield
        for conn in mine:
            _refuse_replaced(conn)
        for conn in sorted(mine, key=lambda c: c is last):
            conn.execute("COMMIT")
    except BaseException:
        for conn in reversed(mine):
            if conn.in_transaction:
                conn.execute("ROLLBACK")
        raise
