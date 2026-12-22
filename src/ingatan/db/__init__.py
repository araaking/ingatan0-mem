"""SQLite connections, transactions and numbered migrations (stdlib `sqlite3` only)."""

from __future__ import annotations

import hashlib
import os
import re
import shutil
import sqlite3
import threading
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from importlib import resources
from pathlib import Path

from ingatan import timeutil
from ingatan.db import health, lock, scrub
from ingatan.db._dates import extract_fact_dates
from ingatan.errors import ConfigError, SchemaError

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
    "sweep_leftovers",
    "transaction",
    "transaction_group",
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
    whitespace, and trailing punctuation. Nothing else: "<" and ">" or "5" and "-5" still
    differ, because a sign or a comparison is part of what a fact says."""
    # After the collapse the only whitespace left is " ", so `rstrip` with this set removes
    # exactly what the old `[.!?,;:\s]+$` regex did, in one pass (the regex retried from every
    # dot of a long run of punctuation). Stored `text_key` values depend on this result.
    return _WHITESPACE.sub(" ", text).strip().rstrip(_TRAILING_CHARS).casefold()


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
        # `_ensure_fact_dates`) so two concurrent openers cannot observe the same unbackfilled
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


# Marker in the SQLite header (`PRAGMA application_id`, otherwise unused by Ingatan) written only
# after the `fact_dates` backfill finished, so a process that died halfway retries it.
_FACT_DATES_DONE = 0x49474401


def _ensure_fact_dates(conn: sqlite3.Connection) -> None:
    if int(conn.execute("PRAGMA application_id").fetchone()[0]) == _FACT_DATES_DONE:
        return
    with transaction(conn):
        if int(conn.execute("PRAGMA application_id").fetchone()[0]) == _FACT_DATES_DONE:
            return
        backfill_fact_dates(conn)
        conn.execute(f"PRAGMA application_id = {_FACT_DATES_DONE}")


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


class _Connection(sqlite3.Connection):
    """A connection that releases its hold on the store lock when closed."""

    release: Callable[[], None] | None = None

    def close(self) -> None:
        super().close()
        release, self.release = self.release, None
        if release is not None:
            release()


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
        _ensure_fact_dates(conn)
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
    if track:
        health.check_not_lost(target)
    if read_only:
        if not target.is_file():
            raise ConfigError(
                f"Database {target.name} does not exist yet. Run any `ingatan` command once "
                "before starting in read-only mode."
            )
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
                _ensure_fact_dates(conn)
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
    except BaseException as exc:
        conn.close()
        if track:
            health.note(target, exc)
        raise
    if track:
        health.mark_initialised(target)
    return conn


def _open(target: Path, *, track: bool, create: bool = False) -> sqlite3.Connection:
    release = lock.hold_shared(target.parent) if track and target.parent.is_dir() else None
    try:
        if create:
            _ensure_private_file(target)
        conn = sqlite3.connect(
            str(target), isolation_level=None, check_same_thread=False, factory=_Connection
        )
        conn.release = release
    except BaseException as exc:
        if release is not None:
            release()
        if track:
            health.note(target, exc)
        raise
    return conn


@contextmanager
def transaction(conn: sqlite3.Connection) -> Iterator[sqlite3.Connection]:
    """`BEGIN IMMEDIATE` ... `COMMIT`, rolled back if the block raises.

    If the connection is already inside a transaction, the block joins it and the
    outer `transaction` decides the outcome.
    """
    if conn.in_transaction:
        yield conn
        return
    conn.execute("BEGIN IMMEDIATE")
    try:
        yield conn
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
        for conn in sorted(mine, key=lambda c: c is last):
            conn.execute("COMMIT")
    except BaseException:
        for conn in reversed(mine):
            if conn.in_transaction:
                conn.execute("ROLLBACK")
        raise
