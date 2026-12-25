"""Markdown ingest: one document note per heading section (FR-53, FR-54, FR-62, OQ-15).

Notes are searchable through `search.recall` (as `RecallResult.notes`) and are never part
of a brief. They skip the proposal queue because the user ran the command.

What a run reads is the folder it was given: a link to a file outside that folder is not
followed, a FIFO or a device is not opened for reading, and no file is read past
`MAX_INGEST_BYTES`. A note can be forgotten for good with `forget_note` (the CLI's
`ingatan forget n_<id>`), with the same byte-level guarantee as a forgotten fact.
"""

from __future__ import annotations

import contextlib
import hashlib
import os
import re
import sqlite3
import stat
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

from ingatan import audit, timeutil
from ingatan.db import scrub, transaction
from ingatan.errors import NotFoundError
from ingatan.facts._util import clean_text
from ingatan.ingest.chunking import NoteChunk, chunk_section
from ingatan.ingest.markdown import extract_wikilinks, split_sections
from ingatan.scope import Context
from ingatan.search import embed as embed_store
from ingatan.search._fence import DELETE_FENCE, conn_fence_key

__all__ = [
    "CHUNKER_VERSION",
    "IngestReport",
    "Note",
    "Skipped",
    "find_missing",
    "find_note",
    "forget_note",
    "ingest_path",
    "parse_note_id",
    "prune_missing",
    "resolve_note_links",
]


# Bump when chunking, heading or date-token output changes: files stored under an older
# version are then read again instead of being skipped as "unchanged". It is part of the
# stored `file_hash` (`<version>:<mode>:<sha256>`), so no schema change is needed.
# 5: control and invisible characters are removed, titles have a limit, and redaction knows
# more secrets, so a file read before is read again and loses what it should not have kept.
CHUNKER_VERSION = "5"


def _stored_hash(mode: str, digest: str) -> str:
    return f"{CHUNKER_VERSION}:{mode}:{digest}"


@dataclass(frozen=True)
class Skipped:
    path: str
    reason: str

    def __str__(self) -> str:
        return f"{self.path} ({self.reason})"


@dataclass(frozen=True)
class IngestReport:
    """What one run did.

    `files`: Markdown files looked at. `created`: notes written. `replaced`: old notes
    deleted because their file changed. `skipped`: files not ingested, with the reason
    (unchanged, empty, not UTF-8, unreadable, a link out of the folder, not a regular
    file).
    `not_read`: files left for the next run, because this one already wrote
    `MAX_INGEST_FILES` files; running the same command again goes on with them.
    """

    files: int = 0
    created: int = 0
    replaced: int = 0
    skipped: list[Skipped] = field(default_factory=lambda: [])
    not_read: int = 0


@dataclass(frozen=True)
class Note:
    id: int
    path: str
    heading: str
    text: str


_SKIP_DIRS = frozenset({".git", ".hg", ".svn", ".venv", "venv", "node_modules", "__pycache__"})

# Single-file cap: a .md larger than this is skipped, not loaded whole in RAM.
MAX_INGEST_BYTES = 10 * 1024 * 1024
# Files one run writes notes for. An unchanged file does not count, so a run after a full
# one goes on where it stopped instead of reading the same first files again.
MAX_INGEST_FILES = 1_000
# Notes one file may become. A 10 MiB file of prose gives fewer than 10,000; one made of
# nothing but tiny sections would grow a hundredfold in the database.
MAX_FILE_NOTES = 20_000

_NOTE_ID = re.compile(r"n_([1-9][0-9]{0,18})")
_TOO_LARGE = "too large (over 10 MiB, skipped)"


def _files(target: Path) -> tuple[list[Path], list[Skipped]]:
    """The `.md` files under `target` (sorted), and the links that point out of it."""
    if not target.is_dir():
        return [target.resolve()], []
    root = target.resolve()
    found: list[Path] = []
    seen_resolved: set[Path] = set()
    outside: list[Skipped] = []
    for dirpath, dirnames, filenames in os.walk(target):
        # Not followed into linked folders either (os.walk's default).
        dirnames[:] = sorted(
            name for name in dirnames if name not in _SKIP_DIRS and not name.startswith(".")
        )
        folder = Path(dirpath)
        for name in sorted(filenames):
            if not name.lower().endswith(".md"):
                continue
            candidate = folder / name
            if candidate.is_symlink():
                try:
                    resolved = candidate.resolve(strict=True)
                except (OSError, RuntimeError):
                    outside.append(Skipped(candidate.as_posix(), "broken link, not followed"))
                    continue
                if not resolved.is_relative_to(root):
                    # A cloned repository can hold `README.md -> ~/.ssh/...`: what is read
                    # is the folder the user named, not whatever its links point at.
                    outside.append(
                        Skipped(candidate.as_posix(), "link to a file outside the folder")
                    )
                    continue
                target_file = resolved
            else:
                try:
                    target_file = candidate.resolve(strict=True)
                except (OSError, RuntimeError):
                    target_file = candidate
            if target_file in seen_resolved:
                continue
            seen_resolved.add(target_file)
            found.append(target_file)
    return sorted(found), outside


def _read(file: Path, *, max_bytes: int = MAX_INGEST_BYTES) -> bytes | str:
    """The bytes of a regular file of at most `max_bytes`, or why it is skipped.

    Opened without blocking and without following symlinks (`O_NOFOLLOW`) and checked on the
    open handle: a FIFO, a swapped symlink, or a device named `*.md` is never read from, and
    a file that grows after the check is still cut off.
    """
    too_large = (
        _TOO_LARGE
        if max_bytes == MAX_INGEST_BYTES
        else f"too large (over {max_bytes // 1024} KiB, skipped)"
    )
    flags = (
        os.O_RDONLY
        | getattr(os, "O_NONBLOCK", 0)
        | getattr(os, "O_BINARY", 0)
        | getattr(os, "O_NOFOLLOW", 0)
    )
    try:
        fd = os.open(file, flags)
    except OSError as exc:
        return f"cannot read: {exc.strerror or exc}"
    try:
        with os.fdopen(fd, "rb") as handle:
            info = os.fstat(handle.fileno())
            if not stat.S_ISREG(info.st_mode):
                return "not a regular file"
            if info.st_size > max_bytes:
                return too_large
            raw = handle.read(max_bytes + 1)
    except OSError as exc:
        return f"cannot read: {exc.strerror or exc}"
    if len(raw) > max_bytes:
        return too_large
    return raw


def ingest_path(
    ctx: Context,
    path: str | Path,
    *,
    max_bytes: int = MAX_INGEST_BYTES,
    preprocess: Callable[[str, str], str] | None = None,
    mode: str = "markdown",
    force: bool = False,
) -> IngestReport:
    """Ingest one Markdown file, or every `.md` file under a folder (sorted order).

    A file is skipped as unchanged only when its bytes, this module's `CHUNKER_VERSION` and
    `mode` (how the text is prepared before chunking) all match what is stored. `force`
    reads every file again.
    """
    target = Path(path).expanduser()
    if not target.exists():
        raise NotFoundError(f"No file or folder at {path}.")
    files = created = replaced = written = not_read = 0
    found, skipped = _files(target)
    for position, file in enumerate(found):
        if written >= MAX_INGEST_FILES:
            not_read = len(found) - position
            break
        files += 1
        stored = file.resolve().as_posix()
        raw = _read(file, max_bytes=max_bytes)
        if isinstance(raw, str):
            skipped.append(Skipped(stored, raw))
            continue
        try:
            content = raw.decode("utf-8-sig")
        except UnicodeDecodeError:
            skipped.append(Skipped(stored, "not valid UTF-8"))
            continue
        if preprocess is not None:
            content = preprocess(content, file.name)
        digest = _stored_hash(mode, hashlib.sha256(raw).hexdigest())
        hashes = {
            r["file_hash"]
            for r in ctx.business.execute(
                "SELECT DISTINCT file_hash FROM notes WHERE path = ?", (stored,)
            )
        }
        if hashes == {digest} and not force:
            skipped.append(Skipped(stored, "unchanged"))
            continue
        chunks: list[NoteChunk] = []
        for section in split_sections(content, file.name):
            chunks += chunk_section(clean_text(section.heading), clean_text(section.text))
            if len(chunks) > MAX_FILE_NOTES:
                break
        if len(chunks) > MAX_FILE_NOTES:
            skipped.append(Skipped(stored, f"more than {MAX_FILE_NOTES} sections"))
            continue
        if not chunks and not hashes:
            # Nothing to store, and no older notes of this file to remove: say so, or the
            # file would be counted and then show up nowhere in the report.
            skipped.append(Skipped(stored, "empty file"))
            continue
        written += 1
        # The model runs here, before the write lock: a file with many sections would
        # otherwise keep every other writer waiting for as long as the embedding takes.
        embeddings_on = embed_store.is_enabled(ctx.scope.embeddings)
        model = embed_store.effective_model(ctx.scope.embeddings)
        chunk_texts = [f"{chunk.heading}\n{chunk.text}".strip() for chunk in chunks]
        chunk_hashes = [embed_store.content_hash_text(text) for text in chunk_texts]
        reusable: dict[str, list[tuple[int, int, float | None, bytes]]] = {}
        if embeddings_on and model and hashes:
            try:
                reuse_rows = ctx.business.execute(
                    "SELECT ne.note_id, ne.content_hash, ne.chunk_idx, ne.dims, ne.scale, ne.vec "
                    "FROM note_embeddings ne "
                    "JOIN notes n ON n.id = ne.note_id "
                    "WHERE n.path = ? AND ne.model = ? AND ne.content_hash IS NOT NULL "
                    "ORDER BY ne.note_id ASC, ne.chunk_idx ASC",
                    (stored, model),
                ).fetchall()
            except sqlite3.OperationalError:
                reuse_rows = []
            seen_note_for_hash: dict[str, int] = {}
            for r in reuse_rows:
                ch = str(r["content_hash"])
                nid = int(r["note_id"])
                if seen_note_for_hash.setdefault(ch, nid) != nid:
                    continue
                scale_val = float(r["scale"]) if r["scale"] is not None else None
                reusable.setdefault(ch, []).append(
                    (int(r["chunk_idx"]), int(r["dims"]), scale_val, bytes(r["vec"]))
                )

        to_embed_pieces: list[str] = []
        chunk_piece_counts: list[int] = []
        if embeddings_on:
            for text, chash in zip(chunk_texts, chunk_hashes, strict=True):
                if chash in reusable:
                    chunk_piece_counts.append(0)
                else:
                    pieces = embed_store.split_embed_chunks(text)
                    chunk_piece_counts.append(len(pieces))
                    to_embed_pieces.extend(pieces)
            embedded_flat = (
                embed_store.embed_batch(ctx.scope.embeddings, to_embed_pieces, is_query=False)
                if to_embed_pieces
                else []
            )
            chunk_vectors: list[list[list[float] | None]] = []
            offset = 0
            for count in chunk_piece_counts:
                if count == 0:
                    chunk_vectors.append([])
                else:
                    chunk_vectors.append(embedded_flat[offset : offset + count])
                    offset += count
        else:
            chunk_vectors = [[] for _ in chunks]

        now = timeutil.iso(timeutil.now())
        with transaction(ctx.business):
            # Scrub the audit copy of notes that are about to be replaced, so a
            # changed file does not keep its old text forever in `log`.
            old_ids = [
                r["id"]
                for r in ctx.business.execute(
                    "SELECT id FROM notes WHERE path = ?", (stored,)
                ).fetchall()
            ]
            db_key = conn_fence_key(ctx.business)
            for old_id in old_ids:
                DELETE_FENCE.mark_deleted(db_key, f"note:{old_id}")
                audit.scrub(ctx.business, f"n_{old_id}")
            if old_ids:
                marks = ",".join("?" for _ in old_ids)
                with contextlib.suppress(sqlite3.OperationalError):
                    ctx.business.execute(
                        f"UPDATE note_links SET target_id = NULL WHERE target_id IN ({marks})",
                        old_ids,
                    )
            ctx.business.execute(
                "DELETE FROM note_embeddings WHERE note_id IN "
                "(SELECT id FROM notes WHERE path = ?)",
                (stored,),
            )
            removed = ctx.business.execute("DELETE FROM notes WHERE path = ?", (stored,)).rowcount
            for chunk_ord, (chunk, chash, vecs) in enumerate(
                zip(chunks, chunk_hashes, chunk_vectors, strict=True)
            ):
                try:
                    note_id = ctx.business.execute(
                        "INSERT INTO notes "
                        "(path, heading, text, file_hash, created_at, is_user_chunk, "
                        "fts_date_tokens, chunk_ord) "
                        "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                        (
                            stored,
                            chunk.heading,
                            chunk.text,
                            digest,
                            now,
                            1 if chunk.is_user_chunk else 0,
                            chunk.fts_date_tokens,
                            chunk_ord,
                        ),
                    ).lastrowid
                except sqlite3.OperationalError as exc:
                    msg = str(exc).lower()
                    if "chunk_ord" not in msg and "no column" not in msg:
                        raise
                    note_id = ctx.business.execute(
                        "INSERT INTO notes "
                        "(path, heading, text, file_hash, created_at, "
                        "is_user_chunk, fts_date_tokens) "
                        "VALUES (?, ?, ?, ?, ?, ?, ?)",
                        (
                            stored,
                            chunk.heading,
                            chunk.text,
                            digest,
                            now,
                            1 if chunk.is_user_chunk else 0,
                            chunk.fts_date_tokens,
                        ),
                    ).lastrowid
                if note_id is not None and embeddings_on:
                    reused = reusable.get(chash)
                    if reused:
                        embed_store.store_note_chunks(
                            ctx.business,
                            int(note_id),
                            chunk.heading,
                            chunk.text,
                            ctx.scope.embeddings,
                            packed_chunks=reused,
                            content_hash=chash,
                        )
                    elif vecs and all(v for v in vecs):
                        embed_store.store_note_chunks(
                            ctx.business,
                            int(note_id),
                            chunk.heading,
                            chunk.text,
                            ctx.scope.embeddings,
                            vectors=vecs,
                            content_hash=chash,
                        )
                # G11: wikilinks [[target]] stored alongside the note (raw, unresolved).
                if note_id is not None:
                    for raw_link in extract_wikilinks(chunk.text + "\n" + chunk.heading):
                        with contextlib.suppress(sqlite3.Error):
                            ctx.business.execute(
                                "INSERT OR IGNORE INTO note_links (note_id, raw, target_id) "
                                "VALUES (?, ?, NULL)",
                                (int(note_id), raw_link),
                            )
                audit.write(
                    ctx.business,
                    agent=ctx.scope.agent,
                    op="ingest",
                    fact_id=f"n_{note_id}",
                    tier="business",
                    owner=ctx.scope.agent,
                    before=None,
                    after={"path": stored, "heading": chunk.heading, "text": chunk.text},
                )
        created += len(chunks)
        replaced += removed
    if written > 0 or replaced > 0:
        resolve_note_links(ctx.business)
    if replaced:
        # Deleted note pages are zeroed by secure_delete; checkpoint so WAL
        # page images do not linger (same reason as forget's _purge).
        for table in ("notes_fts", "notes_tri"):
            with contextlib.suppress(Exception):
                ctx.business.execute(f"INSERT INTO {table} ({table}) VALUES ('optimize')")
        with contextlib.suppress(Exception):
            ctx.business.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()
    return IngestReport(
        files=files, created=created, replaced=replaced, skipped=skipped, not_read=not_read
    )


# ---- wikilink resolution ----------------------------------------------------------------


# A link is matched to the end of a path by at most this many of its last parts.
_MAX_SUFFIX_PARTS = 16


class _NoteIndex:
    """Where a wikilink can point, in tables with one entry per name.

    Every table maps a name to what it means, or to None when it means more than one thing:
    an ambiguous link stays unresolved. A lookup costs the same however many notes there
    are, so a file with a hundred thousand links does not keep `ingest` busy for hours.
    """

    def __init__(self, rows: Iterable[sqlite3.Row]) -> None:
        self.first: dict[str, int] = {}  # path -> its first note
        self.path_of: dict[int, str] = {}
        # Tried in this order; the first table that knows the name decides.
        self.exact: dict[str, str | None] = {}
        self.suffix: dict[str, str | None] = {}
        self.filename: dict[str, str | None] = {}
        self.stem: dict[str, str | None] = {}
        self.headings: dict[tuple[str, str], int | None] = {}  # (path or "", heading) -> note
        for row in rows:
            note_id = int(row["id"])
            raw_path = str(row["path"]).replace("\\", "/")
            path = raw_path.casefold()
            self.path_of[note_id] = path
            if path not in self.first:
                self.first[path] = note_id
                self._add_path(PurePosixPath(raw_path), path)
            heading = str(row["heading"])
            for name in {heading.casefold(), heading.rsplit(" > ", 1)[-1].casefold()}:
                for scope in (path, ""):
                    if self.headings.setdefault((scope, name), note_id) != note_id:
                        self.headings[scope, name] = None

    def _add_path(self, posix: PurePosixPath, path: str) -> None:
        no_extension = posix.with_suffix("").as_posix().casefold()
        names = [(self.filename, posix.name.casefold()), (self.stem, posix.stem.casefold())]
        for full in (path, no_extension):
            names.append((self.exact, full))
            parts = full.rsplit("/", _MAX_SUFFIX_PARTS)
            names += [(self.suffix, "/".join(parts[i:])) for i in range(1, len(parts))]
        for table, name in names:
            if table.setdefault(name, path) != path:
                table[name] = None

    def file(self, target: str) -> tuple[bool, str | None]:
        """`(known, path)` of the file `target` names; `(True, None)` when several match."""
        name = target.strip().replace("\\", "/").casefold()
        relative = name.lstrip("/")
        lookups = [(self.exact, name)]
        if "/" in name:
            lookups.append((self.suffix, relative))
        lookups += [(self.filename, relative), (self.stem, relative)]
        for table, key in lookups:
            if key and key in table:
                return True, table[key]
        return False, None


def _resolve_one_wikilink(source_note_id: int, raw: str, index: _NoteIndex) -> int | None:
    target, has_hash, heading = raw.split("|", 1)[0].strip().partition("#")
    target = target.strip()
    heading = heading.strip().casefold()
    resolved: int | None = None
    if target:
        known, path = index.file(target)
        if has_hash and heading:
            resolved = index.headings.get((path, heading)) if path else None
        elif known:
            resolved = index.first[path] if path else None
        else:
            resolved = index.headings.get(("", target.casefold()))
    elif has_hash and heading and source_note_id in index.path_of:
        resolved = index.headings.get((index.path_of[source_note_id], heading))
    return None if resolved == source_note_id else resolved


def resolve_note_links(conn: sqlite3.Connection) -> int:
    """Resolve unresolved or stale `note_links.target_id` pointers deterministically.

    Returns the number of `note_links` rows resolved to a live note id. Ambiguous targets
    remain `NULL`.
    """
    try:
        pending = conn.execute(
            "SELECT note_id, raw, target_id FROM note_links "
            "WHERE target_id IS NULL OR target_id NOT IN (SELECT id FROM notes)"
        ).fetchall()
    except sqlite3.OperationalError:
        return 0
    if not pending:
        return 0

    index = _NoteIndex(conn.execute("SELECT id, path, heading FROM notes ORDER BY id ASC"))

    updates: list[tuple[int | None, int, str]] = []
    resolved = 0
    for prow in pending:
        src_id = int(prow["note_id"])
        raw_link = str(prow["raw"])
        old_target = int(prow["target_id"]) if prow["target_id"] is not None else None
        new_target = _resolve_one_wikilink(src_id, raw_link, index)
        if new_target is not None:
            resolved += 1
        if new_target != old_target:
            updates.append((new_target, src_id, raw_link))

    if updates:
        with transaction(conn):
            conn.executemany(
                "UPDATE note_links SET target_id = ? WHERE note_id = ? AND raw = ?",
                updates,
            )
    return resolved


# ---- forgetting a note ------------------------------------------------------------------


def parse_note_id(value: str) -> int | None:
    """The number in a note id such as `n_12`, or None when `value` is not one."""
    match = _NOTE_ID.fullmatch(value.strip())
    return int(match.group(1)) if match else None


def find_note(ctx: Context, note_id: int) -> Note | None:
    row = ctx.business.execute(
        "SELECT id, path, heading, text FROM notes WHERE id = ?", (note_id,)
    ).fetchone()
    if row is None:
        return None
    return Note(int(row["id"]), str(row["path"]), str(row["heading"]), str(row["text"]))


def forget_note(ctx: Context, note_id: int) -> Note:
    """Delete one ingested note and every copy of its text, down to the bytes on disk.

    The note row, its search index rows, its vector and the text in its `ingest` log
    entries go, and one content-free `forget` entry is written. Notes belong to the business
    and were put there by the user, so this is for the CLI, like `forget` of a shared fact.
    Raises `NotFoundError` for an unknown id. The file on disk is not touched: ingesting it
    again after a change brings its sections back.
    """
    note = find_note(ctx, note_id)
    if note is None:
        raise NotFoundError(f"No note n_{note_id}.")
    with transaction(ctx.business):
        _delete_note(ctx, note_id)
    _purge(ctx.business, "The note")
    return note


def _delete_note(ctx: Context, note_id: int) -> None:
    """Remove one note and the copies of its text, inside the caller's transaction."""
    audit.scrub(ctx.business, f"n_{note_id}")
    with contextlib.suppress(sqlite3.OperationalError):
        ctx.business.execute(
            "UPDATE note_links SET target_id = NULL WHERE target_id = ?", (note_id,)
        )
    DELETE_FENCE.mark_deleted(conn_fence_key(ctx.business), f"note:{note_id}")
    ctx.business.execute("DELETE FROM note_embeddings WHERE note_id = ?", (note_id,))
    ctx.business.execute("DELETE FROM notes WHERE id = ?", (note_id,))
    audit.write(
        ctx.business,
        agent=ctx.scope.agent,
        op="forget",
        fact_id=f"n_{note_id}",
        tier="business",
        owner=ctx.scope.agent,
        before=None,
        after=None,
    )


def _is_gone(path: str) -> bool:
    """Whether the system says that nothing is at `path`. A folder that cannot be read, or any
    other error, is not an answer: the file may well be there."""
    try:
        os.lstat(path)
    except (FileNotFoundError, NotADirectoryError):
        return True
    except OSError:
        return False
    return False


def find_missing(ctx: Context, folder: str | Path) -> list[str]:
    """The ingested files under `folder` that are no longer there, sorted.

    Their notes still answer searches: after a rename the old text stands beside the new one.
    Every stored path is looked up by itself, so an incomplete listing of the folder cannot
    make a file look deleted. A folder without a single Markdown file gives an empty list: it
    is more likely an unmounted disk than a deleted set of documents.
    """
    target = Path(folder).expanduser()
    if not target.is_dir():
        return []
    root = PurePosixPath(target.resolve().as_posix())
    stored = [
        str(r["path"]) for r in ctx.business.execute("SELECT DISTINCT path FROM notes").fetchall()
    ]
    gone = [p for p in stored if PurePosixPath(p).is_relative_to(root) and _is_gone(p)]
    return sorted(gone) if gone and _files(target)[0] else []


def prune_missing(ctx: Context, folder: str | Path) -> tuple[list[str], int]:
    """Forget the notes of the files `find_missing` names. Returns the files and the count of
    notes. Like `forget_note` this cannot be undone, so only the CLI does it, when asked."""
    paths = find_missing(ctx, folder)
    count = 0
    with transaction(ctx.business):
        for path in paths:
            rows = ctx.business.execute("SELECT id FROM notes WHERE path = ?", (path,)).fetchall()
            for row in rows:
                _delete_note(ctx, int(row["id"]))
            count += len(rows)
    if count:
        _purge(ctx.business, "The notes")
    return paths, count


def _purge(conn: sqlite3.Connection, what: str) -> None:
    """Make the deleted bytes unrecoverable in the database file and the WAL file.

    `secure_delete` (set by `db.connect`) zeroes the freed pages and the FTS5 tables of
    notes use `secure-delete`; `optimize` rewrites their segments and the checkpoint copies
    the zeroed pages into the file and empties the write-ahead log.
    """
    deadline = time.monotonic() + scrub.BUDGET_SECONDS
    if not scrub.scrub(conn, ("notes_fts", "notes_tri"), deadline=deadline):
        raise scrub.pending_error(what)
