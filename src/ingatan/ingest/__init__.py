"""Markdown ingest: one document note per heading section (FR-53, FR-54, FR-62, OQ-15).

Notes are searchable through `search.recall` (as `RecallResult.notes`) and are never part
of a brief. They skip the proposal queue because the user ran the command.
"""

from __future__ import annotations

import contextlib
import hashlib
import os
from dataclasses import dataclass, field
from pathlib import Path

from ingatan import audit, timeutil
from ingatan.db import transaction
from ingatan.errors import NotFoundError
from ingatan.ingest.markdown import split_sections
from ingatan.redact import redact
from ingatan.scope import Context
from ingatan.search import embed as embed_store

__all__ = ["IngestReport", "Skipped", "ingest_path"]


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
    (unchanged, not UTF-8, unreadable).
    """

    files: int = 0
    created: int = 0
    replaced: int = 0
    skipped: list[Skipped] = field(default_factory=lambda: [])


_SKIP_DIRS = frozenset({".git", ".hg", ".svn", ".venv", "venv", "node_modules", "__pycache__"})

# Single-file cap: a .md larger than this is skipped, not loaded whole in RAM.
MAX_INGEST_BYTES = 10 * 1024 * 1024
MAX_INGEST_FILES = 1_000


def _files(path: Path) -> list[Path]:
    if path.is_dir():
        found: list[Path] = []
        for root, dirnames, filenames in os.walk(path):
            dirnames[:] = sorted(
                name for name in dirnames if name not in _SKIP_DIRS and not name.startswith(".")
            )
            root_path = Path(root)
            for name in sorted(filenames):
                if name.lower().endswith(".md"):
                    candidate = root_path / name
                    if candidate.is_file():
                        found.append(candidate)
        return sorted(found)
    return [path]


def ingest_path(ctx: Context, path: str | Path) -> IngestReport:
    """Ingest one Markdown file, or every `.md` file under a folder (sorted order)."""
    target = Path(path).expanduser()
    if not target.exists():
        raise NotFoundError(f"No file or folder at {path}.")
    files = created = replaced = 0
    skipped: list[Skipped] = []
    for file in _files(target)[:MAX_INGEST_FILES]:
        files += 1
        stored = file.resolve().as_posix()
        try:
            if file.stat().st_size > MAX_INGEST_BYTES:
                skipped.append(Skipped(stored, "too large (over 10 MiB, skipped)"))
                continue
            raw = file.read_bytes()
        except OSError as exc:
            skipped.append(Skipped(stored, f"cannot read: {exc.strerror or exc}"))
            continue
        try:
            content = raw.decode("utf-8-sig")
        except UnicodeDecodeError:
            skipped.append(Skipped(stored, "not valid UTF-8"))
            continue
        digest = hashlib.sha256(raw).hexdigest()
        hashes = {
            r["file_hash"]
            for r in ctx.business.execute(
                "SELECT DISTINCT file_hash FROM notes WHERE path = ?", (stored,)
            )
        }
        if hashes == {digest}:
            skipped.append(Skipped(stored, "unchanged"))
            continue
        sections = [
            (redact(section.heading), redact(section.text))
            for section in split_sections(content, file.name)
        ]
        # The model runs here, before the write lock: a file with many sections would
        # otherwise keep every other writer waiting for as long as the embedding takes.
        embeddings_on = embed_store.is_enabled(ctx.scope.embeddings)
        vectors = (
            embed_store.embed_batch(
                ctx.scope.embeddings,
                [f"{heading}\n{text}".strip() for heading, text in sections],
                is_query=False,
            )
            if embeddings_on
            else [None for _ in sections]
        )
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
            for old_id in old_ids:
                audit.scrub(ctx.business, f"n_{old_id}")
            ctx.business.execute(
                "DELETE FROM note_embeddings WHERE note_id IN "
                "(SELECT id FROM notes WHERE path = ?)",
                (stored,),
            )
            removed = ctx.business.execute("DELETE FROM notes WHERE path = ?", (stored,)).rowcount
            for (heading, text), vector in zip(sections, vectors, strict=True):
                note_id = ctx.business.execute(
                    "INSERT INTO notes (path, heading, text, file_hash, created_at) "
                    "VALUES (?, ?, ?, ?, ?)",
                    (stored, heading, text, digest, now),
                ).lastrowid
                if note_id is not None and embeddings_on:
                    # An empty vector means "could not embed": store nothing, compute nothing.
                    embed_store.store_note_embedding(
                        ctx.business,
                        int(note_id),
                        heading,
                        text,
                        ctx.scope.embeddings,
                        vector=vector or [],
                    )
                audit.write(
                    ctx.business,
                    agent=ctx.scope.agent,
                    op="ingest",
                    fact_id=f"n_{note_id}",
                    tier="business",
                    owner=ctx.scope.agent,
                    before=None,
                    after={"path": stored, "heading": heading, "text": text},
                )
        created += len(sections)
        replaced += removed
    if replaced:
        # Deleted note pages are zeroed by secure_delete; checkpoint so WAL
        # page images do not linger (same reason as forget's _purge).
        for table in ("notes_fts", "notes_tri"):
            with contextlib.suppress(Exception):
                ctx.business.execute(f"INSERT INTO {table} ({table}) VALUES ('optimize')")
        with contextlib.suppress(Exception):
            ctx.business.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()
    return IngestReport(files=files, created=created, replaced=replaced, skipped=skipped)
