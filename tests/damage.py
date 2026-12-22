"""Build a small store and damage it the ways a disk or a crash can."""

from __future__ import annotations

import sqlite3
from pathlib import Path

from ingatan import facts
from ingatan.scope import Scope, db_path, open_context

FACTS = 300


def scope(home: Path) -> Scope:
    return Scope(business="tokoku", agent="claude-code", home=home)


def build(home: Path, count: int = FACTS) -> Path:
    """A closed store of `count` facts for business tokoku; returns the database path."""
    with open_context(scope(home)) as ctx:
        for i in range(count):
            facts.remember(
                ctx,
                f"catatan {i} tentang pemasok beras nomor {i * 7} " + "lorem ipsum " * 8,
                keywords=["pemasok"],
                kind="stable",
                check_conflicts=False,
            )
        ctx.business.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    return db_path(home, "tokoku")


def _smash(path: Path, offset: int, length: int) -> None:
    with path.open("r+b") as handle:
        handle.seek(offset)
        handle.write(b"\xa5" * length)


def _last_leaf(path: Path, name: str) -> tuple[int, int]:
    conn = sqlite3.connect(path)
    try:
        size = conn.execute("PRAGMA page_size").fetchone()[0]
        page = conn.execute(
            "SELECT pageno FROM dbstat WHERE name = ? AND pagetype = 'leaf' ORDER BY pageno DESC",
            (name,),
        ).fetchone()[0]
    finally:
        conn.close()
    return size, page


def header(path: Path) -> None:
    _smash(path, 0, 100)


def table_page(path: Path) -> None:
    size, page = _last_leaf(path, "facts")
    _smash(path, (page - 1) * size + size // 2, size // 2)


def index_page(path: Path) -> None:
    size, page = _last_leaf(path, "facts_tier_agent")
    _smash(path, (page - 1) * size, size)


def stale_index(path: Path) -> None:
    """An index whose entries no longer match its table."""
    conn = sqlite3.connect(path)
    try:
        conn.execute("PRAGMA writable_schema = ON")
        conn.execute(
            "UPDATE sqlite_master SET sql = 'CREATE INDEX facts_tier_agent ON facts (agent, tier)' "
            "WHERE name = 'facts_tier_agent'"
        )
        conn.commit()
    finally:
        conn.close()


def search_index(path: Path) -> None:
    conn = sqlite3.connect(path)
    try:
        conn.execute("UPDATE facts_fts_data SET block = zeroblob(length(block)) WHERE id > 10")
        conn.commit()
    finally:
        conn.close()


def old_table_root(new: Path, old: Path) -> None:
    """Put the pages the `facts` table had in the earlier copy `old` back into `new`: the
    table is an older, well-formed version while its indexes are current."""
    conn = sqlite3.connect(old)
    try:
        size = conn.execute("PRAGMA page_size").fetchone()[0]
        pages = [r[0] for r in conn.execute("SELECT pageno FROM dbstat WHERE name = 'facts'")]
    finally:
        conn.close()
    before = old.read_bytes()
    with new.open("r+b") as handle:
        for page in pages:
            handle.seek((page - 1) * size)
            handle.write(before[(page - 1) * size : page * size])


def count(path: Path, table: str = "facts") -> int:
    conn = sqlite3.connect(path)
    try:
        return int(conn.execute(f"SELECT count(*) FROM {table} NOT INDEXED").fetchone()[0])
    finally:
        conn.close()
