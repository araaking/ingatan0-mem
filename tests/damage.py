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


def _tree(path: Path, name: str) -> tuple[int, list[int], list[int]]:
    """(page size, interior pages, leaf pages) of the b-tree of a table or index.

    Read from the file itself: not every SQLite build has the `dbstat` table. Rows here are
    small, so there are no overflow pages.
    """
    conn = sqlite3.connect(path)
    try:
        size = int(conn.execute("PRAGMA page_size").fetchone()[0])
        query = "SELECT rootpage FROM sqlite_master WHERE name = ?"
        todo = [int(conn.execute(query, (name,)).fetchone()[0])]
    finally:
        conn.close()
    raw = path.read_bytes()
    interior: list[int] = []
    leaves: list[int] = []
    while todo:
        number = todo.pop()
        page = raw[(number - 1) * size : number * size]
        if page[0] in (10, 13):  # leaf of an index, leaf of a table
            leaves.append(number)
            continue
        assert page[0] in (2, 5), page[0]
        interior.append(number)
        for cell in range(int.from_bytes(page[3:5], "big")):
            at = int.from_bytes(page[12 + 2 * cell : 14 + 2 * cell], "big")
            todo.append(int.from_bytes(page[at : at + 4], "big"))
        todo.append(int.from_bytes(page[8:12], "big"))
    return size, interior, leaves


def _last_leaf(path: Path, name: str) -> tuple[int, int]:
    size, _, leaves = _tree(path, name)
    return size, max(leaves)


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
    """Blank the postings of the word index. Some SQLite versions still accept writes then."""
    _update(path, "UPDATE facts_fts_data SET block = zeroblob(length(block)) WHERE id > 10")


def search_structure(path: Path) -> None:
    """Break the structure record of the word index, which every SQLite version reads before
    any use: after the four-byte cookie, more levels and segments than the format allows."""
    _update(
        path,
        "UPDATE facts_fts_data SET block = ? WHERE id = 10",
        (b"\0" * 4 + b"\xff" * 32,),
    )


def _update(path: Path, sql: str, values: tuple[object, ...] = ()) -> None:
    conn = sqlite3.connect(path)
    try:
        conn.execute(sql, values)
        conn.commit()
    finally:
        conn.close()


def old_table_root(new: Path, old: Path) -> None:
    """Put the pages the `facts` table had in the earlier copy `old` back into `new`: the
    table is an older, well-formed version while its indexes are current."""
    size, interior, leaves = _tree(old, "facts")
    before = old.read_bytes()
    with new.open("r+b") as handle:
        for page in (*interior, *leaves):
            handle.seek((page - 1) * size)
            handle.write(before[(page - 1) * size : page * size])


def count(path: Path, table: str = "facts") -> int:
    conn = sqlite3.connect(path)
    try:
        return int(conn.execute(f"SELECT count(*) FROM {table} NOT INDEXED").fetchone()[0])
    finally:
        conn.close()
