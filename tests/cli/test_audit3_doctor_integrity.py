"""`ingatan doctor` reports a damaged database file instead of passing it."""

from __future__ import annotations

import re
import sqlite3
from collections.abc import Callable
from pathlib import Path

import pytest
from typer.testing import Result

from ingatan import facts
from ingatan.scope import Scope, open_context

Invoke = Callable[..., Result]

PAGE = 4096


@pytest.fixture
def populated(invoke: Invoke, ingatan_home: Path) -> Path:
    """A project whose business database spans many pages, with no connection left open."""
    assert invoke("init", "--business", "tokoku", "--agent", "claude-code").exit_code == 0
    scope = Scope(business="tokoku", agent="claude-code", home=ingatan_home)
    with open_context(scope) as ctx:
        for n in range(300):
            facts.remember(
                ctx,
                f"Pesanan nomor {n} dikirim ke alamat pelanggan di kota nomor {n * 7}",
                tier="business",
                check_conflicts=False,
            )
    return ingatan_home / "tokoku.db"


def _status(output: str, name: str) -> str:
    found = re.findall(r"^\[(pass|FAIL|skip)\] ([^:]+):", output, re.MULTILINE)
    return {n: s for s, n in found}[name]


def _scribble_on_a_middle_page(path: Path) -> None:
    pages = path.stat().st_size // PAGE
    assert pages > 8
    with path.open("r+b") as handle:
        handle.seek((pages // 2) * PAGE)
        handle.write(b"\xff" * PAGE)


def test_a_healthy_database_still_passes(invoke: Invoke, populated: Path) -> None:
    result = invoke("doctor")
    assert result.exit_code == 0, result.output
    assert "All checks passed." in result.stdout


def test_a_damaged_page_fails_the_database_check_and_exits_one(
    invoke: Invoke, populated: Path
) -> None:
    _scribble_on_a_middle_page(populated)
    with pytest.raises(sqlite3.DatabaseError):  # the premise: SQLite itself sees the damage
        conn = sqlite3.connect(populated)
        conn.execute("PRAGMA quick_check").fetchall()

    result = invoke("doctor")

    assert result.exit_code == 1, result.output
    assert _status(result.stdout, "database tokoku") == "FAIL"
    assert "ingatan restore" in result.stdout
    assert "All checks passed." not in result.stdout


def test_doctor_does_not_write_to_the_file_it_checks(invoke: Invoke, populated: Path) -> None:
    before = populated.read_bytes()
    assert invoke("doctor", "--deep").exit_code == 0
    assert populated.read_bytes() == before


def test_an_index_that_disagrees_with_its_content_fails_quick_and_deep(
    invoke: Invoke, populated: Path
) -> None:
    conn = sqlite3.connect(populated)
    conn.execute("DELETE FROM facts_fts_content WHERE id = 1")
    conn.commit()
    conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    conn.close()

    for args in (("doctor",), ("doctor", "--deep")):
        result = invoke(*args)
        assert result.exit_code == 1, result.output
        assert _status(result.stdout, "database tokoku") == "FAIL"
        assert "facts_fts" in result.stdout


def test_the_deep_check_looks_at_every_full_text_table(populated: Path) -> None:
    from ingatan.cli import doctor as doctor_module

    conn = sqlite3.connect(populated)
    try:
        assert set(doctor_module._fts_tables(conn)) == {  # pyright: ignore[reportPrivateUsage]
            "facts_fts",
            "facts_tri",
            "notes_fts",
            "notes_tri",
        }
        assert doctor_module._integrity_problem(conn, deep=True) is None  # pyright: ignore[reportPrivateUsage]
    finally:
        conn.close()
