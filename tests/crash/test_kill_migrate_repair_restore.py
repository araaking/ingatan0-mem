"""A process killed while a file is upgraded, repaired or restored."""

from __future__ import annotations

import sqlite3
from contextlib import closing
from pathlib import Path

from tests import crash_harness as h
from tests import damage
from typer.testing import CliRunner

from ingatan import db, facts
from ingatan.cli import app
from ingatan.scope import open_context

_OLD_FACT = (
    "INSERT INTO facts (id, text, entities, keywords, tier, agent, kind, valid_from, source, "
    "created_at) VALUES (?, ?, '[]', '[]', 'agent', 'claude-code', 'stable', "
    "'2026-11-11T09:00:00Z', '{}', '2026-11-11T09:00:00Z')"
)


def _texts(path: Path) -> list[str]:
    with closing(sqlite3.connect(path)) as conn:
        return [r[0] for r in conn.execute("SELECT text FROM facts NOT INDEXED ORDER BY seq")]


def test_a_killed_migration_is_completed_by_the_next_open(tmp_path: Path) -> None:
    """From the first schema to the latest: each side of the snapshot and of each step."""
    template = tmp_path / "t"
    template.mkdir()
    with closing(sqlite3.connect(template / "tokoku.db", isolation_level=None)) as conn:
        conn.execute("PRAGMA journal_mode = WAL")
        db.migrate(conn, db.load_migrations()[:1])
        for n in range(3):
            conn.execute(_OLD_FACT, (f"f_{n:012x}", f"catatan lama {n} harga besok"))
    old = _texts(template / "tokoku.db")

    def check(home: Path, _kill: str) -> None:
        with closing(sqlite3.connect(home / "tokoku.db")) as conn:
            version = conn.execute("PRAGMA user_version").fetchone()[0]
            assert 1 <= version <= db.LATEST_VERSION
        h.assert_sound(home)
        assert _texts(home / "tokoku.db")[:3] == old
        assert not list(home.glob("backups/*")), "a snapshot of the old store is left"

    found = h.statements(template, tmp_path, "open", "tokoku.db")
    commits = [n for n, text in enumerate(found, 1) if text == "COMMIT"]
    # Before every commit (the step is not done) and after it (the next one has not begun).
    chosen = {n for c in commits for n in (c, c + 1)} | {1, 2, len(found) // 2, len(found) + 1}
    kills = [f"sql:{n}" for n in sorted(chosen)] + ["backup:1", "backup:3"]
    kills.append("call:Path.unlink:2")  # upgraded, the snapshot not yet deleted
    h.kill_each(template, tmp_path, "open", kills, check, lambda _home: "tokoku.db")


def _repair_case(tmp_path: Path, harm: str) -> None:
    template = tmp_path / "t"
    damage.build(template, 60)
    getattr(damage, harm)(template / "tokoku.db")
    done = h.copy(template, tmp_path / "done")
    h.child(done, "repair", "none")
    expected = _texts(done / "tokoku.db")
    assert len(expected) > 30

    def check(home: Path, _kill: str) -> None:
        assert (home / "tokoku.db").is_file()
        h.child(home, "repair", "none")
        assert _texts(home / "tokoku.db") == expected
        h.assert_sound(home)

    found = h.statements(template, tmp_path, "repair")
    kills = [f"sql:{n}" for n in h.points(found, sample=2)]
    kills += ["call:shutil.copyfile:2", "call:Path.unlink:1"]
    if harm == "table_page":  # salvage: a new file is put in place of the damaged one
        kills += ["call:os.replace:2", "call:Path.unlink:4"]
    h.kill_each(template, tmp_path, "repair", kills, check)


def test_a_killed_repair_that_rebuilds_can_be_run_again(tmp_path: Path) -> None:
    _repair_case(tmp_path, "index_page")


def test_a_killed_repair_that_salvages_can_be_run_again(tmp_path: Path) -> None:
    _repair_case(tmp_path, "table_page")


def test_a_killed_restore_leaves_each_file_old_or_restored(tmp_path: Path) -> None:
    template = tmp_path / "t"
    with open_context(h.scope(template)) as ctx:
        for tier in ("agent", "global"):
            facts.remember(ctx, f"isi cadangan {tier} " * 40, tier=tier, kind="stable")
    result = CliRunner().invoke(
        app,
        ["backup"],
        env={"INGATAN_HOME": str(template), "INGATAN_BUSINESS": "tokoku", "INGATAN_AGENT": "x"},
    )
    assert result.exit_code == 0, result.output
    backup = next((template / "backups").iterdir()).relative_to(template)
    with open_context(h.scope(template)) as ctx:
        for tier in ("agent", "global"):
            facts.remember(ctx, f"sesudah cadangan {tier}", tier=tier, kind="stable")
    names = ("tokoku.db", "global.db")

    def check(home: Path, _kill: str) -> None:
        for name in names:
            if not (home / name).is_file():
                continue
            if (home / name).stat().st_size:
                assert len(_texts(home / name)) in (1, 2), name
        h.child(home, "restore", "none", str(home / backup))
        for name in names:
            assert len(_texts(home / name)) == 1, name
        h.assert_sound(home)

    def argument(home: Path) -> str:
        return str(home / backup)

    done = h.copy(template, tmp_path / "count")
    found = h.json_statements(h.child(done, "restore", "count", argument(done)))
    kills = [f"sql:{n}" for n in h.points(found, sample=5)]
    kills += ["backup:2", "backup:40"]
    h.kill_each(template, tmp_path, "restore", kills, check, argument)
