"""`ingatan restore` of a damaged live database, the pre-restore manifest, and the checks."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Callable
from pathlib import Path

import pytest
from typer.testing import Result

from ingatan import db, facts
from ingatan.db import backup as db_backup
from ingatan.scope import Scope, open_context

Invoke = Callable[..., Result]

BEFORE = "Harga kopi Rp 9.000"
AFTER = "Fakta setelah cadangan"


@pytest.fixture(autouse=True)
def _env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("INGATAN_BUSINESS", "toko-d")
    monkeypatch.setenv("INGATAN_AGENT", "asisten")


def _scope(home: Path) -> Scope:
    return Scope(business="toko-d", agent="asisten", home=home)


def _remember(home: Path, text: str) -> None:
    """Write one fact and close, so no connection keeps the files open (Windows)."""
    with open_context(_scope(home)) as ctx:
        facts.remember(ctx, text, tier="business")


def _texts(home: Path) -> set[str]:
    with open_context(_scope(home)) as ctx:
        return {str(r["text"]) for r in ctx.business.execute("SELECT text FROM facts")}


def _backup(invoke: Invoke, tmp_path: Path) -> Path:
    target = tmp_path / "cadangan"
    assert invoke("backup", str(target)).exit_code == 0
    return target


def test_restore_replaces_a_damaged_live_database(
    invoke: Invoke, ingatan_home: Path, tmp_path: Path
) -> None:
    _remember(ingatan_home, BEFORE)
    target = _backup(invoke, tmp_path)
    live = ingatan_home / "toko-d.db"
    live.write_bytes(live.read_bytes()[:5000])  # a truncated file: SQLite calls it malformed
    for leftover in ("-wal", "-shm"):
        (ingatan_home / f"toko-d.db{leftover}").unlink(missing_ok=True)

    result = invoke("restore", str(target), "--yes")

    assert result.exit_code == 0, result.output + result.stderr
    assert "raw copies" in result.output and "toko-d.db" in result.output
    assert "cannot be restored as it is" in result.output
    assert _texts(ingatan_home) == {BEFORE}
    (safety,) = (ingatan_home / "backups").glob("pre-restore-*")
    assert (safety / "toko-d.db").stat().st_size == 5000  # the damaged file, byte for byte
    manifest = db_backup.read_manifest(safety)
    assert manifest.unreadable == ["toko-d.db"] and "toko-d.db" not in manifest.databases
    assert "cannot be restored as it is" in manifest.note


def test_the_pre_restore_folder_is_itself_restorable(
    invoke: Invoke, ingatan_home: Path, tmp_path: Path
) -> None:
    _remember(ingatan_home, BEFORE)
    target = _backup(invoke, tmp_path)
    _remember(ingatan_home, AFTER)
    assert invoke("restore", str(target), "--yes").exit_code == 0
    assert _texts(ingatan_home) == {BEFORE}
    (safety,) = (ingatan_home / "backups").glob("pre-restore-*")

    back = invoke("restore", str(safety), "--yes")

    assert back.exit_code == 0, back.output + back.stderr
    assert _texts(ingatan_home) == {BEFORE, AFTER}


def test_restoring_raw_copies_of_a_damaged_file_says_they_are_left_out(
    invoke: Invoke, ingatan_home: Path, tmp_path: Path
) -> None:
    _remember(ingatan_home, BEFORE)
    target = _backup(invoke, tmp_path)
    live = ingatan_home / "toko-d.db"
    live.write_bytes(live.read_bytes()[:5000])
    assert invoke("restore", str(target), "--yes").exit_code == 0
    (safety,) = (ingatan_home / "backups").glob("pre-restore-*")
    before = _texts(ingatan_home)

    again = invoke("restore", str(safety), "--yes")

    assert "raw copy of a damaged file" in again.output
    assert _texts(ingatan_home) == before  # the damaged file was not put back


def test_a_backup_from_a_newer_ingatan_is_refused_before_anything_changes(
    invoke: Invoke, ingatan_home: Path, tmp_path: Path
) -> None:
    _remember(ingatan_home, BEFORE)
    target = _backup(invoke, tmp_path)
    conn = sqlite3.connect(target / "toko-d.db")
    conn.execute(f"PRAGMA user_version = {db.LATEST_VERSION + 1}")
    conn.close()
    _remember(ingatan_home, AFTER)

    result = invoke("restore", str(target), "--yes")

    assert result.exit_code == 1
    assert "newer Ingatan" in result.stderr
    assert _texts(ingatan_home) == {BEFORE, AFTER}
    assert not (ingatan_home / "backups").exists()


def test_check_database_accepts_the_current_schema(
    invoke: Invoke, ingatan_home: Path, tmp_path: Path
) -> None:
    _remember(ingatan_home, BEFORE)
    target = _backup(invoke, tmp_path)
    db_backup.check_database(target / "toko-d.db")


@pytest.mark.parametrize("bad", ["notes.txt", "Bad Name.db", "..db", ".db"])
def test_a_manifest_may_only_list_database_names_of_ingatan(
    invoke: Invoke, ingatan_home: Path, tmp_path: Path, bad: str
) -> None:
    _remember(ingatan_home, BEFORE)
    target = _backup(invoke, tmp_path)
    (target / bad).write_bytes((target / "toko-d.db").read_bytes())
    path = target / db_backup.MANIFEST_NAME
    data = json.loads(path.read_text(encoding="utf-8"))
    data["databases"].append(bad)
    path.write_text(json.dumps(data), encoding="utf-8")

    result = invoke("restore", str(target), "--yes")

    assert result.exit_code == 1 and bad in result.stderr
    assert not (ingatan_home / bad).exists()


def test_with_config_copies_back_only_the_known_files(
    invoke: Invoke, ingatan_home: Path, tmp_path: Path
) -> None:
    _remember(ingatan_home, BEFORE)
    (ingatan_home / "tokens.json").write_text("[]\n", encoding="utf-8")
    target = _backup(invoke, tmp_path)
    (target / "evil.cmd").write_text("echo x\n", encoding="utf-8")
    path = target / db_backup.MANIFEST_NAME
    data = json.loads(path.read_text(encoding="utf-8"))
    data["other_files"].append("evil.cmd")
    path.write_text(json.dumps(data), encoding="utf-8")

    result = invoke("restore", str(target), "--yes", "--with-config")

    assert result.exit_code == 1 and "evil.cmd" in result.stderr
    assert not (ingatan_home / "evil.cmd").exists()


def test_backup_onto_an_existing_file_is_one_line_not_a_traceback(
    invoke: Invoke, ingatan_home: Path, tmp_path: Path
) -> None:
    _remember(ingatan_home, BEFORE)
    occupied = tmp_path / "ada.txt"
    occupied.write_text("x", encoding="utf-8")

    result = invoke("backup", str(occupied))

    assert result.exit_code == 1
    assert result.stderr.startswith("ingatan: ")
    assert "Traceback" not in result.output


def test_a_failed_multi_file_restore_names_what_was_restored_and_the_safety_copy(
    invoke: Invoke, ingatan_home: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _remember(ingatan_home, BEFORE)
    target = _backup(invoke, tmp_path)
    real = db_backup.restore_database
    calls: list[str] = []

    def second_fails(src: Path, dst: Path) -> None:
        calls.append(dst.name)
        if len(calls) == 2:
            raise OSError("disk full")
        real(src, dst)

    monkeypatch.setattr(db_backup, "restore_database", second_fails)

    result = invoke("restore", str(target), "--yes")

    assert result.exit_code == 1
    assert "disk full" in result.stderr
    assert f"Already restored: {calls[0]}" in result.stderr
    assert "pre-restore-" in result.stderr


def test_restore_prompt_warns_about_forgotten_facts_and_revived_tokens(
    invoke: Invoke, ingatan_home: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _remember(ingatan_home, BEFORE)
    target = _backup(invoke, tmp_path)
    monkeypatch.setattr("ingatan.cli.cmd_backup.is_interactive", lambda: True)

    result = invoke("restore", str(target), "--with-config", input="n\n")

    assert "forgotten after this backup" in result.output
    assert "revoked" in result.output
