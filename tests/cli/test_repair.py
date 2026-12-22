"""`ingatan repair`, and what `doctor`, `backup` and `export` do around a damaged store."""

from __future__ import annotations

import os
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

import pytest
from tests import damage
from typer.testing import Result

from ingatan import facts, search
from ingatan.db import backup, health, salvage
from ingatan.errors import StoreDamagedError
from ingatan.scope import db_path, open_context

Invoke = Callable[..., Result]
pytestmark = pytest.mark.usefixtures("configured")


def _works(home: Path) -> None:
    with open_context(damage.scope(home)) as ctx:
        assert search.recall(ctx, "pemasok beras").facts
        assert facts.remember(ctx, "catatan setelah perbaikan", kind="stable").created


@pytest.mark.parametrize("break_it", [damage.search_index, damage.stale_index])
def test_index_damage_is_rebuilt_in_place_without_loss(
    ingatan_home: Path, invoke: Invoke, break_it: Callable[[Path], None]
) -> None:
    path = damage.build(ingatan_home)
    break_it(path)
    before = path.read_bytes()

    dry = invoke("repair")
    assert dry.exit_code == 0, dry.output + dry.stderr
    assert "rebuild the indexes in place" in dry.stdout and "Dry run" in dry.stdout
    assert path.read_bytes() == before
    assert "tokoku.db" in health.read(ingatan_home)

    done = invoke("repair", "--apply")
    assert done.exit_code == 0, done.output + done.stderr
    assert "tokoku.db: repaired" in done.stdout
    assert health.read(ingatan_home) == {}
    assert damage.count(path) == damage.FACTS
    kept = next((ingatan_home / "backups").glob("pre-repair-*"))
    assert (kept / "tokoku.db").read_bytes() == before
    assert not list(ingatan_home.glob(".repair-*"))
    _works(ingatan_home)


def test_a_smashed_index_page_is_copied_into_a_fresh_file_without_loss(
    ingatan_home: Path, invoke: Invoke
) -> None:
    path = damage.build(ingatan_home)
    damage.index_page(path)  # its pages cannot even be freed, so no rebuild in place

    done = invoke("repair", "--apply")

    assert done.exit_code == 0, done.output + done.stderr
    assert f"facts: {damage.FACTS} kept, 0 lost" in done.stdout
    assert damage.count(path) == damage.FACTS
    _works(ingatan_home)


def test_table_damage_is_salvaged_and_deleted_rows_stay_deleted(
    ingatan_home: Path, invoke: Invoke
) -> None:
    path = damage.build(ingatan_home)
    with open_context(damage.scope(ingatan_home)) as ctx:
        secret = facts.remember(ctx, "kode brankas SENTINELXYZ", tier="agent", kind="stable")
        assert secret.fact_id is not None
        facts.forget(ctx, secret.fact_id)
        highest = ctx.business.execute(
            "SELECT seq FROM sqlite_sequence WHERE name = 'facts'"
        ).fetchone()[0]
    damage.table_page(path)

    done = invoke("repair", "--apply")
    assert done.exit_code == 0, done.output + done.stderr
    assert "restored from the audit log, 0 lost" in done.stdout
    assert damage.count(path) == damage.FACTS
    assert damage.count(path, "facts_fts") == damage.FACTS
    assert b"SENTINELXYZ" not in path.read_bytes()
    with open_context(damage.scope(ingatan_home)) as ctx:
        assert salvage.problems(ctx.business) == []
        assert ctx.business.execute("PRAGMA application_id").fetchone()[0] != 0
        sequence = ctx.business.execute("SELECT seq FROM sqlite_sequence WHERE name = 'facts'")
        assert sequence.fetchone()[0] >= highest
    _works(ingatan_home)


def _tables(output: str) -> list[str]:
    return [line for line in output.splitlines() if line.startswith("    ")]


@pytest.mark.parametrize("scrubbed", [False, True])
def test_rows_an_old_table_root_lost_are_found_named_and_restored(
    ingatan_home: Path, invoke: Invoke, scrubbed: bool
) -> None:
    path = damage.build(ingatan_home, 7)
    old = ingatan_home / "earlier.copy"
    old.write_bytes(path.read_bytes())  # closed and checkpointed
    with open_context(damage.scope(ingatan_home)) as ctx:
        saved = [
            facts.remember(
                ctx,
                f"jadwal kirim toko ke {i}",
                tier="agent",
                kind="stable",
                check_conflicts=False,
            ).fact_id
            for i in range(10)
        ]
        ids = [i for i in saved if i is not None]
        forgotten = ids.pop()
        facts.forget(ctx, forgotten)  # no index lists it: it must not come back
        facts.retract(ctx, ids[0], "salah baca")
        if scrubbed:
            ctx.business.execute("UPDATE log SET change = NULL WHERE fact_id = ?", (ids[1],))
        ctx.business.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    damage.old_table_root(path, old)
    old.unlink()
    assert damage.count(path) == 7  # a plain scan sees nothing wrong

    dry = invoke("repair")
    done = invoke("repair", "--apply")

    lost = 1 if scrubbed else 0
    assert dry.exit_code == done.exit_code == (3 if scrubbed else 0), done.output + done.stderr
    assert _tables(dry.stdout) == _tables(done.stdout)
    assert f"facts: 7 kept, {9 - lost} restored from the audit log, {lost} lost" in done.stdout
    assert "rows that were kept may miss later changes" in done.stdout
    if scrubbed:
        assert f"      lost: {ids[1]}\n" in done.stdout
    assert forgotten not in done.stdout
    assert damage.count(path) == 16 - lost
    with open_context(damage.scope(ingatan_home)) as ctx:
        rows = dict(ctx.business.execute("SELECT id, valid_to FROM facts").fetchall())
        assert forgotten not in rows
        assert rows[ids[0]] is not None  # still retracted
        assert rows[ids[2]] is None
        assert salvage.problems(ctx.business) == []


def test_a_cut_off_file_still_gives_the_rows_before_the_cut(
    ingatan_home: Path, invoke: Invoke
) -> None:
    path = damage.build(ingatan_home)
    os.truncate(path, path.stat().st_size // 2)

    done = invoke("repair", "--apply")

    assert done.exit_code == 3, done.output + done.stderr  # repaired, with loss
    assert 0 < damage.count(path) < damage.FACTS
    _works(ingatan_home)


def test_a_destroyed_header_needs_a_backup_and_doctor_names_it(
    ingatan_home: Path, invoke: Invoke
) -> None:
    path = damage.build(ingatan_home, 20)
    assert invoke("backup", str(ingatan_home / "backups" / "good")).exit_code == 0
    damage.header(path)
    before = path.read_bytes()

    done = invoke("repair", "--apply")
    assert done.exit_code == 1
    assert "cannot be repaired" in done.stderr and "good" in done.stdout
    assert path.read_bytes() == before

    checked = invoke("doctor")
    assert checked.exit_code == 1
    assert "ingatan restore" in checked.stdout and "good" in checked.stdout

    restored = invoke("restore", str(ingatan_home / "backups" / "good"), "--yes")
    assert restored.exit_code == 0, restored.output + restored.stderr
    assert health.read(ingatan_home) == {}
    _works(ingatan_home)


def test_doctor_names_the_damaged_index_and_says_repair_keeps_every_row(
    ingatan_home: Path, invoke: Invoke
) -> None:
    path = damage.build(ingatan_home)
    damage.search_index(path)

    checked = invoke("doctor")

    assert checked.exit_code == 1
    assert "rebuild it in place" in checked.stdout
    assert "tokoku.db" in health.read(ingatan_home)
    assert not list(ingatan_home.glob(".doctor-*"))


def test_backup_of_a_damaged_store_fails_and_keeps_a_marked_copy(
    ingatan_home: Path, invoke: Invoke
) -> None:
    path = damage.build(ingatan_home)
    damage.table_page(path)
    folder = ingatan_home / "backups" / "bad"

    done = invoke("backup", str(folder))

    assert done.exit_code == 1 and "tokoku.db is damaged" in done.stderr
    manifest = backup.read_manifest(folder)
    assert manifest.unreadable == ["tokoku.db"] and "tokoku.db" not in manifest.databases
    assert (folder / "tokoku.db").is_file()
    assert backup.newest_clean_backup(ingatan_home / "backups", "tokoku.db") is None


@pytest.mark.parametrize("command", [["repair", "--apply"], ["restore", "BACKUP", "--yes"]])
@pytest.mark.skipif(os.name == "nt", reason="the holder below uses flock semantics")
def test_repair_and_restore_refuse_while_another_process_uses_the_store(
    ingatan_home: Path, invoke: Invoke, command: list[str]
) -> None:
    path = damage.build(ingatan_home, 20)
    assert invoke("backup", str(ingatan_home / "backups" / "good")).exit_code == 0
    command = [str(ingatan_home / "backups" / "good") if a == "BACKUP" else a for a in command]
    holder = subprocess.Popen(
        [
            sys.executable,
            "-c",
            "import sys; from pathlib import Path; from ingatan import db; "
            "c = db.connect(Path(sys.argv[1])); print('open', flush=True); sys.stdin.read()",
            str(path),
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        assert holder.stdout is not None and holder.stdout.readline().strip() == "open"
        refused = invoke(*command)
        assert refused.exit_code == 1
        assert "Stop every `ingatan serve`" in refused.stderr
    finally:
        holder.communicate("")
    allowed = invoke(*command)
    assert allowed.exit_code == 0, allowed.output + allowed.stderr


@pytest.mark.parametrize("name", ["tokoku.db", "global.db", "tokoku.db-wal", "new.db"])
def test_export_refuses_to_write_over_a_database(
    ingatan_home: Path, invoke: Invoke, name: str
) -> None:
    damage.build(ingatan_home, 3)
    target = ingatan_home / name
    before = target.read_bytes() if target.exists() else None

    done = invoke("export", str(target), "--force")

    assert done.exit_code == 1 and "database of Ingatan" in done.stderr
    assert (target.read_bytes() if target.exists() else None) == before


@pytest.mark.parametrize("lose", ["delete", "empty"])
def test_a_lost_database_is_not_replaced_by_an_empty_one(
    ingatan_home: Path, invoke: Invoke, lose: str
) -> None:
    path = damage.build(ingatan_home, 3)
    for suffix in ("-wal", "-shm"):
        path.with_name(path.name + suffix).unlink(missing_ok=True)
    path.unlink() if lose == "delete" else os.truncate(path, 0)

    with pytest.raises(StoreDamagedError):
        open_context(damage.scope(ingatan_home))
    with pytest.raises(StoreDamagedError):
        open_context(damage.scope(ingatan_home), borrowed=True)

    assert not path.exists() or path.stat().st_size == 0
    assert "tokoku.db" in health.read(ingatan_home)
    assert "was not replaced" in invoke("doctor").stdout
    assert invoke("repair").exit_code == 1


def test_a_new_store_is_created_without_friction(ingatan_home: Path) -> None:
    with open_context(damage.scope(ingatan_home), borrowed=True):
        pass
    # An empty file made just now is a store another process is creating.
    fresh = db_path(ingatan_home, "toko-b")
    fresh.touch()
    assert health.lost_reason(fresh) is None
    os.utime(fresh, (1, 1))
    assert health.lost_reason(fresh) == "empty (0 bytes)"
