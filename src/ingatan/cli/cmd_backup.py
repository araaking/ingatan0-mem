"""`ingatan backup` / `restore`, and `ingatan hooks install` for Claude Code."""

from __future__ import annotations

import os
import shutil
import tempfile
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Annotated

import typer

from ingatan import __version__
from ingatan.cli._shared import (
    BusinessOption,
    _import,
    _resolve,
    app,
    cli_command,
    hooks_app,
    is_interactive,
    require_database,
)
from ingatan.cli.render import safe
from ingatan.errors import ConfigError, NotFoundError, ValidationError
from ingatan.scope import GLOBAL_NAME, HOME_CONFIG_NAME, data_home, db_path, validate_business

if TYPE_CHECKING:
    from ingatan.db import backup as db_backup
    from ingatan.db import salvage

__all__ = ["BACKUPS_DIR"]

BACKUPS_DIR = "backups"
# Files beside the databases that a backup carries (when present).
_OTHER_FILES = ("tokens.json", HOME_CONFIG_NAME)


_DAMAGED_NOTE = (
    "A copy of a damaged file cannot be restored as it is: open it with the sqlite3 "
    "tool to salvage what you can."
)


def _check_manifest_names(manifest: db_backup.BackupManifest) -> None:
    """Refuse a manifest (maybe edited by hand) that names anything but Ingatan's own files.

    A restore writes into the data folder under these names, so they are limited to
    `global.db`, `<business>.db` and the two files `backup` itself carries.
    """
    for name in manifest.databases:
        stem = name[: -len(".db")] if name.endswith(".db") else ""
        try:
            if stem != GLOBAL_NAME:
                validate_business(stem)
        except ConfigError as exc:
            raise ValidationError(
                f"The backup lists {name!r}, which is not a database file name of Ingatan "
                f"({exc.message}). Nothing was restored."
            ) from exc
    for name in manifest.other_files:
        if name not in _OTHER_FILES:
            raise ValidationError(
                f"The backup lists {name!r}, which is not one of {', '.join(_OTHER_FILES)}. "
                "Nothing was restored."
            )


def _stamp() -> str:
    return datetime.now().strftime("%Y%m%d-%H%M%S")


def _private_folder(folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True, mode=0o700)
    if os.name != "nt":
        folder.chmod(0o700)


def _business_names(home: Path) -> list[str]:
    """Every business that has a database file in `home`."""
    names: list[str] = []
    for path in sorted(home.glob("*.db")):
        if path.stem == GLOBAL_NAME:
            continue
        try:
            names.append(validate_business(path.stem))
        except ConfigError:
            continue  # not a file Ingatan made
    return names


def _write_backup(home: Path, names: list[str], folder: Path) -> tuple[list[str], list[str]]:
    """Copy the databases of `names` plus `global.db` and the other files into `folder`.

    Returns the good copies and the names of the databases found damaged: their copies are
    kept but listed as `unreadable`, so a restore leaves them out.
    """
    from ingatan import timeutil
    from ingatan.db import backup as db_backup
    from ingatan.db import health

    if folder.exists() and any(folder.iterdir()):
        raise ValidationError(f"{folder} is not empty. Choose a new folder.")
    _private_folder(folder)
    databases: list[str] = []
    damaged: list[str] = []
    for name in [*names, GLOBAL_NAME]:
        source = db_path(home, name)
        reason = health.lost_reason(source)
        if source.is_file():
            raw = db_backup.preserve_database(source, folder / source.name)
            if raw or reason is not None or health.problem(folder / source.name) is not None:
                damaged.append(source.name)
                health.record(source, reason or health.problem(source) or "the copy is damaged")
            else:
                databases.append(source.name)
        elif reason is not None:
            damaged.append(source.name)
            health.record(source, f"the file is {reason}")
    if not databases and not damaged:
        raise NotFoundError(f"No database to back up in {home}.")
    others: list[str] = []
    for name in _OTHER_FILES:
        source = home / name
        if source.is_file():
            shutil.copyfile(source, folder / name)
            if os.name != "nt":
                (folder / name).chmod(0o600)
            others.append(name)
    db_backup.write_manifest(
        folder,
        db_backup.BackupManifest(
            created_at=timeutil.iso(timeutil.now()),
            version=__version__,
            databases=databases,
            other_files=others,
            unreadable=[name for name in damaged if (folder / name).is_file()],
            note=_DAMAGED_NOTE if damaged else "",
        ),
    )
    return [*databases, *others], damaged


@app.command()
@cli_command
def backup(
    destination: Annotated[
        Path | None,
        typer.Argument(
            help="A new folder for the copy (default: backups/<time> in the data folder)."
        ),
    ] = None,
    all_businesses: Annotated[
        bool, typer.Option("--all", help="Every business in the data folder, not just this one.")
    ] = False,
    business: BusinessOption = None,
) -> None:
    """Copy the databases (and tokens.json, config.toml) safely, even while a server runs."""
    home = data_home()
    if all_businesses:
        names = _business_names(home)
    else:
        names = [_resolve(business=business).business]
        # One named business that has no file is a typo (or a business never used): say so
        # instead of backing up `global.db` alone and reporting success.
        require_database(home, names[0])
    folder = destination if destination is not None else home / BACKUPS_DIR / _stamp()
    written, damaged = _write_backup(home, names, folder)
    typer.echo(f"Backed up {', '.join(written) or 'nothing usable'} to {folder}")
    typer.echo(
        "A backup keeps the text of facts you forget later: delete old backups you no longer need."
    )
    if damaged:
        raise ValidationError(
            f"{', '.join(damaged)} is damaged: there is no good backup of it in {folder} (any "
            "copy there is marked unreadable). Run `ingatan doctor`, then `ingatan repair`."
        )


@app.command()
@cli_command
def restore(
    source: Annotated[Path, typer.Argument(help="A folder made by `ingatan backup`.")],
    with_config: Annotated[
        bool,
        typer.Option("--with-config", help="Also put back tokens.json and config.toml."),
    ] = False,
    yes: Annotated[bool, typer.Option("--yes", "-y", help="Do not ask for confirmation.")] = False,
) -> None:
    """Put a backup back in place. Stop every Ingatan server and client first.

    What is replaced is backed up first, to backups/pre-restore-<time> in the data folder.
    """
    from ingatan.db import backup as db_backup

    manifest = db_backup.read_manifest(source)
    _check_manifest_names(manifest)
    for name in manifest.databases:
        db_backup.check_database(source / name)
    others = [name for name in manifest.other_files if with_config]
    home = data_home()
    typer.echo(safe(f"Backup of {manifest.created_at} (Ingatan {manifest.version or '?'})."))
    if manifest.unreadable:
        typer.echo(
            safe(
                f"  {', '.join(manifest.unreadable)}: raw copy of a damaged file. It cannot be "
                "restored as it is, and is left out."
            )
        )
    for name in [*manifest.databases, *others]:
        state = "replaces the current file" if (home / name).exists() else "new"
        typer.echo(safe(f"  {name}: {state}"))
    if not yes:
        if not is_interactive():
            raise ConfigError(
                "restore needs your confirmation. Pass --yes (there is no terminal to ask on)."
            )
        typer.echo(
            "Warning: a fact forgotten after this backup was made comes back with it. "
            "Forget it again afterwards if it must stay gone."
        )
        if with_config:
            typer.echo(
                "Warning: --with-config puts back the tokens.json of that day. A token revoked "
                "since then works again; run `ingatan token list` to review them."
            )
        if not typer.confirm("Stop every Ingatan server first. Restore now?", default=False):
            typer.echo("Nothing was restored.")
            raise typer.Exit(1)
    from ingatan.db import health, lock

    with lock.exclusive(home, [home / name for name in manifest.databases]):
        _replace_files(source, home, manifest, others)
        for name in manifest.databases:
            health.clear(home / name)
            (home / f".{name}.scrub").unlink(missing_ok=True)
            health.mark_initialised(home / name)
    typer.echo(f"Restored {', '.join([*manifest.databases, *others])}. Run `ingatan doctor`.")


def _replace_files(
    source: Path, home: Path, manifest: db_backup.BackupManifest, others: list[str]
) -> None:
    """The writing half of `restore`, run while no other process uses the store."""
    from ingatan import timeutil
    from ingatan.db import backup as db_backup
    from ingatan.db import health

    existing = [name for name in [*manifest.databases, *others] if (home / name).is_file()]
    damaged: list[str] = []
    safety: Path | None = None
    if existing:
        safety = home / BACKUPS_DIR / f"pre-restore-{_stamp()}"
        repeat = 1
        while safety.exists():  # two restores within one second must not share a folder
            repeat += 1
            safety = home / BACKUPS_DIR / f"pre-restore-{_stamp()}-{repeat}"
        _private_folder(safety)
        kept_databases: list[str] = []
        kept_others: list[str] = []
        for name in existing:
            if not name.endswith(".db"):
                shutil.copyfile(home / name, safety / name)
                if os.name != "nt":
                    (safety / name).chmod(0o600)
                kept_others.append(name)
            elif (
                db_backup.preserve_database(home / name, safety / name)
                or health.lost_reason(home / name) is not None
                or health.problem(safety / name) is not None
            ):
                damaged.append(name)
            else:
                kept_databases.append(name)
        # A manifest, so that this folder is itself something `ingatan restore` accepts.
        db_backup.write_manifest(
            safety,
            db_backup.BackupManifest(
                created_at=timeutil.iso(timeutil.now()),
                version=__version__,
                databases=kept_databases,
                other_files=kept_others,
                unreadable=damaged,
                note=_DAMAGED_NOTE if damaged else "",
            ),
        )
        typer.echo(f"The files it replaces are kept in {safety}")
        if damaged:
            typer.echo(
                f"{', '.join(damaged)} is damaged: kept in that folder as found (as raw copies, "
                f"with their -wal and -shm, where SQLite cannot read the file). {_DAMAGED_NOTE}"
            )
    _private_folder(home)
    lost = [n for n in manifest.databases if health.lost_reason(home / n) is not None]
    for name in [*damaged, *lost]:
        # Nothing of a damaged file can be written into; the backup goes into a fresh one.
        db_backup.remove_database_files(home / name)
    done: list[str] = []
    try:
        for name in manifest.databases:
            db_backup.restore_database(source / name, home / name)
            done.append(name)
        for name in others:
            shutil.copyfile(source / name, home / name)
            if os.name != "nt":
                (home / name).chmod(0o600)
            done.append(name)
    except Exception as exc:
        # Files are put back one by one, so a failure leaves some of them replaced.
        left = [name for name in [*manifest.databases, *others] if name not in done]
        kept = f" The files it replaced are kept in {safety}." if safety is not None else ""
        reason = getattr(exc, "message", None) or str(exc)
        raise ConfigError(
            f"Restore stopped part-way: {reason}. "
            f"Already restored: {', '.join(done) or 'nothing'}. Not restored: {', '.join(left)}."
            f"{kept} Run `ingatan restore` again, or put the kept files back."
        ) from exc


@app.command()
@cli_command
def repair(
    apply: Annotated[
        bool, typer.Option("--apply", help="Repair. Without it, only report what would happen.")
    ] = False,
) -> None:
    """Repair damaged memory files. Stop every Ingatan server and client first.

    Damaged indexes are rebuilt in place. Otherwise the readable rows are copied into a
    fresh file. The damaged files are copied to backups/pre-repair-<time> before any change.

    Exit code 0: healthy, or repaired (or repairable) completely. 3: repaired (or
    repairable) with rows lost, or with a loss that cannot be counted. 1: not repaired.
    """
    from ingatan import db
    from ingatan.db import health, lock, salvage

    home = data_home()
    found = {p.name for p in home.glob("*.db")}
    found |= {p.name[1 : -len(".init")] for p in home.glob(".*.db.init")}
    names = sorted(
        n for n in found if n == f"{GLOBAL_NAME}.db" or n[: -len(".db")] in _business_stems(found)
    )
    if not names:
        raise NotFoundError(f"No database to repair in {home}.")
    paths = [home / name for name in names]
    with lock.exclusive(home, paths):
        db.sweep_leftovers(home)  # work folders of a repair that was killed
        work = Path(tempfile.mkdtemp(prefix=f".repair-{os.getpid()}-", dir=home))
        try:
            plans = [salvage.plan(path, work / path.stem) for path in paths]
            for item in plans:
                _report(home, item)
            broken = [p for p in plans if p.action in ("rebuild", "salvage")]
            for item in plans:
                if item.action == "healthy":
                    health.clear(home / item.name)
                else:
                    health.record(home / item.name, item.found)
            if apply and broken:
                _apply_repairs(home, broken)
        finally:
            shutil.rmtree(work, ignore_errors=True)
    if broken and not apply:
        typer.echo("Dry run: nothing was changed. Run `ingatan repair --apply` to repair.")
    lost = [p.name for p in plans if p.action == "restore"]
    if lost:
        raise ValidationError(
            f"{', '.join(lost)} cannot be repaired: restore a backup with `ingatan restore`."
        )
    if any(
        table.lost != 0 and table.table not in salvage.REBUILDABLE
        for item in plans
        for table in item.tables
    ):
        typer.echo("Rows are lost, or may be: see above (exit code 3).")
        raise typer.Exit(3)


def _business_stems(files: set[str]) -> set[str]:
    stems: set[str] = set()
    for name in files:
        try:
            stems.add(validate_business(name[: -len(".db")]))
        except ConfigError:
            continue  # not a file Ingatan made
    return stems


def _report(home: Path, item: salvage.Plan) -> None:
    from ingatan.db import backup as db_backup

    if item.action == "healthy":
        typer.echo(f"{item.name}: healthy")
        return
    where = f" in {', '.join(item.objects)}" if item.objects else ""
    typer.echo(safe(f"{item.name}: damaged{where} ({item.found})"))
    if item.action == "rebuild":
        typer.echo("  repair: rebuild the indexes in place; no rows are lost")
    elif item.action == "salvage":
        typer.echo("  repair: copy the readable rows into a fresh file")
        for table in item.tables:
            if table.kept or table.lost != 0 or table.restored or table.issued:
                _report_table(table)
    else:
        typer.echo("  repair: not possible")
    backup_folder = db_backup.newest_clean_backup(home / BACKUPS_DIR, item.name)
    if backup_folder is not None:
        typer.echo(
            safe(
                f"  newest clean backup: {backup_folder} (`ingatan restore`; facts forgotten "
                "since it was made would come back)"
            )
        )


def _report_table(table: salvage.TableReport) -> None:
    from ingatan.db import salvage

    restored = f"{table.restored} restored from the audit log, " if table.restored else ""
    lost = "an unknown number" if table.lost is None else str(table.lost)
    note = " (derived: computed again)" if table.table in salvage.REBUILDABLE else ""
    typer.echo(f"    {table.table}: {table.kept} kept, {restored}{lost} lost{note}")
    if table.restored_ids:
        typer.echo(safe(f"      restored: {', '.join(table.restored_ids)}"))
    if table.lost_ids:
        typer.echo(safe(f"      lost: {', '.join(table.lost_ids)}"))
    if table.stale:
        typer.echo(
            "      this table is an earlier version of itself: rows that were kept may miss "
            "later changes"
        )
    if table.issued is not None:
        typer.echo(
            f"      ids up to {table.issued} were issued, the highest found is {table.highest} "
            "(deleted rows, or lost ones)"
        )


def _apply_repairs(home: Path, plans: list[salvage.Plan]) -> None:
    from ingatan import timeutil
    from ingatan.db import backup as db_backup
    from ingatan.db import health, salvage

    kept = home / BACKUPS_DIR / f"pre-repair-{_stamp()}-{os.getpid()}"
    _private_folder(kept)
    for item in plans:
        salvage.copy_raw(home / item.name, kept)
    db_backup.write_manifest(
        kept,
        db_backup.BackupManifest(
            created_at=timeutil.iso(timeutil.now()),
            version=__version__,
            databases=[],
            other_files=[],
            unreadable=[item.name for item in plans],
            note=_DAMAGED_NOTE,
        ),
    )
    typer.echo(
        f"The damaged files are kept in {kept} (they still hold the text of forgotten facts: "
        "delete the folder once you no longer need it)."
    )
    for item in plans:
        live = home / item.name
        if item.candidate is None:
            if not salvage.rebuild_in_place(live):
                raise ConfigError(f"Rebuilding {item.name} failed. Its copy is in {kept}.")
        else:
            salvage.swap(item.candidate, live)
        left = health.problem(live, full=True)
        if left is not None:
            raise ConfigError(f"{item.name} still does not check clean: {left}")
        health.clear(live)
        health.mark_initialised(live)
        typer.echo(f"{item.name}: repaired")


@hooks_app.command("install")
@cli_command
def hooks_install(
    user: Annotated[
        bool,
        typer.Option(
            "--user", help="Write ~/.claude/settings.json (every project), not this project's."
        ),
    ] = False,
    yes: Annotated[bool, typer.Option("--yes", "-y", help="Do not ask for confirmation.")] = False,
) -> None:
    """Add Ingatan's hooks to Claude Code's settings.json, after showing the change."""
    module = "ingatan.integrations.claude_code.install"
    if user:
        settings: Path = _import(module, "user_settings_path")()
        change = _import(module, "global_hooks_change")()
    else:
        settings = Path.cwd() / _import(module, "SETTINGS_FILE")
        change = _import(module, "hooks_change")(settings)
    if change is None:
        typer.echo(f"{settings} already runs the Ingatan hooks. Nothing to change.")
        return
    typer.echo(
        f"This {'changes' if change.note else 'adds'} the Ingatan hooks "
        f"{'in' if change.note else 'to'} {change.path}:"
    )
    if change.note:
        typer.echo(change.note)
    for line in _import(module, "diff_lines")(change):
        typer.echo(safe(line))
    if not yes:
        if not is_interactive():
            raise ConfigError(
                f"hooks install needs your confirmation before it writes {change.path}. "
                "Pass --yes (there is no terminal to ask on)."
            )
        if not typer.confirm(f"Write this change to {change.path}?", default=False):
            typer.echo(f"Left {change.path} unchanged.")
            raise typer.Exit(1)
    _import(module, "write_change")(change)
    typer.echo(f"Wrote {change.path}. Restart Claude Code to load the hooks.")


@hooks_app.command("status")
@cli_command
def hooks_status(
    business: BusinessOption = None,
) -> None:
    """Report capture health: last episode, pending prompts, hook settings, and recent errors."""
    status_mod = _import("ingatan.integrations.claude_code.status", "inspect_capture_health")
    render_fn = _import("ingatan.integrations.claude_code.status", "render_status")
    home = data_home()
    try:
        scope = _resolve(business=business)
    except ConfigError:
        scope = None
    health = status_mod(scope, home)
    typer.echo(safe(render_fn(health), keep_newlines=True))
