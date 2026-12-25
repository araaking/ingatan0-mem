"""`ingatan backup` / `restore` and `ingatan hooks install`."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Callable
from pathlib import Path

import pytest
from typer.testing import Result

from ingatan import facts, search
from ingatan.db import backup as db_backup
from ingatan.errors import ValidationError
from ingatan.integrations.claude_code import install
from ingatan.scope import Context

Invoke = Callable[..., Result]
MakeContext = Callable[..., Context]


def texts(ctx: Context) -> set[str]:
    return {str(r["text"]) for c in ctx.connections() for r in c.execute("SELECT text FROM facts")}


# ---- backup / restore ------------------------------------------------------------------


def test_backup_copies_the_business_global_and_tokens_while_open(
    invoke: Invoke, cli_ctx: Context, tmp_path: Path, ingatan_home: Path
) -> None:
    facts.remember(cli_ctx, "Harga kopi Rp 9.000", tier="business")
    facts.remember(cli_ctx, "Zona waktu WIB", tier="global")
    (ingatan_home / "tokens.json").write_text("[]\n", encoding="utf-8")
    target = tmp_path / "cadangan"
    result = invoke("backup", str(target))  # cli_ctx keeps the files open meanwhile
    assert result.exit_code == 0, result.output
    manifest = db_backup.read_manifest(target)
    assert manifest.databases == ["tokoku.db", "global.db"]
    assert manifest.other_files == ["tokens.json"]
    for name in manifest.databases:
        db_backup.check_database(target / name)
        assert not (target / f"{name}-wal").exists()
    copy = sqlite3.connect(target / "tokoku.db")
    assert copy.execute("SELECT text FROM facts").fetchone()[0] == "Harga kopi Rp 9.000"
    copy.close()


def test_backup_refuses_a_folder_that_is_not_empty(
    invoke: Invoke, cli_ctx: Context, tmp_path: Path
) -> None:
    (tmp_path / "isi.txt").write_text("x", encoding="utf-8")
    result = invoke("backup", str(tmp_path))
    assert result.exit_code == 1 and "not empty" in result.stderr


def test_backup_all_takes_every_business(
    invoke: Invoke, configured: None, make_ctx: MakeContext, tmp_path: Path
) -> None:
    make_ctx(business="toko-a")
    make_ctx(business="toko-b")
    result = invoke("backup", str(tmp_path / "semua"), "--all")
    assert result.exit_code == 0, result.output
    names = db_backup.read_manifest(tmp_path / "semua").databases
    assert names == ["toko-a.db", "toko-b.db", "global.db"]


def test_restore_puts_the_backup_back_and_keeps_what_it_replaced(
    invoke: Invoke, cli_ctx: Context, tmp_path: Path, ingatan_home: Path
) -> None:
    facts.remember(cli_ctx, "Harga kopi Rp 9.000", tier="business")
    target = tmp_path / "cadangan"
    assert invoke("backup", str(target)).exit_code == 0
    facts.remember(cli_ctx, "Fakta setelah cadangan", tier="business")

    refused = invoke("restore", str(target))
    assert refused.exit_code == 1 and "--yes" in refused.stderr

    result = invoke("restore", str(target), "--yes")
    assert result.exit_code == 0, result.output
    assert texts(cli_ctx) == {"Harga kopi Rp 9.000"}
    assert search.recall(cli_ctx, "kopi").facts  # the open context reads the restored file
    safety = sorted((ingatan_home / "backups").glob("pre-restore-*"))
    assert len(safety) == 1
    kept = sqlite3.connect(safety[0] / "tokoku.db")
    assert {r[0] for r in kept.execute("SELECT text FROM facts")} == {
        "Harga kopi Rp 9.000",
        "Fakta setelah cadangan",
    }
    kept.close()


def test_restore_refuses_a_folder_that_is_not_a_backup(invoke: Invoke, tmp_path: Path) -> None:
    result = invoke("restore", str(tmp_path), "--yes")
    assert result.exit_code == 1 and "not an Ingatan backup" in result.stderr


def test_restore_refuses_a_damaged_copy(invoke: Invoke, cli_ctx: Context, tmp_path: Path) -> None:
    target = tmp_path / "cadangan"
    assert invoke("backup", str(target)).exit_code == 0
    (target / "tokoku.db").write_bytes(b"bukan sqlite")
    result = invoke("restore", str(target), "--yes")
    assert result.exit_code == 1
    assert "tokoku.db" in result.stderr


def test_a_manifest_cannot_name_a_file_outside_its_folder(tmp_path: Path) -> None:
    (tmp_path / db_backup.MANIFEST_NAME).write_text(
        json.dumps({"databases": ["../luar.db"], "other_files": []}), encoding="utf-8"
    )
    with pytest.raises(ValidationError, match="outside the backup"):
        db_backup.read_manifest(tmp_path)


# ---- hooks install ---------------------------------------------------------------------


def test_hooks_install_writes_every_hook_and_keeps_the_rest(
    invoke: Invoke, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    settings = tmp_path / ".claude" / "settings.json"
    settings.parent.mkdir()
    settings.write_text(
        json.dumps(
            {
                "permissions": {"allow": ["Bash(ls)"]},
                "hooks": {"Stop": [{"hooks": [{"type": "command", "command": "notify"}]}]},
            },
            indent=4,
        ),
        encoding="utf-8",
    )
    result = invoke("hooks", "install", "--yes")
    assert result.exit_code == 0, result.output
    data = json.loads(settings.read_text(encoding="utf-8"))
    assert data["permissions"] == {"allow": ["Bash(ls)"]}
    assert set(data["hooks"]) == set(install.HOOK_ENTRIES)
    assert data["hooks"]["Stop"][0]["hooks"][0]["command"] == "notify"
    assert data["hooks"]["Stop"][1]["hooks"][0]["args"] == ["hook", "stop"]
    assert settings.read_text(encoding="utf-8").startswith('{\n    "')  # indentation kept

    again = invoke("hooks", "install", "--yes")
    assert again.exit_code == 0 and "Nothing to change" in again.stdout


def test_hooks_install_asks_first(
    invoke: Invoke, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    refused = invoke("hooks", "install")
    assert refused.exit_code == 1 and "--yes" in refused.stderr
    monkeypatch.setattr("ingatan.cli.commands._is_interactive", lambda: True)
    declined = invoke("hooks", "install", input="n\n")
    assert declined.exit_code == 1
    assert not (tmp_path / ".claude" / "settings.json").exists()


def test_hooks_install_recognises_a_hook_written_by_hand(tmp_path: Path) -> None:
    settings = tmp_path / "settings.json"
    entry = {"hooks": [{"type": "command", "command": "/opt/bin/ingatan hook stop"}]}
    settings.write_text(json.dumps({"hooks": {"Stop": [entry]}}), encoding="utf-8")
    change = install.hooks_change(settings)
    assert change is not None
    after = json.loads(change.after)
    assert after["hooks"]["Stop"] == [entry]  # not added twice
    assert "SessionStart" in after["hooks"]


def test_hooks_install_refuses_a_file_it_cannot_merge(tmp_path: Path) -> None:
    from ingatan.errors import ConfigError

    settings = tmp_path / "settings.json"
    settings.write_text("{ bukan json", encoding="utf-8")
    with pytest.raises(ConfigError, match="not valid JSON"):
        install.hooks_change(settings)
    settings.write_text(json.dumps({"hooks": {"Stop": {}}}), encoding="utf-8")
    with pytest.raises(ConfigError, match="not a list"):
        install.hooks_change(settings)


def test_the_hooks_in_the_setup_guide_are_the_ones_hooks_install_writes() -> None:
    guide = (Path(__file__).resolve().parents[2] / "docs" / "setup-claude-code.md").read_text(
        encoding="utf-8"
    )
    section = guide[guide.index("## 3. The hooks") :]
    start = section.index("```json\n") + len("```json\n")
    block = json.loads(section[start : section.index("```", start)])
    assert block["hooks"] == {event: [entry] for event, entry in install.HOOK_ENTRIES.items()}


@pytest.mark.parametrize("command", [("hooks", "status"), ("integrations", "status")])
def test_status_says_when_the_config_cannot_be_used(
    invoke: Invoke, command: tuple[str, str]
) -> None:
    # No project at all is a normal state.
    result = invoke(*command)
    assert result.exit_code == 0 and result.stderr == ""
    # A name that cannot exist is a mistake in the command.
    result = invoke(*command, "--business", "TOKO A")
    assert result.exit_code == 1 and "TOKO A" in result.stderr
    # A broken file is why the hooks capture nothing here.
    Path(".ingatan.toml").write_text('business = "tokoku', encoding="utf-8")
    result = invoke(*command)
    assert result.exit_code == 0 and ".ingatan.toml is not valid TOML" in result.stderr
    assert "ingatan:" not in result.stdout
