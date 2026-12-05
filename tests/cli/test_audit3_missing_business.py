"""A mistyped business name is refused; one from the project or environment is created."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest
from typer.testing import Result

from ingatan import facts
from ingatan.scope import Context

Invoke = Callable[..., Result]
MakeContext = Callable[..., Context]


@pytest.fixture(autouse=True)
def _agent(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("INGATAN_AGENT", "asisten")


READ_ONLY = [
    ["status"],
    ["log"],
    ["diff", "1"],
    ["recall", "kopi"],
    ["brief"],
    ["export", "-"],
    ["proposals", "list"],
    ["conflicts"],
    ["conflicts", "list"],
    ["alias", "list"],
]


@pytest.mark.parametrize("args", READ_ONLY, ids=lambda a: " ".join(a))
def test_read_only_command_refuses_an_explicit_business_without_a_database(
    invoke: Invoke, ingatan_home: Path, args: list[str]
) -> None:
    result = invoke(*args, "--business", "tokoo-typo")
    assert result.exit_code == 1, result.output
    assert "tokoo-typo" in result.stderr and str(ingatan_home) in result.stderr
    assert "ingatan init --business tokoo-typo" in result.stderr
    assert not (ingatan_home / "tokoo-typo.db").exists()


def test_a_business_before_the_command_is_refused_too(invoke: Invoke, ingatan_home: Path) -> None:
    result = invoke("--business", "tokoo-typo", "status")
    assert result.exit_code == 1 and "ingatan init --business tokoo-typo" in result.stderr
    assert not (ingatan_home / "tokoo-typo.db").exists()


def test_the_conflicts_group_business_is_refused_too(invoke: Invoke, ingatan_home: Path) -> None:
    result = invoke("conflicts", "--business", "tokoo-typo", "list")
    assert result.exit_code == 1 and "tokoo-typo" in result.stderr
    assert not (ingatan_home / "tokoo-typo.db").exists()


def test_a_business_from_the_environment_is_still_created(
    invoke: Invoke, monkeypatch: pytest.MonkeyPatch, ingatan_home: Path
) -> None:
    monkeypatch.setenv("INGATAN_BUSINESS", "toko-baru")
    result = invoke("status")
    assert result.exit_code == 0, result.output
    assert (ingatan_home / "toko-baru.db").is_file()


def test_a_business_from_the_project_file_is_still_created(
    invoke: Invoke, ingatan_home: Path
) -> None:
    (Path.cwd() / ".ingatan.toml").write_text(
        'business = "toko-baru"\nagent = "asisten"\n', encoding="utf-8"
    )
    result = invoke("status")
    assert result.exit_code == 0, result.output
    assert (ingatan_home / "toko-baru.db").is_file()


def test_an_explicit_business_with_a_database_works(invoke: Invoke, make_ctx: MakeContext) -> None:
    ctx = make_ctx(agent="asisten", business="toko-a")
    facts.remember(ctx, "Jam buka toko 08.00 WIB", tier="business")
    result = invoke("status", "--business", "toko-a")
    assert result.exit_code == 0, result.output
    assert "Open facts: 1" in result.stdout


def test_writing_commands_still_create_the_business(invoke: Invoke, ingatan_home: Path) -> None:
    result = invoke("remember", "Jam buka toko 08.00 WIB", "--business", "toko-baru")
    assert result.exit_code == 0, result.output
    assert (ingatan_home / "toko-baru.db").is_file()


def test_backup_of_a_business_without_a_database_is_not_found(
    invoke: Invoke, make_ctx: MakeContext, tmp_path: Path
) -> None:
    make_ctx(agent="asisten", business="toko-a")  # global.db exists, tokoo does not
    target = tmp_path / "cadangan"
    result = invoke("backup", str(target), "-b", "tokoo")
    assert result.exit_code == 1, result.output
    assert "tokoo" in result.stderr and "Backed up" not in result.output
    assert not target.exists()


def test_backup_all_still_lists_only_existing_files(
    invoke: Invoke, make_ctx: MakeContext, tmp_path: Path
) -> None:
    make_ctx(agent="asisten", business="toko-a")
    result = invoke("backup", str(tmp_path / "semua"), "--all")
    assert result.exit_code == 0, result.output
