"""`ingatan log | head`, a full disk, and arguments that SQLite cannot take."""

from __future__ import annotations

import os
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from typer.testing import Result

from ingatan import facts
from ingatan.integrations.claude_code.status import inspect_capture_health, render_status
from ingatan.scope import Context, Scope

Invoke = Callable[..., Result]
_SRC = str(Path(__file__).resolve().parents[2] / "src")
COMMANDS = [("log",), ("status",), ("lessons",), ("doctor",), ("log", "--help")]


def _run(ingatan_home: Path, args: tuple[str, ...], stdout: Any) -> tuple[int, str]:
    done = subprocess.run(
        [sys.executable, "-m", "ingatan", *args],
        env={**os.environ, "PYTHONPATH": _SRC, "INGATAN_HOME": str(ingatan_home)},
        stdin=subprocess.DEVNULL,
        stdout=stdout,
        stderr=subprocess.PIPE,
        timeout=60,
    )
    return done.returncode, done.stderr.decode("utf-8")


@pytest.mark.skipif(os.name == "nt", reason="POSIX pipes")
@pytest.mark.parametrize("args", COMMANDS)
def test_a_reader_that_has_gone_is_no_error_to_show(
    cli_ctx: Context, ingatan_home: Path, args: tuple[str, ...]
) -> None:
    for number in range(60):
        facts.remember(cli_ctx, f"Harga barang {number} Rp {number}.000", tier="business")
    read, write = os.pipe()
    os.close(read)
    try:
        assert _run(ingatan_home, args, write) == (1, "")
    finally:
        os.close(write)


@pytest.mark.skipif(not os.path.exists("/dev/full"), reason="needs /dev/full")
@pytest.mark.parametrize("args", COMMANDS)
def test_output_that_cannot_be_written_is_said_in_one_line(
    cli_ctx: Context, ingatan_home: Path, args: tuple[str, ...]
) -> None:
    with open("/dev/full", "w") as full:
        code, err = _run(ingatan_home, args, full)
    assert code == 1
    assert err.startswith("ingatan: ") and "No space left" in err and err.count("\n") == 1


@pytest.mark.parametrize(
    ("args", "said"),
    [
        (("log", "--limit", "9" * 21), "too large"),
        (("undo", "--pass", "9" * 21), "too large"),
        (("consolidate", "--done", "9" * 21), "too large"),
        (("remember", "harga \udcff"), "not valid UTF-8"),
        (("forget", "\udcff"), "not valid UTF-8"),
        (("confirm", "\udcff"), "not valid UTF-8"),
    ],
)
def test_an_argument_no_database_takes_is_refused_in_one_line(
    invoke: Invoke, cli_ctx: Context, args: tuple[str, ...], said: str
) -> None:
    result = invoke(*args)
    assert result.exit_code == 1
    assert result.stderr.startswith("ingatan: ") and said in result.stderr
    assert result.stderr.count("\n") == 1


def test_hooks_status_does_not_call_a_damaged_store_empty(ingatan_home: Path) -> None:
    ingatan_home.mkdir()
    (ingatan_home / "tokoku.db").write_bytes(b"not a database" * 400)
    scope = Scope(business="tokoku", agent="claude-code", home=ingatan_home)
    shown = render_status(inspect_capture_health(scope, ingatan_home))
    assert "cannot be read" in shown and "ingatan doctor" in shown
    (ingatan_home / "tokoku.db").write_bytes(b"")
    assert "cannot be read" not in render_status(inspect_capture_health(scope, ingatan_home))


def test_removing_an_alias_that_is_not_there_fails(invoke: Invoke, cli_ctx: Context) -> None:
    result = invoke("alias", "remove", "LP")
    assert result.exit_code == 1 and "No alias for 'LP'" in result.stderr
    assert invoke("alias", "add", "LP", "landing page").exit_code == 0
    assert invoke("alias", "remove", "LP").exit_code == 0
