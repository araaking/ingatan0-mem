"""`ingatan export`: UTF-8 on any stdout, and a replaced file ends up private."""

from __future__ import annotations

import os
import stat
from pathlib import Path

import pytest
from typer.testing import CliRunner

from ingatan import facts
from ingatan.cli import app
from ingatan.scope import Context


def test_export_to_an_ascii_stdout_writes_utf8_without_a_traceback(cli_ctx: Context) -> None:
    facts.remember(cli_ctx, "Kopi susu – harga Rp 18.000", tier="business")
    result = CliRunner(charset="ascii").invoke(app, ["export", "-"])
    assert result.exit_code == 0, result.output
    assert "Kopi susu – harga".encode() in result.stdout_bytes


@pytest.mark.skipif(os.name != "posix", reason="POSIX file modes")
def test_force_overwrite_makes_an_existing_file_user_only(cli_ctx: Context, tmp_path: Path) -> None:
    facts.remember(cli_ctx, "Kopi susu Rp 18.000", tier="business")
    out = tmp_path / "snap.jsonl"
    out.write_text("old", encoding="utf-8")
    out.chmod(0o644)
    result = CliRunner().invoke(app, ["export", str(out), "--force"])
    assert result.exit_code == 0, result.output
    assert stat.S_IMODE(out.stat().st_mode) == 0o600
