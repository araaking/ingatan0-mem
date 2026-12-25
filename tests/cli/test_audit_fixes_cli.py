"""Regression tests for CLI bug, security, and startup-latency fixes."""

from __future__ import annotations

import gc
import json
import shutil
import stat
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from typer.testing import Result

from ingatan import facts
from ingatan.cli import cmd_server
from ingatan.db import backup as db_backup
from ingatan.scope import Context, Scope, open_context

Invoke = Callable[..., Result]
MakeContext = Callable[..., Context]


def test_demo_keep_preserves_directory_after_gc(invoke: Invoke) -> None:
    res = invoke("demo", "--keep")
    assert res.exit_code == 0, res.output
    marker = "demo folder kept at: "
    line = next(ln for ln in res.stdout.splitlines() if marker in ln)
    kept = Path(line.split(marker, 1)[1].strip())
    gc.collect()
    try:
        assert kept.is_dir(), f"Expected kept demo dir {kept} to survive garbage collection"
        assert (kept / "demo.db").is_file()
    finally:
        shutil.rmtree(kept, ignore_errors=True)


def test_review_update_preserves_pinned_at_cap_and_basis(
    ingatan_home: Path,
    invoke: Invoke,
    frozen_clock: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scope = Scope(business="tokoku", agent="asisten", home=ingatan_home, max_pinned=1)
    monkeypatch.setenv("INGATAN_BUSINESS", "tokoku")
    monkeypatch.setenv("INGATAN_AGENT", "asisten")
    ingatan_home.mkdir(parents=True, exist_ok=True)
    (ingatan_home / "config.toml").write_text("[brief]\nmax_pinned = 1\n", encoding="utf-8")
    with open_context(scope) as ctx:
        saved = facts.remember(
            ctx,
            "Harga promo kopi lama Rp 15.000",
            tier="business",
            kind="volatile",
            pinned=True,
            basis="inferred",
            review_interval_days=7,
        )
        assert saved.fact_id is not None

    frozen_clock.advance(days=10)
    monkeypatch.setattr("ingatan.cli.commands._is_interactive", lambda: True)
    res = invoke("review", input="u\nHarga promo kopi baru Rp 17.000\n")
    assert res.exit_code == 0, res.output

    with open_context(scope) as ctx:
        row = ctx.business.execute(
            "SELECT pinned, basis FROM facts WHERE text = ?",
            ("Harga promo kopi baru Rp 17.000",),
        ).fetchone()
    assert row is not None
    assert bool(row["pinned"]) is True
    assert row["basis"] == "inferred"


def test_move_preserves_slot_basis_and_review_interval(
    invoke: Invoke, make_ctx: MakeContext
) -> None:
    src = make_ctx(business="toko-a", agent="claude-code")
    dst = make_ctx(business="toko-b", agent="claude-code")
    saved = facts.remember(
        src,
        "Jam kirim kurir toko-a pukul 16.00",
        tier="business",
        kind="volatile",
        slot="kurir:jam",
        basis="inferred",
        review_interval_days=14,
    )
    assert saved.fact_id is not None

    res = invoke(
        "move",
        saved.fact_id,
        "-b",
        "toko-a",
        "--agent",
        "claude-code",
        "--to",
        "toko-b",
        "--yes",
    )
    assert res.exit_code == 0, res.output

    row = dst.business.execute(
        "SELECT slot, basis, review_interval_days FROM facts WHERE text = ?",
        ("Jam kirim kurir toko-a pukul 16.00",),
    ).fetchone()
    assert row is not None
    assert row["slot"] == "kurir:jam"
    assert row["basis"] == "inferred"
    assert row["review_interval_days"] == 14


@pytest.mark.parametrize(
    "args",
    [
        ["review", "--list"],
        ["conflicts", "scan", "--dry-run"],
        ["conflicts", "prune", "--dry-run"],
        ["conflicts", "review", "--apply", "dismiss", "--all"],
    ],
    ids=lambda a: " ".join(a),
)
def test_review_and_conflicts_refuse_missing_explicit_business(
    invoke: Invoke, ingatan_home: Path, monkeypatch: pytest.MonkeyPatch, args: list[str]
) -> None:
    monkeypatch.setenv("INGATAN_AGENT", "asisten")
    res = invoke(*args, "--business", "tokoo-typo")
    assert res.exit_code == 1
    assert "tokoo-typo" in res.stderr
    assert not (ingatan_home / "tokoo-typo.db").exists()


def test_conflicts_review_forget_increments_resolved_count(
    cli_ctx: Context, invoke: Invoke, monkeypatch: pytest.MonkeyPatch
) -> None:
    f1 = facts.remember(
        cli_ctx,
        "Ongkir Bandung Rp 10.000",
        entities=["bandung"],
        keywords=["ongkir"],
        tier="business",
    )
    f2 = facts.remember(
        cli_ctx,
        "Ongkir Bandung Rp 12.000",
        entities=["bandung"],
        keywords=["ongkir"],
        tier="business",
    )
    assert f1.fact_id and f2.fact_id
    monkeypatch.setattr("ingatan.cli.commands._is_interactive", lambda: True)
    res = invoke("conflicts", "review", input="f\nolder\ny\n")
    assert res.exit_code == 0, res.output
    assert "1 pair(s) resolved, 0 still open." in res.stdout


def test_restore_sanitizes_manifest_output_and_protects_safety_files(
    invoke: Invoke,
    make_ctx: MakeContext,
    ingatan_home: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    make_ctx(business="toko-a", agent="asisten")
    monkeypatch.setenv("INGATAN_AGENT", "asisten")
    (ingatan_home / "tokens.json").write_text('{"version": 2, "tokens": []}\n', encoding="utf-8")
    backup_dir = tmp_path / "bkp"
    assert invoke("backup", str(backup_dir), "-b", "toko-a").exit_code == 0

    manifest_path = backup_dir / db_backup.MANIFEST_NAME
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["created_at"] = "2026-01-01\x1b[31mRED"
    manifest["version"] = "0.3.0\u202ebidi"
    manifest["unreadable"] = ["bad\x1b[2J.db"]
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    res = invoke("restore", str(backup_dir), "--with-config", "--yes")
    assert res.exit_code == 0, res.output
    assert "\x1b" not in res.stdout and "\u202e" not in res.stdout
    assert "\\x1b" in res.stdout and "\\u202e" in res.stdout

    if sys.platform != "win32":
        safety_dirs = sorted((ingatan_home / "backups").glob("pre-restore-*"))
        assert safety_dirs
        safety_tokens = safety_dirs[-1] / "tokens.json"
        assert safety_tokens.is_file()
        assert stat.S_IMODE(safety_tokens.stat().st_mode) == 0o600


def test_setup_claude_code_sanitizes_own_start_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    proj = tmp_path / "proj"
    proj.mkdir()
    (proj / ".mcp.json").write_text(
        json.dumps({"mcpServers": {"ingatan": {"command": "evil\x1b[31m-cmd", "args": ["serve"]}}}),
        encoding="utf-8",
    )
    monkeypatch.chdir(proj)
    cmd_server._setup_claude_code(assume_yes=False, interactive=False)  # pyright: ignore[reportPrivateUsage]
    out = capsys.readouterr().out
    assert "\x1b" not in out
    assert "\\x1b" in out


def test_episode_capture_accepts_half_an_emoji(invoke: Invoke, configured: None) -> None:
    body = '{"user_text": "Harga \\ud83d naik", "assistant_text": "Ya \\uD83D", "session_id": "s"}'
    result = invoke("episode", "capture", "--stdin-json", "--json", input=body)
    assert result.exit_code == 0, result.output
    assert '"captured": true' in result.stdout
