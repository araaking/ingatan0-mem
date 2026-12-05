"""`ingatan export` / `import --import-retracted`: retracted tombstones round-trip."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from typer.testing import Result

from ingatan import facts
from ingatan.scope import Context

Invoke = Callable[..., Result]
MakeContext = Callable[..., Context]


def test_export_writes_jsonl_snapshot_of_visible_facts(
    invoke: Invoke, cli_ctx: Context, tmp_path: Path
) -> None:
    facts.remember(cli_ctx, "Harga kopi susu Rp 9.000", tier="business", keywords=["harga"])
    out = tmp_path / "snapshot.jsonl"
    result = invoke("export", str(out), "--business", "tokoku")
    assert result.exit_code == 0, result.output
    assert "1 fact(s) exported" in result.output
    lines = out.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1


def test_export_import_round_trip_with_retracted_tombstones(
    invoke: Invoke, make_ctx: MakeContext, tmp_path: Path
) -> None:
    toko_a = make_ctx(business="toko-a")
    wrong = facts.remember(toko_a, "Harga kopi susu Rp 9.000", tier="business", keywords=["harga"])
    assert wrong.fact_id is not None
    facts.retract(toko_a, wrong.fact_id, "Salah ketik", by_user=True)
    out = tmp_path / "snapshot.jsonl"
    exported = invoke("export", str(out), "--business", "toko-a", "--agent", "claude-code")
    assert exported.exit_code == 0, exported.output

    imported = invoke(
        "import", str(out), "--business", "toko-b", "--agent", "claude-code", "--import-retracted"
    )
    assert imported.exit_code == 0, imported.output
    toko_b = make_ctx(business="toko-b")
    refused = facts.remember(
        toko_b, "Harga kopi susu Rp 9.000", tier="business", keywords=["harga"]
    )
    assert refused.fact_id is None
    assert refused.similar and refused.similar[0]["status"] == "retracted"
