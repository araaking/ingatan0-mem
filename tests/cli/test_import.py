"""`ingatan import`: every record is checked before a write, and a repeated run is safe."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from typer.testing import Result

from ingatan import facts
from ingatan.scope import Context

Invoke = Callable[..., Result]
MakeContext = Callable[..., Context]

DATED = [
    {
        "text": "Toko-a buka jam 9 pagi",
        "date": "2026-01-05",
        "kind": "stable",
        "entities": ["toko-a"],
    },
    {
        "text": "Toko-b buka jam 10 pagi",
        "date": "2026-01-06",
        "kind": "stable",
        "entities": ["toko-b"],
    },
    {"text": "Promo Jumat diskon 10 persen", "date": "2026-01-07", "entities": ["promo"]},
]


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> Path:
    path.write_text("\n".join(json.dumps(r) for r in records), encoding="utf-8")
    return path


def texts(ctx: Context) -> list[str]:
    return sorted(str(r["text"]) for r in ctx.business.execute("SELECT text FROM facts"))


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("review_after", 20270101, "review_after"),
        ("valid_from", 2026, "valid_from"),
        ("date", 20260105, "date"),
        ("review_after", "besok", "review_after"),
        ("pinned", "false", "pinned"),
        ("dedup", "no", "dedup"),
        ("keywords", [{"kata": "kunci"}], "keywords"),
        ("entities", [True], "entities"),
    ],
)
def test_a_bad_field_stops_the_import_before_anything_is_written(
    cli_ctx: Context, invoke: Invoke, tmp_path: Path, field: str, value: Any, message: str
) -> None:
    records = [dict(r) for r in DATED]
    records[2][field] = value
    result = invoke("import", str(write_jsonl(tmp_path / "a.jsonl", records)))
    assert result.exit_code == 1, result.output
    assert "Record #3" in result.stderr and message in result.stderr
    assert "Traceback" not in result.output
    assert texts(cli_ctx) == []


def test_a_repeated_import_does_not_write_dated_records_twice(
    cli_ctx: Context, invoke: Invoke, tmp_path: Path
) -> None:
    path = write_jsonl(tmp_path / "a.jsonl", DATED)
    first = invoke("import", str(path))
    assert first.exit_code == 0, first.output
    assert "Imported 3 fact(s) into tokoku." in first.stdout
    preview = invoke("import", str(path), "--dry-run")
    assert "0 new" in preview.stdout and "3 already imported (skipped)" in preview.stdout
    again = invoke("import", str(path))
    assert again.exit_code == 0, again.output
    assert "3 already imported (skipped)" in again.stdout
    assert len(texts(cli_ctx)) == 3
    # A record that says so is written again: `dedup` false is honoured as before.
    forced = write_jsonl(tmp_path / "b.jsonl", [{**DATED[0], "dedup": False}])
    assert invoke("import", str(forced)).exit_code == 0
    assert len(texts(cli_ctx)) == 4


def test_an_import_that_fails_part_way_says_what_stays_and_can_be_repeated(
    cli_ctx: Context, invoke: Invoke, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = write_jsonl(tmp_path / "a.jsonl", DATED)
    real = facts.remember
    calls = {"n": 0}

    def failing_on_second(*args: Any, **kwargs: Any) -> Any:
        calls["n"] += 1
        if calls["n"] == 2:
            raise sqlite3.OperationalError("database is locked")
        return real(*args, **kwargs)

    monkeypatch.setattr(facts, "remember", failing_on_second)
    failed = invoke("import", str(path))
    assert failed.exit_code == 1
    assert "record #2 was not imported: database is locked" in failed.stderr
    assert "1 record(s) before it were written" in failed.stderr
    assert "Traceback" not in failed.output
    monkeypatch.setattr(facts, "remember", real)
    again = invoke("import", str(path))
    assert again.exit_code == 0, again.output
    assert "Imported 2 fact(s) into tokoku. (1 already imported (skipped))" in again.stdout
    assert texts(cli_ctx) == sorted(r["text"] for r in DATED)


def test_a_repeated_import_in_approval_mode_does_not_queue_twice(
    cli_ctx: Context, invoke: Invoke, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("INGATAN_REQUIRE_APPROVAL", "1")
    path = write_jsonl(tmp_path / "a.jsonl", [{"text": "Jam buka toko 08.00", "tier": "business"}])
    assert "1 queued as proposal(s)" in invoke("import", str(path)).stdout
    again = invoke("import", str(path))
    assert "1 already imported (skipped)" in again.stdout
    count = cli_ctx.business.execute(
        "SELECT count(*) FROM proposals WHERE status = 'pending'"
    ).fetchone()[0]
    assert count == 1


def test_import_links_part_of_as_well_as_related_to(
    cli_ctx: Context, invoke: Invoke, tmp_path: Path
) -> None:
    whole = facts.remember(
        cli_ctx, "Paket hemat berisi kopi dan roti", tier="business", entities=["paket"]
    ).fact_id
    assert whole is not None
    path = write_jsonl(
        tmp_path / "a.jsonl",
        [
            {"text": "Roti gandum termasuk paket hemat", "part_of": [whole], "kind": "stable"},
            {"text": "Kopi susu dijual terpisah", "related_to": [whole], "kind": "stable"},
        ],
    )
    result = invoke("import", str(path))
    assert result.exit_code == 0, result.output
    edges = sorted(
        str(r["relation"])
        for r in cli_ctx.business.execute("SELECT relation FROM edges WHERE dst_id = ?", (whole,))
    )
    assert edges == ["part_of", "related_to"]


def test_an_import_of_a_retracted_statement_is_counted_as_refused(
    cli_ctx: Context, invoke: Invoke, tmp_path: Path
) -> None:
    wrong = facts.remember(
        cli_ctx, "Harga kopi susu Rp 9.000", tier="business", entities=["kopi susu"]
    )
    assert wrong.fact_id is not None
    facts.retract(cli_ctx, wrong.fact_id, "Salah ketik dari daftar harga lama", by_user=True)
    record = {"text": "Harga kopi susu Rp 9.000", "entities": ["kopi susu"]}
    path = write_jsonl(tmp_path / "r.jsonl", [record, DATED[0]])
    preview = invoke("import", str(path), "--dry-run")
    assert preview.exit_code == 0, preview.output
    assert "1 new" in preview.stdout and "1 retracted before (would be refused" in preview.stdout
    done = invoke("import", str(path))
    assert done.exit_code == 0, done.output
    assert "Imported 1 fact(s) into tokoku." in done.stdout
    assert "1 refused: retracted before" in done.stdout


def test_import_dry_run_counts_retracted_text_with_other_entities_as_withdrawn(
    cli_ctx: Context, invoke: Invoke, tmp_path: Path
) -> None:
    wrong = facts.remember(
        cli_ctx, "Harga kopi susu Rp 9.000", tier="business", entities=["kopi susu"]
    )
    assert wrong.fact_id is not None
    facts.retract(cli_ctx, wrong.fact_id, "Salah ketik dari daftar harga lama", by_user=True)
    record = {"text": "Harga kopi susu Rp 9.000", "entities": ["kopi susu", "botol"]}
    path = write_jsonl(tmp_path / "r.jsonl", [record])
    preview = invoke("import", str(path), "--dry-run")
    assert preview.exit_code == 0, preview.output
    assert "0 new" in preview.stdout
    assert "1 retracted before (would be refused" in preview.stdout
