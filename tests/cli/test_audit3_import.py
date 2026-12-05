"""`ingatan import`: links survive an interrupted run, and approved records count as imported."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from typer.testing import Result

from ingatan import facts
from ingatan.errors import IngatanError
from ingatan.scope import Context

Invoke = Callable[..., Result]

RECORDS: list[dict[str, Any]] = [
    {
        "id": "x",
        "text": "Paket hemat berisi kopi dan roti",
        "date": "2026-01-05",
        "kind": "stable",
        "related_to": ["y"],
    },
    {"id": "y", "text": "Roti gandum dijual per potong", "date": "2026-01-06", "kind": "stable"},
    {"id": "z", "text": "Kopi susu dijual terpisah", "date": "2026-01-07", "kind": "stable"},
]


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> Path:
    path.write_text("\n".join(json.dumps(r) for r in records), encoding="utf-8")
    return path


def edges(ctx: Context) -> list[tuple[str, str]]:
    sql = (
        "SELECT a.text AS s, b.text AS d FROM edges e "
        "JOIN facts a ON a.id = e.src_id JOIN facts b ON b.id = e.dst_id"
    )
    return [(str(r["s"]), str(r["d"])) for r in ctx.business.execute(sql)]


def fail_on(monkeypatch: pytest.MonkeyPatch, text: str) -> None:
    real = facts.remember

    def failing(ctx: Context, given: str, **kwargs: Any) -> Any:
        if given == text:
            raise IngatanError("disk full")
        return real(ctx, given, **kwargs)

    monkeypatch.setattr(facts, "remember", failing)


def test_links_of_written_records_are_made_when_a_later_record_fails(
    cli_ctx: Context, invoke: Invoke, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = write_jsonl(tmp_path / "a.jsonl", RECORDS)
    fail_on(monkeypatch, RECORDS[2]["text"])

    failed = invoke("import", str(path))

    assert failed.exit_code == 1
    assert edges(cli_ctx) == [(RECORDS[0]["text"], RECORDS[1]["text"])]


def test_a_rerun_makes_the_links_an_earlier_run_never_made(
    cli_ctx: Context, invoke: Invoke, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = write_jsonl(tmp_path / "a.jsonl", RECORDS)
    real = facts.remember
    fail_on(monkeypatch, RECORDS[1]["text"])  # stops before the link target exists
    assert invoke("import", str(path)).exit_code == 1
    assert edges(cli_ctx) == []
    monkeypatch.setattr(facts, "remember", real)

    again = invoke("import", str(path))

    assert again.exit_code == 0, again.output
    assert edges(cli_ctx) == [(RECORDS[0]["text"], RECORDS[1]["text"])]
    assert "already imported" in again.stdout  # x was skipped, yet its link was made


def test_a_third_run_changes_nothing(cli_ctx: Context, invoke: Invoke, tmp_path: Path) -> None:
    path = write_jsonl(tmp_path / "a.jsonl", RECORDS)
    assert invoke("import", str(path)).exit_code == 0
    before = edges(cli_ctx)
    again = invoke("import", str(path))
    assert again.exit_code == 0 and edges(cli_ctx) == before
    assert cli_ctx.business.execute("SELECT count(*) FROM facts").fetchone()[0] == 3


def test_an_approved_import_is_not_queued_again(
    cli_ctx: Context, invoke: Invoke, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("INGATAN_REQUIRE_APPROVAL", "1")
    path = write_jsonl(
        tmp_path / "a.jsonl",
        [
            {"text": "Jam buka toko 08.00", "tier": "business"},
            {"text": "Libur setiap hari Minggu", "tier": "business", "date": "2026-01-05"},
        ],
    )
    assert "2 queued as proposal(s)" in invoke("import", str(path)).stdout
    assert invoke("proposals", "approve", "--all").exit_code == 0

    again = invoke("import", str(path))

    assert again.exit_code == 0, again.output
    assert "2 already imported (skipped)" in again.stdout
    pending = cli_ctx.business.execute(
        "SELECT count(*) FROM proposals WHERE status = 'pending'"
    ).fetchone()[0]
    assert pending == 0
    dry = invoke("import", str(path), "--dry-run")
    assert "2 already imported (skipped)" in dry.stdout
