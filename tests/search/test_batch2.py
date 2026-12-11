"""G11 wikilinks + G12 abstract/details + G13 connectors + G15 tasks."""

from __future__ import annotations

from pathlib import Path

from ingatan import facts
from ingatan.ingest import ingest_path
from ingatan.ingest.markdown import extract_wikilinks


def test_extract_wikilinks() -> None:
    assert extract_wikilinks("Lihat [[SOP Refund]] dan [[/arsip]]") == ["SOP Refund", "/arsip"]
    assert extract_wikilinks("tanpa link") == []


def test_ingest_stores_wikilinks(ctx, tmp_path: Path) -> None:
    doc = tmp_path / "sop.md"
    doc.write_text("# SOP\nLihat [[Panduan]], detail di [[arsip]]\n", encoding="utf-8")
    ingest_path(ctx, doc)
    rows = ctx.business.execute("SELECT raw FROM note_links ORDER BY raw").fetchall()
    assert {r["raw"] for r in rows} == {"Panduan", "arsip"}


def test_abstract_written_and_details_false_is_shorter(ctx) -> None:
    fid = facts.remember(
        ctx, "Harga kopi susu naik jadi Rp 18.000. Toko buka jam 08.00.", keywords=["kopi"]
    ).fact_id
    row = ctx.business.execute("SELECT abstract FROM facts WHERE id = ?", (fid,)).fetchone()
    assert row["abstract"] and len(row["abstract"]) <= 140
    from ingatan.mcp.server import _exec_recall

    full = _exec_recall(ctx, "kopi susu", compact=False, details=True)
    compact = _exec_recall(ctx, "kopi susu", compact=False, details=False)
    assert len(compact) < len(full)


def test_connector_list_and_unknown(ctx) -> None:
    from ingatan.ingest.connectors import KNOWN_CONNECTORS, ingest_connector

    assert set(KNOWN_CONNECTORS) == {"github", "notion", "drive"}
    import pytest

    with pytest.raises(ValueError, match="Unknown connector"):
        ingest_connector(ctx, "bogus", "/tmp")


def test_tasks_pass(ctx) -> None:
    from evals.tasks import run_tasks

    results = run_tasks()
    assert len(results) == 2
    assert all(r.passed for r in results)
