"""`ingatan review` update: the replacement mirrors the old fact except for the text."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest
from typer.testing import Result

from ingatan import facts
from ingatan.scope import Context

Invoke = Callable[..., Result]


def test_the_replacement_keeps_kind_slot_keywords_and_links(
    cli_ctx: Context, invoke: Invoke, frozen_clock: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    other = facts.remember(cli_ctx, "Toko-a buka setiap hari", tier="business", kind="stable")
    assert other.fact_id is not None
    old = facts.remember(
        cli_ctx,
        "Alamat gudang toko-a Jalan Mawar 1",
        tier="business",
        kind="stable",
        slot="gudang:alamat",
        keywords=["gudang"],
        related_to=[other.fact_id],
        review_interval_days=10,
    )
    assert old.fact_id is not None
    frozen_clock.advance(days=70)
    monkeypatch.setattr("ingatan.cli.commands._is_interactive", lambda: True)

    # The two cold facts come in no fixed order: skip the one that is not under test.
    listing = invoke("review", "--cold", "--list").output
    first_is_old = listing.index("Mawar") < listing.index("buka setiap")
    answers = "u\nAlamat gudang toko-a Jalan Melati 2\ns\n"
    if not first_is_old:
        answers = "s\nu\nAlamat gudang toko-a Jalan Melati 2\n"
    result = invoke("review", "--cold", input=answers)

    assert result.exit_code == 0, result.output
    row = cli_ctx.business.execute(
        "SELECT id, kind, slot, keywords FROM facts WHERE text = ?",
        ("Alamat gudang toko-a Jalan Melati 2",),
    ).fetchone()
    assert row is not None
    assert row["kind"] == "stable"
    assert row["slot"] == "gudang:alamat"
    assert "gudang" in row["keywords"]
    edge = cli_ctx.business.execute(
        "SELECT relation FROM edges WHERE src_id = ? AND dst_id = ?",
        (row["id"], other.fact_id),
    ).fetchone()
    assert edge is not None
    assert edge["relation"] == "related_to"


def test_ingest_force_reads_an_unchanged_file_again(
    cli_ctx: Context, invoke: Invoke, tmp_path: Any
) -> None:
    doc = tmp_path / "toko.md"
    doc.write_text("# Harga\n\nKopi susu Rp 18.000.\n", encoding="utf-8")
    assert "created: 1" in invoke("ingest", str(doc)).output
    assert "created: 0" in invoke("ingest", str(doc)).output
    forced = invoke("ingest", str(doc), "--force")
    assert "created: 1" in forced.output
    assert "replaced: 1" in forced.output
