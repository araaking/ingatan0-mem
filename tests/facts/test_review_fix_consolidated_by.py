"""`source.consolidated_by` is kept (cleaned), apart from `extracted_by`, and shown in the queue."""

from __future__ import annotations

import pytest
from typer.testing import CliRunner

from ingatan import facts, proposals
from ingatan.cli.commands import app
from ingatan.scope import Context


def test_consolidated_by_is_kept_and_does_not_act_like_extracted_by(ctx: Context) -> None:
    src = facts.remember(ctx, "Sumber catatan satu", keywords=["a"], tier="business").fact_id
    assert src
    res = facts.remember(
        ctx,
        "Ringkasan catatan",
        keywords=["ringkasan"],
        tier="business",
        derived_from=[src],
        source={"consolidated_by": "ollama/local-model"},
        as_proposal=True,
    )
    assert res.proposal_id
    (pending,) = proposals.pending(ctx)
    assert pending.payload["source"]["consolidated_by"] == "ollama/local-model"
    assert "extracted_by" not in pending.payload["source"]
    # Not the extraction case: a link it carries is not dropped for being "model suggested".
    assert pending.payload["links"] == [{"to": src, "relation": "derived_from"}]
    fact_id = proposals.approve(ctx, res.proposal_id)
    row = ctx.business.execute("SELECT source FROM facts WHERE id = ?", (fact_id,)).fetchone()
    assert "ollama/local-model" in row["source"]


def test_consolidated_by_is_redacted(ctx: Context) -> None:
    facts.remember(
        ctx,
        "Ringkasan rahasia",
        keywords=["ringkasan"],
        tier="business",
        source={"consolidated_by": "model sk-abcdefghijklmnopqrstuvwxyz123456"},
        as_proposal=True,
    )
    (pending,) = proposals.pending(ctx)
    assert "sk-abcdefghijklmnopqrstuvwxyz123456" not in pending.payload["source"]["consolidated_by"]


def test_the_proposal_listing_names_the_consolidating_model(
    ctx: Context, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("INGATAN_BUSINESS", "tokoku")
    monkeypatch.setenv("INGATAN_AGENT", "claude-code")
    src = facts.remember(ctx, "Sumber catatan dua", keywords=["b"], tier="business").fact_id
    assert src
    facts.remember(
        ctx,
        "Ringkasan dua",
        keywords=["ringkasan"],
        tier="business",
        derived_from=[src],
        source={"consolidated_by": "ollama/local-model"},
        as_proposal=True,
    )
    result = CliRunner().invoke(app, ["proposals", "list"])
    assert result.exit_code == 0, result.output
    assert "consolidated by ollama/local-model" in result.output
