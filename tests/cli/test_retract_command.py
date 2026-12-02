"""`ingatan retract`: the user withdraws a fact that was never true."""

from __future__ import annotations

from collections.abc import Callable

import pytest
from typer.testing import Result

from ingatan import audit, facts, proposals
from ingatan.scope import Context

Invoke = Callable[..., Result]
MakeContext = Callable[..., Context]

WRONG = "Harga grosir kopi susu literan Rp 85.000 per botol"


def _fact(ctx: Context, tier: str = "business") -> str:
    fact_id = facts.remember(ctx, WRONG, tier=tier, keywords=["harga"]).fact_id
    assert fact_id is not None
    return fact_id


def _retracted(ctx: Context, fact_id: str) -> bool:
    for conn in ctx.connections():
        row = conn.execute("SELECT retracted_at FROM facts WHERE id = ?", (fact_id,)).fetchone()
        if row is not None:
            return row["retracted_at"] is not None
    raise AssertionError(fact_id)


def test_retract_with_yes_withdraws_the_fact(invoke: Invoke, cli_ctx: Context) -> None:
    fact_id = _fact(cli_ctx)
    result = invoke("retract", fact_id, "--reason", "PDF salah cetak", "--yes")
    assert result.exit_code == 0, result.output
    assert f"Retracted {fact_id}" in result.stdout
    assert _retracted(cli_ctx, fact_id)
    log = invoke("log")
    assert "retract" in log.stdout and "never true: PDF salah cetak" in log.stdout


def test_retract_asks_first_and_does_nothing_when_declined(
    invoke: Invoke, cli_ctx: Context
) -> None:
    fact_id = _fact(cli_ctx)
    result = invoke("retract", fact_id, "--reason", "salah", input="n\n")
    assert result.exit_code == 1 and "Nothing was retracted" in result.stdout
    assert WRONG in result.stdout
    assert not _retracted(cli_ctx, fact_id)


def test_retract_needs_a_reason_and_an_existing_fact(invoke: Invoke, cli_ctx: Context) -> None:
    fact_id = _fact(cli_ctx)
    assert invoke("retract", fact_id, "--yes").exit_code != 0
    blank = invoke("retract", fact_id, "--reason", "  ", "--yes")
    assert blank.exit_code == 1 and "reason" in blank.output
    missing = invoke("retract", "f_000000000000", "--reason", "salah", "--yes")
    assert missing.exit_code == 1 and "No fact" in missing.output


def test_the_user_retracts_a_shared_fact_directly_in_approval_mode(
    invoke: Invoke, configured: None, make_ctx: MakeContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("INGATAN_REQUIRE_APPROVAL", "1")
    ctx = make_ctx()
    fact_id = _fact(ctx, tier="global")
    result = invoke("retract", fact_id, "--reason", "salah", "--yes")
    assert result.exit_code == 0, result.output
    assert _retracted(ctx, fact_id)
    assert proposals.pending(ctx) == []


def test_undo_of_the_retract_entry_brings_the_statement_back(
    invoke: Invoke, cli_ctx: Context
) -> None:
    fact_id = _fact(cli_ctx)
    assert invoke("retract", fact_id, "--reason", "salah", "--yes").exit_code == 0
    entry = next(e for e in audit.entries(cli_ctx, fact_id=fact_id) if e.op == "retract")
    assert invoke("undo", str(entry.id)).exit_code == 0
    assert not _retracted(cli_ctx, fact_id)
    again = facts.remember(cli_ctx, WRONG, tier="business", keywords=["harga"])
    assert again.fact_id == fact_id


def test_proposals_list_names_a_queued_retraction(
    invoke: Invoke, configured: None, make_ctx: MakeContext
) -> None:
    approval = make_ctx(require_approval=True)
    fact_id = _fact(make_ctx())
    pid = facts.retract(approval, fact_id, "PDF salah cetak").proposal_id
    listed = invoke("proposals", "list")
    assert pid is not None and pid in listed.stdout
    assert f"would retract {fact_id}" in listed.stdout
