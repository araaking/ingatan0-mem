from __future__ import annotations

from collections.abc import Callable

from typer.testing import Result

from ingatan import facts, proposals
from ingatan.scope import Context

Invoke = Callable[..., Result]
MakeContext = Callable[..., Context]


def _rejected(ctx: Context, text: str) -> str:
    pid = facts.remember(ctx, text, keywords=["x"], tier="business", as_proposal=True).proposal_id
    assert pid is not None
    proposals.reject(ctx, pid)
    return pid


def _payload(ctx: Context, pid: str) -> str:
    row = ctx.business.execute("SELECT payload FROM proposals WHERE id = ?", (pid,)).fetchone()
    return str(row["payload"])


def test_proposals_purge_empties_a_rejected_proposal(invoke: Invoke, cli_ctx: Context) -> None:
    pid = _rejected(cli_ctx, "PIN brankas kantor 4417")
    result = invoke("proposals", "purge", pid, "--yes")
    assert result.exit_code == 0, result.output
    assert f"Purged {pid}" in result.stdout
    assert _payload(cli_ctx, pid) == "{}"
    again = invoke("proposals", "purge", pid, "--yes")
    assert again.exit_code == 0 and "already purged" in again.stdout


def test_proposals_purge_all_and_its_confirmation(invoke: Invoke, cli_ctx: Context) -> None:
    first = _rejected(cli_ctx, "Teks satu")
    second = _rejected(cli_ctx, "Teks dua")
    declined = invoke("proposals", "purge", "--all", input="n\n")
    assert declined.exit_code == 1 and "Nothing was purged" in declined.stdout
    assert _payload(cli_ctx, first) != "{}"
    result = invoke("proposals", "purge", "--all", input="y\n")
    assert result.exit_code == 0, result.output
    assert _payload(cli_ctx, first) == "{}" and _payload(cli_ctx, second) == "{}"
    assert "No rejected proposals" in invoke("proposals", "purge", "--all", "-y").stdout


def test_proposals_purge_refuses_a_pending_proposal(invoke: Invoke, cli_ctx: Context) -> None:
    pid = facts.remember(
        cli_ctx, "Retur maksimal 7 hari", keywords=["x"], tier="business", as_proposal=True
    ).proposal_id
    assert pid is not None
    result = invoke("proposals", "purge", pid, "--yes")
    assert result.exit_code != 0
    assert "Only a rejected proposal" in result.output
