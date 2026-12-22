"""The gap line and the keyword offer in the replies of the MCP tools."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest

try:
    from ingatan.mcp.server import _exec_recall, _exec_remember
except ImportError as exc:  # pragma: no cover - only on machines that block pydantic_core
    if "Application Control" in str(exc):
        pytest.skip(f"the mcp SDK cannot be imported here: {exc}", allow_module_level=True)
    raise

from ingatan import audit
from ingatan.scope import Context, Scope, open_context
from ingatan.search import RecallLedger


@pytest.fixture
def ctx(tmp_path: Path) -> Iterator[Context]:
    context = open_context(Scope(business="tokoku", agent="asisten", home=tmp_path))
    yield context
    context.close()


def _remember(ctx: Context, ledger: RecallLedger, keywords: list[str]) -> str:
    return _exec_remember(
        ctx,
        "Ongkos kirim toko-a ditanggung pembeli.",
        keywords,
        None,
        "business",
        None,
        "fact",
        False,
        None,
        None,
        True,
        None,
        True,
        ledger=ledger,
    )


def test_the_offered_words_make_the_first_wording_succeed_and_undo_takes_them_back(
    ctx: Context,
) -> None:
    ledger = RecallLedger()
    first = _exec_recall(ctx, "biaya paket", ledger=ledger)
    assert "No fact you can see has: biaya, paket." in first
    saved = _remember(ctx, ledger, ["ongkir"])
    assert "earlier search" not in saved  # no word shared, nothing to offer

    _exec_recall(ctx, "biaya pengiriman", ledger=ledger)
    found = _exec_recall(ctx, "ongkos pengiriman", ledger=ledger)
    assert "answers your earlier search for biaya:" in found
    _remember(ctx, ledger, ["biaya"])
    assert "ditanggung pembeli" in _exec_recall(ctx, "biaya", ledger=ledger)

    (log_id,) = ctx.business.execute("SELECT max(id) FROM log WHERE op = 'confirm'").fetchone()
    audit.undo(ctx, log_id)
    assert "No facts found" in _exec_recall(ctx, "biaya", ledger=ledger)


def test_another_connection_is_offered_nothing(ctx: Context) -> None:
    _exec_recall(ctx, "biaya pengiriman", ledger=RecallLedger())
    assert "earlier search" not in _remember(ctx, RecallLedger(), ["ongkir"])


def test_a_weak_result_is_not_called_missing(ctx: Context) -> None:
    """With results on the page (semantic search may have found the answer by meaning), the
    line asks to check them; only an empty recall may say that nothing is stored."""
    ledger = RecallLedger()
    _remember(ctx, ledger, ["ongkir"])
    weak = _exec_recall(ctx, "ongkos asuransi garansi", ledger=ledger)
    assert "No fact you can see has: asuransi, garansi. Check that these results" in weak
    assert "not stored" not in weak
    empty = _exec_recall(ctx, "asuransi garansi", ledger=ledger)
    assert "treat it as not stored" in empty
