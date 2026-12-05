"""`ingatan reindex` drains the embedding queue the proper way before it reindexes.

A queue row is the promise of a late meaning-based conflict check. Reindex alone would store the
vector and leave the row (the worker then embeds the fact twice), and deleting the row would
drop the check.
"""

from __future__ import annotations

from collections.abc import Callable

import pytest
from typer.testing import Result

from ingatan import facts
from ingatan.cli.conflicts import open_conflicts
from ingatan.db import transaction
from ingatan.facts import backfill
from ingatan.scope import Context, EmbeddingConfig
from ingatan.search import embed

Invoke = Callable[..., Result]
MakeContext = Callable[..., Context]

EMBED = EmbeddingConfig(provider="local")
OLD_RATE = "Ongkir ke Bandung Rp 15.000 per kg lewat kurir reguler."
NEW_RATE = "Tarif ongkir Bandung sekarang delapan belas ribu rupiah tiap kilogram."


@pytest.fixture(autouse=True)
def local_provider(monkeypatch: pytest.MonkeyPatch) -> None:
    """The CLI resolves the same embeddings setting as the contexts of these tests."""
    monkeypatch.setenv("INGATAN_EMBED_PROVIDER", "local")


@pytest.fixture
def calls(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """A working stand-in model; the list holds the text of every call."""
    seen: list[str] = []

    def fake(cfg: EmbeddingConfig, text: str, *, is_query: bool) -> list[float]:
        seen.append(text)
        return [1.0, 0.0, 0.0] if "ongkir" in text.casefold() else [0.0, 1.0, 0.0]

    monkeypatch.setattr(embed, "_embed_raw", fake)
    return seen


def _queue(ctx: Context) -> list[str]:
    return [str(r[0]) for r in ctx.business.execute("SELECT fact_id FROM embed_queue")]


def _vectors(ctx: Context) -> list[str]:
    return [str(r[0]) for r in ctx.business.execute("SELECT fact_id FROM fact_embeddings")]


def _save_queued(ctx: Context, text: str, keywords: list[str]) -> str:
    saved = facts.remember(ctx, text, entities=["ongkir Bandung"], keywords=keywords)
    assert saved.fact_id is not None
    with transaction(ctx.business):
        backfill.enqueue(ctx.business, saved.fact_id, check_conflicts=True)
    return saved.fact_id


def test_a_fact_saved_while_the_model_failed_is_embedded_once(
    configured: None,
    make_ctx: MakeContext,
    invoke: Invoke,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def down(cfg: EmbeddingConfig, text: str, *, is_query: bool) -> list[float]:
        raise RuntimeError("model unavailable")

    monkeypatch.setattr(embed, "_embed_raw", down)
    ctx = make_ctx(embeddings=EMBED)
    saved = facts.remember(ctx, OLD_RATE, entities=["ongkir Bandung"])
    assert saved.fact_id is not None
    assert _queue(ctx) == [saved.fact_id] and _vectors(ctx) == []

    seen: list[str] = []

    def up(cfg: EmbeddingConfig, text: str, *, is_query: bool) -> list[float]:
        seen.append(text)
        return [1.0, 0.0, 0.0]

    monkeypatch.setattr(embed, "_embed_raw", up)
    result = invoke("reindex")
    assert result.exit_code == 0, result.output
    assert "Filled 1 fact(s)" in result.stdout
    assert _vectors(ctx) == [saved.fact_id]
    assert _queue(ctx) == []
    assert seen.count(OLD_RATE) == 1  # not once for the queue and again for the reindex


def test_the_late_conflict_check_runs_before_the_queue_row_goes(
    configured: None, make_ctx: MakeContext, invoke: Invoke, calls: list[str]
) -> None:
    plain = make_ctx()
    old = _save_queued(plain, OLD_RATE, ["ongkos kirim", "paket"])
    new = _save_queued(plain, NEW_RATE, ["biaya pengiriman", "harga baru"])
    assert open_conflicts(plain) == []  # the word index alone sees no conflict

    result = invoke("reindex")
    assert result.exit_code == 0, result.output
    assert _queue(plain) == []
    pairs = open_conflicts(make_ctx(embeddings=EMBED))
    assert [{p.fact_a, p.fact_b} for p in pairs] == [{old, new}]


def test_force_drains_the_queue_first_then_recomputes(
    configured: None, make_ctx: MakeContext, invoke: Invoke, calls: list[str]
) -> None:
    plain = make_ctx()
    fact_id = _save_queued(plain, OLD_RATE, ["ongkos kirim"])
    result = invoke("reindex", "--force")
    assert result.exit_code == 0, result.output
    assert "Filled 1 fact(s)" in result.stdout
    assert _queue(plain) == [] and _vectors(plain) == [fact_id]


def test_nothing_queued_behaves_as_before(
    configured: None, make_ctx: MakeContext, invoke: Invoke, calls: list[str]
) -> None:
    plain = make_ctx()
    saved = facts.remember(plain, OLD_RATE, entities=["ongkir Bandung"])
    assert saved.fact_id is not None
    result = invoke("reindex")
    assert result.exit_code == 0, result.output
    assert "Filled" not in result.stdout
    assert "facts indexed=1" in result.stdout
    assert _vectors(plain) == [saved.fact_id]


def test_a_model_that_keeps_failing_leaves_the_rows_queued_and_exits_1(
    configured: None, make_ctx: MakeContext, invoke: Invoke, monkeypatch: pytest.MonkeyPatch
) -> None:
    def down(cfg: EmbeddingConfig, text: str, *, is_query: bool) -> list[float]:
        raise RuntimeError("model unavailable")

    monkeypatch.setattr(embed, "_embed_raw", down)
    plain = make_ctx()
    fact_id = _save_queued(plain, OLD_RATE, ["ongkos kirim"])
    result = invoke("reindex")
    assert result.exit_code == 1
    assert "embedding error" in result.stderr
    assert _queue(plain) == [fact_id] and _vectors(plain) == []
