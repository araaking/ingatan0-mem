"""The resource-id guard keeps its wording override on the entity-free semantic path."""

from __future__ import annotations

from pathlib import Path

import pytest

from ingatan import facts
from ingatan.scope import Context, EmbeddingConfig, Scope, open_context
from ingatan.search import embed, similar_facts

SHEET_A = "1AbCdEfGhIjKlMnOpQrStUvWxYz0123456789"
SHEET_B = "9ZyXwVuTsRqPoNmLkJiHgFeDcBa9876543210"


def test_alike_wording_with_another_sheet_id_is_still_reported_by_a_close_model(
    ingatan_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Every text gets the same vector, so each pair is "close alone" under the generic
    # profile (a model with an entity-free cut-off). The sentences differ only in the id.
    monkeypatch.setattr(embed, "_embed_raw", lambda cfg, text, *, is_query: [1.0, 0.0])
    ctx: Context = open_context(
        Scope(
            business="tokoku",
            agent="asisten",
            home=ingatan_home,
            embeddings=EmbeddingConfig(provider="local", model="fake/generic-model"),
        )
    )
    try:
        old = facts.remember(
            ctx,
            f"Laporan penjualan bulanan ada di sheet {SHEET_A} versi final",
            kind="volatile",
        )
        found = similar_facts(
            ctx, f"Laporan penjualan bulanan ada di sheet {SHEET_B} versi final", [], []
        )
        assert [h.id for h in found] == [old.fact_id]
    finally:
        ctx.close()
