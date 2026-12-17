"""Tests for content-addressable chunk vector reuse on Markdown re-ingest."""

from __future__ import annotations

from pathlib import Path

import pytest
from tests.conftest import MakeContext

from ingatan import search
from ingatan.ingest import ingest_path
from ingatan.scope import EmbeddingConfig
from ingatan.search import embed as embed_store


def _ten_section_doc(edited_idx: int | None = None) -> str:
    sections: list[str] = []
    for i in range(1, 11):
        body = f"Isi bagian nomor {i} untuk dokumentasi proyekku."
        if edited_idx == i:
            body = f"Isi bagian nomor {i} SUDAH_DIUBAH untuk dokumentasi proyekku."
        sections.append(f"# Bagian {i}\n{body}\n")
    return "\n".join(sections)


def test_reingest_reuses_unchanged_section_vectors_via_content_hash(
    make_ctx: MakeContext, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[list[str]] = []

    def stub_embed_batch(
        cfg: EmbeddingConfig, texts: list[str], *, is_query: bool = False
    ) -> list[list[float] | None]:
        calls.append(list(texts))
        out: list[list[float] | None] = []
        for text in texts:
            if "SUDAH_DIUBAH" in text:
                out.append([1.0, 0.0, 0.0])
            else:
                out.append([0.0, 1.0, 0.0])
        return out

    monkeypatch.setattr(embed_store, "embed_batch", stub_embed_batch)
    monkeypatch.setattr(
        embed_store,
        "_embed_raw",
        lambda cfg, text, *, is_query: (
            [1.0, 0.0, 0.0] if "SUDAH_DIUBAH" in text else [0.0, 1.0, 0.0]
        ),
    )

    cfg = EmbeddingConfig(provider="local", model="reuse-test", recall_floor=0.5)
    ctx = make_ctx(embeddings=cfg)
    doc = tmp_path / "panduan.md"
    doc.write_text(_ten_section_doc(), encoding="utf-8")

    first = ingest_path(ctx, doc)
    assert first.created == 10
    assert len(calls) == 1
    assert len(calls[0]) == 10
    assert ctx.business.execute("SELECT count(*) FROM note_embeddings").fetchone()[0] == 10

    # Edit only 1 of the 10 sections and re-ingest.
    doc.write_text(_ten_section_doc(edited_idx=4), encoding="utf-8")
    second = ingest_path(ctx, doc)
    assert second.created == 10
    assert second.replaced == 10
    assert len(calls) == 2
    assert len(calls[1]) == 1
    assert "Bagian 4" in calls[1][0]
    assert "SUDAH_DIUBAH" in calls[1][0]

    rows = ctx.business.execute(
        "SELECT ne.note_id, ne.scale, ne.content_hash, n.heading "
        "FROM note_embeddings ne JOIN notes n ON n.id = ne.note_id "
        "ORDER BY n.chunk_ord ASC"
    ).fetchall()
    assert len(rows) == 10
    assert all(r["scale"] is not None for r in rows)
    assert all(r["content_hash"] is not None for r in rows)

    res = search.recall(ctx, "SUDAH_DIUBAH")
    assert any(hit.heading == "Bagian 4" for hit in res.notes)
