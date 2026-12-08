"""Tests for dialogue-aware note chunking, user-focus digests, and indexed date tokens."""

from __future__ import annotations

from pathlib import Path

from ingatan import search
from ingatan.ingest import ingest_path
from ingatan.ingest.chunking import (
    MAX_CHUNK_CHARS,
    chunk_section,
    extract_note_date_tokens,
)
from ingatan.scope import Context


def test_short_prose_section_is_preserved_as_one_chunk() -> None:
    chunks = chunk_section("Harga", "Kopi susu Rp 18.000 per gelas.")
    assert len(chunks) == 1
    assert chunks[0].heading == "Harga"
    assert chunks[0].text == "Kopi susu Rp 18.000 per gelas."
    assert chunks[0].is_user_chunk is False


def test_long_dialogue_splits_with_user_context_and_emits_user_digest(
    ctx: Context, tmp_path: Path
) -> None:
    filler_a = " ".join(["Pembahasan detail arsitektur gudang dan jadwal shift harian."] * 25)
    filler_b = " ".join(["Rekap laporan operasional toko dan pencatatan stok rutin."] * 25)
    transcript = (
        "# Sesi Diskusi Kopi\n"
        "User: Aku suka minum kopi tubruk gula aren setiap pagi.\n"
        f"Assistant: Baik, dicatat! {filler_a}\n"
        "User: Tolong ingat juga cabang Makassar libur tiap Selasa.\n"
        f"Assistant: Siap, informasi jadwal cabang sudah disimpan. {filler_b}\n"
    )
    assert len(transcript) > MAX_CHUNK_CHARS

    doc = tmp_path / "chat.md"
    doc.write_text(transcript, encoding="utf-8")
    report = ingest_path(ctx, doc)
    assert report.created >= 3

    rows = ctx.business.execute(
        "SELECT heading, text, is_user_chunk FROM notes ORDER BY id"
    ).fetchall()
    assert any(r["is_user_chunk"] == 1 for r in rows)
    assert any("User (context):" in r["text"] for r in rows if r["is_user_chunk"] == 0)

    # First-person query surfaces and boosts user-focus chunks alongside normal chunks.
    res = search.recall(ctx, "aku suka minum kopi tubruk apa?", notes_limit=3, touch=False)
    assert res.notes
    assert any("kopi tubruk gula aren" in hit.text.casefold() for hit in res.notes)


def test_note_date_tokens_index_weekday_and_month_names(ctx: Context, tmp_path: Path) -> None:
    # 2026-10-05 is a Monday / Senin in October / Oktober.
    tokens = extract_note_date_tokens("Log", "Pengiriman paket berlangsung 2026-10-05.")
    assert "Monday" in tokens
    assert "Senin" in tokens
    assert "October" in tokens
    assert "Oktober" in tokens

    doc = tmp_path / "log.md"
    doc.write_text(
        "# Log Pengiriman\nAudit pengiriman gudang berlangsung pada 2026-10-05 "
        "dengan kurir baru.\n",
        encoding="utf-8",
    )
    ingest_path(ctx, doc)

    hits = search.recall(ctx, "audit pengiriman gudang hari Senin Oktober", notes_limit=2).notes
    assert len(hits) == 1
    assert "2026-10-05" in hits[0].text
