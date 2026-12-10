"""Chunking review fixes: long lines after short ones, and dialogue detection that keeps text."""

from __future__ import annotations

from pathlib import Path

from ingatan.ingest import ingest_path
from ingatan.ingest.chunking import MAX_CHUNK_CHARS, TARGET_CHUNK_CHARS, chunk_section
from ingatan.scope import Context


def test_a_long_line_after_a_short_line_is_still_word_split() -> None:
    chunks = chunk_section("H", "Catatan:\n" + "kata " * 1200)
    assert len(chunks) > 1
    assert all(len(c.text) <= MAX_CHUNK_CHARS for c in chunks)


def test_config_note_with_model_and_user_lines_is_not_a_dialogue() -> None:
    filler = "\n".join(f"opsi{i}: nilai{i}" for i in range(600))
    text = f"Model: v2\nUser: admin\n{filler}"
    assert len(text) > MAX_CHUNK_CHARS
    chunks = chunk_section("Config", text)
    assert not any(c.is_user_chunk for c in chunks)
    assert chunks[0].text.startswith("Model: v2\nUser: admin")


def test_short_config_note_keeps_its_text() -> None:
    chunks = chunk_section("Config", "Model: v2\nUser: admin")
    assert [c.text for c in chunks] == ["Model: v2\nUser: admin"]


def test_long_dialogue_keeps_the_original_labels() -> None:
    filler = "kalimat panjang tentang stok gudang. " * 40
    text = "\n".join(
        [
            "Human: tolong catat stok",
            f"AI: baik {filler}",
            "Human: dan jadwal shift",
            f"AI: siap {filler}",
        ]
    )
    assert len(text) > TARGET_CHUNK_CHARS
    chunks = [c for c in chunk_section("Sesi", text) if not c.is_user_chunk]
    joined = "\n".join(c.text for c in chunks)
    assert "Human: tolong catat stok" in joined
    assert "AI: baik" in joined
    assert "Assistant:" not in joined


def test_files_stored_by_an_older_chunker_or_mode_are_read_again(
    tmp_path: Path, ctx: Context
) -> None:
    doc = tmp_path / "toko.md"
    doc.write_text("# Harga\n\nKopi susu Rp 18.000.\n", encoding="utf-8")
    assert ingest_path(ctx, doc).created == 1
    assert ingest_path(ctx, doc).skipped  # unchanged

    # A file stored before the version was part of the hash (a bare sha256).
    ctx.business.execute("UPDATE notes SET file_hash = substr(file_hash, -64)")
    ctx.business.commit()
    again = ingest_path(ctx, doc)
    assert again.created == 1 and again.replaced == 1

    # The same bytes under another ingest mode are not "unchanged" either.
    other = ingest_path(ctx, doc, mode="claude-memory")
    assert other.created == 1 and not other.skipped

    forced = ingest_path(ctx, doc, mode="claude-memory", force=True)
    assert forced.created == 1 and not forced.skipped


def test_files_stored_under_the_previous_chunker_version_are_read_again(
    tmp_path: Path, ctx: Context
) -> None:
    doc = tmp_path / "chat.md"
    doc.write_text("# Chat\n\nUser: a?\nAssistant: b.\n[2026-05-02 09:15]\nUser: c?\n", "utf-8")
    assert ingest_path(ctx, doc).created >= 1

    # Pretend the notes were written by chunker version 3 (before timestamp headers moved).
    ctx.business.execute("UPDATE notes SET file_hash = '3' || substr(file_hash, 2)")
    ctx.business.commit()
    again = ingest_path(ctx, doc)
    assert not again.skipped and again.replaced == 1
