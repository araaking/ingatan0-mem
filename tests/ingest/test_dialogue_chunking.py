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


_STAMP = "[2026-05-02 09:15]"


def _first_user_turn_text() -> str:
    return "User: kapan dikirim?\nAssistant: besok pagi.\n"


def _stamped_chunk_texts(text: str) -> list[str]:
    chunks = chunk_section("Chat", text)
    return [c.text for c in chunks]


def test_timestamp_before_a_middle_turn_moves_to_the_next_turn() -> None:
    from ingatan.ingest.chunking import _split_dialogue_turns

    text = _first_user_turn_text() + f"{_STAMP}\nUser: sudah sampai?\nAssistant: sudah."
    turns = _split_dialogue_turns(text)
    assert turns is not None
    assert turns[0].body == "besok pagi." or turns[1].body == "besok pagi."
    assert _STAMP not in turns[1].body
    assert turns[2].prefix == _STAMP
    assert turns[2].render().startswith(f"{_STAMP}\nUser:")
    # Nothing is lost, duplicated or reordered when the turns are put back together.
    assert "\n".join(t.render() for t in turns) == text


def test_timestamp_before_the_first_turn_is_not_preamble() -> None:
    from ingatan.ingest.chunking import _split_dialogue_turns

    text = f"{_STAMP}\nUser: kapan dikirim?\nAssistant: besok pagi."
    turns = _split_dialogue_turns(text)
    assert turns is not None
    assert [t.role for t in turns] == ["user", "assistant"]
    assert turns[0].render() == f"{_STAMP}\nUser: kapan dikirim?"


def test_timestamp_with_blank_line_before_its_turn_attaches_to_it() -> None:
    from ingatan.ingest.chunking import _split_dialogue_turns

    text = _first_user_turn_text() + f"{_STAMP}\n\nUser: sudah sampai?\nAssistant: sudah."
    turns = _split_dialogue_turns(text)
    assert turns is not None
    assert turns[1].body == "besok pagi."
    assert turns[2].render() == f"{_STAMP}\nUser: sudah sampai?"


def test_bracketed_non_date_line_stays_in_the_previous_turn() -> None:
    from ingatan.ingest.chunking import _split_dialogue_turns

    text = _first_user_turn_text() + "[catatan]\nUser: sudah sampai?\nAssistant: sudah."
    turns = _split_dialogue_turns(text)
    assert turns is not None
    assert turns[1].body == "besok pagi.\n[catatan]"
    assert turns[2].prefix == ""


def test_impossible_date_in_brackets_is_not_a_timestamp() -> None:
    from ingatan.ingest.chunking import _split_dialogue_turns

    text = _first_user_turn_text() + "[2026-13-45]\nUser: sudah sampai?\nAssistant: sudah."
    turns = _split_dialogue_turns(text)
    assert turns is not None
    assert turns[1].body.endswith("[2026-13-45]")


def test_timestamp_followed_by_plain_text_stays_where_it_is() -> None:
    from ingatan.ingest.chunking import _split_dialogue_turns

    text = _first_user_turn_text() + f"{_STAMP}\ncatatan lain\nUser: sudah sampai?\nAssistant: ok."
    turns = _split_dialogue_turns(text)
    assert turns is not None
    assert turns[1].body == f"besok pagi.\n{_STAMP}\ncatatan lain"


def test_timestamp_at_the_end_of_the_text_stays_in_the_last_turn() -> None:
    from ingatan.ingest.chunking import _split_dialogue_turns

    text = _first_user_turn_text() + f"User: ok.\nAssistant: sip.\n{_STAMP}"
    turns = _split_dialogue_turns(text)
    assert turns is not None
    assert turns[-1].body == f"sip.\n{_STAMP}"
    assert all(t.prefix == "" for t in turns)


def test_timestamp_before_a_header_style_turn_attaches_to_it() -> None:
    from ingatan.ingest.chunking import _split_dialogue_turns

    text = (
        "## User\nkapan dikirim?\n## Assistant\nbesok.\n"
        f"{_STAMP}\n## User\nsudah sampai?\n## Assistant\nsudah."
    )
    turns = _split_dialogue_turns(text)
    assert turns is not None
    assert turns[1].body == "besok."
    assert turns[2].render() == f"{_STAMP}\n## User\nsudah sampai?"


def test_timestamp_variants_are_recognised() -> None:
    from ingatan.ingest.chunking import _is_timestamp_line

    for ok in (
        "[2026-05-02]",
        "[2026-05-02T09:15]",
        "[2026-05-02 09:15:30]",
        "[2026-05-02T09:15:30Z]",
        "[2026-05-02T09:15:30+07:00]",
        "[2026-05-02 09:15 WIB]",
    ):
        assert _is_timestamp_line(ok), ok
    for bad in (
        "[catatan]",
        "[2026-05]",
        "2026-05-02",
        "[2026-05-02] selesai",
        "[note 2026-05-02]",
    ):
        assert not _is_timestamp_line(bad), bad


def test_date_tokens_land_on_the_chunk_of_the_stamped_turn() -> None:
    filler = " ".join(["Pembahasan detail arsitektur gudang dan jadwal shift harian."] * 8)
    text = (
        f"User: kapan dikirim? {filler}\nAssistant: besok pagi. {filler}\n"
        f"{_STAMP}\nUser: sudah sampai? {filler}\nAssistant: sudah. {filler}\n"
    )
    assert len(text) > MAX_CHUNK_CHARS
    chunks = [c for c in chunk_section("Chat", text) if not c.is_user_chunk]
    assert len(chunks) >= 2
    first, second = chunks[0], chunks[1]
    assert "2026-05-02" not in first.fts_date_tokens
    assert "2026-05-02" in second.fts_date_tokens
    assert len(chunks) == 2
    assert _STAMP not in first.text
    assert _STAMP in second.text
    assert second.text.index(_STAMP) < second.text.index("User: sudah sampai?")
