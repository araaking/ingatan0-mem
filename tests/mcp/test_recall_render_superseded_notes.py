"""MCP recall text: the note of a swapped-in successor, and one path for consecutive notes."""

from __future__ import annotations

import pytest

try:
    from ingatan.mcp import server
except ImportError as exc:  # pragma: no cover
    if "Application Control" in str(exc):
        pytest.skip(f"the mcp SDK cannot be imported here: {exc}", allow_module_level=True)
    raise

from ingatan import facts, search
from ingatan.scope import Context
from ingatan.search import FactHit, NoteHit, RecallResult

OLD_TEXT = "Ongkir ke Bandung pakai JNE Rp10.000"
NEW_TEXT = "Pengiriman luar kota sekarang lewat SiCepat, tarif 12 ribu"


def _supersede(ctx: Context) -> tuple[str, str]:
    old = facts.remember(ctx, OLD_TEXT, keywords=["x"], dedup=False).fact_id
    new = facts.remember(ctx, NEW_TEXT, keywords=["x"], dedup=False, check_conflicts=False).fact_id
    assert old is not None and new is not None
    facts.supersede(ctx, old, new)
    return old, new


def test_the_swapped_in_fact_says_which_old_fact_it_replaces(ctx: Context) -> None:
    old, new = _supersede(ctx)
    result = search.recall(ctx, "ongkir JNE Bandung", notes_limit=0)
    for compact in (False, True):
        text = server._recall_text("ongkir JNE Bandung", result, False, compact=compact)  # pyright: ignore[reportPrivateUsage]
        assert f"[{new}] {NEW_TEXT}" in text
        assert f"(current version of {old})" in text
        assert f"[{old}]" not in text


def test_a_hit_that_replaces_nothing_has_no_note(ctx: Context) -> None:
    facts.remember(ctx, NEW_TEXT, keywords=["x"])
    result = search.recall(ctx, "SiCepat tarif", notes_limit=0)
    text = server._recall_text("SiCepat tarif", result, False)  # pyright: ignore[reportPrivateUsage]
    assert "current version of" not in text


def test_the_note_is_counted_by_the_token_budget(ctx: Context) -> None:
    _, new = _supersede(ctx)
    result = search.recall(ctx, "ongkir JNE Bandung", notes_limit=0)
    text = server._recall_text("ongkir JNE Bandung", result, False, max_tokens=300)  # pyright: ignore[reportPrivateUsage]
    assert f"[{new}]" in text and "(current version of" in text


def _note(note_id: int, path: str, heading: str, text: str = "isi") -> NoteHit:
    return NoteHit(id=note_id, path=path, heading=heading, text=text)


def _result(*notes: NoteHit) -> RecallResult:
    hit = FactHit(
        "f_000000000001", "Ongkir Bandung", "business", {}, "2026-11-11", "valid", [], [], 1.0
    )
    return RecallResult(facts=[hit], notes=list(notes))


def test_a_lone_note_keeps_the_single_line_header() -> None:
    text = server._recall_text("q", _result(_note(1, "docs/ongkir.md", "Tarif")), False)  # pyright: ignore[reportPrivateUsage]
    assert "--- docs/ongkir.md > Tarif\n| isi" in text


def test_consecutive_notes_of_one_file_print_the_path_once() -> None:
    notes = (
        _note(1, "docs/ongkir.md", "Tarif", "satu"),
        _note(2, "docs/ongkir.md", "Kurir", "dua"),
        _note(3, "docs/ongkir.md", "Syarat", "tiga"),
    )
    text = server._recall_text("q", _result(*notes), False)  # pyright: ignore[reportPrivateUsage]
    assert text.count("docs/ongkir.md") == 1
    assert (
        "--- docs/ongkir.md (3 excerpts)\n> Tarif\n| satu\n> Kurir\n| dua\n> Syarat\n| tiga" in text
    )


def test_notes_of_other_files_between_start_a_new_group_and_keep_their_order() -> None:
    notes = (
        _note(1, "a.md", "Satu"),
        _note(2, "b.md", "Dua"),
        _note(3, "a.md", "Tiga"),
        _note(4, "a.md", "Empat"),
    )
    text = server._recall_text("q", _result(*notes), False)  # pyright: ignore[reportPrivateUsage]
    assert text.index("--- a.md > Satu") < text.index("--- b.md > Dua")
    assert text.index("--- b.md > Dua") < text.index("--- a.md (2 excerpts)")
    assert text.index("> Tiga") < text.index("> Empat")


def test_a_remote_client_sees_only_the_short_location_once() -> None:
    notes = (
        _note(1, "/home/budi/proyekku/docs/ongkir.md", "Tarif"),
        _note(2, "/home/budi/proyekku/docs/ongkir.md", "Kurir"),
    )
    text = server._recall_text("q", _result(*notes), False, remote=True)  # pyright: ignore[reportPrivateUsage]
    assert "--- docs/ongkir.md (2 excerpts)" in text
    assert "budi" not in text and "proyekku" not in text


def test_grouped_notes_fit_the_budget_they_were_costed_with() -> None:
    notes = tuple(_note(n, "docs/ongkir.md", f"Bagian {n}", "x" * 200) for n in range(1, 5))
    result = _result(*notes)
    text, _ = server._render_recall("q", result, False, max_tokens=400)  # pyright: ignore[reportPrivateUsage]
    assert len(text) <= 400 * 4
