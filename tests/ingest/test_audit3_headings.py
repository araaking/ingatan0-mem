from __future__ import annotations

from pathlib import Path

from ingatan import search
from ingatan.ingest import ingest_path
from ingatan.ingest.markdown import split_sections
from ingatan.scope import Context

SHOPS = """# Toko A

## Ongkir

Tarif ongkir reguler Rp 12.000 per kg.

# Toko B

## Ongkir

Tarif ongkir reguler Rp 15.000 per kg.
"""


def test_heading_is_the_path_of_its_ancestors() -> None:
    sections = split_sections(SHOPS, "ongkir.md")
    assert [(s.heading, s.text) for s in sections] == [
        ("Toko A > Ongkir", "Tarif ongkir reguler Rp 12.000 per kg."),
        ("Toko B > Ongkir", "Tarif ongkir reguler Rp 15.000 per kg."),
    ]


def test_levels_decide_which_headings_are_ancestors() -> None:
    doc = "# A\n\n## B\nb\n\n### C\nc\n\n## D\nd\n\n# E\ne\n\n#### F\nf\n"
    assert [s.heading for s in split_sections(doc, "x.md")] == [
        "A > B",
        "A > B > C",
        "A > D",
        "E",
        "E > F",
    ]


def test_text_before_the_first_heading_keeps_the_file_name() -> None:
    sections = split_sections("Pengantar.\n\n# Harga\nRp 1.\n", "toko.md")
    assert [s.heading for s in sections] == ["toko.md", "Harga"]


def test_recall_tells_the_shops_apart(ctx: Context, tmp_path: Path) -> None:
    # (Single-letter names such as "toko b" are dropped from a query by the search itself.)
    doc = tmp_path / "ongkir.md"
    doc.write_text(SHOPS.replace("Toko A", "Toko Mawar").replace("Toko B", "Toko Melati"), "utf-8")
    ingest_path(ctx, doc)
    result = search.recall(ctx, "ongkir toko melati", limit=3, notes_limit=5)
    assert result.notes[0].heading == "Toko Melati > Ongkir"
    assert "15.000" in result.notes[0].text


def test_reingest_of_a_changed_file_replaces_notes_with_the_new_headings(
    ctx: Context, tmp_path: Path
) -> None:
    doc = tmp_path / "ongkir.md"
    doc.write_text(SHOPS, encoding="utf-8")
    ingest_path(ctx, doc)
    # Simulate notes ingested before the change: the same file with flat headings.
    ctx.business.execute("UPDATE notes SET heading = 'Ongkir'")
    ctx.business.commit()
    unchanged = ingest_path(ctx, doc)
    assert [s.reason for s in unchanged.skipped] == ["unchanged"]
    doc.write_text(SHOPS + "\n# Toko C\n\n## Ongkir\n\nRp 9.000.\n", encoding="utf-8")
    ingest_path(ctx, doc)
    headings = [r["heading"] for r in ctx.business.execute("SELECT heading FROM notes ORDER BY id")]
    assert headings == ["Toko A > Ongkir", "Toko B > Ongkir", "Toko C > Ongkir"]
