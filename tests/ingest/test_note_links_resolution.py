"""TDD tests for P0.5: deterministic note_links resolution and 1-hop companion notes."""

from __future__ import annotations

from pathlib import Path

from ingatan import ingest, search
from ingatan.scope import Context


def test_wikilink_resolution_targets_stem_heading_alias_and_ambiguity(
    ctx: Context, tmp_path: Path
) -> None:
    docs = tmp_path / "docs"
    sub1 = docs / "cabang1"
    sub2 = docs / "cabang2"
    sub1.mkdir(parents=True)
    sub2.mkdir(parents=True)

    panduan = docs / "panduan.md"
    panduan.write_text(
        "# Ringkasan\n"
        "Lihat [[#Kebijakan Retur|retur internal]] di bawah.\n\n"
        "## Kebijakan Retur\n"
        "Retur diterima maksimal 3 hari kerja.\n",
        encoding="utf-8",
    )

    ongkir = docs / "ongkir.md"
    ongkir.write_text(
        "# Tarif Ongkir\nLihat [[panduan#Kebijakan Retur|info retur]] dan [[unik]].\n",
        encoding="utf-8",
    )

    unik = docs / "unik.md"
    unik.write_text(
        "# Pengiriman Kilat\nDetail di [[panduan]] dan [[sama]] (ambigu).\n",
        encoding="utf-8",
    )

    (sub1 / "sama.md").write_text("# Cabang Satu\nAlamat cabang satu.\n", encoding="utf-8")
    (sub2 / "sama.md").write_text("# Cabang Dua\nAlamat cabang dua.\n", encoding="utf-8")

    ingest.ingest_path(ctx, docs)

    def note_id(path: Path, heading: str) -> int:
        row = ctx.business.execute(
            "SELECT id FROM notes WHERE path = ? AND heading = ?",
            (path.resolve().as_posix(), heading),
        ).fetchone()
        assert row is not None, f"Missing note {path} > {heading}"
        return int(row["id"])

    panduan_top = note_id(panduan, "Ringkasan")
    panduan_retur = note_id(panduan, "Ringkasan > Kebijakan Retur")
    ongkir_id = note_id(ongkir, "Tarif Ongkir")
    unik_id = note_id(unik, "Pengiriman Kilat")

    links = {
        (int(r["note_id"]), str(r["raw"])): r["target_id"]
        for r in ctx.business.execute("SELECT note_id, raw, target_id FROM note_links").fetchall()
    }
    # Same-file #heading with alias.
    assert links[(panduan_top, "#Kebijakan Retur|retur internal")] == panduan_retur
    # Cross-file target#heading|alias.
    assert links[(ongkir_id, "panduan#Kebijakan Retur|info retur")] == panduan_retur
    # Stem match.
    assert links[(ongkir_id, "unik")] == unik_id
    # Stem match to earliest chunk of multi-chunk file.
    assert links[(unik_id, "panduan")] == panduan_top
    # Ambiguous stem across cabang1/sama.md and cabang2/sama.md remains NULL.
    assert links[(unik_id, "sama")] is None


def test_reingest_and_forget_note_clean_stale_note_link_targets(
    ctx: Context, tmp_path: Path
) -> None:
    docs = tmp_path / "docs"
    docs.mkdir()
    target = docs / "target.md"
    target.write_text("# Bagian Lama\nKonten target lama.\n", encoding="utf-8")
    source = docs / "source.md"
    source.write_text(
        "# Sumber\nMerujuk ke [[target#Bagian Lama]] dan [[target]].\n",
        encoding="utf-8",
    )

    ingest.ingest_path(ctx, docs)

    old_target_id = int(
        ctx.business.execute(
            "SELECT id FROM notes WHERE path = ?", (target.resolve().as_posix(),)
        ).fetchone()["id"]
    )
    rows = ctx.business.execute("SELECT raw, target_id FROM note_links").fetchall()
    assert all(r["target_id"] == old_target_id for r in rows)

    # Re-ingest target with changed heading: old heading link becomes NULL, stem link updates.
    target.write_text("# Bagian Baru\nKonten target baru.\n", encoding="utf-8")
    ingest.ingest_path(ctx, docs)

    new_target_id = int(
        ctx.business.execute(
            "SELECT id FROM notes WHERE path = ?", (target.resolve().as_posix(),)
        ).fetchone()["id"]
    )
    assert new_target_id != old_target_id
    by_raw = {
        str(r["raw"]): r["target_id"]
        for r in ctx.business.execute("SELECT raw, target_id FROM note_links").fetchall()
    }
    assert by_raw["target"] == new_target_id
    assert by_raw["target#Bagian Lama"] is None

    # forget_note clears incoming target_id pointers to NULL before deleting the note.
    ingest.forget_note(ctx, new_target_id)
    after_forget = {
        str(r["raw"]): r["target_id"]
        for r in ctx.business.execute("SELECT raw, target_id FROM note_links").fetchall()
    }
    assert after_forget["target"] is None


def test_recall_surfaces_1hop_companion_note(ctx: Context, tmp_path: Path) -> None:
    docs = tmp_path / "docs"
    docs.mkdir()
    main = docs / "sop-pengepakan.md"
    main.write_text(
        "# SOP Pengepakan Kopi\n"
        "Gunakan kardus tebal untuk kemasan kopi robusta. Lihat [[label-kirim]].\n",
        encoding="utf-8",
    )
    companion = docs / "label-kirim.md"
    companion.write_text(
        "# Instruksi Pencetakan Resi\n"
        "Tempelkan stiker fragil di sisi atas paket sebelum diserahkan ke kurir.\n",
        encoding="utf-8",
    )
    ingest.ingest_path(ctx, docs)

    # Query matches main note uniquely; companion shares no query words ("pengepakan robusta")
    # yet should be surfaced via the resolved 1-hop note_links edge!
    res = search.recall(ctx, "pengepakan robusta", notes_limit=2, touch=False)
    paths = [n.path for n in res.notes]
    assert main.resolve().as_posix() in paths
    assert companion.resolve().as_posix() in paths
    assert len(res.notes) <= 2

    # Limit=1 must still respect len(notes) <= 1.
    res_one = search.recall(ctx, "pengepakan robusta", notes_limit=1, touch=False)
    assert len(res_one.notes) == 1


def test_self_link_stays_null_and_emptied_file_clears_incoming_target(
    ctx: Context, tmp_path: Path
) -> None:
    docs = tmp_path / "docs"
    docs.mkdir()
    target = docs / "kosong.md"
    target.write_text("# Target Awal\nIsi catatan target.\n", encoding="utf-8")
    source = docs / "sumber.md"
    source.write_text(
        "# Sumber\nMerujuk diri sendiri [[sumber]], [[#Sumber]], dan ke [[kosong]].\n",
        encoding="utf-8",
    )

    ingest.ingest_path(ctx, docs)

    by_raw = {
        str(r["raw"]): r["target_id"]
        for r in ctx.business.execute("SELECT raw, target_id FROM note_links").fetchall()
    }
    assert by_raw["sumber"] is None
    assert by_raw["#Sumber"] is None
    assert by_raw["kosong"] is not None

    # Emptying the target file deletes its note chunks and must clear incoming target_ids.
    target.write_text("", encoding="utf-8")
    ingest.ingest_path(ctx, docs)

    after_empty = {
        str(r["raw"]): r["target_id"]
        for r in ctx.business.execute("SELECT raw, target_id FROM note_links").fetchall()
    }
    assert after_empty["kosong"] is None
