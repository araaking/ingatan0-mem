from __future__ import annotations

import hashlib
import os
from pathlib import Path

import pytest

from ingatan import audit, facts, search
from ingatan.errors import NotFoundError
from ingatan.ingest import forget_note, ingest_path, parse_note_id
from ingatan.ingest.markdown import split_sections
from ingatan.redact import MARKER
from ingatan.scope import Context

KEY = "sk-Ab12Cd34Ef56Gh78Ij90Kl12Mn34"

DOC = """Pengantar toko.

# Harga
Kopi susu Rp 18.000 per gelas.

## Promo
Beli dua gratis satu hari Jumat.

# Pengiriman
Kurir lokal jam sepuluh pagi.
"""


def notes(ctx: Context) -> list[tuple[str, str]]:
    return [
        (r["heading"], r["text"])
        for r in ctx.business.execute("SELECT heading, text FROM notes ORDER BY id")
    ]


def test_one_note_per_heading_section(ctx: Context, tmp_path: Path) -> None:
    doc = tmp_path / "toko.md"
    doc.write_text(DOC, encoding="utf-8")
    report = ingest_path(ctx, doc)
    assert (report.files, report.created, report.replaced, report.skipped) == (1, 4, 0, [])
    assert notes(ctx) == [
        ("toko.md", "Pengantar toko."),
        ("Harga", "Kopi susu Rp 18.000 per gelas."),
        ("Harga > Promo", "Beli dua gratis satu hari Jumat."),
        ("Pengiriman", "Kurir lokal jam sepuluh pagi."),
    ]


def test_path_is_resolved_absolute_with_forward_slashes_and_hash_is_sha256(
    ctx: Context, tmp_path: Path
) -> None:
    (tmp_path / "sub").mkdir()
    doc = tmp_path / "sub" / ".." / "toko.md"
    doc.write_bytes(DOC.encode("utf-8"))
    ingest_path(ctx, doc)
    row = ctx.business.execute("SELECT path, file_hash FROM notes LIMIT 1").fetchone()
    assert row["path"] == (tmp_path / "toko.md").resolve().as_posix()
    assert "\\" not in row["path"]
    assert Path(row["path"]).is_absolute()
    assert row["file_hash"].endswith(":" + hashlib.sha256(DOC.encode("utf-8")).hexdigest())


def test_unchanged_file_is_skipped_and_creates_nothing(ctx: Context, tmp_path: Path) -> None:
    doc = tmp_path / "toko.md"
    doc.write_text(DOC, encoding="utf-8")
    ingest_path(ctx, doc)
    before = ctx.business.execute("SELECT COUNT(*) FROM log").fetchone()[0]
    again = ingest_path(ctx, doc)
    assert (again.files, again.created, again.replaced) == (1, 0, 0)
    assert [s.reason for s in again.skipped] == ["unchanged"]
    assert len(notes(ctx)) == 4
    assert ctx.business.execute("SELECT COUNT(*) FROM log").fetchone()[0] == before


def test_changed_file_replaces_its_notes_only(ctx: Context, tmp_path: Path) -> None:
    doc = tmp_path / "toko.md"
    other = tmp_path / "lain.md"
    doc.write_text(DOC, encoding="utf-8")
    other.write_text("# Lain\nCatatan lain.\n", encoding="utf-8")
    ingest_path(ctx, tmp_path)
    doc.write_text("# Harga\nKopi susu Rp 20.000 per gelas.\n", encoding="utf-8")
    report = ingest_path(ctx, tmp_path)
    assert (report.files, report.created, report.replaced) == (2, 1, 4)
    assert sorted(notes(ctx)) == [
        ("Harga", "Kopi susu Rp 20.000 per gelas."),
        ("Lain", "Catatan lain."),
    ]
    # The old text is gone from the search index too.
    assert search.recall(ctx, "Pengiriman kurir").notes == []


def test_folder_is_walked_recursively_in_sorted_order(ctx: Context, tmp_path: Path) -> None:
    (tmp_path / "b").mkdir()
    (tmp_path / "b" / "z.md").write_text("# Z\nisi z\n", encoding="utf-8")
    (tmp_path / "a.md").write_text("# A\nisi a\n", encoding="utf-8")
    (tmp_path / "b" / "c.MD").write_text("# C\nisi c\n", encoding="utf-8")
    (tmp_path / "skip.txt").write_text("# T\nbukan markdown\n", encoding="utf-8")
    report = ingest_path(ctx, tmp_path)
    assert report.files == 3
    assert [h for h, _ in notes(ctx)] == ["A", "C", "Z"]
    paths = [r["path"] for r in ctx.business.execute("SELECT path FROM notes ORDER BY id")]
    assert paths == [(tmp_path / p).resolve().as_posix() for p in ("a.md", "b/c.MD", "b/z.md")]


def test_secret_in_a_file_never_reaches_the_database(
    ctx: Context, tmp_path: Path, ingatan_home: Path
) -> None:
    doc = tmp_path / "rahasia.md"
    doc.write_text(f"# Akses {KEY}\nkunci api: {KEY}\npassword=hunter2xyz\n", encoding="utf-8")
    ingest_path(ctx, doc)
    [(heading, text)] = notes(ctx)
    assert KEY not in heading + text
    assert "hunter2xyz" not in text
    assert MARKER in text
    blob = b""
    for suffix in ("", "-wal", "-shm"):
        p = ingatan_home / f"tokoku.db{suffix}"
        if p.exists():
            blob += p.read_bytes()
    assert KEY.encode() not in blob
    assert b"hunter2xyz" not in blob
    for entry in audit.entries(ctx):
        assert KEY not in str(entry.change)


def test_one_ingest_log_entry_per_note(ctx: Context, tmp_path: Path) -> None:
    doc = tmp_path / "toko.md"
    doc.write_text(DOC, encoding="utf-8")
    ingest_path(ctx, doc)
    entries = [e for e in audit.entries(ctx) if e.op == "ingest"]
    assert len(entries) == 4
    ids = [r["id"] for r in ctx.business.execute("SELECT id FROM notes ORDER BY id")]
    assert [e.fact_id for e in entries] == [f"n_{i}" for i in ids]
    for entry in entries:
        assert entry.tier == "business"
        assert entry.change is not None
        assert entry.change["before"] is None
        after = entry.change["after"]
        assert after["path"] == doc.resolve().as_posix()
        assert {"heading", "text"} <= set(after)
    assert entries[1].change is not None
    assert entries[1].change["after"]["text"] == "Kopi susu Rp 18.000 per gelas."


def test_non_utf8_file_is_skipped_with_a_reason(ctx: Context, tmp_path: Path) -> None:
    (tmp_path / "bad.md").write_bytes(b"# Judul\nkopi \xff\xfe rusak\n")
    (tmp_path / "good.md").write_text("# Baik\nisi baik\n", encoding="utf-8")
    report = ingest_path(ctx, tmp_path)
    assert (report.files, report.created) == (2, 1)
    [skip] = report.skipped
    assert skip.path.endswith("bad.md")
    assert "UTF-8" in skip.reason
    assert notes(ctx) == [("Baik", "isi baik")]


def test_deleted_file_leaves_its_notes_alone(ctx: Context, tmp_path: Path) -> None:
    doc = tmp_path / "toko.md"
    doc.write_text(DOC, encoding="utf-8")
    ingest_path(ctx, doc)
    doc.unlink()
    (tmp_path / "baru.md").write_text("# Baru\nisi baru\n", encoding="utf-8")
    ingest_path(ctx, tmp_path)
    assert len(notes(ctx)) == 5


def test_missing_path_raises_not_found(ctx: Context, tmp_path: Path) -> None:
    with pytest.raises(NotFoundError):
        ingest_path(ctx, tmp_path / "tidak-ada.md")


def test_recall_returns_note_as_document_excerpt(ctx: Context, tmp_path: Path) -> None:
    doc = tmp_path / "toko.md"
    doc.write_text(DOC, encoding="utf-8")
    ingest_path(ctx, doc)
    result = search.recall(ctx, "gratis Jumat")
    assert result.facts == []
    [hit] = result.notes
    assert hit.heading == "Harga > Promo"
    assert hit.path == doc.resolve().as_posix()
    assert "Beli dua gratis" in hit.text


def test_notes_never_affect_recalled_facts(ctx: Context, tmp_path: Path) -> None:
    facts.remember(ctx, "Harga kopi susu 18000", keywords=["kopi", "harga"])
    before = [h.id for h in search.recall(ctx, "kopi susu harga", touch=False).facts]
    doc = tmp_path / "toko.md"
    doc.write_text(DOC, encoding="utf-8")
    ingest_path(ctx, doc)
    result = search.recall(ctx, "kopi susu harga", touch=False)
    assert [h.id for h in result.facts] == before
    assert result.notes  # the note is found, but only under `notes`
    assert ctx.business.execute("SELECT COUNT(*) FROM facts").fetchone()[0] == 1


def test_brief_never_shows_notes(ctx: Context, tmp_path: Path) -> None:
    brief = pytest.importorskip("ingatan.brief")
    if not hasattr(brief, "build"):
        pytest.skip("brief.build is not finished yet")
    doc = tmp_path / "toko.md"
    doc.write_text("# Rahasia dokumen\nzzcatatanunikzz\n", encoding="utf-8")
    ingest_path(ctx, doc)
    assert "zzcatatanunikzz" not in brief.build(ctx)


def test_reingest_scrubs_the_old_notes_audit_copy(ctx: Context, tmp_path: Path) -> None:
    doc = tmp_path / "toko.md"
    doc.write_text("# Harga\nzzoldtextzz\n", encoding="utf-8")
    ingest_path(ctx, doc)
    old_logs = ctx.business.execute("SELECT change FROM log WHERE fact_id LIKE 'n_%'").fetchall()
    assert old_logs and any("zzoldtextzz" in (r["change"] or "") for r in old_logs)
    doc.write_text("# Harga\nzznewtextzz\n", encoding="utf-8")
    ingest_path(ctx, doc)
    remaining = " ".join(
        (r["change"] or "")
        for r in ctx.business.execute("SELECT change FROM log WHERE fact_id LIKE 'n_%'").fetchall()
    )
    assert "zzoldtextzz" not in remaining
    assert "zznewtextzz" in remaining


class TestSplitSections:
    def test_hash_lines_in_fenced_code_are_not_headings(self) -> None:
        md = "# Atas\nteks\n```bash\n# komentar shell\necho hi\n```\nlanjut\n## Bawah\nisi\n"
        sections = split_sections(md, "f.md")
        assert [s.heading for s in sections] == ["Atas", "Atas > Bawah"]
        assert "# komentar shell" in sections[0].text

    def test_tilde_fence_and_longer_closing_fence(self) -> None:
        md = "# A\n~~~\n# x\n~~~\n````\n# y\n```\n# masih kode\n````\n# B\nb\n"
        assert [s.heading for s in split_sections(md, "f.md")] == ["A", "B"]

    def test_empty_sections_are_skipped(self) -> None:
        md = "# Kosong\n\n# Ada\nisi\n## Kosong lagi\n"
        assert [(s.heading, s.text) for s in split_sections(md, "f.md")] == [("Ada", "isi")]

    def test_levels_closing_hashes_and_non_headings(self) -> None:
        md = "###### Enam ######\na\n####### tujuh\n#tanpa spasi\n    # kode berindent\n"
        sections = split_sections(md, "f.md")
        assert [s.heading for s in sections] == ["Enam"]
        assert "####### tujuh" in sections[0].text
        assert "#tanpa spasi" in sections[0].text

    def test_preamble_gets_file_name_and_crlf_is_handled(self) -> None:
        sections = split_sections("awal\r\n# H\r\nisi\r\n", "catatan.md")
        assert [(s.heading, s.text) for s in sections] == [("catatan.md", "awal"), ("H", "isi")]

    def test_no_headings_gives_one_section(self) -> None:
        assert len(split_sections("hanya teks", "x.md")) == 1
        assert split_sections("   \n\n", "x.md") == []


# ---- what a run reads ---------------------------------------------------------------------


def test_a_link_to_a_file_outside_the_folder_is_not_followed(ctx: Context, tmp_path: Path) -> None:
    private = tmp_path / "private"
    private.mkdir()
    (private / "credentials").write_text("[default]\nzzrahasiaprivatzz\n", encoding="utf-8")
    repo = tmp_path / "repo"
    repo.mkdir()
    try:
        (repo / "README.md").symlink_to(private / "credentials")
    except OSError:  # Windows without the right to create links
        pytest.skip("cannot create symbolic links here")
    (repo / "dangling.md").symlink_to(tmp_path / "tidak-ada.md")
    (repo / "docs.md").write_text("# Dokumen\nisi dokumen\n", encoding="utf-8")
    (repo / "alias.md").symlink_to(repo / "docs.md")  # inside the folder: fine
    report = ingest_path(ctx, repo)
    assert "zzrahasiaprivatzz" not in " ".join(text for _, text in notes(ctx))
    reasons = {Path(skip.path).name: skip.reason for skip in report.skipped}
    assert reasons["README.md"] == "link to a file outside the folder"
    assert "broken link" in reasons["dangling.md"]
    assert notes(ctx) == [("Dokumen", "isi dokumen")]


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="needs a POSIX FIFO")
def test_a_fifo_is_skipped_without_waiting_for_a_writer(ctx: Context, tmp_path: Path) -> None:
    folder = tmp_path / "docs"
    folder.mkdir()
    os.mkfifo(folder / "pipa.md")  # pyright: ignore[reportAttributeAccessIssue]
    (folder / "biasa.md").write_text("# Biasa\nisi\n", encoding="utf-8")
    report = ingest_path(ctx, folder)
    assert [(Path(s.path).name, s.reason) for s in report.skipped] == [
        ("pipa.md", "not a regular file")
    ]
    lone = ingest_path(ctx, folder / "pipa.md")  # named directly: still not read
    assert [s.reason for s in lone.skipped] == ["not a regular file"]
    assert notes(ctx) == [("Biasa", "isi")]


def test_a_full_run_says_what_it_left_and_the_next_run_goes_on(
    ctx: Context, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import ingatan.ingest as ingest_module

    monkeypatch.setattr(ingest_module, "MAX_INGEST_FILES", 2)
    for n in range(5):
        (tmp_path / f"n{n}.md").write_text(f"# Catatan {n}\nisi {n}\n", encoding="utf-8")
    first = ingest_path(ctx, tmp_path)
    assert (first.created, first.not_read) == (2, 3)
    second = ingest_path(ctx, tmp_path)
    assert (second.created, second.not_read) == (2, 1)
    third = ingest_path(ctx, tmp_path)
    assert (third.created, third.not_read) == (1, 0)
    assert len(notes(ctx)) == 5
    assert ingest_path(ctx, tmp_path).created == 0


# ---- forgetting a note --------------------------------------------------------------------

NOTE_MARK = "zzcatatanrahasiazz"


def _raw_bytes(home: Path, name: str) -> bytes:
    blob = b""
    for suffix in ("", "-wal", "-shm"):
        path = home / f"{name}.db{suffix}"
        if path.exists():
            blob += path.read_bytes()
    return blob


def test_parse_note_id() -> None:
    assert parse_note_id("n_12") == 12
    assert parse_note_id(" n_3 ") == 3
    for value in ("n_0", "n_", "f_12", "n_12x", "12", "n_-1"):
        assert parse_note_id(value) is None


def test_forget_note_removes_every_byte_of_its_text(
    ctx: Context, tmp_path: Path, ingatan_home: Path
) -> None:
    doc = tmp_path / "toko.md"
    doc.write_text(f"# Rahasia\nPIN brankas {NOTE_MARK}\n\n# Umum\nJam buka 08.00\n", "utf-8")
    ingest_path(ctx, doc)
    ctx.business.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    assert NOTE_MARK.encode() in _raw_bytes(ingatan_home, "tokoku")
    [secret_id] = [
        int(r["id"]) for r in ctx.business.execute("SELECT id FROM notes WHERE heading = 'Rahasia'")
    ]
    forgotten = forget_note(ctx, secret_id)
    assert forgotten.heading == "Rahasia"
    assert notes(ctx) == [("Umum", "Jam buka 08.00")]
    assert search.recall(ctx, "PIN brankas").notes == []
    assert NOTE_MARK.encode() not in _raw_bytes(ingatan_home, "tokoku")
    [entry] = audit.entries(ctx, fact_id=f"n_{secret_id}", newest_first=True)[:1]
    assert entry.op == "forget" and entry.change is None
    with pytest.raises(NotFoundError):
        forget_note(ctx, secret_id)


def test_an_empty_file_is_reported_as_skipped(ctx: Context, tmp_path: Path) -> None:
    (tmp_path / "kosong.md").write_text("", encoding="utf-8")
    (tmp_path / "toko.md").write_text(DOC, encoding="utf-8")
    report = ingest_path(ctx, tmp_path)
    assert report.files == 2
    assert [s.reason for s in report.skipped] == ["empty file"]
