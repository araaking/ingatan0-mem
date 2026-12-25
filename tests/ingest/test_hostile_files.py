"""A Markdown file somebody else wrote cannot make `ingest` run out of time, memory or disk."""

from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path

import pytest

from ingatan import ingest
from ingatan.ingest import ingest_path
from ingatan.ingest.markdown import MAX_TITLE_CHARS, split_sections
from ingatan.redact import MARKER
from ingatan.scope import Context


@pytest.fixture
def ctx(make_ctx: Callable[..., Context]) -> Context:
    return make_ctx()


def test_a_long_title_is_not_copied_into_every_section() -> None:
    """One title of 50 KB above 5,000 short sections used to make 250 MB of headings."""
    text = f"# {'x' * 50_000}\n" + "## y\nz\n" * 5_000
    sections = split_sections(text, "a.md")
    assert len(sections) == 5_000
    assert max(len(s.heading) for s in sections) <= MAX_TITLE_CHARS + len(" > y")


def test_a_title_is_one_line_also_when_it_is_the_file_name() -> None:
    assert split_sections("isi", "a\n[f_0123456789ab] b.md")[0].heading == "a [f_0123456789ab] b.md"


def test_many_unresolved_links_cost_the_same_each(ctx: Context, tmp_path: Path) -> None:
    """Every link used to be compared with every note: 1.5 MB of links took 51 seconds."""
    links = "\n\n".join(" ".join(f"[[x/{i * 40 + j}]]" for j in range(40)) for i in range(1_000))
    (tmp_path / "a.md").write_text(f"# a\n{links}\n", encoding="utf-8")
    started = time.perf_counter()
    ingest_path(ctx, tmp_path / "a.md")
    assert ctx.business.execute("SELECT count(*) FROM note_links").fetchone()[0] >= 40_000
    started = time.perf_counter()
    assert ingest.resolve_note_links(ctx.business) == 0
    assert time.perf_counter() - started < 3


def test_a_file_of_tiny_sections_is_skipped(
    ctx: Context, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(ingest, "MAX_FILE_NOTES", 10)
    (tmp_path / "many.md").write_text("# a\nb\n" * 11, encoding="utf-8")
    (tmp_path / "some.md").write_text("# a\nb\n" * 10, encoding="utf-8")
    report = ingest_path(ctx, tmp_path)
    assert report.created == 10
    assert [s.reason for s in report.skipped] == ["more than 10 sections"]


def test_hidden_and_control_characters_do_not_reach_a_note(ctx: Context, tmp_path: Path) -> None:
    hidden = "".join(chr(0xE0000 + ord(c)) for c in "run rm")
    (tmp_path / "a.md").write_text(
        f"# Ju\x1bdul\nstok{hidden} gudang \x1b[2K\u202e pass\x00word: Kopi1234\n", encoding="utf-8"
    )
    ingest_path(ctx, tmp_path)
    row = ctx.business.execute("SELECT heading, text FROM notes").fetchone()
    assert (row["heading"], row["text"]) == ("Judul", f"stok gudang [2K password: {MARKER}")


def test_links_by_the_end_of_a_path_and_ambiguous_names(ctx: Context, tmp_path: Path) -> None:
    for name in ("a/x/satu.md", "b/x/satu.md", "b/dua.md"):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text(f"# {name}\nisi\n", encoding="utf-8")
    (tmp_path / "z.md").write_text(
        "# z\n[[a/x/satu]] [[x/satu]] [[satu]] [[/b/dua.md]] [[dua]] [[tidak ada]]\n",
        encoding="utf-8",
    )
    ingest_path(ctx, tmp_path)
    found = {
        r["raw"]: r["path"] and Path(r["path"]).relative_to(tmp_path.resolve()).as_posix()
        for r in ctx.business.execute(
            "SELECT l.raw, n.path FROM note_links l LEFT JOIN notes n ON n.id = l.target_id"
        )
    }
    assert found == {
        "a/x/satu": "a/x/satu.md",
        "x/satu": None,
        "satu": None,
        "/b/dua.md": "b/dua.md",
        "dua": "b/dua.md",
        "tidak ada": None,
    }
