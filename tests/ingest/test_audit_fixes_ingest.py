"""Regression tests for ingest security and parsing fixes."""

from __future__ import annotations

import os
import time
from pathlib import Path

import pytest

from ingatan import ingest
from ingatan.ingest import _read
from ingatan.ingest.claude_memory import apply_frontmatter_heading
from ingatan.ingest.markdown import split_sections
from ingatan.scope import Scope, open_context


def test_closing_hashes_is_linear_on_long_whitespace_heading() -> None:
    # Previously O(N^2) via _CLOSING_HASHES regex; 50k spaces must finish well under 0.5s.
    heading = "# judul" + (" " * 50_000) + "akhir"
    md = f"{heading}\nisi catatan\n"
    started = time.monotonic()
    sections = split_sections(md, "file.md")
    elapsed = time.monotonic() - started
    assert elapsed < 0.5, f"split_sections took too long ({elapsed:.3f}s)"
    assert len(sections) == 1
    assert sections[0].heading == "judul" + (" " * 50_000) + "akhir"


def test_closing_hashes_preserves_commonmark_semantics() -> None:
    md = "# C#\nisi csharp\n# Judul ###\nisi judul\n# ###\nisi fallback\n"
    sections = split_sections(md, "doc.md")
    assert [(s.heading, s.text) for s in sections] == [
        ("C#", "isi csharp"),
        ("Judul", "isi judul"),
        ("doc.md", "isi fallback"),
    ]


def test_inline_backtick_span_at_line_start_does_not_lock_fence_state() -> None:
    md = (
        "# Pertama\n"
        "```inline_code``` di awal baris\n"
        "# Kedua\n"
        "isi bagian kedua\n"
        "```python\n"
        "# komentar kode bukan heading\n"
        "```\n"
        "# Ketiga\n"
        "isi bagian ketiga\n"
    )
    sections = split_sections(md, "doc.md")
    assert [s.heading for s in sections] == ["Pertama", "Kedua", "Ketiga"]
    assert "# komentar kode bukan heading" in sections[1].text


def test_apply_frontmatter_heading_does_not_duplicate_matching_h1() -> None:
    raw = (
        "---\n"
        "name: Aturan Deploy\n"
        "---\n\n"
        "# Aturan Deploy\n\n"
        "Selalu jalankan tes sebelum rilis.\n"
    )
    out = apply_frontmatter_heading(raw, "deploy.md")
    assert out.count("# Aturan Deploy") == 1
    assert out.startswith("# Aturan Deploy\n")

    raw_diff = (
        "---\n"
        "name: Aturan Deploy\n"
        "---\n\n"
        "# Judul Berbeda\n\n"
        "Isi catatan.\n"
    )
    out_diff = apply_frontmatter_heading(raw_diff, "deploy.md")
    assert out_diff.startswith("# Aturan Deploy\n\n# Judul Berbeda")


def test_read_uses_nofollow_and_deduplicates_in_tree_symlinks(tmp_path: Path) -> None:
    folder = tmp_path / "docs"
    folder.mkdir()
    real_doc = folder / "asli.md"
    real_doc.write_text("# Asli\nIsi dokumen asli.\n", encoding="utf-8")
    alias = folder / "salinan.md"
    try:
        alias.symlink_to(real_doc)
    except OSError:
        pytest.skip("symlinks not supported")

    # Direct _read on a symlink refuses to follow when O_NOFOLLOW is supported.
    if hasattr(os, "O_NOFOLLOW"):
        raw = _read(alias)
        assert isinstance(raw, str) and raw.startswith("cannot read:")

    # In-tree symlink to another file in the same folder is deduplicated to one ingested file.
    with open_context(Scope(business="tokoku", agent="asisten", home=tmp_path / "home")) as ctx:
        report = ingest.ingest_path(ctx, folder)
        assert report.files == 1
        assert report.created == 1
        rows = ctx.business.execute("SELECT heading, text FROM notes").fetchall()
        assert [(r["heading"], r["text"]) for r in rows] == [("Asli", "Isi dokumen asli.")]
