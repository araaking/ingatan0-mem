"""Tests for F16: importing Claude Code's project memory Markdown files."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from ingatan import ingest, search
from ingatan.errors import NotFoundError
from ingatan.ingest.claude_memory import (
    CLAUDE_MEMORY_MAX_BYTES,
    apply_frontmatter_heading,
    encode_project_dir,
    ingest_claude_memory,
    locate_claude_memory_dir,
)
from ingatan.scope import Context


def test_apply_frontmatter_heading_extracts_name_and_description() -> None:
    raw = (
        "---\n"
        "name: Aturan Deploy\n"
        "description: Urutan rilis mingguan\n"
        "type: project\n"
        "---\n\n"
        "Selalu jalankan pytest sebelum build.\n"
    )
    out = apply_frontmatter_heading(raw, "deploy.md")
    assert out.startswith("# Aturan Deploy — Urutan rilis mingguan\n")
    assert "Selalu jalankan pytest sebelum build." in out


def test_ingest_claude_memory_happy_path_idempotent_size_cap_and_missing_folder(
    ctx: Context, tmp_path: Path
) -> None:
    proj = tmp_path / "proyekku"
    proj.mkdir()
    claude_home = tmp_path / "dotclaude"
    mem_dir = claude_home / "projects" / encode_project_dir(proj) / "memory"
    mem_dir.mkdir(parents=True)

    # Normal memory note with YAML frontmatter.
    (mem_dir / "deploy.md").write_text(
        "---\nname: Prosedur Rilis\ndescription: Langkah rilis\n---\n\n"
        "Gunakan cabang release untuk rilis bulanan proyekku.\n",
        encoding="utf-8",
    )
    # Oversized file (> 64 KiB) must be skipped and named.
    (mem_dir / "huge.md").write_text("x" * (CLAUDE_MEMORY_MAX_BYTES + 100), encoding="utf-8")

    # Optional symlink escape check (skip cleanly if platform disallows symlinks without elevation).
    outside = tmp_path / "outside.md"
    outside.write_text("# Rahasia luar\nTidak boleh terbaca.\n", encoding="utf-8")
    escape_link = mem_dir / "escape.md"
    symlink_created = False
    try:
        os.symlink(outside, escape_link)
        symlink_created = True
    except OSError:
        pass

    assert locate_claude_memory_dir(proj, claude_home=claude_home) == mem_dir

    rep1 = ingest_claude_memory(ctx, cwd=proj, claude_home=claude_home)
    assert rep1.created >= 1
    assert any("huge.md" in s.path and "64 KiB" in s.reason for s in rep1.skipped)
    if symlink_created:
        assert any("escape.md" in s.path and "outside" in s.reason for s in rep1.skipped)

    # Searchable as note with frontmatter heading and forgettable via `forget_note`.
    hits = search.recall(ctx, "cabang release bulanan proyekku", notes_limit=3)
    assert hits.notes
    assert "Prosedur Rilis" in hits.notes[0].heading

    # Second run is a no-op (idempotent hash).
    rep2 = ingest_claude_memory(ctx, cwd=proj, claude_home=claude_home)
    assert rep2.created == 0
    assert rep2.replaced == 0

    # Forget note cleanly.
    ingest.forget_note(ctx, hits.notes[0].id)
    assert search.recall(ctx, "cabang release bulanan proyekku", notes_limit=3).notes == []

    # Missing folder gives a clear NotFoundError message.
    other_proj = tmp_path / "no-memory-here"
    other_proj.mkdir()
    with pytest.raises(NotFoundError, match="No Claude Code memory folder found"):
        ingest_claude_memory(ctx, cwd=other_proj, claude_home=claude_home)


def test_a_moved_claude_folder_is_followed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    project = tmp_path / "proyekku"
    project.mkdir()
    moved = tmp_path / "claude-lain"
    memory = moved / "projects" / encode_project_dir(project) / "memory"
    memory.mkdir(parents=True)
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(moved))
    assert locate_claude_memory_dir(project) == memory
