"""Notes of documents that were deleted or renamed: reported, and forgotten on request."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from ingatan import search
from ingatan.ingest import find_missing, ingest_path, prune_missing
from ingatan.scope import Context


def _paths(ctx: Context) -> set[str]:
    return {Path(r["path"]).name for r in ctx.business.execute("SELECT path FROM notes")}


@pytest.fixture
def docs(ctx: Context, tmp_path: Path) -> Path:
    folder = tmp_path / "docs"
    (folder / "sub").mkdir(parents=True)
    (folder / "harga.md").write_text("# Harga\nKopi susu Rp 12.000 zebrafinch.", encoding="utf-8")
    (folder / "sub" / "kirim.md").write_text("# Kirim\nKurir jam sepuluh.", encoding="utf-8")
    ingest_path(ctx, folder)
    return folder


def test_a_renamed_file_is_named_and_pruned(ctx: Context, docs: Path) -> None:
    assert find_missing(ctx, docs) == []
    (docs / "harga.md").rename(docs / "tarif.md")
    (docs / "tarif.md").write_text("# Harga\nKopi susu Rp 15.000.", encoding="utf-8")
    ingest_path(ctx, docs)
    assert [n.text for n in search.recall(ctx, "harga kopi susu", touch=False).notes] != []
    assert _paths(ctx) == {"harga.md", "tarif.md", "kirim.md"}

    gone, count = prune_missing(ctx, docs)
    assert [Path(p).name for p in gone] == ["harga.md"] and count == 1
    assert _paths(ctx) == {"tarif.md", "kirim.md"}
    texts = [n.text for n in search.recall(ctx, "harga kopi susu", touch=False).notes]
    assert texts == ["Kopi susu Rp 15.000."]
    assert prune_missing(ctx, docs) == ([], 0)


def test_the_bytes_of_pruned_notes_are_gone(ctx: Context, docs: Path) -> None:
    (docs / "harga.md").unlink()
    prune_missing(ctx, docs)
    folder = ctx.scope.home
    ctx.close()
    for file in folder.glob("*.db*"):
        assert b"zebrafinch" not in file.read_bytes(), file.name


def test_only_the_given_folder_is_looked_at(ctx: Context, docs: Path, tmp_path: Path) -> None:
    other = tmp_path / "docs-lama"  # the same prefix, another folder
    other.mkdir()
    (other / "arsip.md").write_text("# Arsip\nCatatan lama.", encoding="utf-8")
    ingest_path(ctx, other)
    (other / "arsip.md").unlink()
    assert find_missing(ctx, docs) == []
    assert find_missing(ctx, docs / "sub") == []


def test_a_folder_that_became_empty_is_left_alone(ctx: Context, docs: Path) -> None:
    (docs / "harga.md").unlink()
    (docs / "sub" / "kirim.md").unlink()
    assert find_missing(ctx, docs) == [] and prune_missing(ctx, docs) == ([], 0)
    assert _paths(ctx) == {"harga.md", "kirim.md"}


@pytest.mark.skipif(
    os.name == "nt" or (hasattr(os, "geteuid") and os.geteuid() == 0),
    reason="needs a folder that this user cannot read",
)
def test_an_unreadable_folder_is_not_a_deleted_one(ctx: Context, docs: Path) -> None:
    os.chmod(docs / "sub", 0)
    try:
        assert find_missing(ctx, docs) == []
    finally:
        os.chmod(docs / "sub", 0o700)
