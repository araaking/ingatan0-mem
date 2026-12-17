from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from typer.testing import Result

from ingatan import search
from ingatan.scope import Context

Invoke = Callable[..., Result]


def test_ingest_connector_github_ingests_markdown_notes(
    configured: None,
    invoke: Invoke,
    cli_ctx: Context,
    tmp_path: Path,
) -> None:
    repo_dir = tmp_path / "repo-notes"
    repo_dir.mkdir()
    (repo_dir / "README.md").write_text(
        "# Proyekku\n\nLayanan sync laporan menggunakan `sync_report.py` setiap jam 09:00.\n",
        encoding="utf-8",
    )

    result = invoke("ingest", "--connector", "github", str(repo_dir))
    assert result.exit_code == 0, result.output
    assert "Files: 1" in result.output
    assert "created: 1" in result.output

    res = search.recall(cli_ctx, "sync_report.py")
    assert any("sync_report.py" in note.text for note in res.notes)


def test_ingest_unknown_connector_lists_valid_connectors(
    configured: None,
    invoke: Invoke,
    tmp_path: Path,
) -> None:
    notes_dir = tmp_path / "notes"
    notes_dir.mkdir()

    result = invoke("ingest", "--connector", "foo", str(notes_dir))
    assert result.exit_code == 1
    assert "github, notion, drive" in result.stderr


def test_ingest_connector_validation_errors(
    configured: None,
    invoke: Invoke,
    tmp_path: Path,
) -> None:
    notes_dir = tmp_path / "notes"
    notes_dir.mkdir()

    missing_path = invoke("ingest", "--connector", "github")
    assert missing_path.exit_code == 1
    assert "Pass one or more paths when using --connector." in missing_path.stderr

    combined = invoke("ingest", "--connector", "github", "--claude-memory", str(notes_dir))
    assert combined.exit_code == 1
    assert "Cannot combine --connector with --claude-memory." in combined.stderr
