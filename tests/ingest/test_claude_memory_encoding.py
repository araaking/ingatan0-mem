"""F16: the project folder name is encoded the way Claude Code does it."""

from __future__ import annotations

from pathlib import Path

from ingatan.ingest.claude_memory import encode_project_dir, locate_claude_memory_dir


def test_underscore_dot_and_space_become_dashes(tmp_path: Path) -> None:
    project = tmp_path / "nama_user" / "proyek.ku v2"
    project.mkdir(parents=True)
    encoded = encode_project_dir(project)
    assert "_" not in encoded
    assert "." not in encoded
    assert " " not in encoded
    assert encoded.endswith("-nama-user-proyek-ku-v2")

    claude_home = tmp_path / "claude"
    memory = claude_home / "projects" / encoded / "memory"
    memory.mkdir(parents=True)
    assert locate_claude_memory_dir(project, claude_home=claude_home) == memory
