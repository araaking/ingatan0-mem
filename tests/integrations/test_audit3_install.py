from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from ingatan.errors import ConfigError
from ingatan.integrations.claude_code import install


def _change(folder: Path) -> install.ConfigChange:
    change = install.mcp_entry_change(folder)
    assert change is not None
    return change


def test_write_change_follows_a_symlinked_file(tmp_path: Path) -> None:
    real = tmp_path / "shared" / "mcp.json"
    real.parent.mkdir()
    real.write_text("{}\n", encoding="utf-8")
    folder = tmp_path / "proyekku"
    folder.mkdir()
    link = folder / ".mcp.json"
    try:
        os.symlink(real, link)
    except (OSError, NotImplementedError):
        pytest.skip("symlinks are not available here")
    install.write_change(_change(folder))
    assert link.is_symlink()
    assert "ingatan" in json.loads(real.read_text(encoding="utf-8"))["mcpServers"]


def test_write_change_refuses_a_file_that_changed_after_the_diff(tmp_path: Path) -> None:
    folder = tmp_path / "proyekku"
    folder.mkdir()
    target = folder / ".mcp.json"
    target.write_text('{"mcpServers": {}}\n', encoding="utf-8")
    change = _change(folder)
    edited = '{"mcpServers": {"lain": {"command": "x"}}}\n'
    target.write_text(edited, encoding="utf-8")
    with pytest.raises(ConfigError, match="changed since"):
        install.write_change(change)
    assert target.read_text(encoding="utf-8") == edited


def test_write_change_refuses_a_file_created_after_the_diff(tmp_path: Path) -> None:
    folder = tmp_path / "proyekku"
    folder.mkdir()
    change = _change(folder)
    (folder / ".mcp.json").write_text("{}\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="changed since"):
        install.write_change(change)


def test_write_change_still_creates_a_missing_file(tmp_path: Path) -> None:
    folder = tmp_path / "proyekku"
    folder.mkdir()
    install.write_change(_change(folder))
    assert (folder / ".mcp.json").is_file()
