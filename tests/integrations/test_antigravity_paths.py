"""Antigravity's CLI reads `~/.gemini/config/mcp_config.json`; only an older IDE reads
`~/.gemini/antigravity/mcp_config.json`. `agy mcp list` (1.6.4) ignores the second one."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pytest

from ingatan.integrations import _shared, status
from ingatan.integrations.antigravity import inspect_status, install

ROOT = "C:" if os.name == "nt" else ""  # a path without a drive is not absolute on Windows


def _install(home: Path) -> None:
    for change in install.install_changes(home, env={}):
        _shared.write_change(change)


def _servers(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))["mcpServers"]


def _put(path: Path, servers: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"mcpServers": servers}, indent=2), encoding="utf-8")


def _overall(home: Path) -> status.HarnessStatus:
    found = status.inspect_all_integrations(home_dir=home, env={})
    return next(item for item in found if item.name == "antigravity")


def test_the_server_goes_where_the_cli_reads_it(tmp_path: Path) -> None:
    _install(tmp_path)
    entry = _servers(tmp_path / install.MCP_CONFIG_REL)["ingatan"]
    assert entry["args"] == ["serve"]
    assert entry["env"] == {"INGATAN_AGENT": "antigravity"}
    # No folder of an IDE that is not there is made up.
    assert not (tmp_path / install.OLDER_MCP_CONFIG_REL).parent.exists()
    assert _overall(tmp_path).configured
    assert install.install_changes(tmp_path, env={}) == []


def test_an_older_ide_keeps_its_own_file(tmp_path: Path) -> None:
    shared, older = tmp_path / install.MCP_CONFIG_REL, tmp_path / install.OLDER_MCP_CONFIG_REL
    _put(older, {"lain": {"command": "x"}})
    _put(shared, {"punya-orang": {"url": "https://example.test/mcp"}})
    _install(tmp_path)
    assert set(_servers(older)) == {"lain", "ingatan"}
    assert set(_servers(shared)) == {"punya-orang", "ingatan"}
    found = inspect_status(tmp_path)
    assert found.mcp_configured and found.older_ide_mcp_configured


def test_an_install_of_an_earlier_version_is_not_called_ready(tmp_path: Path) -> None:
    """The state every machine set up before this change is in."""
    shared, older = tmp_path / install.MCP_CONFIG_REL, tmp_path / install.OLDER_MCP_CONFIG_REL
    _install(tmp_path)
    shared.rename(tmp_path / "x.json")
    _put(older, {"ingatan": {"command": "ingatan", "args": ["serve"]}})
    before = older.read_bytes()

    found = _overall(tmp_path)
    assert not found.configured
    assert any(str(older) in w and str(shared) in w for w in found.warnings)

    _install(tmp_path)
    assert _overall(tmp_path).configured
    assert older.read_bytes() == before


def test_the_older_files_own_entry_is_carried_over(tmp_path: Path) -> None:
    own = {"url": "https://memory.example.test/mcp", "headers": {"Authorization": "Bearer x"}}
    _put(tmp_path / install.OLDER_MCP_CONFIG_REL, {"ingatan": own})
    _install(tmp_path)
    assert _servers(tmp_path / install.MCP_CONFIG_REL)["ingatan"] == own
    # A launcher that is gone is not worth copying.
    other = tmp_path / "other"
    gone = {"command": str(tmp_path / "gone" / "ingatan"), "args": ["serve"]}
    _put(other / install.OLDER_MCP_CONFIG_REL, {"ingatan": gone})
    _install(other)
    assert _servers(other / install.MCP_CONFIG_REL)["ingatan"]["command"] != gone["command"]


def test_one_file_behind_a_link_is_written_once(tmp_path: Path) -> None:
    shared, older = tmp_path / install.MCP_CONFIG_REL, tmp_path / install.OLDER_MCP_CONFIG_REL
    _put(shared, {"lain": {"command": "x"}})
    older.parent.mkdir(parents=True)
    try:
        os.symlink(shared, older)
    except OSError:
        pytest.skip("symlinks are not available")
    _install(tmp_path)
    assert older.is_symlink()
    assert set(_servers(shared)) == {"lain", "ingatan"}


def test_a_server_bundled_in_the_plugin_is_not_registered_again(tmp_path: Path) -> None:
    _put(tmp_path / install.PLUGIN_REL / "mcp_config.json", {"ingatan": {"command": "ingatan"}})
    _install(tmp_path)
    assert not (tmp_path / install.MCP_CONFIG_REL).exists()
    assert _overall(tmp_path).configured


@pytest.mark.parametrize(
    ("rel", "content", "named"),
    [
        (
            install.MCP_CONFIG_REL,
            '{"mcpServers": {"ingatan": {"command": "ingatan", "disabled": true}}}',
            "agy mcp enable ingatan",
        ),
        (
            install.MCP_CONFIG_REL,
            json.dumps({"mcpServers": {"ingatan": {"command": f"{ROOT}/nowhere/ingatan"}}}),
            f"{ROOT}/nowhere/ingatan",
        ),
        (install.MCP_CONFIG_REL, "{oops", "cannot be read as JSON"),
        (
            Path(".gemini/config/config.json"),
            '{"plugins": {"ingatan": {"enabled": false}}}',
            "agy plugin enable ingatan",
        ),
        (install.PLUGIN_REL / "hooks.json", "[]", "not a JSON object"),
        (
            install.PLUGIN_REL / "hooks.json",
            json.dumps(
                {
                    "m": {
                        "Stop": [
                            {"command": _shared.shell_command(f"{ROOT}/no where/ingatan", "hook")}
                        ]
                    }
                }
            ),
            f"{ROOT}/no where/ingatan",
        ),
        (
            install.PLUGIN_REL / "hooks.json",
            '{"m": {"enabled": false, "Stop": [{"command": "ingatan hook stop"}]}}',
            "turned off",
        ),
    ],
)
def test_status_says_what_cannot_work(tmp_path: Path, rel: Path, content: str, named: str) -> None:
    _install(tmp_path)
    assert _overall(tmp_path).configured
    (tmp_path / rel).write_text(content, encoding="utf-8")
    found = _overall(tmp_path)
    assert not found.configured
    assert any(named in warning for warning in found.warnings), found.warnings
