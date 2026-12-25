"""Antigravity plugin and MCP integration."""

from __future__ import annotations

from ingatan.integrations.antigravity.install import (
    install_changes,
    mcp_config_changes,
    plugin_changes,
)
from ingatan.integrations.antigravity.status import AntigravityStatus, inspect_status

__all__ = [
    "AntigravityStatus",
    "inspect_status",
    "install_changes",
    "mcp_config_changes",
    "plugin_changes",
]
