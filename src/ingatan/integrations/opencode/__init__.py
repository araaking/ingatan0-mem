"""OpenCode MCP and TypeScript lifecycle plugin integration."""

from __future__ import annotations

from ingatan.integrations.opencode.install import (
    install_changes,
    opencode_mcp_change,
    opencode_plugin_change,
)
from ingatan.integrations.opencode.status import OpenCodeStatus, inspect_status

__all__ = [
    "OpenCodeStatus",
    "inspect_status",
    "install_changes",
    "opencode_mcp_change",
    "opencode_plugin_change",
]
