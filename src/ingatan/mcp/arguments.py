"""Tells an agent which arguments of a tool call were not used.

The SDK drops an argument that is not in the tool's schema without a word. An agent that calls
`remember(text, expires_at=...)` would be told "Saved" and believe in an expiry date that does
not exist, and one that names another business would have saved into the wrong one.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import CallToolResult, TextContent

__all__ = ["CheckedServer", "ignored_line"]

_MAX_NAMES = 5
_MAX_NAME_CHARS = 40


def _show(name: str) -> str:
    kept = "".join(ch for ch in name if ch.isprintable())
    return kept if len(kept) <= _MAX_NAME_CHARS else kept[: _MAX_NAME_CHARS - 1] + "…"


def ignored_line(names: Iterable[str]) -> str:
    """The line that names the unused arguments. Never their values: they may be private."""
    listed = sorted(names)
    shown = ", ".join(_show(name) for name in listed[:_MAX_NAMES])
    more = f" and {len(listed) - _MAX_NAMES} more" if len(listed) > _MAX_NAMES else ""
    return f"Ignored, this tool has no such argument: {shown}{more}."


class CheckedServer(MCPServer):
    """An `MCPServer` whose tools report unknown arguments.

    `fixed` holds what the server decides itself and no tool takes as an argument (`business`,
    `agent`). A call that names another one is refused before anything is read or written.
    """

    def __init__(self, name: str, *, instructions: str, fixed: Mapping[str, str]) -> None:
        super().__init__(name, instructions=instructions)
        self._fixed = dict(fixed)
        self._known: dict[str, frozenset[str]] = {}

    def declare(self, tool: str, arguments: Iterable[str]) -> None:
        """Record the argument names of a registered tool."""
        self._known[tool] = frozenset(arguments)

    async def call_tool(self, name: str, arguments: dict[str, Any], context: Any = None) -> Any:
        known = self._known.get(name)
        unknown = set() if known is None else set(arguments) - known
        for key, own in self._fixed.items():
            if key not in unknown:
                continue
            if arguments[key] not in (own, "", None):
                raise ToolError(
                    f"Nothing was done: this server works only for {key} '{own}' and cannot "
                    f"act for another one. Leave out `{key}` to use '{own}'."
                )
            unknown.discard(key)
        result = await super().call_tool(name, arguments, context)
        if unknown and isinstance(result, CallToolResult):
            result.content.append(TextContent(type="text", text=ignored_line(unknown)))
        return result
