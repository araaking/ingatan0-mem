"""What a Hermes user adds to `$HERMES_HOME/config.yaml` to run the Ingatan MCP server.

Ingatan does not edit that file: it is YAML, no YAML parser is a dependency, and a merge
made without one could damage another application's configuration. `ingatan setup` prints
this block instead.
"""

from __future__ import annotations

import json
import re

__all__ = ["mcp_block"]

_BARE_YAML_CMD = re.compile(r"^[A-Za-z/][A-Za-z0-9_./-]*$")
_YAML_KEYWORDS = frozenset({"true", "false", "null", "yes", "no", "on", "off"})


def _reject_control_lines(label: str, value: str) -> str:
    if any(ch in value for ch in ("\n", "\r", "\x00")):
        raise ValueError(f"{label} must not contain newline or NUL characters.")
    return value


def _yaml_double_quoted(label: str, value: str) -> str:
    return json.dumps(_reject_control_lines(label, value), ensure_ascii=False)


def _yaml_single_quoted(label: str, value: str) -> str:
    quoted = _reject_control_lines(label, value).replace("'", "''")
    return f"'{quoted}'"


def _yaml_command(command: str) -> str:
    clean = _reject_control_lines("command", command)
    if _BARE_YAML_CMD.fullmatch(clean) and clean.casefold() not in _YAML_KEYWORDS:
        return clean
    return _yaml_single_quoted("command", clean)


def mcp_block(
    business: str,
    agent: str,
    home: str | None = None,
    *,
    command: str = "ingatan",
) -> str:
    """The `mcp_servers` block for one business and agent (see docs/setup-hermes.md).

    Hermes passes an MCP server only the `env` listed here, so the scope must be in the
    block. The names are quoted: a valid name such as `no` or `123` is not a YAML string
    otherwise. `home` is the data folder when it is not the default one (`INGATAN_HOME` is
    set where this runs): without it in the block, the server Hermes starts would open the
    default folder, another store than the one the command line works on. A path goes in
    single quotes, where a backslash is a backslash and only a quote needs doubling.
    """
    data_folder = ""
    if home is not None:
        data_folder = f"      INGATAN_HOME: {_yaml_single_quoted('home', home)}\n"
    return (
        "mcp_servers:\n"
        "  ingatan:\n"
        f"    command: {_yaml_command(command)}\n"
        '    args: ["serve"]\n'
        "    env:\n"
        f"      INGATAN_BUSINESS: {_yaml_double_quoted('business', business)}\n"
        f"      INGATAN_AGENT: {_yaml_double_quoted('agent', agent)}\n"
        f"{data_folder}"
        "    enabled: true"
    )
