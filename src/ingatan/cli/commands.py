"""The `ingatan` CLI: thin assembly of the command groups.

Command bodies live in `cmd_server`, `cmd_tokens`, `cmd_audit`, `cmd_proposals`,
`cmd_ingest`, `cmd_conflicts`, `cmd_semantic`, `cmd_memory` and `cmd_backup`; shared
machinery (app, sub-typers, `cli_command`, option types) lives in `_shared`. Importing
this module registers every command. The patchable seams `_open` / `_is_interactive` are
re-exported here so existing monkeypatch sites keep working: every command body calls them
through this module's attributes at call time (`commands._open(...)`).
"""

from __future__ import annotations

from ingatan.cli import (  # noqa: F401  (importing registers every command)
    cmd_audit,
    cmd_backup,
    cmd_conflicts,
    cmd_consolidate,
    cmd_demo,
    cmd_episodes,
    cmd_ingest,
    cmd_lessons,
    cmd_memory,
    cmd_proposals,
    cmd_search,
    cmd_semantic,
    cmd_server,
    cmd_sleep,
    cmd_studio,
    cmd_tokens,
)
from ingatan.cli._shared import (
    AgentOption,
    BusinessOption,
    _is_interactive,
    _open,
    _pick_business,  # noqa: F401
    app,
    cli_command,
)

__all__ = [
    "AgentOption",
    "BusinessOption",
    "_is_interactive",
    "_open",
    "app",
    "cli_command",
]
