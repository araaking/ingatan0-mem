"""Connectors: named presets over `ingest_path` (G13, from supermemory).

No background sync daemon: a connector ingests a local folder (a GitHub
clone, an exported Notion folder, a Drive sync folder) exactly like
`ingatan ingest` does. Network fetching is never done by the server;
point the connector at a folder you already have locally.
"""

from __future__ import annotations

from ingatan.ingest import IngestReport, ingest_path
from ingatan.scope import Context

__all__ = ["KNOWN_CONNECTORS", "ingest_connector"]

KNOWN_CONNECTORS: tuple[str, ...] = ("github", "notion", "drive")


def ingest_connector(ctx: Context, name: str, path: str, *, force: bool = False) -> IngestReport:
    """Ingest `path` as connector `name` (must be in KNOWN_CONNECTORS)."""
    if name not in KNOWN_CONNECTORS:
        raise ValueError(f"Unknown connector '{name}'. Use one of: {', '.join(KNOWN_CONNECTORS)}")
    return ingest_path(ctx, path, force=force)
