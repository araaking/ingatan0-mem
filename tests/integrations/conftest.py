from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def _no_relocated_client_folders(monkeypatch: pytest.MonkeyPatch) -> None:  # pyright: ignore[reportUnusedFunction]
    """A client folder moved by the developer's own environment is never read or written."""
    for name in ("CLAUDE_CONFIG_DIR", "CODEX_HOME", "HERMES_HOME", "XDG_CONFIG_HOME"):
        monkeypatch.delenv(name, raising=False)
