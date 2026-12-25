from __future__ import annotations

import pytest

_CLIENT_VARIABLES = (
    "CLAUDE_CONFIG_DIR",
    "CLAUDE_PROJECT_DIR",
    "CODEX_HOME",
    "HERMES_HOME",
    "XDG_CONFIG_HOME",
)


@pytest.fixture(autouse=True)
def _no_relocated_client_folders(monkeypatch: pytest.MonkeyPatch) -> None:  # pyright: ignore[reportUnusedFunction]
    """A client folder moved by the developer's own environment is never read or written."""
    for name in _CLIENT_VARIABLES:
        monkeypatch.delenv(name, raising=False)
