"""Read-only inspection of Pi Code Ingatan extension."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from ingatan.integrations.pi.install import extension_path

__all__ = ["PiStatus", "inspect_status"]


@dataclass(frozen=True)
class PiStatus:
    extension_installed: bool
    path: Path


def inspect_status(home_dir: Path | None = None) -> PiStatus:
    path = extension_path(home_dir)
    return PiStatus(extension_installed=path.is_file(), path=path)
