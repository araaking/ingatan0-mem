"""Read-only inspection of Pi Code Ingatan extension."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from ingatan.integrations._shared import launcher_problem
from ingatan.integrations.opencode.status import embedded_command, is_outdated
from ingatan.integrations.pi.extension_ts import EXTENSION_VERSION
from ingatan.integrations.pi.install import extension_path

__all__ = ["PiStatus", "inspect_status"]


@dataclass(frozen=True)
class PiStatus:
    extension_installed: bool
    path: Path
    warnings: tuple[str, ...] = ()


def inspect_status(home_dir: Path | None = None) -> PiStatus:
    path = extension_path(home_dir)
    if not path.is_file():
        return PiStatus(extension_installed=False, path=path)
    problem = launcher_problem(embedded_command(path))
    if problem is None and is_outdated(path, EXTENSION_VERSION):
        problem = "is from an earlier Ingatan and gives the brief to the first turn only"
    if problem is None:
        return PiStatus(extension_installed=True, path=path)
    warning = f"{path} {problem}. Run `ingatan setup --client pi`."
    return PiStatus(extension_installed=False, path=path, warnings=(warning,))
