"""Non-destructive detection of coding agent harnesses installed on this machine."""

from __future__ import annotations

import os
import shutil
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

__all__ = ["HARNESS_ORDER", "HarnessDetection", "detect_harnesses"]

HARNESS_ORDER: tuple[str, ...] = (
    "claude-code",
    "antigravity",
    "codex",
    "opencode",
    "pi",
    "hermes",
)


@dataclass(frozen=True)
class HarnessDetection:
    name: str
    detected: bool
    reasons: tuple[str, ...]


def _check_paths_and_bins(
    paths: tuple[Path, ...],
    bins: tuple[str, ...],
) -> tuple[bool, tuple[str, ...]]:
    reasons: list[str] = []
    for path in paths:
        if path.exists():
            reasons.append(str(path))
    for binary in bins:
        found = shutil.which(binary)
        if found:
            reasons.append(found)
    return bool(reasons), tuple(reasons)


def detect_harnesses(
    home_dir: Path | None = None,
    env: Mapping[str, str] | None = None,
) -> list[HarnessDetection]:
    """Check local config directories and `PATH` executables for known harnesses."""
    user_home = home_dir if home_dir is not None else Path.home()
    source = os.environ if env is None else env

    hermes_home_raw = (source.get("HERMES_HOME") or "").strip()
    hermes_home = Path(hermes_home_raw).expanduser() if hermes_home_raw else user_home / ".hermes"
    codex_home_raw = (source.get("CODEX_HOME") or "").strip()
    codex_home = Path(codex_home_raw).expanduser() if codex_home_raw else user_home / ".codex"

    config_home = (source.get("XDG_CONFIG_HOME") or "").strip()
    opencode_dir = (Path(config_home) if config_home else user_home / ".config") / "opencode"
    claude_moved = (source.get("CLAUDE_CONFIG_DIR") or "").strip()

    specs: dict[str, tuple[tuple[Path, ...], tuple[str, ...]]] = {
        "claude-code": (
            (
                user_home / ".claude.json",
                user_home / ".claude",
                *((Path(claude_moved),) if claude_moved else ()),
            ),
            ("claude",),
        ),
        "antigravity": (
            (
                user_home / ".gemini" / "antigravity",
                user_home / ".gemini" / "config",
            ),
            ("agy", "antigravity"),
        ),
        "codex": (
            (codex_home,),
            ("codex",),
        ),
        "opencode": (
            (opencode_dir,),
            ("opencode",),
        ),
        "pi": (
            (user_home / ".pi",),
            ("pi",),
        ),
        "hermes": (
            (hermes_home,),
            ("hermes",),
        ),
    }

    results: list[HarnessDetection] = []
    for name in HARNESS_ORDER:
        paths, bins = specs[name]
        found, reasons = _check_paths_and_bins(paths, bins)
        results.append(HarnessDetection(name=name, detected=found, reasons=reasons))
    return results
