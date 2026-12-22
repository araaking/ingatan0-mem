"""Multi-harness integrations: detection, installers, hooks, and status checks."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from ingatan.integrations._shared import (
        ConfigChange,
        diff_lines,
        resolve_ingatan_command,
        write_change,
    )
    from ingatan.integrations.detect import (
        HARNESS_ORDER,
        HarnessDetection,
        detect_harnesses,
    )
    from ingatan.integrations.status import (
        HarnessStatus,
        collect_global_changes,
        inspect_all_integrations,
        one_line_integrations_summary,
        render_integrations_status,
    )

__all__ = [
    "HARNESS_ORDER",
    "ConfigChange",
    "HarnessDetection",
    "HarnessStatus",
    "collect_global_changes",
    "detect_harnesses",
    "diff_lines",
    "inspect_all_integrations",
    "one_line_integrations_summary",
    "render_integrations_status",
    "resolve_ingatan_command",
    "write_change",
]

_LAZY = {
    "ConfigChange": "_shared",
    "diff_lines": "_shared",
    "resolve_ingatan_command": "_shared",
    "write_change": "_shared",
    "HARNESS_ORDER": "detect",
    "HarnessDetection": "detect",
    "detect_harnesses": "detect",
    "HarnessStatus": "status",
    "collect_global_changes": "status",
    "inspect_all_integrations": "status",
    "one_line_integrations_summary": "status",
    "render_integrations_status": "status",
}


def __getattr__(name: str) -> Any:
    module = _LAZY.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from importlib import import_module

    value = getattr(import_module(f"{__name__}.{module}"), name)
    globals()[name] = value
    return value
