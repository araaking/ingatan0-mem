"""Multi-harness integrations: detection, installers, hooks, and status checks."""

from __future__ import annotations

from ingatan.integrations._shared import (
    ConfigChange,
    diff_lines,
    resolve_ingatan_command,
    write_change,
)
from ingatan.integrations.detect import HARNESS_ORDER, HarnessDetection, detect_harnesses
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
