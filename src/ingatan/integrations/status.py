"""Unified read-only inspection across all supported agent harnesses."""

from __future__ import annotations

import contextlib
import json
import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ingatan.integrations._shared import ConfigChange, launcher_problem
from ingatan.integrations.antigravity.install import install_changes as antigravity_changes
from ingatan.integrations.antigravity.status import inspect_status as inspect_antigravity
from ingatan.integrations.claude_code.install import MCP_FILE, claude_json_path, start_of
from ingatan.integrations.claude_code.install import global_install_changes as claude_global_changes
from ingatan.integrations.claude_code.status import inspect_capture_health
from ingatan.integrations.codex.install import install_changes as codex_changes
from ingatan.integrations.codex.status import inspect_status as inspect_codex
from ingatan.integrations.detect import detect_harnesses
from ingatan.integrations.opencode.install import install_changes as opencode_changes
from ingatan.integrations.opencode.status import inspect_status as inspect_opencode
from ingatan.integrations.pi.install import install_changes as pi_changes
from ingatan.integrations.pi.status import inspect_status as inspect_pi
from ingatan.scope import Scope, data_home

__all__ = [
    "HarnessStatus",
    "collect_global_changes",
    "inspect_all_integrations",
    "one_line_integrations_summary",
    "render_integrations_status",
]


@dataclass(frozen=True)
class HarnessStatus:
    name: str
    detected: bool
    configured: bool
    detail: str
    warnings: tuple[str, ...] = ()


def collect_global_changes(
    harness: str,
    *,
    home_dir: Path | None = None,
    env: Mapping[str, str] | None = None,
    write_gemini_md: bool = True,
) -> list[ConfigChange]:
    """Compute pending global `ConfigChange` entries for one harness."""
    key = harness.strip().casefold()
    if key == "claude-code":
        return claude_global_changes(home_dir, env=env)
    if key == "antigravity":
        return antigravity_changes(home_dir, env=env, write_gemini_md=write_gemini_md)
    if key == "codex":
        return codex_changes(home_dir, env=env)
    if key == "opencode":
        return opencode_changes(home_dir, env=env)
    if key == "pi":
        return pi_changes(home_dir, env=env)
    return []


def inspect_all_integrations(
    scope: Scope | None = None,
    home: Path | None = None,
    *,
    home_dir: Path | None = None,
    env: Mapping[str, str] | None = None,
) -> list[HarnessStatus]:
    """Inspect detection and installation status for every supported harness."""
    user_home = home_dir if home_dir is not None else Path.home()
    data_dir = home if home is not None else data_home(env)
    detected_map = {item.name: item for item in detect_harnesses(home_dir=user_home, env=env)}
    statuses: list[HarnessStatus] = []

    # 1. Claude Code
    cc_det = detected_map["claude-code"]
    cc_health = inspect_capture_health(scope, data_dir, user_home=user_home)
    cc_mcp = cc_mcp_project = cc_broken = False
    cc_warnings = list(cc_health.warnings)
    claude_json = claude_json_path(user_home, env)
    if claude_json.is_file():
        try:
            parsed: Any = json.loads(claude_json.read_text(encoding="utf-8-sig"))
        except (OSError, ValueError) as exc:
            cc_warnings.append(f"{claude_json} unreadable or invalid JSON: {exc}")
        else:
            if not isinstance(parsed, dict):
                cc_warnings.append(f"{claude_json} is not a JSON object")
            else:
                servers: Any = parsed.get("mcpServers")  # pyright: ignore[reportUnknownMemberType,reportUnknownVariableType]
                entry: Any = servers.get("ingatan") if isinstance(servers, dict) else None  # pyright: ignore[reportUnknownMemberType,reportUnknownVariableType]
                cc_mcp = start_of(entry) is not None
                problem = launcher_problem(str(entry.get("command") or "")) if cc_mcp else None
                if problem:
                    cc_mcp, cc_broken = False, True
                    cc_warnings.append(
                        f"The Ingatan server in {claude_json} {problem}. Run "
                        "`ingatan setup --client claude-code --scope global`."
                    )
    if not cc_mcp:
        with contextlib.suppress(OSError, ValueError, LookupError, TypeError):
            servers = json.loads((Path.cwd() / MCP_FILE).read_text(encoding="utf-8-sig"))
            entry = servers["mcpServers"]["ingatan"]
            cc_mcp_project = start_of(entry) is not None and not launcher_problem(
                str(entry.get("command") or "")
            )
    cc_hooks = bool(
        (cc_health.user_hooks and cc_health.user_hooks.installed_events)
        or (cc_health.project_hooks and cc_health.project_hooks.installed_events)
    )
    hook_files = (cc_health.user_hooks, cc_health.project_hooks)
    cc_broken = cc_broken or any(state is not None and state.broken for state in hook_files)
    cc_parts: list[str] = []
    if cc_mcp:
        cc_parts.append("MCP")
    if cc_mcp_project:
        cc_parts.append("MCP (this project)")
    if cc_hooks:
        cc_parts.append("hooks")
    statuses.append(
        HarnessStatus(
            name="claude-code",
            detected=cc_det.detected,
            configured=(cc_mcp or cc_mcp_project or cc_hooks) and not cc_broken,
            detail=" + ".join(cc_parts) if cc_parts else "not configured",
            warnings=tuple(cc_warnings),
        )
    )

    # 2. Antigravity
    agy_det = detected_map["antigravity"]
    agy = inspect_antigravity(user_home)
    agy_parts: list[str] = []
    if agy.mcp_configured:
        agy_parts.append("MCP")
    if agy.older_ide_mcp_configured:
        agy_parts.append("MCP (older IDE)")
    if agy.plugin_installed:
        agy_parts.append("plugin+hooks" if agy.hooks_installed else "plugin")
    if agy.shared_skill_installed:
        agy_parts.append("skill")
    if agy.gemini_md_configured:
        agy_parts.append("GEMINI.md")
    statuses.append(
        HarnessStatus(
            name="antigravity",
            detected=agy_det.detected,
            configured=agy.mcp_configured and agy.plugin_installed and agy.hooks_installed,
            detail=" + ".join(agy_parts) if agy_parts else "not configured",
            warnings=agy.warnings,
        )
    )

    # 3. Codex
    cdx_det = detected_map["codex"]
    cdx = inspect_codex(user_home, env=env)
    cdx_parts: list[str] = []
    if cdx.mcp_configured:
        cdx_parts.append("MCP")
    if cdx.hooks_installed:
        cdx_parts.append("hooks" if cdx.hooks_enabled else "hooks (enable in config)")
    statuses.append(
        HarnessStatus(
            name="codex",
            detected=cdx_det.detected,
            configured=cdx.mcp_configured and cdx.hooks_installed,
            detail=" + ".join(cdx_parts) if cdx_parts else "not configured",
            warnings=cdx.warnings,
        )
    )

    # 4. OpenCode
    oc_det = detected_map["opencode"]
    oc = inspect_opencode(user_home, env=env)
    oc_parts: list[str] = []
    if oc.mcp_configured:
        oc_parts.append("MCP")
    if oc.plugin_installed:
        oc_parts.append("plugin")
    statuses.append(
        HarnessStatus(
            name="opencode",
            detected=oc_det.detected,
            configured=oc.mcp_configured and oc.plugin_installed,
            detail=" + ".join(oc_parts) if oc_parts else "not configured",
            warnings=oc.warnings,
        )
    )

    # 5. Pi Code
    pi_det = detected_map["pi"]
    pi_st = inspect_pi(user_home)
    statuses.append(
        HarnessStatus(
            name="pi",
            detected=pi_det.detected,
            configured=pi_st.extension_installed,
            detail="extension" if pi_st.extension_installed else "not configured",
            warnings=pi_st.warnings,
        )
    )

    # 6. Hermes
    her_det = detected_map["hermes"]
    source_env = os.environ if env is None else env
    hermes_home_raw = (source_env.get("HERMES_HOME") or "").strip()
    hermes_cfg_path = (
        Path(hermes_home_raw).expanduser() / "config.yaml"
        if hermes_home_raw
        else user_home / ".hermes" / "config.yaml"
    )
    her_configured = False
    her_warnings: list[str] = []
    if hermes_cfg_path.is_file():
        try:
            her_text = hermes_cfg_path.read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            her_warnings.append(f"{hermes_cfg_path} cannot be read: {exc}")
        else:
            her_configured = any(
                "ingatan" in line.split("#", 1)[0] for line in her_text.splitlines()
            )
    statuses.append(
        HarnessStatus(
            name="hermes",
            detected=her_det.detected,
            configured=her_configured,
            detail="config.yaml" if her_configured else "manual YAML setup",
            warnings=tuple(her_warnings),
        )
    )

    return statuses


def render_integrations_status(statuses: list[HarnessStatus]) -> str:
    lines: list[str] = []
    for item in statuses:
        det_label = "detected" if item.detected else "not detected"
        state = "ready" if item.configured else "pending"
        lines.append(f"{item.name:<12}  {state:<8}  ({det_label})  {item.detail}")
        for warning in item.warnings:
            lines.append(f"  warning: {warning}")
    return "\n".join(lines)


def one_line_integrations_summary(statuses: list[HarnessStatus]) -> str:
    active = [s.name for s in statuses if s.configured]
    detected_unconfigured = [s.name for s in statuses if s.detected and not s.configured]
    parts: list[str] = []
    if active:
        parts.append(f"configured: {', '.join(active)}")
    else:
        parts.append("configured: none")
    if detected_unconfigured:
        parts.append(f"detected unconfigured: {', '.join(detected_unconfigured)}")
    return "integrations: " + "; ".join(parts)
