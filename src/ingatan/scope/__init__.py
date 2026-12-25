"""Who is calling (business, agent), where the data lives, and what each caller may see."""

from __future__ import annotations

import contextlib
import json
import math
import os
import re
import sqlite3
import stat
import sys
import tempfile
import threading
import time
import urllib.parse
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from types import TracebackType
from typing import Any

from ingatan import db, timeutil
from ingatan.errors import ConfigError, IngatanError, ValidationError
from ingatan.filerefs import project_root
from ingatan.scope._net import (
    Deadline,
    RedirectRefused,
    build_opener,
    is_loopback_host,
    is_private_or_loopback_host,
)

if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover - exercised on Python 3.10 only
    import tomli as tomllib

__all__ = [
    "CONFIG_NAME",
    "DEFAULT_EPISODE_SHARE",
    "DEFAULT_HOOK_DEADLINE_MS",
    "DEFAULT_MAX_PINNED",
    "DEFAULT_RECALL_FUSION",
    "DEFAULT_RERANK_TIMEOUT_MS",
    "DEFAULT_TOKEN_BUDGET",
    "EMBED_PROVIDERS",
    "GLOBAL_NAME",
    "HOME_CONFIG_NAME",
    "LLM_PROVIDERS",
    "MAX_ACTR_ALPHA",
    "MAX_EMBED_THREADS",
    "MAX_EPISODE_SHARE",
    "MAX_HOOK_DEADLINE_MS",
    "MAX_RERANK_TIMEOUT_MS",
    "MAX_TOUCH_THROTTLE_SECONDS",
    "MIN_HOOK_DEADLINE_MS",
    "NAME_PATTERN",
    "PROJECT_EMBED_PROVIDERS",
    "PROJECT_LLM_PROVIDERS",
    "RECALL_FUSION_MODES",
    "RERANK_PROVIDERS",
    "VISIBLE_SQL",
    "VISIBLE_SQL_GLOBAL",
    "WINDOWS_DEVICE_NAMES",
    "Context",
    "Deadline",
    "EmbeddingConfig",
    "EpisodesConfig",
    "LlmConfig",
    "RedirectRefused",
    "Scope",
    "build_opener",
    "data_home",
    "db_path",
    "find_config",
    "find_fact",
    "is_loopback_host",
    "is_private_or_loopback_host",
    "load_embeddings",
    "load_home_config",
    "open_context",
    "open_context_with_retry",
    "parse_actr_alpha",
    "parse_bool",
    "parse_embeddings",
    "parse_env_timezone",
    "parse_episode_share",
    "parse_episodes_config",
    "parse_hook_deadline_ms",
    "parse_lexical_prf",
    "parse_llm",
    "parse_max_pinned",
    "parse_recall_fusion",
    "parse_token_budget",
    "parse_touch_throttle_seconds",
    "resolve_allowed_businesses",
    "resolve_episode_share",
    "resolve_episodes_config",
    "resolve_hook_opt_in",
    "resolve_max_pinned",
    "resolve_read_only",
    "resolve_recall_token_budget",
    "resolve_scope",
    "validate_agent",
    "validate_api_base",
    "validate_api_key_env",
    "validate_business",
    "visible_sql",
]

CONFIG_NAME = ".ingatan.toml"
HOME_CONFIG_NAME = "config.toml"
GLOBAL_NAME = "global"
# `\Z`, not `$`: `$` also matches before a trailing newline, so "tokoku\n" would pass.
NAME_PATTERN = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}\Z")
DEFAULT_TOKEN_BUDGET = 1000
DEFAULT_MAX_PINNED = 20
DEFAULT_MMR_LAMBDA = 0.78
DEFAULT_RECALL_FUSION = "rrf"
RECALL_FUSION_MODES = ("rrf", "interleave", "magnitude")
DEFAULT_RERANK_TIMEOUT_MS = 150
MAX_RERANK_TIMEOUT_MS = 10_000
MAX_TOUCH_THROTTLE_SECONDS = 3600.0
MAX_ACTR_ALPHA = 10.0
DEFAULT_HOOK_DEADLINE_MS = 1800
MIN_HOOK_DEADLINE_MS = 100
MAX_HOOK_DEADLINE_MS = 10_000
# `[brief] episode_share`: when facts fill the brief, the largest share of its budget given up
# (least used facts first) so that one pending episode, cut short, is still shown. 0 never
# gives up a fact for an episode.
DEFAULT_EPISODE_SHARE = 0.20
MAX_EPISODE_SHARE = 0.5
MAX_EMBED_THREADS = 64
EMBED_PROVIDERS = ("none", "local", "static", "ollama", "openai", "gemini")
RERANK_PROVIDERS = ("none", "local")
LLM_PROVIDERS = ("none", "ollama", "openai")
# What a project `.ingatan.toml` may choose. Every other provider sends text to a server, so
# only the user's own `<INGATAN_HOME>/config.toml` or the environment can switch it on.
PROJECT_EMBED_PROVIDERS = ("none", "local")
PROJECT_LLM_PROVIDERS = ("none",)
# A business name becomes `<name>.db`. On Windows these names are devices, not files, in
# every folder (with any extension on older versions), so they are refused everywhere.
WINDOWS_DEVICE_NAMES = frozenset(
    {"con", "prn", "aux", "nul"}
    | {f"com{digit}" for digit in range(10)}
    | {f"lpt{digit}" for digit in range(10)}
)

# WHERE clause for facts in the business file. Bind `:agent` to the caller's agent name.
VISIBLE_SQL = "(tier = 'business' OR (tier = 'agent' AND agent = :agent))"
# WHERE clause for the global file.
VISIBLE_SQL_GLOBAL = "tier = 'global'"


@dataclass(frozen=True)
class EmbeddingConfig:
    """Semantic search settings. The default is no embeddings at all: pure FTS5.

    `model_dir` is where the local provider keeps its model files (empty means
    `<INGATAN_HOME>/models`). With `defer`, `remember` saves a fact without waiting for the
    model and a background step of the server fills the vector in afterwards. With
    `shared`, the local model is held by one separate process that every server of the data
    folder asks for vectors, instead of one copy per server. The three
    similarity fields override the cut-offs calibrated for the model family; None keeps the
    calibrated value.
    """

    provider: str = "none"
    model: str = ""
    api_base: str = ""
    api_key_env: str = ""
    timeout: float = 15.0
    threads: int = 2
    idle_unload_seconds: int = 300
    model_dir: str = ""
    defer: bool = False
    shared: bool = False
    recall_floor: float | None = None
    conflict_similarity: float | None = None
    conflict_strict_similarity: float | None = None
    static_table: str = ""
    reranker: str = "none"
    reranker_model: str = ""
    reranker_model_dir: str = ""
    reranker_multilingual: bool = False
    reranker_timeout_ms: int = DEFAULT_RERANK_TIMEOUT_MS


@dataclass(frozen=True)
class LlmConfig:
    """The model behind the optional fact extraction (`ingatan extract`). Off by default.

    With `provider = "none"` no text is ever sent to a model. `ollama` is a model on this
    machine; `openai` is any OpenAI-compatible endpoint, named by `api_base`. There is no
    default model: the user chooses what reads their conversations.
    """

    provider: str = "none"
    model: str = ""
    api_base: str = ""
    api_key_env: str = ""
    timeout: float = 60.0


@dataclass(frozen=True)
class ConsolidateConfig:
    """Optional agent-driven consolidation pass settings (`[consolidate]`). Off by default."""

    enabled: bool = False
    min_new_facts: int = 30
    min_hours: int = 24
    auto_sleep: bool = False


@dataclass(frozen=True)
class EpisodesConfig:
    """Optional MCP episode capture settings (`[episodes]`). Off by default."""

    mcp_capture: bool = False


@dataclass(frozen=True)
class Scope:
    business: str
    agent: str
    home: Path
    token_budget: int = DEFAULT_TOKEN_BUDGET
    require_approval: bool = False
    embeddings: EmbeddingConfig = EmbeddingConfig()
    llm: LlmConfig = LlmConfig()
    episode_share: float = DEFAULT_EPISODE_SHARE
    read_only: bool = False
    max_pinned: int = DEFAULT_MAX_PINNED
    recall_token_budget: int | None = None
    timezone: str = ""
    feedback_enabled: bool = False
    consolidate: ConsolidateConfig = ConsolidateConfig()
    record_misses: bool = False
    inject_recall: bool = False
    directives: bool = True
    episodes: EpisodesConfig = EpisodesConfig()
    sync_rules_file: bool = False
    hook_deadline_ms: int = DEFAULT_HOOK_DEADLINE_MS
    mmr_lambda: float = DEFAULT_MMR_LAMBDA
    expand_neighbors: bool = True
    tool_receipts: bool = True
    subagent_brief: bool = True
    failure_recall: bool = True
    usage_reminder: bool = False
    file_recall: bool = False
    fusion: str = DEFAULT_RECALL_FUSION
    lexical_prf: bool = False
    touch_throttle_seconds: float = 0.0
    actr_alpha: float = 0.0
    # The folder of the project this session works in; "" when unknown (HTTP, no marker).
    project_dir: str = ""


def _warn(message: str) -> None:
    """Tell the user on stderr (never stdout: in stdio mode stdout carries the protocol)."""
    print(f"ingatan: warning: {message}", file=sys.stderr)


def _suggest_name(value: str) -> str | None:
    """A valid name close to `value` (`Toko A` -> `toko-a`), or None when there is none."""
    candidate = re.sub(r"[^a-z0-9_-]+", "-", value.strip().lower()).strip("-_")[:64]
    return candidate if candidate and NAME_PATTERN.fullmatch(candidate) else None


def _check_name(kind: str, value: object) -> str:
    if not isinstance(value, str) or not NAME_PATTERN.fullmatch(value):
        hint = _suggest_name(value) if isinstance(value, str) else None
        raise ConfigError(
            f"Invalid {kind} name {value!r}. Use 1 to 64 characters: lowercase letters, "
            "digits, '_' or '-', starting with a letter or digit."
            + (f" For example: {hint}" if hint and hint != value else "")
        )
    return value


def validate_business(name: object) -> str:
    """Return `name` if it is a valid business name, else raise `ConfigError`."""
    value = _check_name("business", name)
    if value == GLOBAL_NAME:
        raise ConfigError(f"'{GLOBAL_NAME}' is reserved and cannot be used as a business name.")
    if value in WINDOWS_DEVICE_NAMES:
        raise ConfigError(
            f"'{value}' cannot be used as a business name: on Windows it names a device, "
            "not a file. Choose another name."
        )
    return value


def validate_agent(name: object) -> str:
    """Return `name` if it is a valid agent name, else raise `ConfigError`."""
    return _check_name("agent", name)


def data_home(env: Mapping[str, str] | None = None) -> Path:
    """`$INGATAN_HOME` if set, else `~/.ingatan`."""
    source = os.environ if env is None else env
    configured = (source.get("INGATAN_HOME") or "").strip()
    if configured:
        return Path(configured).expanduser()
    return Path.home() / ".ingatan"


def db_path(home: Path, name: str) -> Path:
    """Database file for a business name, or for `"global"`."""
    if name != GLOBAL_NAME:
        validate_business(name)
    return home / f"{name}.db"


def find_config(start: Path | None = None) -> Path | None:
    """The nearest `.ingatan.toml` in `start` (default: current folder) or a parent.

    A linked git worktree without a file of its own (the file is not committed) uses the one
    of its main checkout, before any folder further up that belongs to something else.
    """
    folder = (start if start is not None else Path.cwd()).resolve()
    for candidate in (folder, *folder.parents):
        path = candidate / CONFIG_NAME
        if path.is_file():
            return path
        main = _main_checkout(candidate)
        if main is not None and (main / CONFIG_NAME).is_file():
            return main / CONFIG_NAME
    return None


def _main_checkout(folder: Path) -> Path | None:
    """The main checkout that `folder` is a linked git worktree of, or None.

    Read from git's own files, without starting git. The `.git` file of a folder is as
    untrusted as the folder: an unpacked archive can name any repository of the user. So the
    repository must name the folder too, in `worktrees/<name>/gitdir`, which only somebody
    who can write to that repository can arrange.
    """

    def pointer(file: Path) -> str:
        with file.open("rb") as handle:
            return handle.read(4096).decode("utf-8").strip()

    link = folder / ".git"
    try:
        if not stat.S_ISREG(link.lstat().st_mode):
            return None  # a main checkout has a folder here
        target = pointer(link)
        if not target.startswith("gitdir:"):
            return None
        git_dir = (folder / target.removeprefix("gitdir:").strip()).resolve(strict=True)
        common = git_dir.parent.parent
        if git_dir.parent.name != "worktrees" or common.name != ".git":
            return None  # a submodule, or a worktree of a bare repository
        if (git_dir / pointer(git_dir / "gitdir")).resolve() != link.resolve():
            return None
        if (git_dir / pointer(git_dir / "commondir")).resolve() != common:
            return None
    except (OSError, ValueError, RuntimeError):
        return None
    return common.parent


# A project file is untrusted, and `tomllib` takes time that grows with the square of the
# length of a dotted key: 80 KB of `a.a.a...` kept a server from starting for minutes.
MAX_PROJECT_CONFIG_BYTES = 32 * 1024
MAX_HOME_CONFIG_BYTES = 1024 * 1024


def _read_config(path: Path, max_bytes: int = MAX_PROJECT_CONFIG_BYTES) -> dict[str, Any]:
    try:
        with path.open("rb") as handle:
            raw = handle.read(max_bytes + 1)
    except OSError as exc:
        raise ConfigError(f"Cannot read {path}: {exc}") from exc
    if len(raw) > max_bytes:
        raise ConfigError(f"{path} is too large for a configuration file (over {max_bytes} bytes).")
    try:
        return tomllib.loads(raw.decode("utf-8"))
    except RecursionError as exc:
        raise ConfigError(f"{path} is not valid TOML: nested too deeply") from exc
    except ValueError as exc:  # also text that is not UTF-8 and a number of too many digits
        raise ConfigError(f"{path} is not valid TOML: {exc}") from exc


def load_home_config(home: Path) -> dict[str, Any]:
    """Read `<home>/config.toml` if present, else an empty dict."""
    path = home / HOME_CONFIG_NAME
    if not path.is_file():
        return {}
    return _read_config(path, MAX_HOME_CONFIG_BYTES)


def parse_bool(value: object, *, label: str) -> bool:
    """Parse a boolean from TOML or an environment variable string."""
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        cleaned = value.strip().casefold()
        if cleaned in ("1", "true", "yes", "on"):
            return True
        if cleaned in ("0", "false", "no", "off"):
            return False
    raise ConfigError(f"{label} must be true or false (got {value!r}).")


def parse_token_budget(config: Mapping[str, Any], origin: str) -> int | None:
    """`[brief] token_budget` of one config file, or None when unset."""
    brief_section = config.get("brief")
    if isinstance(brief_section, dict) and "token_budget" in brief_section:
        raw = brief_section["token_budget"]  # pyright: ignore[reportUnknownVariableType]
        if isinstance(raw, bool) or not isinstance(raw, int) or raw <= 0:
            raise ConfigError(f"[brief] token_budget in {origin} must be a positive integer.")
        return raw
    return None


_parse_budget = parse_token_budget


def _parse_inject_recall(
    source: Mapping[str, str],
    project_cfg: Mapping[str, Any],
    project_origin: str,
    home_cfg: Mapping[str, Any],
    home_origin: str,
) -> bool:
    """`[hooks] inject_recall` (F15): opt-in, trusted home config / env only.

    A project `.ingatan.toml` travels with a repository and must not turn per-prompt
    injection on by itself (though it may disable it for that project).
    """
    raw_env = (source.get("INGATAN_INJECT_RECALL") or "").strip()
    if raw_env:
        return parse_bool(raw_env, label="INGATAN_INJECT_RECALL")
    home_sec = home_cfg.get("hooks")
    home_on = (
        parse_bool(home_sec["inject_recall"], label=f"[hooks] inject_recall in {home_origin}")
        if isinstance(home_sec, dict) and "inject_recall" in home_sec
        else False
    )
    if not home_on:
        return False
    proj_sec = project_cfg.get("hooks")
    if isinstance(proj_sec, dict) and "inject_recall" in proj_sec:
        return parse_bool(
            proj_sec["inject_recall"], label=f"[hooks] inject_recall in {project_origin}"
        )
    return True


def _parse_directives(
    source: Mapping[str, str],
    project_cfg: Mapping[str, Any],
    project_origin: str,
    home_cfg: Mapping[str, Any],
    home_origin: str,
) -> bool:
    """`[hooks] directives`: save an explicit chat memory instruction as a fact. On by default.

    Resolved like `inject_recall`: `INGATAN_HOOK_DIRECTIVES`, else the trusted home config.
    A project `.ingatan.toml` may turn it off for that project, but cannot turn it back on
    when the home config turned it off.
    """
    raw_env = (source.get("INGATAN_HOOK_DIRECTIVES") or "").strip()
    if raw_env:
        return parse_bool(raw_env, label="INGATAN_HOOK_DIRECTIVES")
    home_sec = home_cfg.get("hooks")
    home_on = (
        parse_bool(home_sec["directives"], label=f"[hooks] directives in {home_origin}")
        if isinstance(home_sec, dict) and "directives" in home_sec
        else True
    )
    if not home_on:
        return False
    proj_sec = project_cfg.get("hooks")
    if isinstance(proj_sec, dict) and "directives" in proj_sec:
        return parse_bool(proj_sec["directives"], label=f"[hooks] directives in {project_origin}")
    return True


def _parse_tool_receipts(
    source: Mapping[str, str],
    project_cfg: Mapping[str, Any],
    project_origin: str,
    home_cfg: Mapping[str, Any],
    home_origin: str,
) -> bool:
    """`[hooks] tool_receipts`: capture verified tool receipts in `PostToolUse`. On by default.

    Resolved like `directives`: `INGATAN_TOOL_RECEIPTS`, else `<home>/config.toml`, with
    `.ingatan.toml` able to disable it for that project.
    """
    raw_env = (source.get("INGATAN_TOOL_RECEIPTS") or "").strip()
    if raw_env:
        return parse_bool(raw_env, label="INGATAN_TOOL_RECEIPTS")
    home_sec = home_cfg.get("hooks")
    home_on = (
        parse_bool(home_sec["tool_receipts"], label=f"[hooks] tool_receipts in {home_origin}")
        if isinstance(home_sec, dict) and "tool_receipts" in home_sec
        else True
    )
    if not home_on:
        return False
    proj_sec = project_cfg.get("hooks")
    if isinstance(proj_sec, dict) and "tool_receipts" in proj_sec:
        return parse_bool(
            proj_sec["tool_receipts"], label=f"[hooks] tool_receipts in {project_origin}"
        )
    return True


def _parse_hook_switch(
    key: str,
    env_name: str,
    source: Mapping[str, str],
    project_cfg: Mapping[str, Any],
    project_origin: str,
    home_cfg: Mapping[str, Any],
    home_origin: str,
) -> bool:
    """An on-by-default `[hooks]` switch, resolved like `directives`: the env variable, else
    the trusted home config; a project `.ingatan.toml` can only turn it off."""
    raw_env = (source.get(env_name) or "").strip()
    if raw_env:
        return parse_bool(raw_env, label=env_name)
    for cfg, origin in ((home_cfg, home_origin), (project_cfg, project_origin)):
        section = cfg.get("hooks")
        if (
            isinstance(section, dict)
            and key in section
            and not parse_bool(section[key], label=f"[hooks] {key} in {origin}")
        ):
            return False
    return True


def _parse_hook_opt_in(
    key: str,
    env_name: str,
    source: Mapping[str, str],
    project_cfg: Mapping[str, Any],
    project_origin: str,
    home_cfg: Mapping[str, Any],
    home_origin: str,
) -> bool:
    """An off-by-default `[hooks]` switch, resolved like `inject_recall`: the env variable,
    else the trusted home config; a project `.ingatan.toml` can only turn it off."""
    raw_env = (source.get(env_name) or "").strip()
    if raw_env:
        return parse_bool(raw_env, label=env_name)
    home_sec = home_cfg.get("hooks")
    if not (
        isinstance(home_sec, dict)
        and key in home_sec
        and parse_bool(home_sec[key], label=f"[hooks] {key} in {home_origin}")
    ):
        return False
    proj_sec = project_cfg.get("hooks")
    if isinstance(proj_sec, dict) and key in proj_sec:
        return parse_bool(proj_sec[key], label=f"[hooks] {key} in {project_origin}")
    return True


def resolve_hook_opt_in(key: str, env: Mapping[str, str] | None = None) -> bool:
    """Whether the user turned the off-by-default `[hooks] <key>` on (`INGATAN_<KEY>` or the
    home config). For installers, which run for no particular project. A configuration that
    cannot be read leaves it off (`ingatan doctor` reports the file itself)."""
    source = os.environ if env is None else env
    try:
        home = data_home(source)
        return _parse_hook_opt_in(
            key,
            f"INGATAN_{key.upper()}",
            source,
            {},
            CONFIG_NAME,
            load_home_config(home),
            str(home / HOME_CONFIG_NAME),
        )
    except (ConfigError, OSError):
        return False


def parse_hook_deadline_ms(value: object, default: int = DEFAULT_HOOK_DEADLINE_MS) -> int:
    """Parse a positive integer hook deadline in ms, clamped to [100, 10000].

    Invalid, non-integer, empty, zero, or negative values return `default` (never minimum 100).
    """
    if value is None or isinstance(value, bool):
        return default
    if isinstance(value, int):
        parsed = value
    elif isinstance(value, str):
        cleaned = value.strip()
        if not cleaned:
            return default
        try:
            parsed = int(cleaned)
        except ValueError:
            return default
    else:
        return default
    if parsed <= 0:
        return default
    return max(MIN_HOOK_DEADLINE_MS, min(MAX_HOOK_DEADLINE_MS, parsed))


def _parse_hook_deadline_ms(
    source: Mapping[str, str],
    project_cfg: Mapping[str, Any],
    home_cfg: Mapping[str, Any],
) -> int:
    """Resolve `[hooks] deadline_ms` from env, project `.ingatan.toml`, or `<home>/config.toml`."""
    base = DEFAULT_HOOK_DEADLINE_MS
    home_sec = home_cfg.get("hooks")
    if isinstance(home_sec, dict) and "deadline_ms" in home_sec:
        base = parse_hook_deadline_ms(home_sec["deadline_ms"], default=base)
    proj_sec = project_cfg.get("hooks")
    if isinstance(proj_sec, dict) and "deadline_ms" in proj_sec:
        base = parse_hook_deadline_ms(proj_sec["deadline_ms"], default=base)
    raw_env = source.get("INGATAN_HOOK_DEADLINE_MS")
    if raw_env is not None:
        return parse_hook_deadline_ms(raw_env, default=base)
    return base


def parse_episodes_config(
    source: Mapping[str, str],
    project_cfg: Mapping[str, Any],
    project_origin: str,
    home_cfg: Mapping[str, Any],
    home_origin: str,
) -> EpisodesConfig:
    """Resolve `[episodes] mcp_capture`: `INGATAN_MCP_CAPTURE`, else home config.

    Off by default to keep the default eight-tool MCP schema budget intact. A project
    `.ingatan.toml` may disable `mcp_capture`, never enable what home config kept off.
    """
    raw_env = (source.get("INGATAN_MCP_CAPTURE") or "").strip()
    if raw_env:
        return EpisodesConfig(mcp_capture=parse_bool(raw_env, label="INGATAN_MCP_CAPTURE"))
    home_sec = home_cfg.get("episodes")
    home_on = (
        parse_bool(home_sec["mcp_capture"], label=f"[episodes] mcp_capture in {home_origin}")
        if isinstance(home_sec, dict) and "mcp_capture" in home_sec
        else False
    )
    proj_sec = project_cfg.get("episodes")
    if isinstance(proj_sec, dict) and "mcp_capture" in proj_sec:
        proj_on = parse_bool(
            proj_sec["mcp_capture"], label=f"[episodes] mcp_capture in {project_origin}"
        )
        if not proj_on:
            return EpisodesConfig(mcp_capture=False)
        if not home_on:
            _warn(
                f"[episodes] mcp_capture = true in {project_origin} is ignored because "
                f"{home_origin} does not enable it."
            )
            return EpisodesConfig(mcp_capture=False)
    return EpisodesConfig(mcp_capture=home_on)


def _parse_sync_rules_file(
    source: Mapping[str, str],
    project_cfg: Mapping[str, Any],
    project_origin: str,
    home_cfg: Mapping[str, Any],
    home_origin: str,
) -> bool:
    """Resolve `[brief] sync_rules_file`: `INGATAN_SYNC_RULES_FILE`, else home config.

    Off by default. A project `.ingatan.toml` may disable it for that project, but cannot
    enable it when `<INGATAN_HOME>/config.toml` leaves it off.
    """
    raw_env = (source.get("INGATAN_SYNC_RULES_FILE") or "").strip()
    if raw_env:
        return parse_bool(raw_env, label="INGATAN_SYNC_RULES_FILE")
    home_sec = home_cfg.get("brief")
    home_on = (
        parse_bool(home_sec["sync_rules_file"], label=f"[brief] sync_rules_file in {home_origin}")
        if isinstance(home_sec, dict) and "sync_rules_file" in home_sec
        else False
    )
    proj_sec = project_cfg.get("brief")
    if isinstance(proj_sec, dict) and "sync_rules_file" in proj_sec:
        proj_on = parse_bool(
            proj_sec["sync_rules_file"], label=f"[brief] sync_rules_file in {project_origin}"
        )
        if not proj_on:
            return False
        if not home_on:
            _warn(
                f"[brief] sync_rules_file = true in {project_origin} is ignored because "
                f"{home_origin} does not enable it."
            )
            return False
    return home_on


def resolve_episodes_config(
    start: Path | None = None, env: Mapping[str, str] | None = None
) -> EpisodesConfig:
    """`[episodes]` as `resolve_scope` resolves it (default disabled)."""
    source = os.environ if env is None else env
    home = data_home(source)
    config_file = find_config(start)
    config = _read_config(config_file) if config_file is not None else {}
    return parse_episodes_config(
        source,
        config,
        str(config_file) if config_file is not None else CONFIG_NAME,
        load_home_config(home),
        str(home / HOME_CONFIG_NAME),
    )


def parse_record_misses(config: Mapping[str, Any], origin: str) -> bool | None:
    """`[stats] record_misses` of one config file, or None when unset."""
    sec = config.get("stats")
    if isinstance(sec, dict) and "record_misses" in sec:
        return parse_bool(sec["record_misses"], label=f"[stats] record_misses in {origin}")
    return None


def resolve_record_misses(start: Path | None = None, env: Mapping[str, str] | None = None) -> bool:
    """`[stats] record_misses` as `resolve_scope` resolves it (default False)."""
    source = os.environ if env is None else env
    raw_env = (source.get("INGATAN_RECORD_MISSES") or "").strip()
    if raw_env:
        return parse_bool(raw_env, label="INGATAN_RECORD_MISSES")
    home = data_home(source)
    config_file = find_config(start)
    config = _read_config(config_file) if config_file is not None else {}
    found = parse_record_misses(
        config, str(config_file) if config_file is not None else CONFIG_NAME
    )
    if found is not None:
        return found
    home_val = parse_record_misses(load_home_config(home), str(home / HOME_CONFIG_NAME))
    return bool(home_val) if home_val is not None else False


def parse_consolidate(config: Mapping[str, Any], origin: str) -> ConsolidateConfig | None:
    """`[consolidate]` section of one config file, or None when absent."""
    sec = config.get("consolidate")
    if not isinstance(sec, dict):
        return None
    enabled = (
        parse_bool(sec["enabled"], label=f"[consolidate] enabled in {origin}")
        if "enabled" in sec
        else False
    )
    min_new_facts = 30
    if "min_new_facts" in sec:
        raw_n = sec["min_new_facts"]  # pyright: ignore[reportUnknownVariableType]
        if isinstance(raw_n, bool) or not isinstance(raw_n, int) or raw_n < 0:
            raise ConfigError(
                f"[consolidate] min_new_facts in {origin} must be a non-negative integer."
            )
        min_new_facts = raw_n
    min_hours = 24
    if "min_hours" in sec:
        raw_h = sec["min_hours"]  # pyright: ignore[reportUnknownVariableType]
        if isinstance(raw_h, bool) or not isinstance(raw_h, int) or raw_h < 0:
            raise ConfigError(
                f"[consolidate] min_hours in {origin} must be a non-negative integer."
            )
        min_hours = raw_h
    auto_sleep = (
        parse_bool(sec["auto_sleep"], label=f"[consolidate] auto_sleep in {origin}")
        if "auto_sleep" in sec
        else False
    )
    return ConsolidateConfig(
        enabled=enabled, min_new_facts=min_new_facts, min_hours=min_hours, auto_sleep=auto_sleep
    )


def _parse_auto_sleep(
    source: Mapping[str, str],
    project_cfg: Mapping[str, Any],
    project_origin: str,
    home_cfg: Mapping[str, Any],
    home_origin: str,
) -> bool:
    """Resolve `[consolidate] auto_sleep`: `INGATAN_AUTO_SLEEP`, else `<home>/config.toml`.

    Opt-in (`False` by default). A project `.ingatan.toml` may disable it for that project,
    but cannot enable background sleep spawning when `<home>/config.toml` leaves it off.
    """
    raw_env = (source.get("INGATAN_AUTO_SLEEP") or "").strip()
    if raw_env:
        return parse_bool(raw_env, label="INGATAN_AUTO_SLEEP")
    home_sec = home_cfg.get("consolidate")
    home_on = (
        parse_bool(home_sec["auto_sleep"], label=f"[consolidate] auto_sleep in {home_origin}")
        if isinstance(home_sec, dict) and "auto_sleep" in home_sec
        else False
    )
    proj_sec = project_cfg.get("consolidate")
    if isinstance(proj_sec, dict) and "auto_sleep" in proj_sec:
        proj_on = parse_bool(
            proj_sec["auto_sleep"], label=f"[consolidate] auto_sleep in {project_origin}"
        )
        if not proj_on:
            return False
        if not home_on:
            _warn(
                f"[consolidate] auto_sleep = true in {project_origin} is ignored because "
                f"{home_origin} does not enable it."
            )
            return False
    return home_on


def resolve_consolidate(
    start: Path | None = None, env: Mapping[str, str] | None = None
) -> ConsolidateConfig:
    """`[consolidate]` as `resolve_scope` resolves it (default disabled)."""
    source = os.environ if env is None else env
    home = data_home(source)
    config_file = find_config(start)
    config = _read_config(config_file) if config_file is not None else {}
    proj_origin = str(config_file) if config_file is not None else CONFIG_NAME
    home_cfg = load_home_config(home)
    home_origin = str(home / HOME_CONFIG_NAME)
    cfg = parse_consolidate(config, proj_origin) or parse_consolidate(home_cfg, home_origin)
    base = cfg if cfg is not None else ConsolidateConfig()
    raw_env = (source.get("INGATAN_CONSOLIDATE_ENABLED") or "").strip()
    enabled = parse_bool(raw_env, label="INGATAN_CONSOLIDATE_ENABLED") if raw_env else base.enabled
    auto_sleep = _parse_auto_sleep(source, config, proj_origin, home_cfg, home_origin)
    return ConsolidateConfig(
        enabled=enabled,
        min_new_facts=base.min_new_facts,
        min_hours=base.min_hours,
        auto_sleep=auto_sleep,
    )


def parse_feedback_enabled(config: Mapping[str, Any], origin: str) -> bool | None:
    """`[feedback] enabled` of one config file, or None when unset."""
    sec = config.get("feedback")
    if isinstance(sec, dict) and "enabled" in sec:
        return parse_bool(sec["enabled"], label=f"[feedback] enabled in {origin}")
    return None


def resolve_feedback_enabled(
    start: Path | None = None, env: Mapping[str, str] | None = None
) -> bool:
    """`[feedback] enabled` as `resolve_scope` resolves it (default False)."""
    source = os.environ if env is None else env
    raw_env = (source.get("INGATAN_FEEDBACK_ENABLED") or "").strip()
    if raw_env:
        return parse_bool(raw_env, label="INGATAN_FEEDBACK_ENABLED")
    home = data_home(source)
    config_file = find_config(start)
    config = _read_config(config_file) if config_file is not None else {}
    found = parse_feedback_enabled(
        config, str(config_file) if config_file is not None else CONFIG_NAME
    )
    if found is not None:
        return found
    home_val = parse_feedback_enabled(load_home_config(home), str(home / HOME_CONFIG_NAME))
    return bool(home_val) if home_val is not None else False


def parse_timezone(config: Mapping[str, Any], origin: str) -> str | None:
    """`[time] timezone` of one config file, validated against `timeutil.resolve_timezone`."""
    sec = config.get("time")
    if isinstance(sec, dict) and "timezone" in sec:
        raw = sec["timezone"]  # pyright: ignore[reportUnknownVariableType]
        if not isinstance(raw, str) or not raw.strip():
            raise ConfigError(f"[time] timezone in {origin} must be a non-empty timezone name.")
        value = raw.strip()
        try:
            timeutil.resolve_timezone(value)
        except IngatanError as exc:
            raise ConfigError(f"[time] timezone in {origin}: {exc.message}") from exc
        return value
    return None


def parse_env_timezone(source: Mapping[str, str]) -> str:
    """`INGATAN_TIMEZONE`, validated, or `""` when it is not set."""
    raw_env = (source.get("INGATAN_TIMEZONE") or "").strip()
    if raw_env:
        try:
            timeutil.resolve_timezone(raw_env)
        except IngatanError as exc:
            raise ConfigError(f"INGATAN_TIMEZONE: {exc.message}") from exc
    return raw_env


_env_timezone = parse_env_timezone


def resolve_timezone_name(start: Path | None = None, env: Mapping[str, str] | None = None) -> str:
    """`[time] timezone` as `resolve_scope` resolves it, or `""` (machine local)."""
    source = os.environ if env is None else env
    raw_env = _env_timezone(source)
    if raw_env:
        return raw_env
    home = data_home(source)
    config_file = find_config(start)
    config = _read_config(config_file) if config_file is not None else {}
    found = parse_timezone(config, str(config_file) if config_file is not None else CONFIG_NAME)
    if found is None:
        found = parse_timezone(load_home_config(home), str(home / HOME_CONFIG_NAME))
    return found or ""


def parse_recall_token_budget(config: Mapping[str, Any], origin: str) -> int | None:
    """`[recall] token_budget` of one config file, or None when unset."""
    sec = config.get("recall")
    if isinstance(sec, dict) and "token_budget" in sec:
        raw = sec["token_budget"]  # pyright: ignore[reportUnknownVariableType]
        if isinstance(raw, bool) or not isinstance(raw, int) or raw <= 0:
            raise ConfigError(f"[recall] token_budget in {origin} must be a positive integer.")
        return raw
    return None


def parse_mmr_lambda(config: Mapping[str, Any], origin: str) -> float | None:
    """`[recall] mmr_lambda` of one config file (clamped to `[0.0, 1.0]`), or None when unset."""
    sec = config.get("recall")
    if isinstance(sec, dict) and "mmr_lambda" in sec:
        raw = sec["mmr_lambda"]  # pyright: ignore[reportUnknownVariableType]
        if (
            isinstance(raw, bool)
            or not isinstance(raw, (int, float))
            or not math.isfinite(float(raw))
        ):
            raise ConfigError(f"[recall] mmr_lambda in {origin} must be a finite number.")
        return max(0.0, min(1.0, float(raw)))
    return None


def parse_expand_neighbors(config: Mapping[str, Any], origin: str) -> bool | None:
    """`[recall] expand_neighbors` of one config file, or None when unset."""
    sec = config.get("recall")
    if isinstance(sec, dict) and "expand_neighbors" in sec:
        return parse_bool(
            sec["expand_neighbors"],
            label=f"[recall] expand_neighbors in {origin}",
        )
    return None


def parse_recall_fusion(config: Mapping[str, Any], origin: str) -> str | None:
    """`[recall] fusion` (`rrf` | `interleave` | `magnitude`), or None when unset."""
    sec = config.get("recall")
    if isinstance(sec, dict) and "fusion" in sec:
        raw = sec["fusion"]  # pyright: ignore[reportUnknownVariableType]
        if not isinstance(raw, str):
            raise ConfigError(
                f"[recall] fusion in {origin} must be one of: {', '.join(RECALL_FUSION_MODES)}."
            )
        cleaned = raw.strip().casefold()
        if cleaned not in RECALL_FUSION_MODES:
            raise ConfigError(
                f"[recall] fusion in {origin} must be one of: "
                f"{', '.join(RECALL_FUSION_MODES)} (got {raw!r})."
            )
        return cleaned
    return None


def parse_lexical_prf(config: Mapping[str, Any], origin: str) -> bool | None:
    """`[recall] lexical_prf` of one config file, or None when unset."""
    sec = config.get("recall")
    if isinstance(sec, dict) and "lexical_prf" in sec:
        return parse_bool(sec["lexical_prf"], label=f"[recall] lexical_prf in {origin}")
    return None


def parse_touch_throttle_seconds(config: Mapping[str, Any], origin: str) -> float | None:
    """`[recall] touch_throttle_seconds` (finite float in `[0.0, 3600.0]`), or None when unset."""
    sec = config.get("recall")
    if isinstance(sec, dict) and "touch_throttle_seconds" in sec:
        raw = sec["touch_throttle_seconds"]  # pyright: ignore[reportUnknownVariableType]
        if (
            isinstance(raw, bool)
            or not isinstance(raw, (int, float))
            or not math.isfinite(float(raw))
            or float(raw) < 0.0
            or float(raw) > MAX_TOUCH_THROTTLE_SECONDS
        ):
            raise ConfigError(
                f"[recall] touch_throttle_seconds in {origin} must be a finite number "
                f"between 0 and {MAX_TOUCH_THROTTLE_SECONDS:g}."
            )
        return float(raw)
    return None


def _resolve_touch_throttle_seconds(
    project_cfg: Mapping[str, Any],
    project_origin: str,
    home_cfg: Mapping[str, Any],
    home_origin: str,
) -> float:
    home_tt = parse_touch_throttle_seconds(home_cfg, home_origin)
    chosen = 0.0 if home_tt is None else home_tt
    proj_sec = project_cfg.get("recall")
    if isinstance(proj_sec, dict) and "touch_throttle_seconds" in proj_sec:
        proj_tt = parse_touch_throttle_seconds(project_cfg, project_origin)
        if proj_tt is not None and proj_tt != chosen:
            _warn(
                f"[recall] touch_throttle_seconds in {project_origin} is ignored: usage-write "
                f"throttling is set only in {home_origin}, so a repository cannot disable "
                "recall usage tracking."
            )
    return chosen


def parse_actr_alpha(config: Mapping[str, Any], origin: str) -> float | None:
    """`[brief] actr_alpha` (finite float in `[0.0, 10.0]`), or None when unset."""
    sec = config.get("brief")
    if isinstance(sec, dict) and "actr_alpha" in sec:
        raw = sec["actr_alpha"]  # pyright: ignore[reportUnknownVariableType]
        if (
            isinstance(raw, bool)
            or not isinstance(raw, (int, float))
            or not math.isfinite(float(raw))
            or float(raw) < 0.0
            or float(raw) > MAX_ACTR_ALPHA
        ):
            raise ConfigError(
                f"[brief] actr_alpha in {origin} must be a finite number "
                f"between 0 and {MAX_ACTR_ALPHA:g}."
            )
        return float(raw)
    return None


_parse_recall_budget = parse_recall_token_budget


def resolve_recall_token_budget(
    start: Path | None = None, env: Mapping[str, str] | None = None
) -> int | None:
    """`[recall] token_budget` as `resolve_scope` resolves it, or None when unset."""
    source = os.environ if env is None else env
    home = data_home(source)
    config_file = find_config(start)
    config = _read_config(config_file) if config_file is not None else {}
    found = _parse_recall_budget(
        config, str(config_file) if config_file is not None else CONFIG_NAME
    )
    if found is None:
        found = _parse_recall_budget(load_home_config(home), str(home / HOME_CONFIG_NAME))
    return found


def parse_max_pinned(config: Mapping[str, Any], origin: str) -> int | None:
    """`[brief] max_pinned` of one config file, or None when unset (non-negative int)."""
    brief_section = config.get("brief")
    if not isinstance(brief_section, dict) or "max_pinned" not in brief_section:
        return None
    raw = brief_section["max_pinned"]  # pyright: ignore[reportUnknownVariableType]
    if isinstance(raw, bool) or not isinstance(raw, int) or raw < 0:
        raise ConfigError(f"[brief] max_pinned in {origin} must be an integer >= 0 (got {raw!r}).")
    return raw


def _pick_max_pinned(
    project_cfg: Mapping[str, Any],
    project_origin: str,
    home_cfg: Mapping[str, Any],
    home_origin: str,
) -> int:
    val = parse_max_pinned(project_cfg, project_origin)
    if val is None:
        val = parse_max_pinned(home_cfg, home_origin)
    return DEFAULT_MAX_PINNED if val is None else val


def resolve_max_pinned(start: Path | None = None, env: Mapping[str, str] | None = None) -> int:
    """`[brief] max_pinned` as `resolve_scope` resolves it."""
    source = os.environ if env is None else env
    home = data_home(source)
    config_file = find_config(start)
    config = _read_config(config_file) if config_file is not None else {}
    return _pick_max_pinned(
        config,
        str(config_file) if config_file is not None else CONFIG_NAME,
        load_home_config(home),
        str(home / HOME_CONFIG_NAME),
    )


def parse_episode_share(config: Mapping[str, Any], origin: str) -> float | None:
    """`[brief] episode_share` of one config file, or None when the file does not set it.

    A number from 0 to `MAX_EPISODE_SHARE`. It only moves room inside the brief, so a
    project file may set it like `token_budget`.
    """
    brief_section = config.get("brief")
    if not isinstance(brief_section, dict) or "episode_share" not in brief_section:
        return None
    raw = brief_section["episode_share"]  # pyright: ignore[reportUnknownVariableType]
    if (
        isinstance(raw, bool)
        or not isinstance(raw, (int, float))
        or not 0 <= raw <= MAX_EPISODE_SHARE
    ):
        raise ConfigError(
            f"[brief] episode_share in {origin} must be a number from 0 to "
            f"{MAX_EPISODE_SHARE:g} (got {raw!r})."
        )
    return float(raw)


def _pick_episode_share(
    project_cfg: Mapping[str, Any],
    project_origin: str,
    home_cfg: Mapping[str, Any],
    home_origin: str,
) -> float:
    share = parse_episode_share(project_cfg, project_origin)
    if share is None:
        share = parse_episode_share(home_cfg, home_origin)
    return DEFAULT_EPISODE_SHARE if share is None else share


def resolve_episode_share(start: Path | None = None, env: Mapping[str, str] | None = None) -> float:
    """`[brief] episode_share` as `resolve_scope` resolves it: `.ingatan.toml`, else
    `<INGATAN_HOME>/config.toml`, else the default. For callers that build a `Scope` by hand
    (the multi-business server)."""
    source = os.environ if env is None else env
    home = data_home(source)
    config_file = find_config(start)
    config = _read_config(config_file) if config_file is not None else {}
    return _pick_episode_share(
        config,
        str(config_file) if config_file is not None else CONFIG_NAME,
        load_home_config(home),
        str(home / HOME_CONFIG_NAME),
    )


def _parse_read_only(
    source: Mapping[str, str],
    project_cfg: Mapping[str, Any],
    project_origin: str,
    home_cfg: Mapping[str, Any],
    home_origin: str,
) -> bool:
    """Resolve read-only mode: `INGATAN_READ_ONLY`, else `[server] read_only`.

    Like `require_approval`, a project file may turn read-only on, but cannot turn off
    `read_only = true` set in `<INGATAN_HOME>/config.toml`.
    """
    raw_env = (source.get("INGATAN_READ_ONLY") or "").strip()
    if raw_env:
        return parse_bool(raw_env, label="INGATAN_READ_ONLY")
    home_server = _section(home_cfg, "server")
    proj_server = _section(project_cfg, "server")
    from_home = (
        parse_bool(home_server["read_only"], label=f"[server] read_only in {home_origin}")
        if "read_only" in home_server
        else False
    )
    if "read_only" in proj_server:
        from_project = parse_bool(
            proj_server["read_only"], label=f"[server] read_only in {project_origin}"
        )
        if from_project or not from_home:
            return from_project
        _warn(
            f"[server] read_only = false in {project_origin} is ignored because {home_origin} "
            "sets read_only = true. A project file can only tighten read-only mode."
        )
    return from_home


def resolve_read_only(start: Path | None = None, env: Mapping[str, str] | None = None) -> bool:
    """`[server] read_only` / `INGATAN_READ_ONLY` as `resolve_scope` resolves it."""
    source = os.environ if env is None else env
    home = data_home(source)
    config_file = find_config(start)
    config = _read_config(config_file) if config_file is not None else {}
    return _parse_read_only(
        source,
        config,
        str(config_file) if config_file is not None else CONFIG_NAME,
        load_home_config(home),
        str(home / HOME_CONFIG_NAME),
    )


def _parse_approval(
    source: Mapping[str, str],
    project_cfg: Mapping[str, Any],
    project_origin: str,
    home_cfg: Mapping[str, Any],
    home_origin: str,
) -> bool:
    """Environment, else the project file, else the home config, else off.

    The approval queue is the user's brake on agents, and an agent can usually write the
    project file. So `.ingatan.toml` can turn approval on, but `require_approval = false`
    there does not turn off what `<INGATAN_HOME>/config.toml` turned on (a warning says so).
    """
    raw_env = (source.get("INGATAN_REQUIRE_APPROVAL") or "").strip()
    if raw_env:
        return parse_bool(raw_env, label="INGATAN_REQUIRE_APPROVAL")
    from_home = (
        parse_bool(home_cfg["require_approval"], label=f"require_approval in {home_origin}")
        if "require_approval" in home_cfg
        else False
    )
    if "require_approval" in project_cfg:
        from_project = parse_bool(
            project_cfg["require_approval"], label=f"require_approval in {project_origin}"
        )
        if from_project or not from_home:
            return from_project
        _warn(
            f"require_approval = false in {project_origin} is ignored because {home_origin} "
            "turns approval on. A project file can only turn approval on. To turn it off, "
            f"set require_approval = false in {home_origin} or INGATAN_REQUIRE_APPROVAL=0."
        )
    return from_home


def validate_api_base(
    value: str,
    *,
    section: str = "embeddings",
    env_name: str = "INGATAN_EMBED_API_BASE",
) -> str:
    """Validate a remote `api_base` URL for `[embeddings]` or `[llm]`.

    Only `https` is allowed, except `http` to a loopback/private address
    (for a local Ollama server). Credentials in the URL are refused, so a key
    can never be smuggled inside the base URL.
    """
    text = value.strip()
    if not text:
        return ""
    parsed = urllib.parse.urlparse(text)
    if parsed.username is not None or parsed.password is not None:
        raise ConfigError(f"[{section}] api_base must not contain credentials.")
    if not parsed.hostname:
        raise ConfigError(f"[{section}] api_base must be an absolute http(s) URL.")
    try:
        _ = parsed.port
    except ValueError as exc:
        raise ConfigError(f"[{section}] api_base has an invalid port: {value!r}.") from exc
    host = parsed.hostname.casefold()
    is_loopback = is_private_or_loopback_host(host)
    if parsed.scheme == "https":
        return text
    if parsed.scheme == "http" and is_loopback:
        return text
    raise ConfigError(
        f"[{section}] api_base must use https, except http to a loopback or "
        f"private address (local Ollama). Got {value!r}. "
        f"Set it in <INGATAN_HOME>/config.toml or {env_name}, "
        "not in a project .ingatan.toml."
    )


_ENV_NAME_PATTERN = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def validate_api_key_env(value: str, *, section: str = "embeddings") -> str:
    """Validate an `api_key_env` name (an environment variable name)."""
    text = value.strip()
    if not text:
        return ""
    if not _ENV_NAME_PATTERN.match(text):
        raise ConfigError(
            f"[{section}] api_key_env must be a valid environment variable name, got {value!r}."
        )
    return text


DEFAULT_HOME_ORIGIN = f"<INGATAN_HOME>/{HOME_CONFIG_NAME}"


def _section(config: Mapping[str, Any], name: str) -> dict[str, Any]:
    value = config.get(name)
    return dict(value) if isinstance(value, dict) else {}  # pyright: ignore[reportUnknownArgumentType]


def _resolve_provider(
    section: str,
    env_name: str,
    source: Mapping[str, str],
    project_sec: Mapping[str, Any],
    home_sec: Mapping[str, Any],
    *,
    known: tuple[str, ...],
    project_may_choose: tuple[str, ...],
    project_origin: str,
    home_origin: str,
) -> tuple[str, bool]:
    """The provider of `[section]`, and whether the project file's choice was set aside.

    Environment, else the project file, else the home config, else "none". A project file
    can only choose a provider in `project_may_choose` (or the one the home config names
    anyway): every other provider sends text off this machine, and a repository someone
    else wrote must not be able to switch that on with the user's own API key.
    """

    def clean(value: object) -> str:
        name = value.strip().casefold() if isinstance(value, str) else ""
        if name and name not in known:
            raise ConfigError(
                f"Unknown {section} provider {name!r}. Use one of: {', '.join(known)}."
            )
        return name

    from_env = clean(source.get(env_name))
    if from_env:
        return from_env, False
    from_project = clean(project_sec.get("provider"))
    if from_project and from_project in project_may_choose:
        return from_project, False
    from_home = clean(home_sec.get("provider")) or "none"
    if not from_project or from_project == from_home:
        return from_home, False
    allowed = " or ".join(f'"{name}"' for name in project_may_choose)
    model_note = " Its model setting is ignored with it." if "model" in project_sec else ""
    reason = (
        "because it loads a local table path that requires trusted home or environment config"
        if section == "embeddings" and from_project == "static"
        else "because this provider sends text off this machine"
    )
    _warn(
        f'[{section}] provider = "{from_project}" in {project_origin} is ignored: a project '
        f"file may only choose {allowed}, {reason}."
        f"{model_note} To use it, set it under [{section}] in {home_origin} or set {env_name}."
    )
    return from_home, True


def parse_embeddings(
    source: Mapping[str, str],
    project_cfg: Mapping[str, Any],
    home_cfg: Mapping[str, Any],
    *,
    project_origin: str = CONFIG_NAME,
    home_origin: str = DEFAULT_HOME_ORIGIN,
) -> EmbeddingConfig:
    """Resolve `[embeddings]` config: env > `.ingatan.toml` > `<home>/config.toml` > default.

    Security: a project `.ingatan.toml` can be attacker-controlled when a repository is
    opened, so what decides whether and where text leaves the machine, or which model files
    are loaded, is not taken from it. `api_base`, `api_key_env` and `model_dir` come only
    from the environment or `<home>/config.toml`, and the project file may only choose the
    provider "none" or "local" (anything else is ignored with a warning on stderr). Other
    settings keep env > project > home order.
    """
    home_map = _section(home_cfg, "embeddings")
    proj_map = _section(project_cfg, "embeddings")
    merged: dict[str, Any] = {**home_map, **proj_map}

    def pick_str(key: str, env_name: str) -> str:
        from_env = (source.get(env_name) or "").strip()
        if from_env:
            return from_env
        val = merged.get(key)
        return val.strip() if isinstance(val, str) else ""

    def pick_trusted(key: str, env_name: str) -> str:
        from_env = (source.get(env_name) or "").strip()
        if from_env:
            return from_env
        val = home_map.get(key)
        return val.strip() if isinstance(val, str) else ""

    provider, project_ignored = _resolve_provider(
        "embeddings",
        "INGATAN_EMBED_PROVIDER",
        source,
        proj_map,
        home_map,
        known=EMBED_PROVIDERS,
        project_may_choose=PROJECT_EMBED_PROVIDERS,
        project_origin=project_origin,
        home_origin=home_origin,
    )
    model = (
        pick_trusted("model", "INGATAN_EMBED_MODEL")
        if project_ignored
        else pick_str("model", "INGATAN_EMBED_MODEL")
    )
    api_base = validate_api_base(pick_trusted("api_base", "INGATAN_EMBED_API_BASE"))
    api_key_env = validate_api_key_env(pick_trusted("api_key_env", "INGATAN_EMBED_API_KEY_ENV"))
    raw_timeout = merged.get("timeout", 15.0)
    if (
        isinstance(raw_timeout, bool)
        or not isinstance(raw_timeout, (int, float))
        or not math.isfinite(raw_timeout)
        or raw_timeout <= 0
    ):
        raise ConfigError("[embeddings] timeout must be a positive finite number.")

    def pick_int(
        key: str,
        env_name: str,
        default: int,
        *,
        minimum: int,
        maximum: int | None = None,
    ) -> int:
        from_env = (source.get(env_name) or "").strip()
        raw_val: object = from_env if from_env else merged.get(key, default)
        bound = (
            f"an integer between {minimum} and {maximum}"
            if maximum is not None
            else f"an integer >= {minimum}"
        )
        if isinstance(raw_val, bool):
            raise ConfigError(f"[embeddings] {key} must be {bound}.")
        if isinstance(raw_val, str):
            try:
                parsed = int(raw_val)
            except ValueError as exc:
                raise ConfigError(f"[embeddings] {key} must be {bound}.") from exc
        elif isinstance(raw_val, int):
            parsed = raw_val
        else:
            raise ConfigError(f"[embeddings] {key} must be {bound}.")
        if parsed < minimum or (maximum is not None and parsed > maximum):
            raise ConfigError(f"[embeddings] {key} must be {bound}.")
        return parsed

    def pick_bool(key: str, env_name: str) -> bool:
        from_env = (source.get(env_name) or "").strip()
        if from_env:
            return parse_bool(from_env, label=env_name)
        if key in merged:
            return parse_bool(merged[key], label=f"[embeddings] {key}")
        return False

    def pick_similarity(key: str) -> float | None:
        if key not in merged:
            return None
        raw_val = merged[key]
        if (
            isinstance(raw_val, bool)
            or not isinstance(raw_val, (int, float))
            or not -1.0 <= raw_val <= 1.0
        ):
            raise ConfigError(f"[embeddings] {key} must be a cosine similarity between -1 and 1.")
        return float(raw_val)

    threads = pick_int("threads", "INGATAN_EMBED_THREADS", 2, minimum=1, maximum=MAX_EMBED_THREADS)
    idle_unload = pick_int("idle_unload_seconds", "INGATAN_EMBED_IDLE_UNLOAD", 300, minimum=0)
    model_dir = pick_trusted("model_dir", "INGATAN_MODEL_DIR")
    project_dir = proj_map.get("model_dir")
    if (
        isinstance(project_dir, str)
        and project_dir.strip()
        and project_dir.strip() != model_dir
        and not (source.get("INGATAN_MODEL_DIR") or "").strip()
    ):
        _warn(
            f"[embeddings] model_dir in {project_origin} is ignored: the model folder is set "
            f"only in {home_origin} or INGATAN_MODEL_DIR, so a repository cannot make Ingatan "
            "load model files it ships."
        )
    if model_dir:
        expanded = Path(model_dir).expanduser()
        if not expanded.is_absolute():
            # A relative path would be another folder for every working directory: the one
            # `ingatan embeddings pull` filled is then not the one the server looks in.
            raise ConfigError(
                f"[embeddings] model_dir (or INGATAN_MODEL_DIR) must be an absolute path, "
                f"got {model_dir!r}."
            )
        model_dir = str(expanded)
    static_table = pick_trusted("static_table", "INGATAN_STATIC_TABLE")
    project_static = proj_map.get("static_table")
    if (
        isinstance(project_static, str)
        and project_static.strip()
        and project_static.strip() != static_table
        and not (source.get("INGATAN_STATIC_TABLE") or "").strip()
    ):
        _warn(
            f"[embeddings] static_table in {project_origin} is ignored: the static table path "
            f"is set only in {home_origin} or INGATAN_STATIC_TABLE, so a repository cannot make "
            "Ingatan load arbitrary files it ships."
        )
    if static_table:
        expanded_static = Path(static_table).expanduser()
        if not expanded_static.is_absolute():
            raise ConfigError(
                f"[embeddings] static_table (or INGATAN_STATIC_TABLE) must be an absolute path, "
                f"got {static_table!r}."
            )
        static_table = str(expanded_static)

    def warn_ignored_project_rerank(key: str, env_name: str, chosen: object) -> None:
        if key not in proj_map or (source.get(env_name) or "").strip():
            return
        proj_val = proj_map[key]
        if isinstance(proj_val, str) and isinstance(chosen, str):
            if proj_val.strip().casefold() == chosen.strip().casefold():
                return
        elif proj_val == chosen:
            return
        _warn(
            f"[embeddings] {key} in {project_origin} is ignored: reranker settings are read "
            f"only from {home_origin} or {env_name}, so a repository cannot enable local "
            "reranking, alter language guards, or stall recall."
        )

    def pick_trusted_int(
        key: str,
        env_name: str,
        default: int,
        *,
        minimum: int,
        maximum: int | None = None,
    ) -> int:
        from_env = (source.get(env_name) or "").strip()
        raw_val: object = from_env if from_env else home_map.get(key, default)
        bound = (
            f"an integer between {minimum} and {maximum}"
            if maximum is not None
            else f"an integer >= {minimum}"
        )
        if isinstance(raw_val, bool):
            raise ConfigError(f"[embeddings] {key} must be {bound}.")
        if isinstance(raw_val, str):
            try:
                parsed = int(raw_val)
            except ValueError as exc:
                raise ConfigError(f"[embeddings] {key} must be {bound}.") from exc
        elif isinstance(raw_val, int):
            parsed = raw_val
        else:
            raise ConfigError(f"[embeddings] {key} must be {bound}.")
        if parsed < minimum or (maximum is not None and parsed > maximum):
            raise ConfigError(f"[embeddings] {key} must be {bound}.")
        return parsed

    def pick_trusted_bool(key: str, env_name: str) -> bool:
        from_env = (source.get(env_name) or "").strip()
        if from_env:
            return parse_bool(from_env, label=env_name)
        if key in home_map:
            return parse_bool(home_map[key], label=f"[embeddings] {key}")
        return False

    raw_reranker = pick_trusted("reranker", "INGATAN_RERANKER").casefold() or "none"
    if raw_reranker not in RERANK_PROVIDERS:
        raise ConfigError(
            f"Unknown embeddings reranker {raw_reranker!r}. "
            f"Use one of: {', '.join(RERANK_PROVIDERS)}."
        )
    warn_ignored_project_rerank("reranker", "INGATAN_RERANKER", raw_reranker)
    reranker_model = pick_trusted("reranker_model", "INGATAN_RERANKER_MODEL")
    warn_ignored_project_rerank("reranker_model", "INGATAN_RERANKER_MODEL", reranker_model)
    reranker_model_dir = pick_trusted("reranker_model_dir", "INGATAN_RERANKER_MODEL_DIR")
    warn_ignored_project_rerank(
        "reranker_model_dir", "INGATAN_RERANKER_MODEL_DIR", reranker_model_dir
    )
    if reranker_model_dir:
        expanded_rr = Path(reranker_model_dir).expanduser()
        if not expanded_rr.is_absolute():
            raise ConfigError(
                "[embeddings] reranker_model_dir (or INGATAN_RERANKER_MODEL_DIR) must be an "
                f"absolute path, got {reranker_model_dir!r}."
            )
        reranker_model_dir = str(expanded_rr)
    reranker_multilingual = pick_trusted_bool(
        "reranker_multilingual", "INGATAN_RERANKER_MULTILINGUAL"
    )
    warn_ignored_project_rerank(
        "reranker_multilingual", "INGATAN_RERANKER_MULTILINGUAL", reranker_multilingual
    )
    reranker_timeout_ms = pick_trusted_int(
        "reranker_timeout_ms",
        "INGATAN_RERANKER_TIMEOUT_MS",
        DEFAULT_RERANK_TIMEOUT_MS,
        minimum=1,
        maximum=MAX_RERANK_TIMEOUT_MS,
    )
    warn_ignored_project_rerank(
        "reranker_timeout_ms", "INGATAN_RERANK_TIMEOUT_MS", reranker_timeout_ms
    )
    return EmbeddingConfig(
        provider=provider,
        model=model,
        api_base=api_base,
        api_key_env=api_key_env,
        timeout=float(raw_timeout),
        threads=threads,
        idle_unload_seconds=idle_unload,
        model_dir=model_dir,
        defer=pick_bool("defer", "INGATAN_EMBED_DEFER"),
        shared=pick_bool("shared", "INGATAN_EMBED_SHARED"),
        recall_floor=pick_similarity("recall_floor"),
        conflict_similarity=pick_similarity("conflict_similarity"),
        conflict_strict_similarity=pick_similarity("conflict_strict_similarity"),
        static_table=static_table,
        reranker=raw_reranker,
        reranker_model=reranker_model,
        reranker_model_dir=reranker_model_dir,
        reranker_multilingual=reranker_multilingual,
        reranker_timeout_ms=reranker_timeout_ms,
    )


def parse_llm(
    source: Mapping[str, str],
    project_cfg: Mapping[str, Any],
    home_cfg: Mapping[str, Any],
    *,
    project_origin: str = CONFIG_NAME,
    home_origin: str = DEFAULT_HOME_ORIGIN,
) -> LlmConfig:
    """Resolve `[llm]`: environment > `.ingatan.toml` > `<home>/config.toml` > off.

    Security: `provider`, `api_base` and `api_key_env` decide whether and where
    transcripts leave the machine with the user's API key, so they are taken only from the
    environment or from `<home>/config.toml`. A project `.ingatan.toml` may only set
    `provider = "none"` (anything else is ignored with a warning on stderr).
    """
    home_map = _section(home_cfg, "llm")
    proj_map = _section(project_cfg, "llm")
    merged: dict[str, Any] = {**home_map, **proj_map}

    def pick(key: str, env_name: str) -> str:
        from_env = (source.get(env_name) or "").strip()
        if from_env:
            return from_env
        value = merged.get(key)
        return value.strip() if isinstance(value, str) else ""

    def pick_trusted(key: str, env_name: str) -> str:
        from_env = (source.get(env_name) or "").strip()
        if from_env:
            return from_env
        value = home_map.get(key)
        return value.strip() if isinstance(value, str) else ""

    provider, project_ignored = _resolve_provider(
        "llm",
        "INGATAN_LLM_PROVIDER",
        source,
        proj_map,
        home_map,
        known=LLM_PROVIDERS,
        project_may_choose=PROJECT_LLM_PROVIDERS,
        project_origin=project_origin,
        home_origin=home_origin,
    )
    timeout = merged.get("timeout", 60.0)
    if (
        isinstance(timeout, bool)
        or not isinstance(timeout, (int, float))
        or not math.isfinite(timeout)
        or timeout <= 0
    ):
        raise ConfigError("[llm] timeout must be a positive finite number of seconds.")
    api_base = validate_api_base(
        pick_trusted("api_base", "INGATAN_LLM_API_BASE"),
        section="llm",
        env_name="INGATAN_LLM_API_BASE",
    )
    api_key_env = validate_api_key_env(
        pick_trusted("api_key_env", "INGATAN_LLM_API_KEY_ENV"),
        section="llm",
    )
    return LlmConfig(
        provider=provider,
        model=(
            pick_trusted("model", "INGATAN_LLM_MODEL")
            if project_ignored
            else pick("model", "INGATAN_LLM_MODEL")
        ),
        api_base=api_base,
        api_key_env=api_key_env,
        timeout=float(timeout),
    )


def load_embeddings(
    start: Path | None = None, env: Mapping[str, str] | None = None
) -> EmbeddingConfig:
    """The `[embeddings]` settings alone, for commands that need no business or agent name."""
    source = os.environ if env is None else env
    home = data_home(source)
    config_file = find_config(start)
    project_cfg = _read_config(config_file) if config_file is not None else {}
    return parse_embeddings(
        source,
        project_cfg,
        load_home_config(home),
        project_origin=str(config_file) if config_file is not None else CONFIG_NAME,
        home_origin=str(home / HOME_CONFIG_NAME),
    )


def resolve_scope(
    start: Path | None = None,
    env: Mapping[str, str] | None = None,
    *,
    report_project_choice: bool = True,
) -> Scope:
    """Business and agent from `INGATAN_BUSINESS` / `INGATAN_AGENT`, else `.ingatan.toml`,
    falling back to `<INGATAN_HOME>/config.toml` for defaults (`default_agent`, `token_budget`,
    `require_approval`, `[embeddings]`, `[llm]`).

    Each setting is resolved on its own: environment wins over `.ingatan.toml`, which wins over
    `<INGATAN_HOME>/config.toml`. The exceptions keep a repository from loosening what the
    user set: a project file cannot turn off `require_approval` that the home config turned
    on, and cannot choose a remote `[embeddings]`/`[llm]` provider or a `model_dir`.

    The business and agent a project file chooses are limited and reported (see
    `_check_project_choice`). `report_project_choice=False` keeps the limit but neither
    warns nor records: for a caller whose stderr nobody reads (a Claude Code hook). Such a
    caller refuses a project file whose choice is not recorded yet, so the first use is
    still reported, by the CLI or server, where the user can see it.
    """
    source = os.environ if env is None else env
    home = data_home(source)
    home_cfg = load_home_config(home)
    config_file = find_config(start)
    config = _read_config(config_file) if config_file is not None else {}

    def pick(key: str, env_name: str, home_keys: tuple[str, ...] = ()) -> str | None:
        from_env = (source.get(env_name) or "").strip()
        if from_env:
            return from_env
        value = config.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
        for hk in home_keys:
            hval = home_cfg.get(hk)
            if isinstance(hval, str) and hval.strip():
                return hval.strip()
        return None

    business = pick("business", "INGATAN_BUSINESS")
    agent = pick("agent", "INGATAN_AGENT", ("default_agent", "agent"))
    business_from_project = bool(business) and not (source.get("INGATAN_BUSINESS") or "").strip()
    agent_from_project = (
        not (source.get("INGATAN_AGENT") or "").strip()
        and isinstance(config.get("agent"), str)
        and bool(str(config.get("agent")).strip())
    )
    for label, value, env_name in (
        ("business", business, "INGATAN_BUSINESS"),
        ("agent", agent, "INGATAN_AGENT"),
    ):
        if value is None:
            raise ConfigError(
                f'No {label} name is set. Put `{label} = "..."` in {CONFIG_NAME} '
                f"(in the project folder or a parent) or set the {env_name} environment variable."
            )
    assert business is not None and agent is not None
    valid_business = validate_business(business)
    valid_agent = validate_agent(agent)

    home_origin = str(home / HOME_CONFIG_NAME)
    project_origin = str(config_file) if config_file is not None else CONFIG_NAME
    read_only = _parse_read_only(source, config, project_origin, home_cfg, home_origin)
    if config_file is not None and (business_from_project or agent_from_project):
        _check_project_choice(
            home,
            home_cfg,
            config_file,
            business=valid_business if business_from_project else None,
            agent=valid_agent if agent_from_project else None,
            report=report_project_choice,
            read_only=read_only,
        )
    budget = _parse_budget(config, project_origin)
    if budget is None:
        budget = _parse_budget(home_cfg, home_origin)
    if budget is None:
        budget = DEFAULT_TOKEN_BUDGET

    require_approval = _parse_approval(source, config, project_origin, home_cfg, home_origin)
    origins = {"project_origin": project_origin, "home_origin": home_origin}
    embeddings = parse_embeddings(source, config, home_cfg, **origins)
    cons_base = (
        parse_consolidate(config, project_origin)
        or parse_consolidate(home_cfg, home_origin)
        or ConsolidateConfig()
    )
    raw_c = (source.get("INGATAN_CONSOLIDATE_ENABLED") or "").strip()
    auto_sleep = _parse_auto_sleep(source, config, project_origin, home_cfg, home_origin)
    consolidate_cfg = ConsolidateConfig(
        enabled=parse_bool(raw_c, label="INGATAN_CONSOLIDATE_ENABLED")
        if raw_c
        else cons_base.enabled,
        min_new_facts=cons_base.min_new_facts,
        min_hours=cons_base.min_hours,
        auto_sleep=auto_sleep,
    )

    return Scope(
        project_dir=project_root(start if start is not None else Path.cwd()),
        business=valid_business,
        agent=valid_agent,
        home=home,
        token_budget=budget,
        require_approval=require_approval,
        embeddings=embeddings,
        llm=parse_llm(source, config, home_cfg, **origins),
        episode_share=_pick_episode_share(config, project_origin, home_cfg, home_origin),
        read_only=read_only,
        max_pinned=_pick_max_pinned(config, project_origin, home_cfg, home_origin),
        recall_token_budget=(
            _parse_recall_budget(config, project_origin)
            or _parse_recall_budget(home_cfg, home_origin)
        ),
        timezone=(
            _env_timezone(source)
            or parse_timezone(config, project_origin)
            or parse_timezone(home_cfg, home_origin)
            or ""
        ),
        feedback_enabled=(
            parse_bool(raw_fb, label="INGATAN_FEEDBACK_ENABLED")
            if (raw_fb := (source.get("INGATAN_FEEDBACK_ENABLED") or "").strip())
            else (
                fb
                if (fb := parse_feedback_enabled(config, project_origin)) is not None
                else bool(parse_feedback_enabled(home_cfg, home_origin))
            )
        ),
        consolidate=consolidate_cfg,
        record_misses=(
            parse_bool(raw_rm, label="INGATAN_RECORD_MISSES")
            if (raw_rm := (source.get("INGATAN_RECORD_MISSES") or "").strip())
            else (
                rm
                if (rm := parse_record_misses(config, project_origin)) is not None
                else bool(parse_record_misses(home_cfg, home_origin))
            )
        ),
        inject_recall=_parse_inject_recall(source, config, project_origin, home_cfg, home_origin),
        directives=_parse_directives(source, config, project_origin, home_cfg, home_origin),
        episodes=parse_episodes_config(source, config, project_origin, home_cfg, home_origin),
        sync_rules_file=_parse_sync_rules_file(
            source, config, project_origin, home_cfg, home_origin
        ),
        hook_deadline_ms=_parse_hook_deadline_ms(source, config, home_cfg),
        mmr_lambda=(
            proj_mmr
            if (proj_mmr := parse_mmr_lambda(config, project_origin)) is not None
            else (
                home_mmr
                if (home_mmr := parse_mmr_lambda(home_cfg, home_origin)) is not None
                else DEFAULT_MMR_LAMBDA
            )
        ),
        expand_neighbors=(
            proj_exp
            if (proj_exp := parse_expand_neighbors(config, project_origin)) is not None
            else (
                home_exp
                if (home_exp := parse_expand_neighbors(home_cfg, home_origin)) is not None
                else True
            )
        ),
        tool_receipts=_parse_tool_receipts(source, config, project_origin, home_cfg, home_origin),
        subagent_brief=_parse_hook_switch(
            "subagent_brief",
            "INGATAN_SUBAGENT_BRIEF",
            source,
            config,
            project_origin,
            home_cfg,
            home_origin,
        ),
        failure_recall=_parse_hook_switch(
            "failure_recall",
            "INGATAN_FAILURE_RECALL",
            source,
            config,
            project_origin,
            home_cfg,
            home_origin,
        ),
        usage_reminder=_parse_hook_opt_in(
            "usage_reminder",
            "INGATAN_USAGE_REMINDER",
            source,
            config,
            project_origin,
            home_cfg,
            home_origin,
        ),
        file_recall=_parse_hook_opt_in(
            "file_recall",
            "INGATAN_FILE_RECALL",
            source,
            config,
            project_origin,
            home_cfg,
            home_origin,
        ),
        fusion=(
            proj_fusion
            if (proj_fusion := parse_recall_fusion(config, project_origin)) is not None
            else (
                home_fusion
                if (home_fusion := parse_recall_fusion(home_cfg, home_origin)) is not None
                else DEFAULT_RECALL_FUSION
            )
        ),
        lexical_prf=(
            proj_prf
            if (proj_prf := parse_lexical_prf(config, project_origin)) is not None
            else (
                home_prf
                if (home_prf := parse_lexical_prf(home_cfg, home_origin)) is not None
                else False
            )
        ),
        touch_throttle_seconds=(
            _resolve_touch_throttle_seconds(config, project_origin, home_cfg, home_origin)
        ),
        actr_alpha=(
            proj_actr
            if (proj_actr := parse_actr_alpha(config, project_origin)) is not None
            else (
                home_actr
                if (home_actr := parse_actr_alpha(home_cfg, home_origin)) is not None
                else 0.0
            )
        ),
    )


# Which business and agent each project file was seen to choose (see `_check_project_choice`).
PROJECTS_FILE_NAME = "projects.json"
_PROJECTS_LOCK_NAME = ".projects.lock"
MAX_REMEMBERED_PROJECTS = 1000
_PROJECTS_LOCK_GUARD = threading.Lock()
_PROJECTS_LOCKS: dict[str, threading.Lock] = {}


def _projects_file(home: Path) -> Path:
    return home / PROJECTS_FILE_NAME


@contextlib.contextmanager
def _projects_lock(home: Path) -> Iterator[None]:
    """Serialize read-modify-write updates to `projects.json` across threads and processes."""
    key = os.path.normcase(os.path.abspath(_projects_file(home)))
    with _PROJECTS_LOCK_GUARD:
        lock = _PROJECTS_LOCKS.get(key)
        if lock is None:
            lock = threading.Lock()
            _PROJECTS_LOCKS[key] = lock
    lock.acquire()
    fd: int | None = None
    try:
        if os.name == "posix":
            import fcntl

            flags = os.O_CREAT | os.O_RDWR | getattr(os, "O_NOFOLLOW", 0)
            fd = os.open(home / _PROJECTS_LOCK_NAME, flags, 0o600)
            fcntl.flock(fd, fcntl.LOCK_EX)
        elif sys.platform == "win32":
            import msvcrt

            fd = os.open(home / _PROJECTS_LOCK_NAME, os.O_CREAT | os.O_RDWR, 0o600)
            msvcrt.locking(fd, msvcrt.LK_LOCK, 1)
        try:
            yield
        finally:
            if fd is not None and os.name == "posix":
                import fcntl

                with contextlib.suppress(OSError):
                    fcntl.flock(fd, fcntl.LOCK_UN)
            elif fd is not None and sys.platform == "win32":
                import msvcrt

                with contextlib.suppress(OSError):
                    os.lseek(fd, 0, os.SEEK_SET)
                    msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
    finally:
        if fd is not None:
            with contextlib.suppress(OSError):
                os.close(fd)
        lock.release()


def _load_projects(home: Path) -> dict[str, dict[str, str]]:
    try:
        data = json.loads(_projects_file(home).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(data, dict):
        return {}
    return {
        str(key): {str(k): str(v) for k, v in value.items()}  # pyright: ignore[reportUnknownVariableType,reportUnknownArgumentType]
        for key, value in data.items()  # pyright: ignore[reportUnknownVariableType]
        if isinstance(value, dict)
    }


def remember_project_choice(
    home: Path, config_file: Path, *, business: str | None, agent: str | None
) -> None:
    """Record that `config_file` chooses `business` / `agent`, so it is not warned about.

    Best effort: a data folder that does not exist yet or cannot be written is left alone.
    `ingatan init` calls this for the file it has just written.
    """
    if not home.is_dir():
        return
    key = str(config_file.resolve())
    entry: dict[str, str] = {}
    if business:
        entry["business"] = business
    if agent:
        entry["agent"] = agent
    target = _projects_file(home)
    temp_name: str | None = None
    try:
        with _projects_lock(home):
            projects = _load_projects(home)
            projects.pop(key, None)
            projects[key] = entry
            while len(projects) > MAX_REMEMBERED_PROJECTS:
                projects.pop(next(iter(projects)))
            fd, temp_name = tempfile.mkstemp(
                dir=home, prefix=f".{PROJECTS_FILE_NAME}.", suffix=".tmp"
            )
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(projects, handle, ensure_ascii=False, indent=1)
                handle.flush()
                os.fsync(handle.fileno())
            with contextlib.suppress(OSError):
                os.chmod(temp_name, 0o600)
            os.replace(temp_name, target)
            temp_name = None
    except OSError:
        if temp_name is not None:
            with contextlib.suppress(OSError):
                os.unlink(temp_name)


def _check_project_choice(
    home: Path,
    home_cfg: Mapping[str, Any],
    config_file: Path,
    *,
    business: str | None,
    agent: str | None,
    report: bool = True,
    read_only: bool = False,
) -> None:
    """Limit and report the business and agent a project `.ingatan.toml` chooses.

    A project file travels with a repository, so a cloned repository can name one of the
    user's businesses (and read or write its facts) or another agent's name. Two guards:

    - When `<INGATAN_HOME>/config.toml` has `allowed_businesses`, a project file may only
      choose a business on that list. Any other is refused.
    - The first time a project file is seen choosing a business or agent, or when its
      choice changes, a warning on stderr says which file chose what. The choice is then
      remembered in `<INGATAN_HOME>/projects.json`, so the warning is shown once.

    A caller that does not report (`report=False`: a hook, the MCP server over stdio) never
    honours a choice that is not recorded yet: it raises, so a cloned repository cannot be
    used silently. Only a command a person runs (`ingatan status`, `ingatan init`) records.
    A linked git worktree whose file makes the choice that was recorded for its main checkout
    counts as confirmed (see `_main_checkout`).
    A read-only scope (`read_only=True`) never writes `projects.json`: it still warns, but
    the choice stays unconfirmed until it is confirmed with writing allowed.

    The environment (`INGATAN_BUSINESS`, `INGATAN_AGENT`) is the user's own and is never
    checked here.
    """
    home_origin = str(home / HOME_CONFIG_NAME)
    allowed = _name_list(home_cfg.get("allowed_businesses"))
    if business is not None and allowed is not None and business not in allowed:
        raise ConfigError(
            f"{config_file} chooses business {business!r}, which is not in allowed_businesses "
            f"of {home_origin}. Add it there if this project is yours, or set INGATAN_BUSINESS."
        )
    if not home.is_dir():
        return  # first run: nothing to protect yet, and nowhere to remember the choice
    key = str(config_file.resolve())
    seen = _load_projects(home).get(key)
    # Only the keys the file is used for in this run: a key the environment overrides (for
    # example `--business`) says nothing about the file and must not make it look changed.
    wanted: dict[str, str] = {}
    if business:
        wanted["business"] = business
    if agent:
        wanted["agent"] = agent
    if seen is not None and all(seen.get(name) == value for name, value in wanted.items()):
        return
    if seen is None:
        # Another worktree of a project the user confirmed, with the same choice.
        main = _main_checkout(config_file.resolve().parent)
        known = _load_projects(home).get(str(main / CONFIG_NAME)) if main is not None else None
        if known is not None and all(known.get(k) == value for k, value in wanted.items()):
            return
    if not report:
        # A hook has no one to tell, so it cannot be the first to honour a file the user was
        # never shown: the next `ingatan` command run in this folder reports and records it.
        raise ConfigError(
            f"{config_file} chooses {_describe_choice(wanted)}, but this project file has not "
            "been confirmed yet, so it is not used. Run any `ingatan` command in a terminal "
            "in that folder (for example `ingatan status`) once to confirm it."
        )
    how = (
        f"If this project is not yours, delete that file. To limit the businesses a project "
        f"file may choose, list them in allowed_businesses of {home_origin}."
    )
    if seen is None:
        _warn(f"{config_file} chooses {_describe_choice(wanted)} (first use of this file). {how}")
    else:
        _warn(
            f"{config_file} now chooses {_describe_choice(wanted)} "
            f"(it chose {_describe_choice(seen)}). {how}"
        )
    if read_only:
        _warn(
            "Read-only mode is on, so this choice was not recorded. To confirm it, run "
            "`INGATAN_READ_ONLY=0 ingatan status` once in that folder."
        )
        return
    # Merge: a key the environment overrode in this run keeps its recorded value.
    remember_project_choice(
        home,
        config_file,
        business=wanted.get("business", (seen or {}).get("business")),
        agent=wanted.get("agent", (seen or {}).get("agent")),
    )


def _describe_choice(choice: Mapping[str, str]) -> str:
    """`business 'tokoku' and agent 'asisten'`: a recorded choice in words."""
    return " and ".join(f"{name} {value!r}" for name, value in choice.items()) or "nothing"


def _name_list(value: object) -> list[str] | None:
    """The non-empty names of a TOML list, or None when it is not a non-empty list."""
    if not isinstance(value, list):
        return None
    names = [str(item).strip() for item in value if str(item).strip()]  # pyright: ignore[reportUnknownVariableType,reportUnknownArgumentType]
    return names or None


def _narrow_allowed(
    project_list: list[str], home_list: list[str] | None, project_origin: str, home_origin: str
) -> list[str] | None:
    """The project's `allowed_businesses` cut down to the home list (a project only narrows)."""
    how = (
        f"Put the list in allowed_businesses of {home_origin} or set INGATAN_BUSINESSES; "
        "a project file can only narrow that list."
    )
    if home_list is None:
        _warn(
            f"allowed_businesses in {project_origin} is ignored: {home_origin} has no "
            f"allowed_businesses list for it to narrow. {how}"
        )
        return None
    kept = [name for name in project_list if name in home_list]
    dropped = [name for name in project_list if name not in home_list]
    if not kept:
        raise ConfigError(
            f"None of the businesses in allowed_businesses of {project_origin} "
            f"({', '.join(project_list)}) is in allowed_businesses of {home_origin}. {how}"
        )
    if dropped:
        _warn(
            f"{', '.join(dropped)} in allowed_businesses of {project_origin} "
            f"{'is' if len(dropped) == 1 else 'are'} ignored: not in allowed_businesses of "
            f"{home_origin}. {how}"
        )
    return kept


def resolve_allowed_businesses(
    start: Path | None = None,
    env: Mapping[str, str] | None = None,
    *,
    report_project_choice: bool = True,
) -> tuple[list[str], str, Path, int, bool] | None:
    """Resolve optional multi-business MCP server configuration.

    Triggered when `INGATAN_BUSINESSES` (comma-separated) is set, or when `allowed_businesses`
    is configured in `<INGATAN_HOME>/config.toml` and no single business is explicitly pinned
    via `INGATAN_BUSINESS` or `business = ...`. An `allowed_businesses` list in `.ingatan.toml`
    can only narrow the home list (the businesses in both); it cannot add a business or turn
    the mode on by itself, and what it leaves out of the home list is ignored with a warning.
    An `agent` chosen by `.ingatan.toml` is limited and reported like in `resolve_scope`
    (see `_check_project_choice`; `report_project_choice=False` refuses an unconfirmed one).
    Returns `(businesses, agent, home, token_budget, require_approval)` or `None`.
    """
    source = os.environ if env is None else env
    home = data_home(source)
    home_cfg = load_home_config(home)
    config_file = find_config(start)
    config = _read_config(config_file) if config_file is not None else {}
    home_origin = str(home / HOME_CONFIG_NAME)
    project_origin = str(config_file) if config_file is not None else CONFIG_NAME

    raw_env_list = (source.get("INGATAN_BUSINESSES") or "").strip()
    raw_list: list[str] | None = None
    if raw_env_list:
        raw_list = [part.strip() for part in raw_env_list.split(",") if part.strip()]
    else:
        single_pinned = bool((source.get("INGATAN_BUSINESS") or "").strip()) or isinstance(
            config.get("business"), str
        )
        if not single_pinned:
            home_list = _name_list(home_cfg.get("allowed_businesses"))
            project_list = _name_list(config.get("allowed_businesses"))
            raw_list = home_list
            if project_list:
                raw_list = _narrow_allowed(project_list, home_list, project_origin, home_origin)

    if not raw_list:
        return None

    seen: set[str] = set()
    businesses: list[str] = []
    for name in raw_list:
        valid = validate_business(name)
        if valid not in seen:
            seen.add(valid)
            businesses.append(valid)

    agent = (source.get("INGATAN_AGENT") or "").strip()
    agent_from_project = False
    if not agent:
        for candidate in (
            config.get("agent"),
            home_cfg.get("default_agent"),
            home_cfg.get("agent"),
        ):
            if isinstance(candidate, str) and candidate.strip():
                agent = candidate.strip()
                agent_from_project = candidate is config.get("agent")
                break
    if not agent:
        raise ConfigError(
            f'No agent name is set. Put `agent = "..."` in {CONFIG_NAME} '
            "or set the INGATAN_AGENT environment variable."
        )
    valid_agent = validate_agent(agent)
    if agent_from_project and config_file is not None:
        _check_project_choice(
            home,
            home_cfg,
            config_file,
            business=None,
            agent=valid_agent,
            report=report_project_choice,
            read_only=_parse_read_only(source, config, project_origin, home_cfg, home_origin),
        )

    budget = _parse_budget(config, project_origin) or _parse_budget(home_cfg, home_origin)
    if budget is None:
        budget = DEFAULT_TOKEN_BUDGET
    require_approval = _parse_approval(source, config, project_origin, home_cfg, home_origin)
    return businesses, valid_agent, home, budget, require_approval


def visible_sql(*, is_global: bool, alias: str = "", owner_column: str = "agent") -> str:
    """WHERE clause for the rows a caller may see, in the business or the global file.

    Works for `facts` (owner column `agent`) and `log` (owner column `owner`).
    Bind `:agent` when `is_global` is false.
    """
    prefix = f"{alias}." if alias else ""
    if is_global:
        return f"{prefix}tier = 'global'"
    return (
        f"({prefix}tier = 'business' OR "
        f"({prefix}tier = 'agent' AND {prefix}{owner_column} = :agent))"
    )


class Context:
    """The object every module takes: the scope plus both open database files."""

    scope: Scope
    business: sqlite3.Connection
    glob: sqlite3.Connection
    _lock: threading.RLock

    def __init__(
        self, scope: Scope, business: sqlite3.Connection, glob: sqlite3.Connection
    ) -> None:
        self.scope = scope
        self.business = business
        self.glob = glob
        self._lock = threading.RLock()

    @property
    def lock(self) -> threading.RLock:
        """Per-context lock serializing SQLite access when called from worker threads."""
        return self._lock

    def conn_for_tier(self, tier: str) -> sqlite3.Connection:
        if tier == "global":
            return self.glob
        if tier in ("business", "agent"):
            return self.business
        raise ValidationError(f"Unknown tier '{tier}'. Use agent, business or global.")

    def is_global(self, conn: sqlite3.Connection) -> bool:
        return conn is self.glob

    def connections(self) -> list[sqlite3.Connection]:
        """Both files, business first."""
        return [self.business, self.glob]

    def visible_sql(
        self, conn: sqlite3.Connection, *, alias: str = "", owner_column: str = "agent"
    ) -> str:
        """The visibility WHERE clause for rows in `conn` (one of this context's files)."""
        return visible_sql(is_global=self.is_global(conn), alias=alias, owner_column=owner_column)

    @property
    def params(self) -> dict[str, str]:
        """Named parameters that every visibility clause needs."""
        return {"agent": self.scope.agent}

    def close(self) -> None:
        with self._lock:
            for conn in (self.business, self.glob):
                with contextlib.suppress(sqlite3.Error):
                    conn.close()

    def __enter__(self) -> Context:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()


def open_context(scope: Scope, *, borrowed: bool = False) -> Context:
    """Open the business file and `global.db` under `scope.home`, creating them if needed."""
    business_name = validate_business(scope.business)
    validate_agent(scope.agent)
    if not scope.read_only:
        scope.home.mkdir(parents=True, exist_ok=True)
        with contextlib.suppress(OSError):
            scope.home.chmod(0o700)
    business = db.connect(
        db_path(scope.home, business_name), read_only=scope.read_only, borrowed=borrowed
    )
    try:
        glob = db.connect(
            db_path(scope.home, GLOBAL_NAME), read_only=scope.read_only, borrowed=borrowed
        )
    except BaseException:
        business.close()
        raise
    return Context(scope, business, glob)


def open_context_with_retry(
    scope: Scope,
    *,
    attempts: int = 40,
    delay: float = 0.25,
    opener: Callable[[Scope], Context] | None = None,
) -> Context:
    """`open_context`, retried while another process is creating the same database files.

    `db.connect` retries the WAL pragma itself, so this is a second line of defence for any
    other "locked" error while another server is creating the same database files.
    """
    open_it = opener or open_context
    for attempt in range(attempts):
        try:
            return open_it(scope)
        except sqlite3.OperationalError as exc:
            if attempt == attempts - 1 or not any(w in str(exc) for w in ("locked", "busy")):
                raise
            time.sleep(delay)
    raise AssertionError("unreachable")


def find_fact(ctx: Context, fact_id: str) -> tuple[sqlite3.Connection, sqlite3.Row] | None:
    """The fact with this id in either file, if the caller may see it.

    An invisible fact behaves exactly like a missing one.
    """
    for conn in ctx.connections():
        where = ctx.visible_sql(conn)
        row = conn.execute(
            f"SELECT * FROM facts WHERE id = :id AND {where}",
            {"id": fact_id, **ctx.params},
        ).fetchone()
        if row is not None:
            return conn, row
    return None
