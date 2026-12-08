# Multi-Harness Auto-Setup & Generic Capture Design

**Date:** 2026-12-08  
**Status:** Implemented (multi-harness Phase 1; Antigravity uses global `mcp_config.json` + `~/.gemini/config/plugins/ingatan/` hooks/skill + optional `GEMINI.md`)  
**Scope:** Project — multi-harness setup, cross-harness brief injection & episode capture, and integration health inspection.

---

## 1. Intent & Why

Ingatan's core memory tools (`brief`, `recall`, `remember`, `supersede`, `confirm`, `retract`, `forget`, `history`) already work over MCP (stdio and HTTP) with any MCP-capable client. However, everything that makes Ingatan feel automatic—one-command configuration (`ingatan setup`), automatic session-start `brief` injection, and automatic per-turn `episodes` capture—is currently tied to Claude Code (project-local `.mcp.json` + Claude Code hooks) and Hermes (`MemoryProvider`).

Users who work across multiple coding harnesses on the same machine (**Claude Code, Codex CLI, OpenCode, Pi Code, Antigravity**, and other MCP/CLI agents) want:
1. **One-time, low-friction setup (`ingatan setup --all`)** that detects installed harnesses and configures them globally at user scope without per-repo manual edits.
2. **Automatic `brief` + episode capture across harnesses**, using each harness's native lifecycle mechanism where available and a clean generic contract where no lifecycle hooks exist.
3. **One shared memory store per business** (`<INGATAN_HOME>/<business>.db` + `global.db`), with each harness properly attributed via `INGATAN_AGENT` so `business` and `global` facts are shared while `agent`-tier notes and audit logs identify which harness wrote them.

---

## 2. Goals, Non-Goals, and Anti-Goals

### Goals
- **One-command global setup (`ingatan setup --all`)**:
  - Auto-detect installed harnesses (`claude-code`, `codex`, `opencode`, `pi`, `antigravity`, `hermes`) via config directories and executables on `PATH`.
  - Configure MCP server entries, native hooks/plugins/extensions, and cross-harness memory skills/instructions safely at **user global scope** (showing unified diffs and asking once/respecting `--yes`, atomic UTF-8 writes, idempotent second run).
  - Preserve existing project-local behavior for `ingatan setup --client claude-code` (or explicit `--scope project`) so existing workflows and tests remain unbroken.
- **Native automatic brief injection & turn capture per harness**:
  - **Claude Code**: global `~/.claude.json` (`mcpServers.ingatan`) + `~/.claude/settings.json` (`SessionStart`, `UserPromptSubmit`, `Stop`).
  - **Codex CLI**: `~/.codex/config.toml` (`[mcp_servers.ingatan]` + `[features] hooks = true`) + `~/.codex/hooks.json` (`SessionStart`, `UserPromptSubmit`, `Stop` invoking `ingatan hook ...` with `INGATAN_AGENT=codex`).
  - **OpenCode**: `~/.config/opencode/opencode.json` (`mcp.ingatan`) + self-contained TypeScript plugin `~/.config/opencode/plugins/ingatan.ts` (injects `brief` via `experimental.chat.system.transform` / session start and captures turns on `session.idle`).
  - **Pi Code**: self-contained TypeScript extension `~/.pi/agent/extensions/ingatan.ts` (registers `ingatan_*` native tools backed by `ingatan` CLI `--json`, injects `brief` on `before_agent_start`, and captures turns on `agent_end`).
  - **Antigravity & hookless MCP harnesses**: `~/.gemini/antigravity/mcp_config.json` (`mcpServers.ingatan` with `INGATAN_AGENT=antigravity`) + cross-harness agent skill `~/.agents/skills/ingatan-memory/SKILL.md` + optional managed block in `~/.gemini/GEMINI.md`.
- **Generic capture & CLI JSON contract**:
  - `ingatan episode capture` CLI command (`--user`, `--assistant`, `--session`, or `--stdin-json`, plus `--json`) applying `strip_blocks`, `redact`, and `TRUNCATE_AT` identically to Claude Code hooks.
  - Optional `--json` output on `remember`, `supersede`, `confirm`, `retract`, and `history` (matching existing `brief --json` and `recall --json`) for non-MCP extensions such as Pi Code.
  - Opt-in MCP tool `capture_episode` gated by `[episodes] mcp_capture = true` / `INGATAN_MCP_CAPTURE=1` (off by default).
- **Unified integration status (`ingatan integrations status` + `ingatan doctor` summary)**:
  - Read-only inspection showing each supported harness: detected on machine, MCP configured, hook/plugin/skill installed, and actionable warnings.

### Non-Goals
- **No background session-file watcher daemon (`ingatan watch`)** polling `.jsonl` session transcripts on disk.
- **No Node/npm/PyPI package installs during `ingatan setup`**: TypeScript plugin/extension files for OpenCode and Pi Code must be self-contained single-file modules using built-in Node/Bun/jiti APIs (`node:child_process`, `node:fs`, `node:path`).
- **No new Python runtime dependencies**: TOML reading/validation uses stdlib `tomllib`; JSON uses stdlib `json`; no PyYAML (`hermes` keeps printing its YAML block, with detection added).
- **No changes to Ingatan's core memory model** (tiers, SQLite schema, FTS5/trigram, optional embeddings, approval queue, byte-level `forget`).

### Anti-Goals
- **Never break Invariant #7 (8-tool default MCP schema budget)**: `capture_episode` must NOT be registered in default MCP mode; `len(tools) == 8` and `test_default_tool_schema_size_is_within_budget` must continue to pass unchanged.
- **Never clobber unrelated user configuration** in `.claude.json`, `settings.json`, `config.toml`, `hooks.json`, `opencode.json`, `mcp_config.json`, or `GEMINI.md`. Malformed target files must raise `ConfigError` with clear guidance and never be overwritten.
- **Never violate `AGENTS.md` module layering** (`timeutil -> errors -> db -> redact -> scope -> tokens -> audit -> search -> facts -> proposals -> episodes -> brief -> ingest -> extract -> mcp -> cli -> integrations`) or introduce private/personal strings into repository files.
- **Never allow project `.ingatan.toml` files to escalate privileges**: `[episodes] mcp_capture` is read only from `<INGATAN_HOME>/config.toml` or environment (`INGATAN_MCP_CAPTURE`), ignored in project `.ingatan.toml`.

---

## 3. Approaches Considered

| Approach | Summary | Trade-offs | Verdict |
|---|---|---|---|
| **1. Native Adapters Only** | `ingatan setup --all` installs MCP + native hooks/plugins for Claude Code, Codex, OpenCode, Pi, and MCP + skill for Antigravity. | Zero daemon/RAM overhead, fast native lifecycle hooks where supported; hookless harnesses have no programmatic `episodes.capture` path. | Close, but misses a generic capture endpoint for hookless/future harnesses. |
| **2. Background Session Watcher (`ingatan watch`)** | Daemon watches `~/.claude/projects/`, `~/.codex/sessions/`, `~/.pi/agent/sessions/` JSONL logs on disk and extracts turns. | Works without per-harness hooks, but adds persistent RAM/process complexity, breaks whenever upstream JSONL schemas shift, and still cannot inject `brief` before a turn. | Rejected — conflicts with zero-daemon simplicity and cannot solve brief injection. |
| **3. Hybrid (Selected)** | **Native Adapters + Generic Capture Contract**: zero-daemon native adapters for Claude Code, Codex, OpenCode, Pi, and Antigravity, plus `ingatan episode capture` CLI and opt-in MCP `capture_episode` + cross-harness skill `~/.agents/skills/ingatan-memory/SKILL.md`. | Full runtime automation on hook/plugin-capable harnesses, clean generic CLI/MCP contract for hookless or future harnesses, zero background daemons, strict adherence to Ingatan's 8-tool default budget. | **Selected.** |

---

## 4. Detailed Architecture & Design

### 4.1 Executable & `INGATAN_HOME` Resolution
GUI and IDE harnesses (such as Antigravity, or Codex/OpenCode launched from desktop sessions) often do not inherit interactive shell `PATH`.
- Add `resolve_ingatan_command()` in `integrations/_shared.py`:
  - Prefer the resolved absolute executable path if running from an installed script (`Path(sys.argv[0])` when it exists as a file and its stem is `ingatan`), else `shutil.which("ingatan")`, else `"ingatan"`.
  - When writing MCP/hook/plugin entries, store the resolved executable path (or `"ingatan"` when tests explicitly override/expect bare command in project `.mcp.json` — keep `claude_code.install.SERVER_ENTRY` backwards-compatible for existing tests!).
  - If `INGATAN_HOME` is explicitly set in the environment at setup time, propagate `INGATAN_HOME` into generated `env` / `environment` blocks so servers/hooks launched by GUI harnesses use the exact same store.

### 4.2 Scope Resolution in Global Mode
- Generated global configs set `INGATAN_AGENT=<harness>` (`claude-code`, `codex`, `opencode`, `pi`, `antigravity`) without hardcoding `INGATAN_BUSINESS`, so **each workspace's `.ingatan.toml` automatically selects the project's business** when the harness launches `ingatan` in that workspace.
- Optional fallback: if `ingatan brief`, `ingatan hook`, or `ingatan episode capture` runs in a directory without any `.ingatan.toml` (and no `INGATAN_BUSINESS`), `ingatan hook` already exits `0` silently (and logs/skips); `ingatan episode capture` returns a clean `ConfigError` (exit non-zero for direct CLI calls) or `--quiet-unscoped` flag (exit `0` with no-op) for TS plugins so opening an unconfigured directory never breaks chat turns in OpenCode/Pi!
- `ingatan setup --all`:
  - Does **not** require a local `.ingatan.toml` in `cwd` if `--business` is not passed (skips `_init_project`, configures all detected global harnesses, and runs global checks in `doctor`).
  - If `--business` is passed (or `.ingatan.toml` already exists in `cwd`), `_init_project` runs as before and optional `--semantic` can still be configured.

### 4.3 Scope Config for Optional MCP Capture (`src/ingatan/scope/`)
- Add `EpisodesConfig(mcp_capture: bool = False)` and `resolve_episodes_config(start, env)` following the exact pattern of `resolve_feedback_enabled` / `resolve_consolidate`:
  - Reads `[episodes] mcp_capture = true|false` from `<INGATAN_HOME>/config.toml` and `INGATAN_MCP_CAPTURE` env var (env wins).
  - Never read from project `.ingatan.toml` (warn or ignore if present there, matching `[hooks]` / remote `[embeddings]`).

### 4.4 CLI Additions (`src/ingatan/cli/`)
1. **`ingatan episode capture`** (new `episode` Typer group in `cli/cmd_memory.py` or `cli/cmd_episodes.py`):
   - Options: `--user TEXT`, `--assistant TEXT`, `--session ID`, `--stdin-json`, `--json`, `--quiet-unscoped`, `--business`, `--agent`.
   - `--stdin-json` reads `{"user_text": ..., "assistant_text": ..., "session_id": ...}` (also accepts `prompt`/`response` aliases? Keep strict documented keys `user_text`, `assistant_text`, `session_id` to avoid ambiguity).
   - Strips `<private>`, `<ingatan-context>`, `<system-reminder>` blocks via `strip_blocks`, calls `redact`, and delegates to `episodes.capture(ctx, user_text=..., assistant_text=..., session=...)`.
   - Returns `{"captured": true, "episode_id": ..., "signal": ...}` with `--json` (or `{"captured": false, "reason": "unscoped"}` when `--quiet-unscoped` and no business scope resolves).
2. **`--json` on write/history CLI commands** (`remember`, `supersede`, `confirm`, `retract`, `history` in `cmd_memory.py`):
   - Preserves existing human-readable stdout by default; when `--json` is passed, prints deterministic JSON (`id`, `status`/`op`, `tier`, `text`, `conflicts`, `proposal_id` as applicable).
   - Enables the Pi Code TypeScript extension (and scripts) to invoke Ingatan tools cleanly without parsing prose.
3. **Hook Runner Compatibility (`ingatan hook <event>`)**:
   - Extend `integrations/claude_code/hooks.py` (or factor shared payload logic into `integrations/_hooks.py` imported by `claude_code/hooks.py`) so `UserPromptSubmit` and `Stop` pair using `prompt_id` **or** `turn_id` (used by Codex CLI), and gracefully support `last_assistant_message` and `transcript_path` when present.
   - Support `--client` optional tag or rely on `INGATAN_AGENT` passed via hook env/command (`ingatan hook session-start`, `ingatan hook user-prompt`, `ingatan hook stop`).
4. **Setup & Status Commands (`src/ingatan/cli/cmd_server.py`)**:
   - `ingatan setup`:
     - `--client` values: `claude-code`, `codex`, `opencode`, `pi`, `antigravity`, `hermes`, `all`, `none`.
     - `--all`: equivalent to `--client all`.
     - `--scope`: `auto | global | project` (default `auto`).
       - `auto`: `project` when `--client claude-code` is used alone (preserving full backwards compatibility with existing `.mcp.json` / `.claude/settings.json` behavior and tests); `global` when `--client all`/`--all` or `--client` is `codex`, `opencode`, `pi`, or `antigravity`.
       - Explicit `--scope global` with `--client claude-code` writes `~/.claude.json` and `~/.claude/settings.json`.
   - `ingatan integrations status` (and one-line summary in `ingatan doctor`):
     - Lists each harness (`claude-code`, `codex`, `opencode`, `pi`, `antigravity`, `hermes`), whether it was detected on the machine, MCP registration state, hook/plugin/skill state, and any warnings (e.g., Codex `/hooks` approval reminder if `hooks.json` was newly created, or missing executable on `PATH`).

### 4.5 Optional MCP Tool (`src/ingatan/mcp/server.py`)
- When `episodes.mcp_capture` is `True` and `not read_only`:
  - Register `capture_episode(user_text: str, assistant_text: str, session_id: str | None = None) -> dict[str, Any]` calling `strip_blocks`, `redact`, and `episodes.capture`.
  - Default remains `False` so default MCP servers continue exposing the exact 8 tools (`brief`, `recall`, `remember`, `supersede`, `confirm`, `retract`, `forget`, `history`).
- Add a concise generic note to `INSTRUCTIONS`? No — keep `INSTRUCTIONS` concise to avoid inflating schema/instruction token overhead; harness behavior lives in hooks, plugins, extensions, and `SKILL.md`.

### 4.6 Per-Harness Adapters (`src/ingatan/integrations/`)

#### A. Shared Helpers (`integrations/_shared.py`)
- `ConfigChange(path, before, after, note="")`, `diff_lines(change)`, `write_change(change)` (moved/shared from `claude_code/install.py`, re-exported from `claude_code/install.py` for zero breakage).
- `resolve_ingatan_command() -> str` and `base_env(agent: str, home: str | None) -> dict[str, str]`.
- `merge_json_server(...)` preserving indentation and CRLF/LF line endings.
- `merge_toml_sections(...)`: section-aware TOML updater for Codex `config.toml` that:
  - Preserves existing user tables, keys, and comments outside Ingatan's section.
  - Inserts `[mcp_servers.ingatan]` and `[features]` (`hooks = true`, preserving any existing `[features]` table without duplicating headers) cleanly below top-level keys (respecting Codex's TOML rule that top-level keys come before `[table]` headers!).
  - Parses the resulting TOML string with stdlib `tomllib.loads` before returning `ConfigChange`, raising `ConfigError` if the source TOML is invalid or the result fails validation.
- `merge_managed_markdown(path, block_id, body)`: upserts content between `<!-- ingatan:start -->` and `<!-- ingatan:end -->` without touching user-written text outside those markers.

#### B. Harness Detection (`integrations/detect.py`)
Checks both config directories (`~/.claude`, `~/.codex`, `~/.config/opencode`, `~/.pi`, `~/.gemini/antigravity`, `~/.hermes`) and binaries (`shutil.which("claude")`, `"codex"`, `"opencode"`, `"pi"`, `"agy"`, `"hermes"`). Reports detected status + path list cleanly.

#### C. Claude Code (`integrations/claude_code/`)
- **Project scope** (`--scope project` / default single `--client claude-code`): unchanged (`.mcp.json` + `.claude/settings.json`).
- **Global scope** (`--scope global` / `--all`):
  - `~/.claude.json`: merges `mcpServers.ingatan` (`{"type": "stdio", "command": cmd, "args": ["serve"], "env": {"INGATAN_AGENT": "claude-code", ...}}`) without touching other top-level keys or `projects`.
  - `~/.claude/settings.json`: merges `hooks` (`SessionStart`, `UserPromptSubmit`, `Stop`) running `<cmd> hook <event>`.

#### D. Codex CLI (`integrations/codex/`)
- `~/.codex/config.toml`: adds `[mcp_servers.ingatan]` (`command`, `args = ["serve"]`, `env = { INGATAN_AGENT = "codex", ... }`) and ensures `hooks = true` under `[features]`.
- `~/.codex/hooks.json`: merges `hooks` (`SessionStart`, `UserPromptSubmit`, `Stop`) running `<cmd> hook <event>` with `INGATAN_AGENT=codex` (using wrapper helper or inline env/command compatible with Windows and POSIX).
  - Note in `ConfigChange.note`: remind user to run `/hooks` in Codex to approve newly added hooks.

#### E. OpenCode (`integrations/opencode/`)
- `~/.config/opencode/opencode.json`: merges `mcp.ingatan`:
  ```json
  {
    "type": "local",
    "command": ["<ingatan-cmd>", "serve"],
    "environment": { "INGATAN_AGENT": "opencode" },
    "enabled": true
  }
  ```
- `~/.config/opencode/plugins/ingatan.ts`: self-contained TypeScript plugin (written atomically when missing or outdated via a managed header comment `// ingatan-plugin-version: 1`, never overwriting user-modified custom plugins without warning/diff):
  - Tracks latest user prompt per `sessionID` from `chat.message` (or message events) and latest assistant final text.
  - On `experimental.chat.system.transform`: injects `ingatan brief` once per session (cached per `sessionID` in memory, calling `execFileSync` / async `execFile` on `<ingatan-cmd> brief --json` with workspace `cwd` and `INGATAN_AGENT=opencode`, failing silently if unscoped or on error).
  - On `session.idle`: calls `<ingatan-cmd> episode capture --stdin-json --quiet-unscoped` with `{user_text, assistant_text, session_id}` (deduped per turn id so repeated idle events do not double-capture).

#### F. Pi Code (`integrations/pi/`)
- `~/.pi/agent/extensions/ingatan.ts`: self-contained TypeScript extension (no external npm deps beyond Pi's runtime `ExtensionAPI` and `node:child_process`, using raw JSON Schema objects for tool parameters so it has zero external TypeBox import fragility — or left to the builder to match Pi's runtime parameter schema check):
  - Registers tools: `ingatan_brief`, `ingatan_recall`, `ingatan_remember`, `ingatan_supersede`, `ingatan_confirm`, `ingatan_retract`, `ingatan_history` invoking `<ingatan-cmd> ... --json` in `ctx.cwd` with `INGATAN_AGENT=pi`.
  - On `before_agent_start`: once per session, fetches `ingatan brief --json` and appends the brief block to context/system prompt (failing silently if unscoped).
  - On `agent_end`: extracts the last user prompt and last final assistant text from the turn's messages and runs `ingatan episode capture --stdin-json --quiet-unscoped` asynchronously/safely.

#### G. Antigravity & Cross-Harness Skill (`integrations/antigravity/`)
- `~/.gemini/antigravity/mcp_config.json`: merges `mcpServers.ingatan` (`{"command": cmd, "args": ["serve"], "env": {"INGATAN_AGENT": "antigravity", ...}}`).
- `~/.agents/skills/ingatan-memory/SKILL.md`: standard cross-harness skill instructing agents (Antigravity, Codex, OpenCode, etc.) to:
  1. Call `brief` once at session start if not already injected.
  2. Call `recall` before answering questions about past decisions, architecture, or preferences.
  3. Call `remember` (usually `tier="business"`) for durable decisions, rules, and outcomes.
  4. When `[episodes] mcp_capture = true` is active (or via `ingatan ingest` for markdown summaries), capture key session takeaways cleanly.
- `~/.gemini/GEMINI.md`: optional managed block (`<!-- ingatan:start --> ... <!-- ingatan:end -->`) reminding Antigravity to use `ingatan` MCP tools automatically at session start and on durable decisions.

#### H. Hermes (`integrations/hermes/`)
- Keep existing `mcp_block` printing and `MemoryProvider` plugin; add Hermes detection to `integrations/detect.py` and `ingatan integrations status` so `ingatan setup --all` recognizes Hermes and prints/points to its block cleanly without corrupting YAML.

---

## 5. Testing & Verification Plan

All tests must run inside isolated `tmp_path` and temporary `INGATAN_HOME` (never touching real user `~/.claude*`, `~/.codex*`, `~/.config/opencode*`, `~/.pi*`, `~/.gemini*`, or `~/.ingatan`):
1. **Unit tests for `_shared.py` & `detect.py`**:
   - JSON merge (new file, existing keys preserved, CRLF preserved, invalid JSON raises `ConfigError`, idempotent second run).
   - TOML merge (empty file, top-level keys preserved above `[mcp_servers.ingatan]` and `[features]`, existing `[features]` table merged without duplicate section headers, invalid TOML raises `ConfigError`, idempotent second run).
   - Managed Markdown merge (`<!-- ingatan:start/end -->` created, updated in place, user prose preserved).
   - Harness detector with mocked home dir & `PATH`.
2. **Adapter tests per harness** (`claude_code`, `codex`, `opencode`, `pi`, `antigravity`):
   - `ConfigChange` generation, idempotency, malformed config handling, Windows & POSIX executable paths.
   - Codex `turn_id` hook payload pairing in `hooks.py`.
   - OpenCode & Pi TypeScript templates syntax/contract checks (matching exact CLI flags & JSON shapes; optional `node` syntax smoke check if available).
3. **CLI & MCP tests**:
   - `ingatan episode capture` (CLI flags + `--stdin-json`, `<private>`/`<ingatan-context>` stripping, redaction, `--quiet-unscoped`).
   - `--json` flags on `remember`, `supersede`, `confirm`, `retract`, `history`.
   - `capture_episode` MCP tool: absent by default (`len(tools) == 8`), present only when `[episodes] mcp_capture = true` / `INGATAN_MCP_CAPTURE=1`, blocked in `read_only` mode, project `.ingatan.toml` cannot enable it.
   - `ingatan setup --all --yes` and `ingatan integrations status` end-to-end in isolated fake home + `INGATAN_HOME`.
4. **Full repository gates**:
   - `pytest`, `ruff check .`, `ruff format --check .`, `pyright`, `python -m evals`, and `tests/test_invariants_page.py`.

---

## 6. Left to the Builder

1. Exact Windows vs POSIX quoting/env invocation in Codex `hooks.json` (e.g., whether Codex on Windows supports `"env"` inside hook handler objects or passes environment via wrapper/CLI flag `--agent codex` on `ingatan hook`). Builder should verify Codex's `hooks.json` handler schema and prefer passing `--agent codex` directly if `env` in hook entries is not universal across platforms.
2. Exact Pi Code `ExtensionAPI` `registerTool` schema helper (plain JSON schema object vs bundled TypeBox if Pi provides `@sinclair/typebox` in its global module resolution) and verifying the `agent_end` / `before_agent_start` event property names against the installed Pi version.
3. Exact OpenCode plugin `chat.message` / `session.idle` payload property extraction (`event.properties?.sessionID` vs `event.data`) against the installed OpenCode plugin SDK types.
4. Updating `docs/` (`README.md`, per-harness setup guides, `CHANGELOG.md` under `## [Unreleased]`, and `docs/INVARIANTS.md` if new invariant guard tests are added).
