# Set up Ingatan in Antigravity

Antigravity supports both the Ingatan MCP server and native lifecycle hooks + global agent skill installed by a single setup command:

```bash
ingatan setup --client antigravity --yes
# or configure every detected harness on the machine:
ingatan setup --all --yes
```

`ingatan integrations status` inspects whether the Antigravity MCP entry, plugin hooks, skill, and optional `GEMINI.md` instruction block are installed. `MCP` means the shared file, `MCP (older IDE)` the older one. It says `ready` only when the server is in the shared file (or in the plugin folder), the plugin and its hooks are there, nothing of it is turned off, and the program they start exists.

## What `setup --client antigravity` installs

1. **Global MCP registration** (`~/.gemini/config/mcp_config.json`):
   Adds the `ingatan` stdio server (`command = "ingatan"`, `args = ["serve"]`, `env = { "INGATAN_AGENT": "antigravity" }`) while keeping any other MCP servers intact. This is the file the `agy` CLI and every current Antigravity read (**verified** with `agy` 1.6.4: `agy mcp add` writes it and `agy mcp list` shows only it).
   An IDE from before that folder reads `~/.gemini/antigravity/mcp_config.json`. When the folder `~/.gemini/antigravity/` exists, the entry is added there too; the folder is never created. **Not verified** with such an IDE.
   Versions of Ingatan before this change wrote only the older file, so the CLI never loaded the server: run setup once more. An `ingatan` entry of your own in the older file is copied, not replaced.
2. **Native plugin & hooks** (`~/.gemini/config/plugins/ingatan/`):
   - `plugin.json` (verified against Antigravity plugin discovery layout; omit duplicate `mcp_config.json` inside the plugin folder so Antigravity does not launch two servers).
   - `hooks.json` wiring `SessionStart`, `PreInvocation`, `PostToolUse` (matcher `run_command`), and `Stop` (`ingatan hook --harness antigravity --agent antigravity <event>`).
   - `rules/AGENTS.md` & `skills/ingatan-memory/SKILL.md` guiding fallback CLI/tool memory workflow.
3. **Cross-agent global skill** (`~/.agents/skills/ingatan-memory/SKILL.md`).
4. **Global instruction block** (`~/.gemini/GEMINI.md`, skipped with `--no-write-gemini-md`): adds an idempotent `<!-- ingatan:start --> ... <!-- ingatan:end -->` memory block without touching surrounding notes.

## Scope behavior

`PostToolUse` keeps receipts of verification and failed commands, reading the exit code from the
result text (`Command exited with code N`; **not verified** beyond the documentation example).
Antigravity has no `PreCompact`, `SubagentStart` or failed-call event, and its `PostToolUse`
cannot add context, so subagent briefs and failure recall are not available there.

Antigravity runs across folders on your machine. `ingatan hook` exits silently (`0`) without writing anything when a folder has no confirmed `.ingatan.toml` (or `INGATAN_BUSINESS`), and scoped projects record turns directly into `<business>.db` under agent `antigravity`. Run `ingatan init` once in a project folder so its `.ingatan.toml` is registered.
