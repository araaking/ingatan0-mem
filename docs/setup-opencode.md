# Set up Ingatan in OpenCode

One command configures OpenCode's MCP server and the session plugin, for OpenCode 1 and 2:

```bash
ingatan setup --client opencode --yes
# or set up every installed harness:
ingatan setup --all --yes
```

Inspect status anytime with `ingatan integrations status`.

## What `setup --client opencode` writes

1. **Global config** (`~/.config/opencode/opencode.json`, or below `$XDG_CONFIG_HOME` when that is
   set): `mcp.ingatan` (`type = "local"`, `command = ["ingatan", "serve"]`,
   `environment = { "INGATAN_AGENT": "opencode" }`). Everything else in the file stays as it is. A
   server that is already there, as `mcp.ingatan` or as `mcp.servers.ingatan` (what
   `opencode mcp add` of OpenCode 2 writes), is left alone. A file with comments cannot be merged
   into: run `opencode mcp add --global ingatan -- ingatan serve`.
2. **TypeScript plugin** (`~/.config/opencode/plugins/ingatan.ts`), which calls the `ingatan`
   command and runs no daemon:
   - The brief of the session, wrapped in `<ingatan-context>`, is part of the system prompt of every
     request to the model. It is fetched once per session. A subagent's session gets it without
     the offer of episodes to digest.
   - When a turn is over, what the user typed and the last text of the reply are captured. The
     prompt of a subagent's session is not: an agent wrote it.

Scoped projects read `<CWD>/.ingatan.toml`, and unscoped directories stay clean
(`--quiet-unscoped`).

**Upgrading:** run setup again after an upgrade from Ingatan 0.5. The earlier plugin put the brief
into the first request of a session only, which in OpenCode 1 is the one that makes up the
session's title, so the model never saw it; OpenCode 2 does not run that plugin at all.
`ingatan integrations status` names it when it is still there.

**Verified** on 2026-12-25 on Linux with headless sessions (`opencode run`) and a stand-in model:
OpenCode 1.18.28, 1.19.6 and 2.6.6 loaded the plugin, sent the brief with both requests of a turn
that called a tool, connected the MCP server, and the turn was stored. **Not verified**: the
terminal and desktop interfaces, Windows and macOS.
