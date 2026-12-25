# Set up Ingatan in OpenCode

One command configures OpenCode's MCP server and native session plugin:

```bash
ingatan setup --client opencode --yes
# or set up every installed harness:
ingatan setup --all --yes
```

Inspect status anytime with `ingatan integrations status`.

## What `setup --client opencode` writes

1. **Global config** (`~/.config/opencode/opencode.json`, or below `$XDG_CONFIG_HOME` when that is set):
   Merges `mcp.ingatan` (`type = "local"`, `command = ["ingatan", "serve"]`, `environment = { "INGATAN_AGENT": "opencode" }`) and `instructions` pointing to the generated instruction snippet without disturbing unrelated settings.
2. **Native TypeScript plugin** (`~/.config/opencode/plugins/ingatan.ts`):
   *Pattern verified against OpenCode plugin conventions.* Calls `ingatan` CLI subcommands (`brief --json --offer-episodes`, `recall`, `episode capture --stdin-json`) on session start, prompt submission, completion (`session.idle`), and pre-compaction (`experimental.session.compaction`) without running an extra background daemon.

Because no daemon is spawned, scoped projects read `<CWD>/.ingatan.toml` automatically, and unscoped directories stay clean (`--quiet-unscoped`).
