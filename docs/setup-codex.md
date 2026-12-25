# Set up Ingatan in Codex

Codex integrates through the same eight MCP tools (`brief`, `recall`, `remember`,
`supersede`, `confirm`, `retract`, `forget`, `history`) plus Codex CLI lifecycle
hooks when configured via `ingatan setup`:

```bash
ingatan setup --client codex --yes
# or configure every detected harness on this machine:
ingatan setup --all --yes
```

Inspect installation state with `ingatan integrations status`.

Marks follow the other guides: **not verified** means the TOML/hook pattern follows
Codex CLI conventions and has not been run end-to-end against a live Codex session
on every platform. On 2026-12-25 a headless session of Codex 0.179.0 on Linux, with a
stand-in model, ran the hooks as installed here: the brief reached the model, the turn and
a failed command were captured, and the eight tools were offered.

## Local (stdio): automatic setup or manual config

```
uv tool install ingatan          # or: pip install ingatan
```

Give a project its own scope (or set global defaults):

```toml
# .ingatan.toml
business = "tokoku"
agent = "codex"
```

Running `ingatan setup --client codex --yes` atomically merges the following into
`~/.codex/config.toml` and `~/.codex/hooks.json` without overwriting other tables:

1. `[mcp_servers.ingatan]` (`command = "ingatan"`, `args = ["serve"]`, `env = { INGATAN_AGENT = "codex" }`).
2. `[features] hooks = true` (Codex enables hooks by default; the key is written so they stay on).
3. `~/.codex/hooks.json` entries for `SessionStart`, `UserPromptSubmit`, `Stop`, `PostToolUse`
   (matcher `Bash`; with `[hooks] usage_reminder` on also `mcp__ingatan__.*`), `PreCompact`, and `SubagentStart`, in the nested shape
   Codex documents (`{"hooks": {"Stop": [{"hooks": [{"type": "command", "command": "..."}]}]}}`),
   each running `ingatan hook --harness codex --agent codex <event>`. Hooks written flat by an older
   version are wrapped into that shape. Approve new hooks once with `/hooks` in Codex.
   Running `ingatan setup` again adds the events an older install does not have.

   Codex has no `PostToolUseFailure`; failed commands arrive on `PostToolUse`, with their
   output but without their exit code. Ingatan reads the code from the `CommandExecution` item
   that Codex has written to its session file by then (**verified** with Codex 0.179.0, headless);
   where neither says how the command ended, no receipt is made.

   Turns that `Stop` never saved are rescued, and `[hooks] usage_reminder` works, as in
   [setup-claude-code.md](setup-claude-code.md); a reply is read back only from the `Stop`
   payload, so a turn of a crashed session is saved with the prompt alone. With
   `[hooks] file_recall = true`, setup also adds a `PreToolUse` hook (matcher
   `apply_patch|Edit|Write`) that reads the file names from the patch. **Not verified** in a
   live Codex session.

The installer does not touch `notify` or `developer_instructions`.

Manual `~/.codex/config.toml` snippet (add `INGATAN_BUSINESS = "tokoku"` if no project `.ingatan.toml` exists):

```toml
[mcp_servers.ingatan]
command = "ingatan"
args = ["serve"]
env = { INGATAN_BUSINESS = "tokoku", INGATAN_AGENT = "codex" }
```

To restrict Codex to read-only tools (`brief`, `recall`, `history`), pass `args = ["serve", "--read-only"]` (or set `INGATAN_READ_ONLY = "1"`). The same database (`~/.ingatan/tokoku.db` + `global.db`) is shared across harnesses on this machine; agent notes are still separated per agent name.

## Remote (HTTP): no local install

One Ingatan server on a machine you control serves every device
(see `docs/setup-http.md`). Each device gets its own token:

```
# on the server (add --read-only for brief/recall/history only)
ingatan token add --business tokoku --agent codex --label "Laptop"
```

Point Codex at the `/mcp` endpoint with the token as a header
(*not verified* — key names follow the streamable-HTTP pattern):

```toml
[mcp_servers.ingatan]
url = "https://memory.example.net/mcp"
http_headers = { Authorization = "Bearer <token>" }
```

On a private network (Tailscale, WireGuard) use the private address
instead, e.g. `http://100.64.0.7:8765/mcp`, and keep Ingatan behind TLS
or the private network. A token maps to exactly one business and one
agent; the client cannot choose or change its scope.

## What does not work yet

- Hooks and the Hermes plugin read the local database; they do not talk
  to the HTTP server, so there is no automatic brief or capture over HTTP.
- Remote CLI commands (`log`, `diff`, `undo`, `forget`, proposal review)
  run on the server machine with `INGATAN_HOME` pointed at the server's
  data folder.
- No accounts or OAuth — static bearer tokens only.
