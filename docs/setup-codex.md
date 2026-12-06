# Set up Ingatan in Codex

Codex is treated like any other MCP client: it connects to the same eight
tools (`brief`, `recall`, `remember`, `supersede`, `confirm`, `retract`,
`forget`, `history`) over stdio locally or streamable HTTP remotely. Codex has no
Ingatan hooks, so there is no automatic brief injection or turn capture —
the agent calls `brief` itself at the start of a session, as in HTTP mode.
Marks follow the other guides: **not verified** means the pattern below
follows MCP client conventions and has not been run with Ingatan against
a real Codex yet.

## Local (stdio): install and scope

```
uv tool install ingatan          # or: pip install ingatan
```

Give the project a scope (or set env variables instead):

```toml
# .ingatan.toml
business = "tokoku"
agent = "codex"
```

Then add the server to your Codex MCP configuration. Codex reads
`~/.codex/config.toml`; the table below is the usual shape — verify the
exact keys against your Codex version (*not verified*):

```toml
[mcp_servers.ingatan]
command = "ingatan"
args = ["serve"]
env = { INGATAN_BUSINESS = "tokoku", INGATAN_AGENT = "codex" }
```

`INGATAN_BUSINESS` and `INGATAN_AGENT` are required in the block: Codex
does not pass your shell environment to the server. To restrict Codex to read-only tools
(`brief`, `recall`, `history`), pass `args = ["serve", "--read-only"]` (or set
`INGATAN_READ_ONLY = "1"`). The same database (`~/.ingatan/tokoku.db` + `global.db`) is
shared with Claude Code and Hermes on this machine; agent notes are still separated per
agent name.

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
