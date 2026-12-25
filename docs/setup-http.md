# Set up Ingatan in HTTP mode

One Ingatan server on a machine you control (a VPS or a home server) serves the same memory
to every device and harness you work on. A laptop connects with a URL and a token; it does
not need the `ingatan` package.

The design is in [HTTP_MODE.md](HTTP_MODE.md). Stdio mode stays the default and is
unchanged: `ingatan serve` with no flag still starts the stdio server.

Marks used below follow the other setup guides: **verified** means a test in this repository
exercises it (the HTTP tests drive the server in process plus one real loopback socket
round-trip in `tests/mcp/test_http_socket.py`: connect, initialize, tools/list and
remember/recall over TCP). **not verified** means nobody ran it end to end yet: no real
client, reverse proxy or Tailscale network has been used with this server.

## 1. Install and create a token

On the server machine:

```
uv tool install ingatan          # or: pip install ingatan
ingatan token add --business kopi --agent claude-mac --label "MacBook"
ingatan token add --business kopi --agent support-bot --label "Support" --read-only
```

`token add` prints the token once, on its own line. Copy it then. Only its SHA-256 hash is
stored, in `<INGATAN_HOME>/tokens.json` (default `~/.ingatan/tokens.json`), which is not part
of any business database and is never returned by a tool. Whenever any token is created with
`--read-only`, `tokens.json` is written in format version 2 (`{"version": 2, "entries": [...]}`)
so older Ingatan builds fail closed instead of ignoring `read_only` and granting write access.

A token maps to exactly one business and one agent. It is the HTTP equivalent of
`.ingatan.toml`: the client cannot choose or change its scope. Make one token per device or
harness, so you can revoke one without touching the others.

```
ingatan token list               # id, business, agent, created, label. Never the token.
ingatan token revoke t_1a2b3c4d  # the running server rejects it from the next request on
```

Two tokens for the same business and different agents see the same business and global
facts and their own agent notes, like two local agents. `ingatan doctor` reports how many
tokens exist (zero is fine).

## 2. Start the server

```
ingatan serve --http                                    # 127.0.0.1:8765, this machine only
ingatan serve --http --read-only                        # read-only tools only (brief, recall, history)
ingatan serve --http --host 0.0.0.0 --port 9000         # all interfaces
ingatan serve --http --forwarded-allow-ips 10.0.0.0/8   # trust X-Forwarded-For from a non-loopback proxy
```

- The MCP endpoint is `/mcp`. `GET /healthz` answers `200 {"status": "ok"}` without a token
  and says nothing else.
- `/mcp` answers `POST` only (stateless JSON mode). Any other method with a valid token gets
  `405` with `Allow: POST`; without a token every method gets `401` first.
- At most 200 connections are served at once, and an idle keep-alive connection is closed
  after 5 seconds. A reverse proxy in front should also time out slow request headers.
- A remote client sees a document excerpt's folder and file name (`docs/a.md`), not the full
  path on the server. `recall` shows the source document of a fact, and `history` the
  `document` and `path` of a logged change, as the file name only.
- The server refuses to start when no token exists. The message names `ingatan token add`.
- A bind host other than a loopback address prints one warning line to stderr: the traffic is
  not encrypted unless a reverse proxy or a private network is in front.
- HTTP mode does not read `.ingatan.toml`, `INGATAN_BUSINESS` or `INGATAN_AGENT`. The scope of
  each request comes from its token, while shared defaults (`[brief].token_budget`,
  `[brief].episode_share`, `require_approval`, `[server].read_only`, `[embeddings]`) are inherited from `<INGATAN_HOME>/config.toml` and
  reloaded automatically when that file changes. `INGATAN_REQUIRE_APPROVAL` and `INGATAN_READ_ONLY`
  from the environment override `require_approval` and `[server] read_only` in `config.toml`
  (matching stdio and CLI precedence), and `INGATAN_HOME` still selects the data folder.
- **Read-only mode (`--read-only`, `[server] read_only = true`, `INGATAN_READ_ONLY=1`, or a
  `--read-only` token; the environment variable overrides the config file, while a read-only token
  and `--read-only` always force read-only):** exposes only `brief`, `recall`, and `history`, hides all write tools,
  opens existing SQLite files with `PRAGMA query_only = ON` without creating or migrating them
  (run an `ingatan` command once first if a database needs initialization), forces `touch=False`
  on `recall`, and disables episode offers/purging on `brief`.
- **Per-session recall ledger (`Mcp-Session-Id` / `X-Ingatan-Session`):** when clients use
  `recall(skip_served=True)`, HTTP mode isolates the in-memory session recall ledger per
  `(token, session_id)` using the `Mcp-Session-Id` or `X-Ingatan-Session` request header (up to
  512 active ledgers). The server is stateless: requests without either header get a fresh empty
  ledger per request, so `skip_served` has nothing to skip. Send one of the headers on every
  request to use it.
- **Shared embedding model (low RAM):** when the optional local embedding provider is
  enabled, all businesses and agents served by one HTTP process share a single loaded
  model (automatically unloaded after `idle_unload_seconds`, default 300s), instead of
  loading one copy per stdio agent process. See [EMBEDDINGS.md](EMBEDDINGS.md).
- Requests above 1 MiB are refused with `413`. A missing, malformed or unknown token gets
  `401` with `WWW-Authenticate: Bearer`; the body does not say which of the three it was. If
  opening a scope's SQLite database fails, `/mcp` answers `503 {"error": "service unavailable"}`.
  A valid token also gets that `503` while `<INGATAN_HOME>/config.toml` cannot be read or
  holds an invalid setting, and the server prints the error to stderr, once per distinct
  error.
- Requests without a valid token are throttled per client IP: after 30 of them within a
  minute, the next ones get `429` until the earlier ones are a minute old. A request with a
  valid token is never counted or throttled, so others on the same IP cannot lock a client
  out. The client IP is the peer address. Behind a proxy, name the proxy's address with
  `--forwarded-allow-ips` or `INGATAN_HTTP_FORWARDED_ALLOW_IPS` (for example `127.0.0.1`):
  only then is `X-Forwarded-For` used, and only from that address.
- The server makes no outbound network call, unless a remote embedding provider
  (`ollama`, `openai`, `gemini`) is configured in `[embeddings]`.

Run it under your service manager so that it restarts, for example the systemd
unit in `deploy/ingatan.service` (copy it to `/etc/systemd/system/`, adjust
`User`, `INGATAN_HOME` and the binary path, then `enable --now`). The unit
binds Ingatan to loopback only; TLS belongs to the proxy in §3.

## 3. Encryption: reverse proxy or private network

Ingatan does not terminate TLS. A bearer token sent over plain HTTP across the internet can
be read by anyone on the path. Use one of these:

- **Private network (Tailscale, WireGuard).** Keep the default `127.0.0.1` bind and let the
  network layer reach it, or bind to the address of the private interface with `--host`.
  Nothing is exposed to the public internet. (*not verified*)
- **Reverse proxy with TLS.** Keep Ingatan on `127.0.0.1` and put Caddy, nginx or similar in
  front. The proxy must pass `/mcp` and `/healthz` through unchanged, disable response
  buffering for streamable HTTP, and forward the `Authorization` header. Ready-to-adapt
  examples: `deploy/Caddyfile` and `deploy/nginx-ingatan.conf`. A minimal Caddyfile:
  (*not verified*)

  ```
  memory.example.net {
      reverse_proxy 127.0.0.1:8765
  }
  ```

  If your reverse proxy sits on another host or container bridge (not `127.0.0.1` / `::1`),
  pass `--forwarded-allow-ips <proxy-ip-or-cidr>` (or set `INGATAN_HTTP_FORWARDED_ALLOW_IPS`)
  so failed-auth throttling distinguishes individual clients instead of throttling the proxy IP.

The SDK's own Host and Origin check (DNS-rebinding protection) is switched off on purpose,
because the real hostname is not known to Ingatan and every request to `/mcp` already needs
a token that a web page does not have.

## 4. Connect Claude Code

On the laptop, no `ingatan` install needed:

```
claude mcp add --transport http ingatan https://memory.example.net/mcp \
  --header "Authorization: Bearer <token>"
```

For a server on a private network use its address instead, for example
`http://100.64.0.7:8765/mcp`. Add `--scope project` or `--scope user` as you would for any
MCP server. (*not verified*: the flags follow the Claude Code documentation; no real session
has used this server yet.)

Any other MCP client that supports streamable HTTP and a custom `Authorization` header works
the same way: URL `.../mcp`, header `Authorization: Bearer <token>`. For Codex see
[`docs/setup-codex.md`](setup-codex.md).

The agent has to call `brief` itself at the start of a session, as the tool description says.

## Backup and upgrades

What to copy and in what order (stop servers first, or use `sqlite3 .backup`),
how `doctor` confirms a restore, and how to upgrade and restart:
[`docs/backup-restore.md`](backup-restore.md).

## What does not work yet

- **Hooks.** The Claude Code hooks keep reading the local database. They do not talk to the
  HTTP server, so there is no automatic brief injection and no automatic capture of turns
  over HTTP.
- **Hermes plugin.** Same: it reads the local database.
- **Remote CLI.** `ingatan proposals`, `log`, `diff`, `undo` and `forget` run on the server
  machine, with `INGATAN_HOME` pointing at the server's data folder. Business and global
  facts that agents propose over HTTP wait there for your approval.
- **Sync and offline use.** There is one database on the server. Two databases are not
  merged, and a laptop without a connection has no memory.
- **Accounts and OAuth.** Static bearer tokens only.
