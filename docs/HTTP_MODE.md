# HTTP mode (FR-58)

Status: a first version is built (`ingatan serve --http`); this document is its design, and `docs/setup-http.md` says how to run it. Local stdio mode stays the default and does not change.

## Goal

One Ingatan server on a machine the user controls (a VPS or a home server) serves the same
memory to every device and harness the user works on. A laptop connects with a URL and a
token; it does not need the `ingatan` package installed.

## Non-goals for this version

- No sync between two databases, no offline cache, no conflict merging.
- No TLS termination inside Ingatan. The user puts it behind a reverse proxy or a private
  network (Tailscale, WireGuard). The docs say so.
- No remote mode for the Claude Code hooks or the Hermes plugin. They keep reading the local
  database. Over HTTP the agent calls `brief` itself, as the tool description already says.
- No remote CLI. `ingatan proposals`, `log`, `undo`, `forget` run on the server machine.
- No user accounts, no OAuth. Static bearer tokens only.

## Behaviour

### Starting the server

```
ingatan serve                                                # stdio, unchanged
ingatan serve --read-only                                    # stdio, read-only tools only
ingatan serve --http                                         # 127.0.0.1:8765
ingatan serve --http --read-only                             # read-only HTTP server
ingatan serve --http --host 0.0.0.0 --port 9000
ingatan serve --http --forwarded-allow-ips 10.0.0.0/8        # proxy trust allowlist
```

- Transport: MCP streamable HTTP from the `mcp` SDK, at path `/mcp`.
- `GET /healthz` answers `200 {"status": "ok"}` with no auth and no other information.
- The server refuses to start in HTTP mode when no token exists. The message names
  `ingatan token add`.
- A bind host other than a loopback address prints one warning line to stderr that the
  traffic is not encrypted unless a proxy or private network is in front.
- HTTP mode does not read `.ingatan.toml`, `INGATAN_BUSINESS` or `INGATAN_AGENT`. The scope
  of each request comes from its token. `INGATAN_HOME` still selects the data folder.
- The server makes no outbound network call (NFR-3 holds in both modes).

### Tokens

A token maps to exactly one `(business, agent)` scope. This is the HTTP equivalent of
`.ingatan.toml`: the client cannot choose or change its scope.

```
ingatan token add --business kopi --agent claude-mac [--label "MacBook"] [--read-only]
ingatan token list
ingatan token revoke <token-id>
```

- `add` prints the token once. Format: `igt_` followed by 32 bytes from `secrets`, URL-safe
  base64 without padding. Only its SHA-256 hash is stored. Operations acquire both a thread
  lock and an advisory lock outside `<INGATAN_HOME>` so concurrent CLI calls never lose updates.
- Storage: `<INGATAN_HOME>/tokens.json`, written atomically (temp file, then `os.replace`),
  mode `0600` (`0700` parent folder) where the platform supports it. Each record: `id`
  (`t_` + 8 hex chars), `hash`, `business`, `agent`, `label`, `created`, and optional
  `read_only` (`true` when created with `--read-only`).
- **Format version 2 (fail-closed):** whenever any token has `read_only: true`, `tokens.json`
  is written as `{"version": 2, "entries": [...]}` (`FILE_VERSION = 2`). Older Ingatan builds
  that do not understand `read_only` refuse `version: 2` rather than silently granting write
  access.
- `business` and `agent` pass `validate_business` / `validate_agent`.
- `list` shows id, business, agent, label, created, and `[read-only]` when applicable. Never the token or the hash.
- `revoke` removes the record. A running server stops accepting the token on the next
  request (it re-reads the file when its mtime changes).
- The token file is not part of any business database and is never returned by a tool.

### Requests

- Every request to `/mcp` needs `Authorization: Bearer <token>`.
- Missing, malformed or unknown token: `401` with `WWW-Authenticate: Bearer` and a JSON body
  `{"error": "unauthorized"}`. The body does not say which of the three it was. Token lookup
  is by hash, compared with `hmac.compare_digest`.
- Failed-auth throttling trusts `X-Forwarded-For` from configured proxy IPs
  (`--forwarded-allow-ips` / `INGATAN_HTTP_FORWARDED_ALLOW_IPS`, defaulting to `127.0.0.1,::1`).
- The server accepts at most 200 simultaneous connections by default and answers `503` above
  that (`/healthz` included). Raise or lower it with `INGATAN_HTTP_LIMIT_CONCURRENCY` or
  `[server] http_limit_concurrency = N` in `<INGATAN_HOME>/config.toml` (a positive whole
  number; the environment wins).
- The token is never written to a log, an error message or stderr.
- A valid token routes the request to the MCP server of its scope. In normal mode, the eight
  default tools (plus opt-in `rate`, `consolidate`, `consolidate_done` when enabled), their
  descriptions and their results are identical to stdio mode. No tool gains a scope parameter.
- **Read-only mode (`--read-only`, `[server] read_only = true`, `INGATAN_READ_ONLY=1`, or a
  `--read-only` token):** `INGATAN_READ_ONLY` from the environment overrides `[server] read_only`
  of the home config; a read-only token and `--read-only` always force read-only, whatever the
  environment says. Registers only `brief`, `recall`, and `history` (with MCP
  `ToolAnnotations` setting `readOnlyHint`/`destructiveHint`/`openWorldHint`); write tools are
  hidden and refused. Databases are opened with `PRAGMA query_only = ON` without creating or
  migrating files, `recall` runs with `touch=False`, and `brief` sets `offer_episodes=False`
  without purging.
- **Per-session recall ledger isolation:** `recall(skip_served=True)` tracks facts already
  shown in the session using an in-memory `RecallLedger` keyed by `(token_signature, session_id)`
  from the `Mcp-Session-Id` or `X-Ingatan-Session` request header (up to `MAX_HTTP_LEDGERS = 512`
  LRU entries). The HTTP server is stateless: requests without either header receive a fresh
  empty ledger per request, so distinct clients never share session state and `skip_served` has
  nothing to skip for them. A client that wants `skip_served` over HTTP must send one of the
  headers on every request.
- Two tokens for the same business and different agents see the same business and global
  facts and their own agent notes, exactly like two local agents today.
- Request bodies above 1 MiB are refused with `413`. If opening a scope database fails, `/mcp`
  answers `503 {"error": "service unavailable"}`.

### Concurrency and scope lifecycle

- One process, one asyncio event loop. A `Context` is opened per `(business, agent)` scope
  (and read-only flag: `(business, agent, True)` when read-only) on first use and cached until
  shutdown, config reload, token revocation, or idle expiry.
- **Per-scope cold-start locking & transient lock retries:** `_get_or_start` serializes cold
  starts per `(business, agent)` via `_scope_locks` outside `self._lock`, and `_start` opens the
  SQLite context through `scope.open_context_with_retry` (`OPEN_ATTEMPTS = 40`,
  `OPEN_DELAY_SECONDS = 0.25`) to ride out transient `"locked"`/`"busy"` errors while another
  process creates or migrates a database. `self._lock` is only held briefly to swap the
  `_ScopeServer` entry into `_servers`, so slow lock retries on one business never stall
  requests for another business or block scope eviction.
- Connections use `check_same_thread=False` paired with a per-`Context` `RLock` (`ctx.lock`),
  and tool calls execute via `asyncio.to_thread` so blocking SQLite or embedding calls never
  freeze the event loop while preserving serialized connection access.
- **Proactive eviction & idle TTL:** A tracked background sweep task (`_sweep_loop`, running
  every `EVICT_INTERVAL_SECONDS = 30.0` seconds and woken on token-store signature changes)
  plus signature-gated request checks (`TokenStore.signature`) proactively evict:
  - **Revoked scopes** — promptly closed even when no `401` arrives (while `401` bursts avoid
    re-reading `tokens.json` when the file signature is unchanged).
  - **Idle scopes** — servers with `active_requests == 0` idle for `IDLE_TTL_SECONDS = 1800.0`
    (30 minutes) are evicted to release SQLite handles, WAL locks, and memory, and are reopened
    lazily on the next valid request.
- **In-flight draining & cleanup:** Replacing or evicting a `_ScopeServer` tracks active requests
  (`_acquire_server` / `_release_server`), drains in-flight work (`DRAIN_TIMEOUT_SECONDS = 10.0`)
  before stopping the session manager and closing DBs, drops search connection caches, and
  prunes unlocked `_scope_locks` entries for evicted scopes.
- The CLI on the same machine may run while the server runs (WAL already allows it).

## Code layout

- `src/ingatan/tokens/__init__.py`: `Token` record, `add`, `list_tokens`, `revoke`,
  `TokenStore` with `lookup(raw) -> Scope | None` and mtime-based reload. No import of
  `mcp`, `starlette` or `pydantic`.
- `src/ingatan/mcp/http.py`: `build_app(home) -> ASGI app` and
  `run_http(host, port, forwarded_allow_ips=None)`. Auth, `/healthz`, body limit,
  in-flight draining per-scope server cache. `mcp/server.py` keeps `build_server` and
  `build_multi_server` for stdio and HTTP.
- `src/ingatan/cli/commands.py`: `--http/--host/--port/--forwarded-allow-ips` on `serve`, and
  the `token` sub-commands.
- `ingatan doctor`: one new line that reports the number of tokens (0 is fine and is not an
  error).

## Tests

- `tests/tokens/`: add/list/revoke, hash-only storage (the raw token does not occur in the
  file bytes), atomic rewrite, invalid names rejected, reload after revoke.
- `tests/mcp/test_http.py`, in process against the ASGI app (no real socket where the SDK
  allows it): 401 for missing, malformed and unknown tokens with identical bodies; healthz
  without auth; a full `initialize` + `tools/list` + `remember` + `recall` round trip with a
  valid token; two tokens with different agents do not see each other's agent facts; two
  tokens with different businesses do not see each other's business facts; a revoked token
  gets 401 on the next request; 413 for an oversized body; exactly eight tools.
- `tests/cli/`: `serve --http` with no token exits non-zero and names `ingatan token add`;
  `token add` output contains the token once; `token list` output does not contain it.

## Documentation

- `docs/setup-http.md`: server setup, token creation, a reverse-proxy or Tailscale note,
  the client configuration for Claude Code (`claude mcp add --transport http ...` with an
  `Authorization` header) and what does not work yet (hooks, Hermes plugin, remote CLI).
- `README.md`: a short section in both languages that links to it.
- `docs/PRD.md`: FR-58 marked as implemented in a first version; the non-goals above listed.
- `docs/ARCHITECTURE.md`: the two new modules.
