# Backup, restore, and upgrade

Ingatan data is plain SQLite files plus config; there is nothing else to back up.

## What to back up

From `$INGATAN_HOME` (default `~/.ingatan/`):

- `<business>.db` for every business, and `global.db`
- `tokens.json` (hashes only; the raw tokens themselves are shown once by `ingatan token add`)
- `config.toml` if you use shared defaults (`default_agent`, `token_budget`, `[embeddings]`, `[llm]`)
- `models/` only if you enabled local semantic search and want to keep the downloaded model

Nothing in the project folder is memory (`.ingatan.toml` is config, safe to commit).

## Backup: stop servers first, or copy with SQLite

Closing the MCP server checkpoints the WAL. Always copy with every `ingatan`
process stopped, or copy while running is out of scope and may tear a write:

```
systemctl stop ingatan      # or quit the MCP client
sqlite3 <INGATAN_HOME>/tokoku.db ".backup '<backup-dir>/tokoku.db'"
sqlite3 <INGATAN_HOME>/global.db ".backup '<backup-dir>/global.db'"
cp <INGATAN_HOME>/tokens.json <backup-dir>/
```

The `.backup` command reads through the database itself, so it is safe even
if a server is running — but a copy that is a running server's mid-write is
not a guaranteed restore point, so stopping is simpler to reason about.

## Restore

```
systemctl stop ingatan
mkdir -p <INGATAN_HOME>
cp <backup-dir>/tokoku.db <backup-dir>/global.db <backup-dir>/tokens.json <INGATAN_HOME>/
chmod 700 <INGATAN_HOME>
chmod 600 <INGATAN_HOME>/*.db <INGATAN_HOME>/tokens.json
systemctl start ingatan
ingatan doctor
```

`doctor` confirms the files open at the current schema and config parses.

## Upgrade

```
uv tool upgrade ingatan      # or: pip install --upgrade ingatan
systemctl restart ingatan
ingatan doctor
```

Restart every client afterwards (stdio servers are per-agent processes;
the HTTP server is one process). Schema changes ship as numbered migrations
in `src/ingatan/db/migrations/` and run automatically on open — a backup
before upgrading is still the cheapest rollback.
