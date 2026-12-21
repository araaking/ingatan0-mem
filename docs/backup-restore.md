# Backup, restore, and upgrade

Ingatan data is plain SQLite files plus config; there is nothing else to back up.

## What to back up

From `$INGATAN_HOME` (default `~/.ingatan/`):

- `<business>.db` for every business, and `global.db`
- `tokens.json` (hashes only; the raw tokens themselves are shown once by `ingatan token add`)
- `config.toml` if you use shared defaults (`default_agent`, `token_budget`, `[embeddings]`, `[llm]`)
- `models/` only if you enabled local semantic search and want to keep the downloaded model

Nothing in the project folder is memory (`.ingatan.toml` is config, safe to commit).

## Backup and restore with `ingatan`

```
ingatan backup                    # this business + global.db, tokens.json, config.toml
ingatan backup /mnt/usb/ingatan   # into a folder of your choice (new or empty)
ingatan backup --all              # every business in the data folder
ingatan restore ~/.ingatan/backups/20261205-101500 --yes
ingatan doctor
```

- `ingatan backup` copies through SQLite's online backup API, so it is consistent even
  while a server is running, and each copy is one self-contained file (no `-wal`). The
  default folder is `backups/<YYYYmmdd-HHMMSS>` in the data folder, readable by you only.
  The folder holds `ingatan-backup.json`, which lists what it contains. `--business NAME`
  with a name that has no database file is an error, not a backup of `global.db` alone.
- `ingatan restore FOLDER` checks every database in the backup with SQLite's integrity
  check first, shows what it will replace, and asks (or takes `--yes`). The current files
  it replaces are copied to `backups/pre-restore-<time>` before anything is written. A
  backup made by a newer Ingatan (a higher schema version) is refused: a backup made after
  the `0009_log_ord` migration (schema version 9) can be restored only by this version or a
  newer one, and so is a manifest
  that lists a file other than `global.db`, `<business>.db`, `tokens.json` or `config.toml`.
  Restore also works when the current database is damaged: a file SQLite cannot read is
  copied byte for byte (with its `-wal` and `-shm`) into the pre-restore folder, and the
  backup is restored into a fresh file. The pre-restore folder gets its own
  `ingatan-backup.json`, so it can be restored with `ingatan restore` too; a raw copy of a
  damaged file is listed there as `unreadable` and is not restored (open it with the
  `sqlite3` tool to salvage what you can). `tokens.json` and `config.toml` are put back only with `--with-config`. Stop every
  Ingatan server and client before restoring: a running server would go on with what it
  had read before.
- `ingatan doctor` runs SQLite's `quick_check` on each database and fails on damage,
  pointing at `ingatan restore`. `ingatan doctor --deep` adds `integrity_check` and the
  FTS5 integrity check (on an in-memory copy: the files are not written to).
- **A backup keeps what `forget` removes later.** `forget` erases a fact's bytes from the
  live files only. Delete backups you no longer need, or forget the fact in a restored
  copy again.

The manual steps below do the same with the `sqlite3` shell.

## Backup by hand: stop servers first, or copy with SQLite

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

## Restore by hand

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

## Portable filtered snapshots (`export` and `import`)

Whole-file SQLite `.backup` copies an entire database verbatim (all agents, raw episodes, audit logs, and ingested notes). When you need to migrate or share a clean subset of facts across environments or businesses, use `ingatan export` and `ingatan import`:

```bash
ingatan export tokoku-snapshot.jsonl --business tokoku --tier business --category rule --entity "Budi"
ingatan import tokoku-snapshot.jsonl --business toko-b --dry-run
ingatan import tokoku-snapshot.jsonl --business toko-b --import-retracted
```

- **Visibility & filtering:** `ingatan export` exports only caller-visible facts (`agent`, `business`, and `global`), optionally filtered by repeatable `--tier`, `--category`, and `--entity` flags, in JSONL (default) or `--format json`.
- **What is excluded:** Raw episodes, audit logs, pending/rejected proposals, ingested notes, internal `seq`/`text_key` columns, and forgotten facts are never included.
- **Tombstones preserved:** Retracted facts (`retracted_at`, `retract_reason`) are included by default (`--no-include-retracted` omits them; `--include-closed` adds superseded/expired records). Default `ingatan import` skips retracted and non-retracted closed snapshot records; pass `--import-retracted` to atomically restore retraction tombstones (preserving `retracted_at` and bypassing the proposal queue) so withdrawn wrong claims remain blocked.
- **Edge remapping:** Intra-snapshot `related_to` and `part_of` links are remapped to the new fact IDs when imported into another business (such as `toko-a` to `toko-b`), while unresolved external links are skipped cleanly.

## Upgrade

```
uv tool upgrade ingatan      # or: pip install --upgrade ingatan
systemctl restart ingatan
ingatan doctor
```

Restart every client afterwards (stdio servers are per-agent processes;
the HTTP server is one process). Schema changes ship as numbered migrations
in `src/ingatan/db/migrations/` (currently `0001`–`0026`, including forward-only
lookup indexes in `0026_perf_indexes.sql`) and run automatically on open — a
backup before upgrading is still the cheapest rollback. Read-write WAL connections
use `PRAGMA synchronous = NORMAL` (process-crash safe; OS power loss may roll
back the last uncheckpointed WAL commit), so prefer `ingatan backup` (SQLite's
online backup API) or stop servers cleanly before copying files by hand.
