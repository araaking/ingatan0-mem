# Set up Ingatan in Hermes Agent

Two pieces: a memory-provider plugin (captures turns, puts the brief in the system prompt)
and the MCP server (the eight tools). Hermes allows one external memory provider at a time;
Ingatan takes that slot. The built-in `MEMORY.md` / `USER.md` memory stays on. The MCP server
does not use the slot, so Ingatan keeps working through MCP alone if you ever switch provider.

**Read the list at the end first.** A user has run the memory-provider plugin on Hermes v0.23.3 and reported what is marked as confirmed there, along with two bugs that are now fixed (the setup file was not read before `initialize()`, and the shared embedding process was started with Hermes' own Python). The rest of the list is still unverified. The MCP stdio server has been used in real sessions.

## 1. Install Ingatan twice: as a command, and where Hermes can import it

Two different programs use Ingatan here, and each needs it in its own place:

- **The `ingatan` command** runs the MCP server and, with semantic search, the shared
  embedding process. Install it as a tool, with the `vector` extra if you want semantic search:

  ```
  uv tool install "ingatan[vector]"     # or `ingatan` alone without semantic search
  ```

- **The plugin** runs inside Hermes and imports the `ingatan` package, so the package must be
  installed into the Python environment that runs Hermes. A tool installed with `uv tool` or
  `pipx` lives in its own environment and is *not* importable from Hermes. Find Hermes'
  Python from the first line of the `hermes` script, then install into it:

  ```
  head -1 "$(command -v hermes)"                 # e.g. #!/home/you/.hermes/.../venv/bin/python
  /home/you/.hermes/.../venv/bin/python -m pip install ingatan
  ```

  The model packages are not needed there: the plugin never loads the model itself.

When Hermes manages its own environment, `hermes update` may recreate it and drop the second
install; run the `pip install` again after an update (`hermes memory status` reports the
provider as unavailable when the package is missing). Keep both installs on the same version:
after `uv tool upgrade ingatan`, run the same `pip install --upgrade ingatan` in Hermes' Python.
From a checkout, `uv tool install --editable /path/to/ingatan` and `pip install -e
/path/to/ingatan` keep both on it, so a `git pull` reaches them after a restart.

With semantic search on and `[embeddings] shared` (the default), the first caller that finds
no shared embedding process starts one. When that caller is the plugin, Hermes' Python usually
lacks the model packages, so Ingatan starts the `ingatan` command found on `PATH` instead.
If Hermes runs without that command on its `PATH` (a systemd unit, for example), set
`INGATAN_BIN` to its full path in Hermes' environment. The process gets Ingatan's own
variables and what an interpreter needs to start, not the rest of Hermes' environment, so
API keys from Hermes' `.env` do not reach it.

## 2. Copy the plugin

The plugin folder ships inside the package: `ingatan/integrations/hermes/` with `plugin.yaml`
and `__init__.py`. Find it and copy it:

```
python -c "import ingatan.integrations.hermes as h, pathlib; print(pathlib.Path(h.__file__).parent)"
cp -r <that folder> $HERMES_HOME/plugins/ingatan      # default HERMES_HOME is ~/.hermes
```

Remove any `__pycache__` in the copy. From a source checkout the folder is
`src/ingatan/integrations/hermes/`.

## 3. Choose the provider and the scope

In `$HERMES_HOME/config.yaml`:

```yaml
memory:
  provider: ingatan
```

or `hermes config set memory.provider ingatan`, or `hermes memory setup`. Check with
`hermes memory status`.

The plugin reads the scope from the environment of the Hermes process (falling back to `.ingatan.toml`, `$HERMES_HOME/ingatan.json` and `<INGATAN_HOME>/config.toml`):

```
INGATAN_BUSINESS=tokoku        # required (or business in .ingatan.toml)
INGATAN_AGENT=hermes           # optional; falls back to .ingatan.toml agent, config.toml default_agent, then "hermes"
INGATAN_HOME=...               # optional, default ~/.ingatan
```

`hermes memory setup` writes the business and agent to `$HERMES_HOME/ingatan.json`. Hermes asks
`is_available()` before it calls `initialize()`, so until then the plugin looks for that file in
the folder Hermes' own `get_hermes_home()` names (it knows the active profile), else in
`HERMES_HOME`, else in `~/.hermes`. Once `initialize()` has passed `hermes_home`, that folder
is used. The file fills in only what nothing else names: its business is used only when
neither `INGATAN_BUSINESS` nor `.ingatan.toml` names one, so a business in `.ingatan.toml`
wins over the set-up file. With no business from any of these sources `is_available()` returns false and the
plugin does nothing.

## 4. The MCP server

Hermes passes an MCP server only the `env` you list plus a safe baseline, not your shell
environment, so the scope must be in the block. In `$HERMES_HOME/config.yaml`:

```yaml
mcp_servers:
  ingatan:
    command: ingatan
    args: ["serve"]
    env:
      INGATAN_BUSINESS: tokoku
      INGATAN_AGENT: hermes
      # INGATAN_HOME: /home/you/.ingatan   # must match the Hermes process if you set it there
    enabled: true
```

If one Hermes agent works across several businesses and you want a single MCP server (8 tools instead of 8 × N), replace `INGATAN_BUSINESS` with a comma-separated `INGATAN_BUSINESSES` allowlist:

```yaml
mcp_servers:
  ingatan:
    command: ingatan
    args: ["serve"]
    env:
      INGATAN_BUSINESSES: toko-a,toko-b,pribadi
      INGATAN_AGENT: hermes
    enabled: true
```

Each tool then accepts a `business` parameter strictly limited to that allowlist, with separate SQLite databases and no cross-business search. By default, writes to `business` and `global` tiers take effect immediately (write-then-undo, reversible via `ingatan undo`); set `INGATAN_REQUIRE_APPROVAL: "1"` (or `require_approval = true` in `~/.ingatan/config.toml`) if you prefer the manual CLI proposal queue.

`ingatan setup --client hermes` prints the first block above with your business and agent
filled in, and with an `INGATAN_HOME` line (as a full path) when that variable is set where you run it: Hermes
hands the server only the variables of the block, so without the line the server would open
the default data folder and not the one the command line uses. It does not edit `config.yaml`:
the file is YAML, and Ingatan carries no YAML parser to merge into it safely.

Apply with `/reload-mcp` and test with `hermes mcp test ingatan`. The tools appear with a
prefix: `mcp_ingatan_brief`, `mcp_ingatan_recall`, `mcp_ingatan_remember`,
`mcp_ingatan_supersede`, `mcp_ingatan_confirm`, `mcp_ingatan_retract`, `mcp_ingatan_forget`,
`mcp_ingatan_history`.
The plugin and the server must use the same business, agent and data folder: the plugin writes
episodes, the server's `brief` and `remember(..., episode=<id>)` read and close them.

## What the plugin does (hybrid)

The provider adds no tools — the eight tools come from the MCP server,
so Ingatan stays usable from any MCP client, not only Hermes:

- `sync_turn(user_content, assistant_content, ...)`: strips balanced `<private>...</private>`,
  `<ingatan-context>...</ingatan-context>`, and `<system-reminder>...</system-reminder>` blocks
  from both user and assistant text before redaction and storage (and skips turns whose user
  text is empty after stripping), then records one episode (redacted, cut at 2000 characters
  each). `messages` is never read, so no tool output is stored. Skipped when `initialize` said
  `agent_context` is `subagent`, `cron` or `flush`. Hermes already runs this hook on its own
  worker, so the write happens inline.
- `system_prompt_block()`: the brief, wrapped in `<ingatan-context>...</ingatan-context>` so
  replies quoting it are never captured back as episodes, built once per session (static text;
  recalled context goes through `prefetch`). Subagent, cron and resumed sessions get the brief
  without the "episodes to digest" section.
- `prefetch(query)` / `queue_prefetch(query)`: per-turn recall (limit 3, no notes, no usage
  touch), also wrapped in `<ingatan-context>...</ingatan-context>`, skipped for empty, slash
  commands and bare greetings. `queue_prefetch` warms the cache for the next turn on a
  `spawn_context_thread` background thread.
- `on_memory_write(action, target, content, ...)`: mirrors a built-in write into Ingatan —
  `memory` to the business tier, `user` to the global tier (`add`/`replace` remember the new
  entry; `remove` is not mirrored because Ingatan forgets by fact id only).
- `on_pre_compress(messages)`: the durable brief for the compression summary prompt
  (empty with no transcript). `on_session_end` stays a no-op (Hermes discards its result).
- `get_config_schema()` / `save_config()`: minimal `hermes memory setup` fields
  (`business`, `agent`) written to `$HERMES_HOME/ingatan.json`; scope falls back to that
  file after env and `.ingatan.toml`. `hermes ingatan status` (optional `cli.py`) prints
  the resolved scope. Failures go to `<INGATAN_HOME>/capture-errors.log`.
- Every method accepts `**kwargs` and none raises (except `save_config` /
  `write_config_fields` refusing an invalid name).

## Confirmed by a user on Hermes v0.23.3

- Hermes calls `is_available()` before `initialize()` (`agent/agent_init_memory_provider.py`),
  so the plugin must find its scope without `hermes_home`. It now does (see section 3).
- A user plugin is loaded under a private module name (`_hermes_user_memory.ingatan__source_<hash>`),
  so a copied folder named `ingatan` does not hide the installed `ingatan` package and does not
  need to be renamed.
- `initialize` receives `agent_context` (`primary`, `cron` or `subagent`), `resumed`,
  `message_count`, `platform` and `hermes_home`.
- `cli.py` is imported without running the plugin's `__init__.py`, so it must work on its own.
  It imports the installed `ingatan` package, not the plugin folder.

## Not yet verified against a real Hermes install

From HOOK_FINDINGS.md section A and the "Not verified" summary. Apart from the points above,
the plugin is written from upstream docs and source read on the web, plus third-party plugins:

- Everything end to end: that Hermes loads this plugin, calls these methods with these
  arguments, and that a session records episodes and receives the brief.
- The installed Hermes version (claude-mem asks for `>=0.21`; `plugin.yaml` sets no
  `requires_hermes`).
- What `kind: exclusive` in `plugin.yaml` does. Only the one-provider rule in
  `MemoryManager.add_provider` is verified.
- Older Hermes versions may not pass `agent_context` and `resumed` to `initialize`; the plugin
  then treats the session as primary.
- Registering the provider through a package entry point, so that a Hermes-managed
  environment installs it by itself, instead of copying the folder and installing the package
  by hand.
- One provider for several businesses (`INGATAN_BUSINESSES`): the plugin captures and prefetches
  for one business per Hermes process; the MCP server already supports an allowlist.
- Hermes on Windows and its default `HERMES_HOME` there. The owner runs Hermes on a VPS.
- That MCP tool names are exactly `mcp_<server>_<tool>`, and that `env` is the only way the
  server gets its scope. `system_prompt_block()` being called once per session is also from
  the docs; the plugin caches its result in case it is called more often.
- `sync_turn` can arrive after the next turn started (seen in claude-mem). Ordering inside
  Ingatan is by insertion, so a rare swap is possible.
- Python 3.10+ is assumed to be what Hermes runs under.
