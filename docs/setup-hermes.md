# Set up Ingatan in Hermes Agent

Two pieces: a memory-provider plugin (captures turns, puts the brief in the system prompt)
and the MCP server (the seven tools). Hermes allows one external memory provider at a time;
Ingatan takes that slot. The built-in `MEMORY.md` / `USER.md` memory stays on. The MCP server
does not use the slot, so Ingatan keeps working through MCP alone if you ever switch provider.

**Read the list at the end first: the memory-provider plugin has not yet run against a real Hermes install (the MCP stdio server has been used in real sessions).**

## 1. Install Ingatan where Hermes can import it

The plugin imports the `ingatan` package, so install it into the Python environment that runs
Hermes (and keep an `ingatan` command available for the MCP server):

```
pip install -e /path/to/ingatan      # or: uv tool install --editable /path/to/ingatan
```

Installing in `--editable` mode ensures `git pull` updates the running binary after you restart Hermes/MCP.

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

Without `INGATAN_BUSINESS` (and no `.ingatan.toml` in Hermes' working folder) `is_available()`
returns false and the plugin does nothing.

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

If one Hermes agent works across several businesses and you want a single MCP server (7 tools instead of 7 × N), replace `INGATAN_BUSINESS` with a comma-separated `INGATAN_BUSINESSES` allowlist:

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
`mcp_ingatan_supersede`, `mcp_ingatan_confirm`, `mcp_ingatan_forget`, `mcp_ingatan_history`.
The plugin and the server must use the same business, agent and data folder: the plugin writes
episodes, the server's `brief` and `remember(..., episode=<id>)` read and close them.

## What the plugin does (hybrid)

The provider adds no tools — the seven tools come from the MCP server,
so Ingatan stays usable from any MCP client, not only Hermes:

- `sync_turn(user_content, assistant_content, ...)`: records one episode (redacted, cut at
  2000 characters each). `messages` is never read, so no tool output is stored. Skipped when
  `initialize` said `agent_context` is `subagent`, `cron` or `flush`. Hermes already runs this
  hook on its own worker, so the write happens inline.
- `system_prompt_block()`: the brief, built once per session (static text; recalled context
  goes through `prefetch`). Subagent, cron and resumed
  sessions get the brief without the "episodes to digest" section.
- `prefetch(query)` / `queue_prefetch(query)`: per-turn recall (limit 3, no notes, no usage
  touch), skipped for empty, slash commands and bare greetings. `queue_prefetch` warms the
  cache for the next turn on a `spawn_context_thread` background thread.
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

## Not yet verified against a real Hermes install

From HOOK_FINDINGS.md section A and the "Not verified" summary. All of the plugin is written
from upstream docs and source read on the web, plus third-party plugins:

- Everything end to end: that Hermes loads this plugin, calls these methods with these
  arguments, and that a session records episodes and receives the brief.
- The installed Hermes version (claude-mem asks for `>=0.21`; `plugin.yaml` sets no
  `requires_hermes`).
- What `kind: exclusive` in `plugin.yaml` does. Only the one-provider rule in
  `MemoryManager.add_provider` is verified.
- Whether Hermes puts the plugin folder on `sys.path` under the name `ingatan`. If it does,
  `import ingatan` inside the plugin would find the plugin folder instead of the installed
  package and the plugin would silently stay idle (see `capture-errors.log` or run
  `hermes memory status`). Rename the copied folder if that happens.
- Whether `initialize` really receives `agent_context` and `resumed` (read from upstream docs;
  older Hermes may omit them, and the plugin then treats the session as primary).
- Hermes on Windows and its default `HERMES_HOME` there. The owner runs Hermes on a VPS.
- That MCP tool names are exactly `mcp_<server>_<tool>`, and that `env` is the only way the
  server gets its scope. `system_prompt_block()` being called once per session is also from
  the docs; the plugin caches its result in case it is called more often.
- `sync_turn` can arrive after the next turn started (seen in claude-mem). Ordering inside
  Ingatan is by insertion, so a rare swap is possible.
- Python 3.10+ is assumed to be what Hermes runs under.
