# Set up Ingatan in Pi

One command installs the Ingatan extension for Pi:

```bash
ingatan setup --client pi --yes
# or set up every installed harness:
ingatan setup --all --yes
```

Inspect status anytime with `ingatan integrations status`.

## What `setup --client pi` writes

One TypeScript extension, `~/.pi/agent/extensions/ingatan.ts`, which calls the `ingatan` command:

- The brief, wrapped in `<ingatan-context>`, is part of the system prompt of every turn (a system
  prompt that an extension returns counts for one turn only). It is fetched once per session.
- When a turn has settled, what the user typed and the last text of the reply are captured, with
  the id of the Pi session.
- Seven tools: `ingatan_brief`, `ingatan_recall`, `ingatan_remember`, `ingatan_supersede`,
  `ingatan_confirm`, `ingatan_retract` and `ingatan_history` (`--as-agent --json`).

Run setup again after an upgrade from Ingatan 0.5: the earlier extension gave the brief to the first
turn of a session only, and stored every session under the same id. `ingatan integrations status`
names it when it is still there.

**Verified** on 2026-12-25 on Linux with Pi 1.11.0, headless (`pi -p` with two prompts) and a stand-in
model: the brief was in all three requests, the tools were offered, both turns were stored.
**Not verified**: the terminal interface, Windows and macOS.

All mutations still pass through `ingatan`'s audit log, approval queue (when `require_approval = true`), secret redaction, and single-business DB isolation.
