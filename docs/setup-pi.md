# Set up Ingatan in Pi

One command registers the Ingatan Pi extension and cross-agent skill:

```bash
ingatan setup --client pi --yes
# or set up every installed harness:
ingatan setup --all --yes
```

Inspect status anytime with `ingatan integrations status`.

## What `setup --client pi` writes

1. **Pi TypeScript extension** (`~/.pi/agent/extensions/ingatan.ts`):
   *Pattern verified against Pi coding-agent extension hooks.* Injects a compact `brief` into context, captures turns after `agent_end`, and exposes native `ingatan_recall`, `ingatan_remember`, and `ingatan_supersede` agent tools backed directly by the `ingatan` CLI (`--as-agent pi --json`).
2. **Pi skill** (`~/.pi/agent/skills/ingatan-memory/SKILL.md`).

All mutations still pass through `ingatan`'s audit log, approval queue (when `require_approval = true`), secret redaction, and single-business DB isolation.
