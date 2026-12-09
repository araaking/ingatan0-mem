# Ingatan documentation

Index of everything in `docs/`. For a one-page overview of the project, see the
[top-level README](../README.md). Terms used across these pages are defined in the
[glossary](GLOSSARY.md).

## Using Ingatan

| File | What it is for |
|---|---|
| [setup-claude-code.md](setup-claude-code.md) | Set up the MCP server and hooks in Claude Code. |
| [setup-codex.md](setup-codex.md) | Set up Ingatan in Codex (MCP tools plus lifecycle hooks). |
| [setup-opencode.md](setup-opencode.md) | Set up Ingatan in OpenCode (MCP server and session plugin). |
| [setup-pi.md](setup-pi.md) | Set up Ingatan in Pi (extension and cross-agent skill). |
| [setup-hermes.md](setup-hermes.md) | Set up Ingatan in Hermes Agent (memory provider plugin and MCP server). |
| [setup-antigravity.md](setup-antigravity.md) | Set up Ingatan in Antigravity (MCP server, hooks and global skill). |
| [setup-http.md](setup-http.md) | Run one HTTP server that several devices and harnesses share. |
| [backup-restore.md](backup-restore.md) | What to back up, how to restore, and how to upgrade. |
| [EMBEDDINGS.md](EMBEDDINGS.md) | Optional semantic search: how to switch it on, what it costs, where the numbers come from. |
| [RAM.md](RAM.md) | Measured memory use of the server and of the optional embedding model. |

## Contributing

Start with [../CONTRIBUTING.md](../CONTRIBUTING.md) and [../AGENTS.md](../AGENTS.md).

| File | What it is for |
|---|---|
| [ARCHITECTURE.md](ARCHITECTURE.md) | The implementation contract: names, signatures, storage layout, ranking details. |
| [INVARIANTS.md](INVARIANTS.md) | Maps each invariant in AGENTS.md to the tests and eval scenarios that guard it. |
| [DESIGN.md](DESIGN.md) | The agreed principles and data model. |
| [HTTP_MODE.md](HTTP_MODE.md) | Design of the HTTP server mode (how to run it is in setup-http.md). |
| [GLOSSARY.md](GLOSSARY.md) | Canonical meaning of the terms used in code and docs. |

## Decisions and plans

These are records. Some are finished and kept for history; each file's opening
"Status" line says which.

| File | What it is for |
|---|---|
| [PRD.md](PRD.md) | The product requirements, and the legend for the FR-, NFR- and OQ- ids cited in code and tests. |
| [ROADMAP.md](ROADMAP.md) | What was agreed as worth building next, and the constraints each item must respect. |
| [FEATURE_PLAN.md](FEATURE_PLAN.md) | Task-level design of the features adopted from peer projects (F1 to F18). |
| [RETRACTION.md](RETRACTION.md) | Design of `retract`, which withdraws a fact that was never true. |
| [ADR-global-graph.md](ADR-global-graph.md) | Decision record: where global-to-global `edges` and `conflicts` live. |
| [HOOK_FINDINGS.md](HOOK_FINDINGS.md) | What was found out about Claude Code and Hermes hooks before building the integrations. |
| [superpowers/specs/](superpowers/specs/) | Design specs written before a change was built, for example the multi-harness auto-setup. |

## Where to start

- **I want to install it.** Read the setup guide for your harness from the first table,
  then [backup-restore.md](backup-restore.md). Run `ingatan doctor` to check the setup.
- **I want to change ranking.** Read the search section of [ARCHITECTURE.md](ARCHITECTURE.md),
  then [INVARIANTS.md](INVARIANTS.md) for the tests and eval scenarios that guard it. If
  scores from an embedding model are involved, read [EMBEDDINGS.md](EMBEDDINGS.md) too.
  Run the checks listed in [../AGENTS.md](../AGENTS.md).
- **I want to know why something was decided.** Read [DESIGN.md](DESIGN.md) for the
  principles, then [PRD.md](PRD.md) (its open-questions table records the owner's
  answers), then the ADR or the feature's section in [FEATURE_PLAN.md](FEATURE_PLAN.md).
- **I met a word I do not know.** See the [glossary](GLOSSARY.md).
