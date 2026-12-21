# Glossary

The terms below are used the same way in code, tests and docs. Each entry points to
where the term is defined or implemented. See the [docs index](README.md) for the rest
of the documentation.

## ACT-R brief ranking

An opt-in session-start ranking (`[brief] actr_alpha`, default `0.0`, capped `[0.0, 10.0]`)
based on ACT-R base-level activation (`ln(1 + age_created^-d + alpha * sum(age_reinf^-d))`).
When enabled and regular facts overflow the brief budget, pinned, `rule`, and `procedure`
entries keep their priority, the newest recency head stays intact, and only the older tail
is re-ranked. Code: `src/ingatan/brief/actr.py`, `src/ingatan/brief/__init__.py`.

## Audit log, `diff` and `undo`

Every change to memory is written to an append-only log. `ingatan log` lists entries,
`ingatan diff` shows the before and after of one entry, and `ingatan undo` reverses one
entry (or a whole consolidation pass with `--pass N`). `forget` is the exception: it
scrubs content, so it cannot be undone. Code: `src/ingatan/audit/`,
`src/ingatan/cli/cmd_audit.py`. Contract: [ARCHITECTURE.md](ARCHITECTURE.md).

## Brief

The summary of memory a session starts with, built within a token budget
(`[brief] token_budget`). Facts are ordered `pinned` first, then by use. Overdue facts
go in a separate "check first" section. Exposed as the `brief` tool and `ingatan brief`.
Code: `src/ingatan/brief/`.

## Business

One project or shop whose memory lives in its own SQLite file (`<business>.db`).
Search never crosses businesses. A business is chosen by `.ingatan.toml` or
`INGATAN_BUSINESS`, never by an agent in the default single-business mode. Defined in
[DESIGN.md](DESIGN.md) (Scope); code in `src/ingatan/scope/`.

## Check first

A status shown on a fact that may no longer be true: a `volatile` fact past its
`review_after`, a fact with a pending proposal to change it, a fact whose `derived_from`
source changed, or a fact with enough `misleading` ratings. `confirm` clears it for an
overdue fact. Rules: the Status bullet in [ARCHITECTURE.md](ARCHITECTURE.md); requirement
FR-5 and FR-7 in [PRD.md](PRD.md).

## Consolidation pass

An opt-in housekeeping round (`[consolidate] enabled = true`). `ingatan consolidate
--start` opens a pass with a work list of conflicts, check-first facts and groups of
related facts, and the agent resolves them with the usual tools. Entries written during
a pass carry its id, so `ingatan undo --pass N` reverses the whole pass. Code:
`src/ingatan/facts/consolidate.py`, `src/ingatan/cli/cmd_consolidate.py`.

## Context Focus

Zero-LLM deterministic compression for long bilingual (EN/ID) dialogue chunks. It keeps
non-assistant turns verbatim and scores assistant turns by IDF-weighted query coverage,
preceding-user coverage, proper-noun coverage, and session rank prior, rebuilding retained
turns in chronological order. Code: `src/ingatan/search/focus.py` (opt-in helper
`mcp/formatters.py:focus_dialogue_text`).

## Derived fact (`derived_from`)

A fact saved with `derived_from` listing the ids of the facts it was inferred from.
When a source is superseded, retracted or forgotten, the derived fact is marked
`check first`. Code: `src/ingatan/facts/`; contract in [ARCHITECTURE.md](ARCHITECTURE.md)
(provenance propagation).

## Episode

A raw conversation turn (user text and assistant text) captured by a hook so it can be
digested into facts later. Episodes are not facts and are not searched as facts. Code:
`src/ingatan/episodes/`; table in [ARCHITECTURE.md](ARCHITECTURE.md).

## Fact

The basic unit of memory: a statement with entities, keywords, a tier, a `kind`, a
validity period and a source. Facts are never overwritten; a changed fact is closed and
linked to its replacement. Defined in [DESIGN.md](DESIGN.md) (Data model); code in
`src/ingatan/facts/`.

## Feedback rating

A `helpful` or `misleading` mark on a fact, given with `rate`. Ratings decay over time
and can influence ranking and the `check first` status. The `rate` tool is only offered
when `[feedback] enabled = true`; `ingatan rate` is always available. Code:
`src/ingatan/facts/feedback.py`, `src/ingatan/search/feedback.py`.

## Forget

Permanent deletion of a fact (or an ingested note) down to the bytes on disk, using
SQLite `secure_delete`, the FTS5 `secure-delete` option, `optimize` and a WAL
`TRUNCATE` checkpoint. Only a content-free log entry remains. On the `business` and
`global` tiers it is CLI-only (`ingatan forget`), because it cannot be undone. Code:
`src/ingatan/facts/forget.py`; invariant in [AGENTS.md](../AGENTS.md).

## Lessons

A deterministic, strictly read-only summary (`ingatan lessons`, Markdown or JSON) grouping
live visible memory into *Preferred sources*, *Tentative*, *Contested*, *Known dead ends*
(from business-shared `recall_misses`), and *Corrections* (retracted tombstones), scored
with exponential time decay. Code: `src/ingatan/facts/lessons.py`,
`src/ingatan/cli/cmd_lessons.py`.

## Note

One section of an ingested Markdown document, stored by heading. Notes are searchable
through `recall` as document excerpts, kept apart from facts, and never part of a brief.
Created by `ingatan ingest`. Code: `src/ingatan/ingest/`; requirement FR-62 in
[PRD.md](PRD.md).

## Pinned

A flag on a fact that puts it first in the brief and prioritises it in recall. Set with
`ingatan remember --pin`. Code: `src/ingatan/facts/`, `src/ingatan/brief/`.

## RaBitQ / `rotsq`

4-bit randomized ±1 diagonal + Fast Walsh-Hadamard Transform vector quantization helpers
(`RSQ4` header, pure-Python fallback + lazy NumPy fast path), compressing float32 vectors
by 5.73x (384d) or 5.86x (768d) raw (5.57x / 5.77x with header). Code:
`src/ingatan/search/rotsq.py`.

## Possible conflict

A status shown on a fact that is in an unresolved pair with another valid fact, for
example two facts that share an entity but disagree, or two facts in the same `slot`.
Resolve it with `supersede`, `retract` or `confirm`. Code: `src/ingatan/facts/`; rule in
[ARCHITECTURE.md](ARCHITECTURE.md) (Status bullet).

## Project file (`.ingatan.toml`)

The config file in a project folder that names its business and agent. It can only
tighten the settings in `<INGATAN_HOME>/config.toml`. A business or agent it chooses is
used only after a person confirms it once from a terminal (`ingatan status` or
`ingatan init`); hooks and the stdio server refuse an unconfirmed choice, so a cloned
repository cannot select a business silently. Code: `src/ingatan/scope/__init__.py`;
overview in [ARCHITECTURE.md](ARCHITECTURE.md) (Config).

## Proposal and approval queue

When `require_approval` is on, a write to `business` or `global` becomes a pending
proposal that the user approves or rejects in the CLI (`ingatan proposals list`, `approve`, `reject`). Agents
never see pending proposals. Code: `src/ingatan/proposals/`; behaviour in
[PRD.md](PRD.md).

## Read-only mode

A server mode, `ingatan serve --read-only`, `INGATAN_READ_ONLY` or `[server] read_only`,
that registers only tools that do not write. A project file can turn it on but cannot
turn off `read_only = true` set in the home config. Code: `src/ingatan/scope/__init__.py`,
`src/ingatan/mcp/server.py`.

## Recall

The `recall` tool: searches the valid facts (and notes) of the current business, plus
`global`, and returns them with source, date and status. Closed facts appear only on
request. Code: `src/ingatan/search/core.py`; ranking described in
[ARCHITECTURE.md](ARCHITECTURE.md).

## Reciprocal rank fusion (RRF)

How recall combines its signals (BM25, trigram match, Indonesian root expansion, entity
match and others) into one ranking: each candidate scores the sum of `1 / (k + rank)`
over the signals, with `k = 60`. Code: `src/ingatan/search/core.py`; see
[ARCHITECTURE.md](ARCHITECTURE.md).

## `require_approval`

The setting that turns the approval queue on. It is off by default, so `remember` and
`supersede` on `business` and `global` apply at once and are reversible with
`ingatan undo`. Set it in `.ingatan.toml`, `<INGATAN_HOME>/config.toml` or
`INGATAN_REQUIRE_APPROVAL=1`; a project file can only turn it on. Code:
`src/ingatan/scope/__init__.py`.

## Retract

Withdraws a fact that was recorded but was never true. The fact stays in the file as a
closed row with a reason, so a later `remember` of the same statement is refused.
Dependants are marked `check first`. Unlike `forget`, it can be undone. Design:
[RETRACTION.md](RETRACTION.md); code: `src/ingatan/facts/retract.py`.

## `review_after`

The date after which a `volatile` fact shows as `check first`. It defaults to 30 days
after the fact becomes valid and can be set per fact. `confirm` moves it later by the
fact's original interval. `stable` facts have none. Requirements FR-10 and FR-13 in
[PRD.md](PRD.md).

## Scope

Which memory a call can see: the current business's database, `global.db`, and the
agent's own `agent` tier facts. Fixed when the server starts. Strict isolation is an
invariant: see [AGENTS.md](../AGENTS.md) and [INVARIANTS.md](INVARIANTS.md). Code:
`src/ingatan/scope/`.

## `SimilarityProfile`

The cosine cut-offs (`recall_floor`, `conflict`, `conflict_strict`) for one embedding
model family. Scores from different models are not comparable, so cut-offs are never
bare constants and change only with numbers from `scripts/calibrate_embeddings.py`.
Only relevant when semantic search is switched on. Code: `src/ingatan/search/embed.py`;
numbers in [EMBEDDINGS.md](EMBEDDINGS.md).

## Slot

An optional key on a fact (for example a price for one product) that says "only one
open fact should hold this". If a second open fact takes the same slot, both are saved
and the pair is flagged as a conflict; nothing is closed automatically. `ingatan slots`
lists slots with more than one open fact. Design: [FEATURE_PLAN.md](FEATURE_PLAN.md)
(F11); code: `src/ingatan/facts/create.py`.

## Static vectors (`static_vec`)

An opt-in, runtime-free `ISTV` v1 `int8` token-vector lookup table (`[embeddings] provider = "static"`,
trusted-only `static_table`) running on Python stdlib with zero NumPy, ONNX Runtime, or
SentencePiece. Its default `STATIC_PROFILE` is currently uncalibrated (`conflict_strict = None`).
Code: `src/ingatan/search/static_vec.py`.

## Supersede

Closes an old fact and links it to the new one that replaces it. The old fact is kept
as history and no longer appears in recall by default. Reversible with `ingatan undo`.
Code: `src/ingatan/facts/change.py`; tool contract in [ARCHITECTURE.md](ARCHITECTURE.md).

## Tier

The level a fact is stored at: `global` (about the user, shared across businesses),
`business` (shared by all agents in one business) or `agent` (private to one agent in
one business). Defined in [DESIGN.md](DESIGN.md) (Scope).

## Volatile and stable (`kind`)

The `kind` of a fact. A `volatile` fact can go out of date, so it gets a `review_after`
and turns `check first` once overdue; it is the default when `kind` is missing. A
`stable` fact has no review date. Defined in [DESIGN.md](DESIGN.md) (Data model).
