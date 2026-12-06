# Feature plan: ideas adopted from peer projects

Status: F1 to F17 shipped together in 0.2.0 (2026-12-06); this page is kept as their design record. F18 stays deferred. Written 2026-12-06, after the 0.1.1 release. Where the built design differs from the plan, the feature carries an "As built" note; the design above it is kept.

This is the task-level plan for eighteen features that came out of reading the source of
fifteen other agent-memory projects (read only, nothing was run). [ROADMAP.md](ROADMAP.md)
says what is worth building and why; this page says how: the design of each feature, the
files it touches, its migration, its tests, and the order to build them in. A feature leaves
this page when it ships and gets its changelog entry.

One idea from that survey is already in 0.1.0 and is not repeated here: finding a conflict
between two facts that share their wording and differ in a figure, with no `entities` given.

## How to read a feature

Every feature below has the same parts:

- **Why**: the problem a user or an agent has today.
- **Seen in**: where the idea was read, as a file in the peer project. The file is the
  thing to open before starting; nothing is copied from it.
- **Design**: what changes for the user and the agent, then the data and the code.
- **Files**, **Migration**, **Tests**, **Docs**: what the change consists of.
- **Watch**: the invariant or the risk that is easiest to break.
- **Size**: S is under a day, M is one to three days, L is about a week.
- **Done when**: the check that closes it.

## Rules every feature follows

These come from [AGENTS.md](../AGENTS.md) and are not restated per feature.

- Works offline with no API key. A model may make a feature better, never make it possible.
- One SQLite file per business plus `global.db`. No second index, no other service, no
  search across businesses.
- `forget` removes the bytes. A feature that stores anything new says how `forget` removes
  it, and the stateful test of F5 is extended to cover it.
- Every mutation is in the audit log and has an `undo` handler, or the feature says why not.
- No model call inside a write transaction. The server never downloads a model.
- Two facts are never merged because they are similar. A feature may flag, order or
  propose; the agent or the user decides.
- A schema change is a new numbered migration. The next free number is `0010`.
- Module layering as in AGENTS.md. `mcp/` and `cli/` stay thin.
- Each feature is built test-first: the failing test, then the code.
- A feature that changes ranking or conflict detection runs `python -m evals` before and
  after, and the counts of checks must not shrink.

### The tool schema is a budget

The eight MCP tools cost about 10,700 characters of description and schema, which every
session pays before the first word (measured 2026-12-05). Several features below add a
parameter or a tool. So:

- A new parameter gets one sentence in the tool description, not a paragraph.
- A tool that belongs to an optional feature is registered only when that feature is
  switched on in the configuration. Off by default means no schema cost by default.
- A test pins the total size of the default schema (`tests/mcp/`), and a feature that raises
  it says by how much in its changelog entry.

### How the work is run

One feature is one unit of work with one owner for a disjoint set of files. The owner
writes the failing tests, then the change, and runs the tests of the folders it touched,
`ruff` and `pyright` on its files. A second pass reviews the diff against this page and
repeats the feature's scenario from the outside, through the CLI or the MCP tools, in a
temporary `INGATAN_HOME`. The changelog, the docs and the eval report are updated once per
release, after the features of that release are reviewed, so that two features never edit
the same paragraph.

## Order

| Release | Features | Why this order |
|---|---|---|
| 0.2.0 | F1 to F17 | One release. F1 to F5 are small and change no stored facts; F4 and F5 are the tooling that makes every later feature checkable (eval steps for documents, aliases, pins and capture, and a stateful test of `forget`). F6 to F11 are provenance and retrieval, and share one set of migrations. F12 to F17 are consolidation and what leans on it; F13 needs F6, and is better with F9 and F11. They were planned as three releases and built in that order, but they ship together. |
| Deferred | F18 | Only after a measurement says it is needed. |

The numbers are identifiers, not ranks. Within a release the order is the listed one.

| # | Feature | Size | Schema |
|---|---|---|---|
| F1 | Private blocks and Ingatan's own context are never captured | S | no |
| F2 | Read-only tokens and a read-only server | S to M | no (tokens file gains a key) |
| F3 | A cap on pinned facts | S | no |
| F4 | Capture health in `doctor`, a limit on hook output | S | no |
| F5 | Eval harness: new steps, MRR, paraphrase suite, compare; stateful test of `forget` | M | no |
| F6 | `derived_from`: a fact knows what it was built from | M | yes |
| F7 | `recall` within a token budget, without repeating itself | M | no |
| F8 | Date-aware recall | M to L | yes |
| F9 | A correction by the user is noticed in a captured turn | S | yes |
| F10 | A hint when an entity name drifts | S to M | no |
| F11 | Slot keys: one current value per named thing | S to M | yes |
| F12 | Helpful or misleading: feedback on a recalled fact | M | yes |
| F13 | Consolidation pass ("dreaming"), run by the connected agent | L | yes |
| F14 | Memory health: cold facts, and what was asked and not found | S to M | yes (opt-in table) |
| F15 | Recall injected per prompt, opt-in | S to M | no |
| F16 | Import of Claude Code's own memory files | S | no |
| F17 | An invariants page mapped to tests | S | no |
| F18 | Smaller vectors (4-bit codes) | M to L | yes |

## Decisions for the owner

Each has a recommendation. A feature that depends on one says so.

| Id | Question | Recommendation |
|---|---|---|
| D1 | F1: does `<private>` also apply to `remember`, or to capture only? | Both. A text an agent passes to `remember` with a private block is stored without it, and the reply says so, as it does for redaction. |
| D2 | F6: a third value for `edges.relation`, or a table of its own? | Widen `edges`. One table keeps `forget`, `gc`, `undo` and the two-hop expansion as they are. The migration rebuilds the table, because SQLite cannot change a CHECK. |
| D3 | F7: is skipping facts already shown on by default? | Off at first, as a parameter. Turn it on by default only after the eval report shows what it saves and that agents still find what they need. |
| D4 | F8: which time zone do "yesterday" and "last month" use? | The machine's local zone, with `[time] timezone` to override. Stored times stay UTC. |
| D5 | F11: may `remember` with a slot close the old fact by itself? | No. It reports the fact in the slot and opens the pair. The agent calls `supersede`. |
| D6 | F12: a new tool, a parameter on `confirm`, or CLI only? | A new tool `rate`, registered only when `[feedback] enabled = true`. "Still true" and "was useful" are two different statements and should not share a call. |
| D7 | F13: free-text notes that survive from one pass to the next? | Not in the first version. A cursor and per-item marks only. Free text written by an agent can restate a fact, and then `forget` has a copy to find. |
| D8 | F14: is recording what was not found on by default? | Off. It stores what the user asked about. |
| D9 | F5: Hypothesis as a development dependency, or a seeded generator of our own? | A seeded generator of our own, about a hundred lines. No new dependency, and a failing seed is one integer to report. |

---

## F1. Private blocks and Ingatan's own context are never captured

**Why.** A user has no way to say "do not keep this" inside a message. And a reply that
quotes the brief is captured as an episode, offered for digest, and can come back as a fact
about the brief itself.

**Seen in.** claude-mem `src/utils/tag-stripping.ts` (`stripBalancedMemoryTags`) and
`src/services/memory/file-watcher.ts` (`SELF_BLOCK`).

**Design.**
- A block `<private>...</private>` is removed from a user message and from a reply before
  anything is written: before the pending prompt file, before redaction, before truncation.
  Matching ignores case. Only a balanced block is removed; an opening tag with no closing
  tag is ordinary text and stays.
- Text that Ingatan itself injected is removed the same way. The brief and the per-prompt
  blocks are wrapped in `<ingatan-context>...</ingatan-context>` when they are injected by a
  hook or by the Hermes provider (the MCP `brief` tool output is not wrapped: it is a tool
  result, not part of a message). Harness blocks such as `<system-reminder>` are removed
  too: they are not the user's words.
- A turn whose user text is empty after stripping is not captured.
- With D1, `remember` strips private blocks from its text and says "Part of the text was
  marked private and was not stored."
- The scanner is one pass over the text with a small stack: no regular expression that can
  be made slow, the same rule the redaction module follows.

**Files.** New `src/ingatan/redact/tags.py` (`strip_blocks(text) -> tuple[str, bool]`);
`episodes/__init__.py` (`capture`, `_clean`); `integrations/claude_code/hooks.py`
(`_user_prompt`, `_session_start` wrapper); `integrations/hermes/__init__.py` (the two
injected blocks, `sync_turn`); `facts/_util.py` or `facts/create.py` (`_prepare`, for D1).

**Migration.** None.

**Tests.** Balanced, nested, unclosed, mixed case, a tag inside a code fence, 200 KB of
unclosed tags returns quickly (assert the result); a turn that quotes the brief is captured
without it; an all-private prompt captures nothing; the pending file on disk never holds
the private text (byte scan); the Hermes path.

**Docs.** SECURITY.md (what is never stored), setup-claude-code.md, setup-hermes.md, README
"Data and privacy".

**Watch.** Stripping happens before the first write, including the pending prompt file,
which today is written before `capture` runs.

**Size.** S. **Done when** a real headless turn whose prompt holds a private block leaves
no trace of it in the data folder.

## F2. Read-only tokens and a read-only server

**Why.** A support bot or a dashboard should read the business tier without being able to
write. Today every token and every stdio server can do everything.

**Seen in.** basic-memory `src/basic_memory/mcp/server.py` (`set_tool_visibility`, the
`WRITES_TAG`, and the test that the tagged set equals the set annotated as writing).

**Design.**
- `ingatan token add --read-only` writes `"read_only": true` into the token's record in
  `tokens.json`. `ingatan serve --read-only`, `INGATAN_READ_ONLY=1` or `[server] read_only
  = true` do the same for stdio.
- A read-only server registers `brief`, `recall` and `history` only. The five writing tools
  are not listed and cannot be called, which also makes the schema smaller.
- Reading must not write either: `recall` runs with `touch=False`, `brief` offers no
  episode and purges nothing, nothing is captured.
- Defence in depth: the connections of a read-only context run with `PRAGMA query_only =
  ON` after opening. A database that still needs a migration, or does not exist, is an
  error that says to run any `ingatan` command once; a read-only server never creates or
  migrates a file.
- Every tool gets MCP annotations (`readOnlyHint`, `destructiveHint` on `forget`).

**Files.** `tokens/__init__.py` (`Token.read_only`, `_record`, `add`); `scope/__init__.py`
(`Scope.read_only`, `open_context`); `mcp/server.py` (`_ToolSpec.writes`, `build_server`,
`build_multi_server`); `mcp/http.py`; `cli/cmd_tokens.py`, `cli/cmd_server.py`.

**Migration.** None. An older Ingatan reading a `tokens.json` with the new key must not
grant write access by ignoring it: check what `_record` does with an unknown key today, and
if it ignores it, bump a `version` field in the file so the older reader refuses it.

**Tests.** The invariant test from basic-memory: the tools hidden in read-only mode are
exactly those whose spec says `writes`; a read-only HTTP token cannot call `remember` (the
tool does not exist) and a direct call is refused; `recall` leaves `use_count` and the
file's `data_version` unchanged; `brief` leaves `episodes.offered` unchanged; a missing or
old database is an error and no file appears.

**Docs.** HTTP_MODE.md, setup-http.md, SECURITY.md, README tools table.

**Watch.** The single-business rule: a read-only server still exposes no `business` or
`agent` field.

**Size.** S to M. **Done when** a byte-for-byte copy of the data folder is unchanged after
a session of read-only calls.

**As built.** In HTTP mode `INGATAN_READ_ONLY` from the environment overrides `[server] read_only` of the home config, as the docs say; a read-only token and `--read-only` always force read-only, whatever the environment says. With `[server] read_only = true` the scope servers are no longer closed and reopened at every eviction pass.

## F3. A cap on pinned facts

**Why.** A pinned fact always leads the brief. With no limit, pins crowd out everything
else, which is the opposite of what a pin is for.

**Seen in.** honcho `src/utils/agent_tools.py` (`MAX_PEER_CARD_FACTS`,
`MAX_PEER_CARD_ENTRY_LENGTH`, and the rejection that returns the offending entries).

**Design.**
- `[brief] max_pinned` (default 20) per tier as the caller sees it: the agent's own
  agent-tier pins, the business's, and global.
- `ingatan pin` beyond the cap is refused, and the message lists the least used pinned
  facts of that tier with the command to unpin one. `remember(pinned=true)` beyond the cap
  saves the fact unpinned and says so with the same list: the fact is not lost because a
  pin was refused.
- A store that is already over the cap is left alone. The brief shows the first
  `max_pinned` by its usual rank, and `doctor --deep` reports the tiers over the cap.

**Files.** `facts/links.py` (`set_pinned`), `facts/create.py`, `brief/__init__.py`,
`scope/__init__.py` (the setting), `cli/doctor.py`.

**Migration.** None. **Tests.** At the cap, over the cap, per tier and per agent, the
message names real ids, undo of a pin frees a place. **Docs.** README, ARCHITECTURE.md.

**Watch.** Agents cannot unpin through MCP. The message must tell the agent to ask the
user, not to retry.

**Size.** S. **Done when** the eval scenario "pins over the cap" passes (needs the `pin`
step of F5).

**As built.** Approving a proposal that asks for a pin when the tier is already at `[brief] max_pinned` saves the fact unpinned and says so; `ingatan proposals approve` prints the note. The log entry holds only the numbers, never the text of other facts.

## F4. Capture health in `doctor`, and a limit on hook output

**Why.** 0.1.0 shipped a Stop hook that captured nothing in headless runs, and nothing said
so: no error, no warning, an empty episode list. A hook that fails silently needs a place
where its failure shows.

**Seen in.** claude-mem `src/services/context/ContextBudget.ts` (`CONTEXT_OUTPUT_LIMIT`,
`fitContextToBudget`); basic-memory `src/basic_memory/cli/commands/hook.py` (`status`).

**Design.**
- `ingatan hooks status`, and a `capture` check in `ingatan doctor` that shows the same in
  one line. It reports, read-only: the time of the last captured episode of this agent; how
  many episodes wait for digest; how many prompt files wait in `pending/` and the age of
  the oldest (a growing pile means Stop is not running or not finishing); the last lines of
  `capture-errors.log` and the time of the last error; and, for the project's and the
  user's Claude Code settings, whether Ingatan's hooks are installed, whether the Stop hook
  still has `"async": true` (a warning with the remedy), and whether `ingatan` is on PATH.
- The SessionStart hook keeps its output under `HOOK_OUTPUT_MAX_CHARS` (9,000). A comment
  in claude-mem says Claude Code drops a hook's context beyond 10,000 characters without an
  error; that is their observation, so the first task is to measure it in a real session and
  record the result in HOOK_FINDINGS.md. When the brief is over the limit it is built again
  with a smaller budget, so whole facts are dropped by priority and nothing is cut in the
  middle, and one line goes to the log.
- `capture-errors.log` is capped (256 KB, oldest lines dropped): an unconfirmed project file
  writes one line per hook call.

**Files.** New `integrations/claude_code/status.py`; `cli/cmd_backup.py` (the `hooks`
group), `cli/doctor.py`; `integrations/claude_code/hooks.py` (`_session_start`,
`_log_failure`).

**Migration.** None. **Tests.** Each state of the report from a prepared data folder; the
async warning; a brief of 12,000 characters comes out under the limit with whole lines; the
log cap. **Docs.** setup-claude-code.md, HOOK_FINDINGS.md, README troubleshooting.

**Watch.** `doctor` stays read-only: it reads settings files, it never writes them.

**Size.** S. **Done when** a data folder prepared like the 0.1.0 failure (prompt files
piling up, no episode, an async Stop entry) makes `doctor` say what is wrong and what to
run.

**As built.** The per-session ledger of fact ids already shown is `pending/<session>.served` (not `.served.json`), pruned after seven days like pending prompts; `ingatan hooks status` and the `capture` check of `ingatan doctor` count prompt files only. SessionStart builds the brief once, with the budget capped so that the output fits 9,000 characters; episodes are offered only when they are shown, and the note in `capture-errors.log` is written only when the lower budget left facts out. A read-only scope no longer logs a purge error at every session start. The `<ingatan-context>` wrapper neutralizes every spelling of its own tag that the stripper accepts, spaced forms such as `< /ingatan-context>` included.

## F5. Eval harness and a stateful test of `forget`

**Why.** The eval suite passed at 100% while more than thirty bugs were open, and three
later scenarios could not be written because the harness had no step for them. A suite that
cannot fail cannot guide. And the byte-level promise of `forget` was broken by a case
nobody had thought to write down.

**Seen in.** basic-memory `test-int/test_search_performance_benchmark.py` and
`test-int/compare_search_benchmarks.py`; hindsight `hindsight-system-evals/` (categories
`currency`, `distinct`, `duplicates`, `temporal`); EverOS
`tests/unit/test_properties/test_memory_delete_jitter.py` and `benchmarks/locomo.md` (a
table with a "calls an LLM" column and a note on what is not statistically real).

**Design: harness.**
- New steps in `evals/scenarios.py`: `ingest` (a Markdown document given inline), `alias`,
  `pin`, `capture` (a turn), `digest`, and for later features `rate` and `consolidate`. Each
  feature of this plan that needs a step it does not have adds it here first.
- New metrics in `evals/metrics.py`: hit@1 and MRR@10 next to recall@5 (a check records
  the rank of each expected fact), mean tokens returned per recall, and recall time as
  p50 and p95. Time is reported and never gates: it depends on the machine.
- The report gets a table of recall@5 and MRR per category.
- A scenario may carry `"suite": "paraphrase"`: its query shares no content word with the
  fact it expects. Without a model these are expected failures; with one they are the
  measure of what the model adds, which today's suite cannot show.
- `python -m evals --json out.json` writes the numbers, and `python -m evals --compare
  old.json new.json` prints each metric with its direction and exits non-zero when one got
  worse by more than a stated margin.

**Design: stateful test.** `tests/test_stateful_forget.py`, with a seeded generator of our
own (D9). A run is a random sequence of the operations an agent and a user can do:
`remember` in each tier with approval on and off, `supersede` including promotion,
`retract`, `confirm`, links, propose, approve and reject, capture and digest, ingest, the
deferred embedding queue and its fill, `undo`, and `forget`. Every statement carries a
unique marker word. After each `forget` the whole data folder, including `-wal` and `-shm`,
is scanned for the marker. At the end: no edge, conflict, vector or queue row names a
missing fact; the log only grew; every entry that reports itself undoable can be undone.
Twenty seeds in the normal run, a thousand under an environment variable.

**Files.** `evals/scenarios.py`, `evals/driver.py`, `evals/runner.py`, `evals/metrics.py`,
`evals/report.py`, `evals/__main__.py`, `scripts/render_eval_charts.py`; new
`tests/test_stateful_forget.py`.

**Migration.** None. **Docs.** evals/README.md, README measured numbers, CONTRIBUTING.md.

**Watch.** A new metric changes the report and the README table: run the chart script, and
keep the old numbers comparable (recall@5 is computed as before).

**Size.** M. **Done when** the stateful test, run on the commit before the same-text
proposal fix of 0.1.0, fails on a seed, and passes on main.

---

## F6. `derived_from`: a fact knows what it was built from

**Why.** An agent writes a summary of three facts. One of the three is superseded,
retracted or forgotten. The summary still reads "valid", and if the source was forgotten
the summary still holds its content.

**Seen in.** hindsight `hindsight_api/engine/reflect/retractions.py`
(`partition_retracted`, `based_on_fact_ids`, `prune_based_on`); honcho
`src/dreamer/specialists.py` (a conclusion must cite `source_ids`, and an id that does not
exist is discarded) and `src/crud/document.py` (`build_source_links`).

**Design.**
- `remember(derived_from=[ids])`, and `--derived-from` in the CLI. Each id must be a fact
  the caller can see. The new fact is saved with `basis = "inferred"`; a fact with no
  sources has `basis = "stated"`, as every fact has today.
- The link is an edge with the relation `derived_from`, from the derived fact to its source,
  written and logged the way `related_to` is.
- When a source is superseded, retracted or forgotten, every fact derived from it gets
  `sources_changed_at`. `status_of` then reads "check first", and `recall` and the brief
  say why: "a fact this was derived from changed". `confirm` clears the mark; `supersede`
  of the derived fact closes it as usual.
- The reply of `supersede`, `retract` and `forget` names the facts that were derived from
  the one it changed. `forget` returns them in `ForgetResult.derived_facts`, because a
  derived fact may restate what was just removed; `ingatan forget --cascade` forgets them
  too, each shown and confirmed.
- `recall` in full form shows "inferred from f_a, f_b". Export and import carry the edges
  and the basis. `undo` of the supersede or retract clears the marks it set, which it
  finds in its own log entry.

**Files.** `facts/links.py` (`RELATIONS`), `facts/create.py`, `facts/change.py`,
`facts/retract.py`, `facts/forget.py` (plain SQL for the marks), `audit/_undo.py`,
`search/core.py` (`status_of`, the related expansion), `facts/export.py`,
`cli/cmd_ingest.py` (import), `mcp/server.py`, `cli/cmd_memory.py`.

**Migration.** `0010`: rebuild `edges` with `relation IN ('related_to', 'part_of',
'derived_from')` (D2); `ALTER TABLE facts ADD COLUMN basis TEXT NOT NULL DEFAULT 'stated'`
and `ADD COLUMN sources_changed_at TEXT`; an index on `edges (dst_id, relation)`.

**Tests.** Each of supersede, retract and forget marks the dependants and names them; a
chain of two derivations marks only the direct one (a second hop is marked when the first
is acted on); `confirm` clears; undo restores; a source in `global.db` with a dependant in
the business file; an id the caller cannot see is refused and reveals nothing; `--cascade`.
Eval: a derived fact reads "check first" after its source is superseded.

**Docs.** ARCHITECTURE.md, RETRACTION.md, README tools and fact status, ADR-global-graph.md
(where an edge between two global facts lives).

**Watch.** Layering: `forget` and `retract` set the marks with plain SQL, as `forget`
already does for episodes. And the rebuilt `edges` table must be scrubbed the way the old
one was: `secure_delete` is on, check that the dropped table's pages are zeroed.

**Size.** M. **Done when** the stateful test of F5 covers derived facts and passes.

## F7. `recall` within a token budget, without repeating itself

**Why.** `recall` returns up to `limit` facts in full every time, and an agent that asks
three related questions reads the same facts three times.

**Seen in.** OpenViking `openviking/retrieve/context_assembler/budget.py` (`plan_entries`,
`per_entry_cap`), `ledger.py` (`RecallLedger.cooled_uris`) and `params.py` (the tiers).

**Design.**
- `recall(max_tokens=N)`. Hits are placed in rank order: in full while the budget lasts,
  then as one compact line each, then as a last line of ids ("also matched: f_a, f_b").
  A fact is never cut in the middle; a level that does not fit falls back to the next
  shorter one. Notes and related facts get fixed shares of the budget. Without the
  parameter `recall` behaves as today; `[recall] token_budget` sets a default.
- A ledger of what this session has been shown: per server process for stdio, per token and
  MCP session for HTTP, the ids served by the last few calls of `brief` and `recall`, with
  an expiry. With `skip_served=true` (D3) a fact already shown comes back as an id in a
  line "already shown in this session: f_a, f_b", not in full. A fact that changed since
  it was shown is shown again.
- The ledger is in memory only: nothing on disk, nothing for `forget` to find. `use_count`
  rises only for a fact that was actually rendered.

**Files.** `search/core.py` (`recall` returns the rendering level per hit, or a new
`search/assemble.py` that plans it), `mcp/server.py` (`_recall_text`, the ledger on the
server object), `mcp/http.py` (ledger per session), `brief/__init__.py` (reports the ids it
listed), `cli/cmd_search.py` (`--max-tokens`).

**Migration.** None. **Tests.** The budget is never exceeded; the order of levels; a
changed fact is not suppressed; two HTTP sessions do not share a ledger; the ledger is
empty after a restart. Eval: mean tokens per recall, with and without (needs F5).

**Docs.** README tools table, ARCHITECTURE.md.

**Watch.** An agent must be able to tell that something was held back, and how to get it.
The line that says so is part of the feature, not an option.

**Size.** M. **Done when** the eval report shows the tokens saved and recall@5 unchanged.

**As built.** Over HTTP the server is stateless: the session ledger exists only for requests that carry an `X-Ingatan-Session` (or `mcp-session-id`) header, one ledger per token and session. Without one every request starts with an empty ledger, and `skip_served` has nothing to skip.

## F8. Date-aware recall

**Why.** "What did we decide last month" finds nothing by date. `as_of` exists, but it is a
parameter an agent must think to pass, and it means "valid at", not "said around".

**Seen in.** hindsight `hindsight_api/engine/search/temporal_extraction.py` and
`engine/query_analyzer.py`.

**Design.**
- A rule-based parser turns date words in a query into a window, in Indonesian and
  English: `kemarin`, `hari ini`, `minggu ini`, `minggu lalu`, `bulan lalu`, `tahun lalu`,
  "3 hari lalu", "12 Nov", "November 2026", "Q3 2026", "W47", ISO dates, and their English
  forms. It reuses the month and week patterns of `search/stopwords.py`. The words that
  made the window are left out of the word search.
- A fact has two kinds of dates: when it was stated (`valid_from`) and the dates its text
  mentions. The second kind is extracted when the fact is written and kept in a table.
- In `recall`, a fact whose dates overlap the window gets a `date` signal in the fusion. It
  orders; it never hides a fact that matches the words. A new parameter `between=[from,
  to]` is the explicit form, and that one filters.
- `recall --explain` shows the window that was read from the query and the `date` signal.

**Files.** New `search/dates.py` (the parser; `extract_date_markers` moves here or is
shared); `search/core.py`; `facts/create.py` (fill the table), `facts/forget.py`,
`db/__init__.py` (a lazy backfill for rows from before the migration, as `_fill_text_keys`
does); `mcp/server.py`, `cli/cmd_search.py`.

**Migration.** `0011`: `fact_dates (fact_seq INTEGER, d_start TEXT, d_end TEXT)` with an
index on the two dates.

**Tests.** A table of phrases and windows with a frozen clock, including month and year
edges and D4's time zone; a query with a date word and no fact in the window returns what
the words match; `between` filters; backfill. Eval: a new `temporal` category.

**Docs.** README, ARCHITECTURE.md.

**Watch.** `lalu` and `ini` are ordinary words: only a recognised phrase is taken out of the
query. The noise evals must stay green.

**Size.** M to L. **Done when** the `temporal` scenarios pass and no existing check moves.

**As built.** Date mentions are stored in `fact_dates` as calendar dates (`YYYY-MM-DD`, no zone). `[time] timezone` only decides which calendar day a relative phrase ("kemarin", "bulan lalu") means and the year of a mention without one, so changing the zone no longer shifts which facts match. A week number needs a year: `W32 2026`, `2026-W32`, `minggu ke-32 2026`; a bare `W32` or `minggu ke-3` is not a date. The words of a query are always searched as written: a date phrase adds a ranking signal and is never removed from the search (the one exception is a purely temporal query such as "kemarin", which lists the facts of that window). `between=[from, to]` / `--between FROM..TO` returns every matching fact in the range (not only the 50 newest of the window) and rejects an impossible date such as 2026-02-30. A wrong `INGATAN_TIMEZONE` fails at startup with a `ConfigError`; its message says that zone data may be missing (Windows has no system zone database) and names the two ways out: install the `tzdata` package, or use a fixed offset such as `+07:00`.

## F9. A correction by the user is noticed in a captured turn

**Why.** "No, that is wrong, the price is 15" is the most valuable turn to digest, and today
it waits in the queue behind small talk.

**Seen in.** MemOS `src/memos/dream/enrichment.py` (`_AGENT_FEEDBACK_RE`,
`DreamHeuristicEnricher`), which flags only what it is sure of.

**Design.**
- At capture, the user's text is tested against a short list of patterns, Indonesian and
  English, anchored to the start of the message or a sentence: "bukan begitu", "itu salah",
  "keliru", "maksud saya", "yang benar", "that's wrong", "no, I meant", "actually it's".
  A match sets `episodes.signal = 'correction'`. The list favours missing a correction over
  inventing one: "salah satu" and "tidak salah" must not match.
- Episodes with the signal are offered first by the brief, with one line: "the user
  corrected something here: check whether a stored fact must be superseded or retracted".
  `ingatan extract` passes the same hint to the model.
- Nothing is changed automatically.

**Files.** `episodes/__init__.py` (`capture`, `offer`, `pending`), `brief/__init__.py`,
`extract/prompt.py`.

**Migration.** `0012`: `ALTER TABLE episodes ADD COLUMN signal TEXT`.

**Tests.** A table of positive and negative sentences; ordering in the offer; the brief
line; a database from before the migration reads as "no signal". Eval: with the `capture`
step of F5.

**Docs.** README, ARCHITECTURE.md.

**Size.** S. **Done when** the negative list has no false positive.

## F10. A hint when an entity name drifts

**Why.** Conflict detection and the entity signal depend on a consistent spelling. "Pak
Budi", "Bapak Budi" and "budi" are three entities today, and nothing says so.

**Seen in.** graphiti `graphiti_core/utils/maintenance/dedup_helpers.py`
(`_has_high_entropy`, `_shingles`, `_jaccard_similarity`: exact match first, a fuzzy match
only for names that are long and varied enough).

**Design.**
- On `remember` with entities, each one that is not already in use (ignoring case) is
  compared with the entities of the store. First in a normal form: lower case, honorifics
  removed (`pak`, `bu`, `bapak`, `ibu`, `mr`, `mrs`), punctuation and spacing folded. Then,
  for names of six letters or more with enough variety, by the overlap of their trigram
  sets against a cut-off of 0.85.
- A match adds one line to the reply: "entity 'Bapak Budi' looks like 'Pak Budi', which 7
  facts use. Use that spelling if it is the same." Nothing is rewritten.
- The entities of the store come from the count that `_generic_entities` already makes, so
  no fact row is read for this; the most used 500 are compared.

**Files.** New `search/entities.py`; `search/core.py` (share the count); `facts/create.py`
(`RememberResult.entity_hints`); `mcp/server.py`, `cli/cmd_memory.py`.

**Migration.** None. **Tests.** The honorific table; short and low-variety names give no
hint; an alias in the glossary suppresses the hint; the cost stays flat with store size.

**Docs.** README, the `remember` tool description (one sentence).

**Watch.** The cut-off is a string measure, not a cosine: it is named and commented as a
module constant, as the lexical conflict thresholds are.

**Size.** S to M. **Done when** the eval "same person, two spellings" shows the hint and
the conflict is then found.

## F11. Slot keys: one current value per named thing

**Why.** "The price of package A" has one current value. Similarity can only guess that two
facts are about it. An exact key lets the agent say so.

**Seen in.** cognee `cognee/modules/session_distillation/lesson_store.py` (`State-Key`,
`find_lessons_by_state_key`).

**Design.**
- `remember(slot="harga:paket-a")`. A slot is lower case, at most 80 characters of
  `[a-z0-9:_-]`.
- If an open fact in the same tier holds the slot, the new fact is saved, the older one is
  listed first under similar facts with "same slot", and the pair is opened as a conflict.
  The agent calls `supersede` (D5).
- `recall` shows the slot. `ingatan slots` lists the slots with more than one open fact.
- This is an exact key the agent chose, not a similarity: it does not touch the rule that
  similar facts are never merged.

**Files.** `facts/create.py`, `search/core.py` (`FactHit.slot`), `mcp/server.py`,
`cli/cmd_memory.py`, `facts/export.py`, import.

**Migration.** `0013`: `ALTER TABLE facts ADD COLUMN slot TEXT`, with a partial index on
`(tier, slot)` where `slot IS NOT NULL`.

**Tests.** Same slot in another tier or another agent's private tier is not reported; an
invalid slot is refused; export and import; undo. Eval: three values of one slot in a row.

**Docs.** README, the `remember` description (one sentence).

**Size.** S to M. **Done when** the eval passes and the default schema budget test holds.

---

## F12. Helpful or misleading: feedback on a recalled fact

**Why.** `use_count` rises every time a fact is recalled, whether it helped or misled. The
only negative signal is `retract`, which means "never true".

**Seen in.** cognee `cognee/infrastructure/session/session_context_builder.py`
(`clamped_net_helpfulness`, `NET_HELP_CLAMP`) and `tasks/memify/apply_feedback_weights.py`;
graphify `graphify/reflect.py` (`aggregate_lessons`, `_decay`: a lesson is trusted only
after two separate positive signals).

**Design.**
- A tool `rate(id, outcome, reason)` with `outcome` in `helpful` or `misleading`,
  registered only with `[feedback] enabled = true` (D6). Also `ingatan rate`.
- Each rating is a row and a log entry. A fact's score is the sum of its ratings, each
  halved every 30 days, clamped to the range -3 to 3.
- Ranking: the score enters the usage term, bounded as usage is, and only once a fact has
  two positive ratings from two different sessions. One enthusiastic agent cannot promote a
  fact.
- A fact at -2 or lower reads "check first" and appears in `ingatan review`. Nothing is
  closed or deleted by a rating.
- `recall --explain` shows the term.

**Files.** New `facts/feedback.py`; `search/core.py`; `mcp/server.py`; `audit/_undo.py`;
`facts/forget.py`; `cli/cmd_memory.py`, `cli/review.py`.

**Migration.** `0014`: `fact_feedback (id, fact_id, outcome, agent, session, ts)`.

**Tests.** Decay with a frozen clock; the clamp; the two-session rule; a global fact rated
by one agent many times; undo; forget removes the rows. Eval: with the `rate` step.

**Docs.** README, ARCHITECTURE.md, the ranking section.

**Watch.** A loop where recalled facts get rated and rated facts get recalled. The bound on
the term is what prevents it; the existing usage evals must stay green.

**Size.** M.

**As built.** A fact reads "check first" when its feedback score is at or below -1.5 (the plan said -2, which two ratings given at different times never reached). In practice two `misleading` ratings given close together flag the fact for about 12 days, until they decay; one rating never does; two misleading against one helpful does not.

## F13. Consolidation pass ("dreaming"), run by the connected agent

**Why.** Facts accumulate. Conflicts stay open, old values stay next to new ones, ten small
facts about one customer never become one line an agent can use. Someone has to look at the
store as a whole now and then.

**Seen in.** honcho `src/dreamer/`: `dream_due.py` (when a dream is due), `orchestrator.py`
(the run and its record), `specialists.py` (what the specialists may do, and that every new
conclusion cites its sources), `working_memory.py` (a cursor that code advances, notes that
expire). MemOS `src/memos/dream/signal_store.py` (a plain count as the trigger).

**What honcho does, and what of it fits.** Honcho has two background stages, both run by a
language model on the server. The *deriver* reads every incoming message and writes
conclusions: what was stated, and what follows from it. The *dreamer* runs later, when
enough new conclusions exist, enough hours have passed and the user has been idle: a
deduction pass replaces outdated conclusions, resolves contradictions and updates a short
profile, and an induction pass writes patterns that at least two conclusions support. Each
run is recorded with what it created and removed.

Ingatan cannot run a model on the server by default, and it does not need one: an agent is
already connected, and it is a model. So the split is: **the server decides when, prepares
the work and keeps the books; the agent does the thinking through the tools it already
has.** This is how episodes are digested today. What carries over from honcho is the
scaffold: the trigger rules, the work list with a cursor that code owns, sources on every
derived fact, and a record of each pass. What does not carry over: a model that reads every
message, sampling by embedding geometry, and a pass that runs with nobody connected.

**Design.**
- **When.** A pass is due when at least `min_new_facts` (30) were written since the last
  one, at least `min_hours` (24) have passed, and the work list is not empty. It is offered
  only at session start, in the brief: one line, "Housekeeping is due: 4 open conflicts, 12
  facts to group. Call `consolidate()`." A new session is Ingatan's "idle".
- **The work list.** `consolidate()` returns it, built by SQL, bounded by a token budget,
  each item with the ids to act on:
  1. open conflict pairs, oldest first;
  2. facts marked "check first", including those whose sources changed (F6);
  3. same-text twins and slots with more than one open fact (F11);
  4. captured corrections not yet digested (F9);
  5. groups: facts written since the cursor that share an entity or a slot, three or more.
     For a group the agent may write one summary with `remember(derived_from=[...])`.
- **Acting.** The agent uses `supersede`, `confirm`, `retract` and `remember`. A summary
  written in a pass must name its sources; one without `derived_from` is refused while a
  pass is open. Nothing is merged by the server.
- **Closing.** `consolidate_done(pass_id)` ends the pass. Code moves the cursor past what
  was listed. If the agent never closes it, the next due pass lists the same items; after
  three such passes the cursor moves anyway, so one stuck item cannot block the rest.
- **The record.** Every log entry written during a pass carries the pass id. `ingatan log
  --pass N` shows what a pass did, and `ingatan undo --pass N` reverses it, newest first.
- **With a model on the server (optional).** `ingatan consolidate --llm` runs the same work
  list through the model configured under `[llm]`. As with `ingatan extract`, everything it
  writes is a proposal.
- The two tools are registered only with `[consolidate] enabled = true`.

**Files.** New `facts/consolidate.py` (due rule, work list, pass state); `brief/__init__.py`
(the one line); `mcp/server.py` (two tools); `audit/__init__.py` (the pass id on an
entry); `cli/cmd_audit.py` (`log --pass`, `undo --pass`); new `cli/cmd_consolidate.py`;
`extract/` (the optional model run).

**Migration.** `0015`: `passes (id, agent, started_at, finished_at, status, cursor_seq,
cursor_seq_global, holds, counts)`. The pass id of a log entry goes into the entry's
`change` JSON, not into a new column.

**Tests.** The due rule with a frozen clock; each kind of work item; the budget of the
list; a summary without sources is refused inside a pass and accepted outside; the cursor
after a closed, an abandoned and a thrice-abandoned pass; undo of a whole pass; two agents
each have their own pass and never see each other's private facts in a list. Eval: a store
with a conflict, a twin and a group is clean after the pass (needs the `consolidate` step).

**Docs.** README (a section of its own), ARCHITECTURE.md, ROADMAP.md.

**Watch.** The work list is a new way for one agent's private facts to reach another:
every query in it goes through `visible_sql`, and the leak evals get a scenario for it.
With D7 there are no free-text notes in the first version.

**Size.** L. Needs F6. Better with F9 and F11.

**Done when** the eval passes with no leak, and a pass in a real session leaves a log a
user can read and undo.

**As built.**
- Bare `ingatan consolidate` is a read-only preview of the work list: no pass is opened and nothing is written. `ingatan consolidate --start` opens a pass; `--llm`, `--status` and `--done N` are unchanged. The MCP tool `consolidate()` still opens a pass.
- An open pass counts for one hour (`PASS_OPEN_TTL_SECONDS`); after that it no longer blocks `remember` and no longer tags log entries. While a pass counts, a `remember` without `derived_from` is refused with an error that names the pass id; `remember(episode=...)` (digesting a captured episode) is allowed.
- `passes` stores only hashes, fact ids, counts and seq numbers: no entity name or slot key, so `forget` leaves nothing there.
- Cursor: finishing a pass moves the cursor to everything the pass saw, so "Housekeeping is due" does not repeat every 24 hours with no new facts. Groups cut off by the token budget are carried over (at most 50) and offered by the next pass. An abandoned pass does not move the cursor; after three abandoned passes that showed the same group, the cursor is released.
- Log entries written during a pass carry `pass_id` and `pass_business`, so `ingatan log --pass N` and `ingatan undo --pass N` in one business never touch another business's entries in the shared `global.db`. Supersede, confirm, retract, rate and link on global-tier facts are tagged too.
- `ingatan undo --pass N` can be resumed (entries already undone are skipped), skips entries that can never be undone (a proposal) and reports them.
- `ingatan consolidate --llm`: when the model fails or answers with something unusable, the pass is left abandoned (the cursor stays and the same work is offered again) instead of being closed as done.

## F14. Memory health: cold facts, and what was asked and not found

**Why.** Nobody can say which facts are never used, or what agents keep asking for that
memory does not hold. Both are lists a user would act on.

**Seen in.** OpenViking `openviking/retrieve/memory_lifecycle.py` (`hotness_score`),
`storage/stats_aggregator.py` and `retrieve/retrieval_stats.py` (`zero_result_rate`).

**Design.**
- `ingatan status --usage`: how many facts are hot, warm and cold, from `use_count` and
  `last_used`, computed by SQL. `ingatan review --cold` walks the cold ones. Nothing is
  removed because it is cold.
- With `[stats] record_misses = true` (D8), a `recall` that returns nothing records the
  content words of its query: redacted, stop words removed, at most 500 rows, each kept 60
  days. `ingatan gaps` lists them by how often they were asked; `ingatan gaps --clear`
  empties the table. A read-only server and a diagnostic recall record nothing.

**Files.** `facts/hygiene.py`, `search/core.py` (the hook after the noise gate),
`cli/cmd_memory.py`, `cli/review.py`.

**Migration.** `0016`: `recall_misses (key, words, n, first_at, last_at)`.

**Tests.** The three bands with a frozen clock; the row cap and the expiry; a query with a
secret records the marker, not the secret; nothing is recorded when the setting is off.

**Docs.** README, SECURITY.md (what is stored and how to clear it).

**Watch.** The table holds what a user asked about. It is opt-in, it is cleared by one
command, and `ingatan doctor` says when it is on.

**Size.** S to M.

**As built.** A fact that was never recalled is cold only once it is older than 60 days; a recalled fact is cold when its last recall is older than 60 days. `ingatan status --usage` and `ingatan review --cold` follow this. With `[stats] record_misses = true`, an empty MCP `recall` is recorded also when `max_tokens`, `[recall] token_budget` or `skip_served` is in use; the diagnostic `ingatan recall` and the hooks record nothing.

## F15. Recall injected per prompt, opt-in

**Why.** Agents often do not call `recall`, and the brief is a snapshot from the start of
the session.

**Seen in.** claude-mem `src/services/worker/http/routes/SearchRoutes.ts` (the semantic
context handler and its `CLAUDE_MEM_SEMANTIC_INJECT_*` settings), which its authors mark as
experimental.

**Design.**
- With `[hooks] inject_recall = true`, the UserPromptSubmit hook runs a word-index recall
  on the prompt: no model, the noise gate on, `touch=False`. Up to three hits are injected
  as one line each (id, the first hundred characters, the status), inside the
  `<ingatan-context>` wrapper of F1, under a fixed limit of characters.
- Skipped for a prompt under twenty characters, for a fact the brief of this session
  already listed, and for a fact injected earlier in the session (a small file next to the
  pending prompts).
- The Hermes provider already does this through `prefetch`; this is the Claude Code
  equivalent.

**Files.** `integrations/claude_code/hooks.py` (`_user_prompt`), `scope/__init__.py` (the
setting, which a project file may not switch on by itself: it is the user's choice).

**Migration.** None. **Tests.** Injection, the three skips, the limit, a stored fact that
holds a fake marker line cannot break out of the block (as in the Hermes fix of 0.1.0).

**Docs.** setup-claude-code.md, SECURITY.md.

**Watch.** The hook already costs about a second per prompt on Windows. Measure the added
time in a real session before recommending the setting.

**Size.** S to M. Needs F1 and F4.

## F16. Import of Claude Code's own memory files

**Why.** A user who starts with Ingatan already has notes that Claude Code wrote for the
project. They should not have to be typed again.

**Seen in.** claude-mem `src/services/memory/ingest.ts` and
`src/services/memory/file-watcher.ts`.

**Design.**
- `ingatan ingest --claude-memory` finds the memory folder Claude Code keeps for the
  current project, and ingests its Markdown files as notes through the existing ingest:
  the same redaction, the same hash that makes a second run a no-op, the same `forget
  n_<id>`.
- A link that leaves the folder is not followed. A file over 64 KB is skipped and named.
  The front matter of a memory file gives the note its heading.
- No watcher. The command is run again to pick up changes.

**Files.** `cli/cmd_ingest.py`, `ingest/__init__.py`, new `ingest/claude_memory.py`.

**Migration.** None. **Tests.** A prepared folder; links; the size cap; a second run
changes nothing; a missing folder is a clear message.

**Docs.** README, setup-claude-code.md.

**Watch.** Where Claude Code keeps that folder is its own business and may change. The
location is looked up at implementation time on a real installation, written into
HOOK_FINDINGS.md with the version it was seen on, and the command fails with a clear
message when the folder is not there.

**Size.** S.

**As built.** The project folder name is encoded the way Claude Code does it: every character that is not an ASCII letter or digit becomes `-`, underscores included, so projects whose path holds an underscore are found.

## F17. An invariants page mapped to tests

**Why.** AGENTS.md states the invariants. Nothing says which test would fail if one broke,
or which invariant has no test.

**Seen in.** EverOS `docs/memory-lifecycle.md`, which lists each invariant with the test
that guards it and the gaps it knows of.

**Design.** `docs/INVARIANTS.md`: one section per invariant of AGENTS.md (scope isolation,
write-then-undo and the approval queue, byte-level forget, optional semantic search, no
bare similarity constants, the layering), each with the tests and eval scenarios that guard
it, and a list of what is not guarded. A test reads the page and fails when a test it names
no longer exists.

**Files.** New `docs/INVARIANTS.md`, new `tests/test_invariants_page.py`.

**Size.** S. Written after F5, whose stateful test is the main guard of one invariant.

---

## F18. Smaller vectors (deferred)

**Why it might matter.** A vector is 384 `float32` values, about 1.5 KB per fact. At ten
thousand facts that is 15 MB, which is not a problem. At a few hundred thousand it would be.

**Seen in.** codebase-memory-mcp `src/semantic/rotsq.c` (`cbm_rsq_encode`): a random sign
flip and a Walsh-Hadamard transform, then four bits per value, scored with integers. Its
header claims about a sixth of the size. No recall numbers were found.

**The gate.** Before any code: `scripts/measure_embed_ram.py` and the size of the vector
table on a store of the size a real user has. Build this only if vectors are more than half
of the database file or the scan time is felt.

**If built.** A codec column next to the vector, a `SimilarityProfile` calibrated for the
codec with `scripts/calibrate_embeddings.py` (a cut-off is never carried over from another
representation), and the numbers in EMBEDDINGS.md and RAM.md next to today's.

**Size.** M to L.

---

## Not in this plan

- The static embedding model: it is in [ROADMAP.md](ROADMAP.md).
- A language model that reads every message on the server, as honcho's deriver does. It is
  the opposite of the first principle.
- A second index, a graph database, a background daemon, cloud sync, telemetry.
- Merging facts because a model judged them the same.
- Markdown files as the source of truth with the database as an index. It would give
  `forget` and the audit log a second copy to keep in step.

## Migrations at a glance

| Number | Feature | What it adds |
|---|---|---|
| 0010 | F6 | `edges` rebuilt with `derived_from`; `facts.basis`, `facts.sources_changed_at` |
| 0011 | F8 | `fact_dates` |
| 0012 | F9 | `episodes.signal` |
| 0013 | F11 | `facts.slot` |
| 0014 | F12 | `fact_feedback` |
| 0015 | F13 | `passes` |
| 0016 | F14 | `recall_misses` |
| later | F18 | a codec column, only if the gate passes |

The numbers are assigned when a feature is merged, in merge order; the table shows the
planned order. A backup made by a version with a newer schema is restored only by that
version or a later one, as the release notes of each must say.
