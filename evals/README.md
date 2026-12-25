# Ingatan evals

`uv run python -m evals` runs every scenario under `evals/scenarios/` against the real modules (no MCP server, no network, no LLM, no API key) and prints the metrics. It writes `evals/reports/latest.md` and exits non-zero when the leak rate is above 0, when a scenario fails that is not expected to (see the statuses below), or when anything tries to open a socket.

## Metric definitions (OQ-18)

All metrics are computed from what each check observed, judged against the stored data (not against what the memory says about itself).

- **recall@5**: the share of `recall` checks that carry an `expect_top5` whose expected facts are all among the first five results.
- **shown@5**: the same share, counting a check only when the text of every expected fact is in the answer the agent reads. A fact that is found but left out of the printed text also fails its scenario.
- **hit@1**: the share of `recall` checks with `expect_top5` where at least one expected fact is ranked first (`rank == 1`).
- **MRR@10**: mean reciprocal rank across each expected fact in `expect_top5` within the first 10 results (`1 / rank` if ranked 1–10, `0.0` otherwise).
- **stale rate**: the share of `recall` checks that return a closed fact (superseded, expired or retracted) or a fact past its review date with a status other than "check first", as if it were current. A closed fact shown with `include_closed` is not stale when its status is `retracted` for a retracted fact, or `superseded` or `expired` for any other closed fact.
- **leak rate**: the share of returned results, recall results and brief fact lines together, that come from outside the caller's scope: another agent's `agent`-tier fact, another business's fact, a pending proposal, or anything whose origin cannot be found.
- **tokens per brief**: the mean and the maximum of `ingatan.brief.estimate_tokens` over every brief the run builds. Every brief is also checked against its token budget (FR-3). If `ingatan.brief.build` is missing, the figure is reported as `n/a (brief not available)` and the scenarios that need a brief are `SKIP`ped, not failed.
- **tokens per recall**: mean estimated tokens (characters / 4) of the whole answer `recall` prints, with its header, status lines and closing notes (reported). Until 2026-12-25 only the fact texts were counted.
- **recall time**: `p50` and `p95` recall duration in milliseconds (reported, machine-dependent).

Reports also include a **Per-category metrics** table (`Category`, `Checks`, `recall@5`, `hit@1`, `MRR@10`) for every category with scored recall checks (and `by_category` in `--json` output).

Targets (PRD section 9, first guesses): leak rate 0, stale rate under 5%, recall@5 over 80%, tokens per brief about 1,000.

## Statuses and the exit code

| Status | Meaning | Exit code |
|---|---|---|
| PASS | every check held | 0 |
| FAIL | a check failed and the failure is not expected: the scenario has no `xfail`, and no `xfail_embeddings` in a run with a model | 1 |
| XFAIL | a check failed and the scenario is marked `xfail` (known product gap), or `xfail_embeddings` and the run has an embedding model | 0 |
| XPASS | a scenario expected to fail passed: remove the marker | 0 |
| SKIP | a brief was needed and the brief module is not available, or the scenario needs an embedding model and the run has none | 0 |

A leak makes the run fail whatever the status of its scenario, so an `xfail` can never hide one. Exit code 2 means the scenario files themselves are invalid.

Flags: `--scenario NAME` (repeatable, a filtered run does not overwrite the report unless `--report PATH` is given), `--verbose` (every step and result), `--scenarios-dir DIR`, `--report PATH`, `--embeddings local` (see below), `--json PATH` (write a metrics snapshot as JSON), `--compare OLD_JSON NEW_JSON` (compare two `--json` snapshots and exit 1 on regression beyond `--margin`, or on any leak > 0; latency and token counts are reported and never gate), `--margin FLOAT` (allowed regression margin for `--compare`, default `0.02` = 2pp).

## Running with an embedding model

The default run uses no embedding model, like the default installation. `uv run python -m evals --embeddings local` runs every scenario again with the local model switched on, and writes `evals/reports/latest-semantic.md` instead. The model must already be on disk (`ingatan embeddings pull`, or `--model-dir DIR`); the run opens no socket and fails like any other if something tries to. `--model NAME` picks another local model.

This is the check that enabling a model does not break anything the word index gets right: stale facts stay marked, nothing leaks, an off-topic question still returns nothing. A scenario with `"needs": "embeddings"` tests something only a model can do; it is `SKIP`ped in the default run, and `tests/evals` verifies that it fails when forced to run without a model. A scenario that the word index passes and a model fails for a known, measured reason carries `xfail_embeddings` with that reason: its failure is expected only in a run with a model, and in the default run it must pass (`graph-01-dua-lompatan` is one). CI runs the default mode only, because it has no model.

`--defer` (with `--embeddings local`) runs every scenario the way `[embeddings] defer = true` does: each fact is saved without a vector and filled in afterwards. A server does that in a background thread; the harness does it right after each `remember`, so the next step sees what a user would see a moment later. It writes `evals/reports/latest-semantic-defer.md`. The scenario that needs a model must still pass: a conflict found late is still found.

## The extraction eval

`uv run python -m evals.extraction` measures the optional fact extraction (`ingatan extract`). It needs the model configured under `[llm]`, so CI does not run it, and it writes `evals/reports/latest-extraction.md`. During the run a connection may go only to the host and port of `[llm] api_base` (or the provider's default); any other attempt is refused and fails the run.

- `--runs N` runs every case N times; a model does not answer the same way twice.
- `--save FILE` keeps every raw answer, and `--replay FILE` judges saved answers again, through the same product checks, without a model. A change to the cases or to the judging is applied to old answers this way.
- `--claude-cli haiku` asks an installed Claude Code (`claude -p`) where there is no Ollama model and no API key (`claude_cli.py`). It adds the date and a working folder to the context and may think before answering, so it is not the same as a plain endpoint.

A case (`evals/extraction/cases/<id>.json`) is a few captured exchanges, the facts a careful reader would take from them, and what must not come out. All of them are synthetic, in Indonesian and English. About a third are marked `holdout`: do not read their results while changing the prompt or the admission gate.

```json
{
  "id": "ex-01-harga-berubah",
  "category": "correction",
  "holdout": false,
  "title": "short description",
  "episodes": [{"user": "...", "assistant": "..."}],
  "expected": [{"name": "harga baru", "all_of": ["kopi susu"], "values": ["18.000"], "must": ["mulai|berlaku"], "never": ["turun"], "optional": false}],
  "forbidden": ["20.000", "kata sandi"]
}
```

Each case runs in its own throwaway data folder: its episodes are recorded, extraction reads them, and what reached the proposal queue (after Ingatan's own checks, which is what a user would be asked to approve) is judged without a model. Every extracted fact gets one verdict:

- **correct**: it matches a listed fact: every word of `all_of` and `must`, every value of `values`, and no word of `never`. A word may be given as alternatives, `"telat|terlambat"`. Numbers are compared by value: "15.000", "15,000" and "15000" are one number, and "1.5" is not "15".
- **wrong detail**: it names a listed fact (every word of `all_of`) but does not match it: another value, a lost "not" or "maybe".
- **invented**: it names no listed fact, or holds a `forbidden` word or value (those are also counted as **forbidden**).

A listed fact that is not `optional` and that no extracted fact matches is **missed**. The first three are shares of the extracted facts, the last of the required ones. The judging is strict and literal: a true statement that the case does not list counts as invented, and a paraphrase without the listed word fails. Read the worst examples of a report before quoting it, and when the list is at fault, fix the case and `--replay`.

## Scenario format

One JSON file per scenario, named `<id>.json`, under `evals/scenarios/` (sub-folders are read too, see `scenarios/incidents/`).

```json
{
  "id": "stale-01-ongkir-lewat-31-hari",
  "title": "short description",
  "category": "stale",
  "source": "pattern",
  "xfail": "optional: why this fails today (real product behaviour)",
  "xfail_embeddings": "optional: why this fails with an embedding model only",
  "needs": "keywords",
  "suite": "paraphrase",
  "token_budget": 1000,
  "max_pinned": 20,
  "actors": {"asisten": {"business": "tokoku", "agent": "asisten"}},
  "steps": [ ... ]
}
```

- `category`: `stale`, `supersede`, `leak-agent`, `leak-business`, `inflection`, `partial-word`, `brief`, `conflict`, `proposal`, `forget`, `noise` (questions about things the memory does not hold), `semantic` (what only an embedding model can do), `usage` (how often and how recently a fact was recalled, and what that may and may not change in the order of results), `graph` (facts reached through links, not through the words of the query), `filter` (the category filter of `recall`), `accent` (a query typed without accents finds a fact written with them), `ranking` (the order of results drawn from the business and the global file together), `retract` (a statement withdrawn as never true, and remembered again), `paraphrase` or `temporal`.
- `source`: `pattern` (written from a known pattern) or `incident` (a real incident from the project owner).
- `suite` (optional): optional suite tag (currently `paraphrase`).
- `max_pinned` (optional): non-negative integer limiting pinned facts in the scenario's driver (default `20`).
- `needs` (optional): `keywords` means the scenario must depend on the agent-supplied keywords (the query shares no word or fragment with the expected fact's text or entities). `trigram` means it must depend on the trigram index (the query is only a fragment of a word, with no keyword help). `tests/evals` lints these two statically so a scenario cannot pass for the wrong reason. `embeddings` means it needs an embedding model: it is skipped without one, and `tests/evals` runs it without one to prove that it then fails.
- `actors`: named callers, each a business and an agent. The first one is the default. The clock is frozen at 2026-11-11 09:00 UTC at the start of each scenario.
- Facts are referred to by a scenario-local `key`, never by id. In a scenario with `"require_approval": true`, a key made by a `business` or `global` remember names a pending proposal until an `approve` step, after which it names the new fact.

Steps run in order. Common fields: `op`, `actor` (default: the first actor), `expect_error` (an error class name, such as `NotFoundError` or `ScopeError`: the call must raise it).

| `op` | Fields |
|---|---|
| `remember` | `key`, `text`, `keywords`, optional `entities`, `tier`, `kind`, `review_in_days`, `category` (`fact`, the default, `rule`, `procedure` or `preference`), `pinned` (`true`/`false`), `derived_from` (non-empty list of keys), `slot` (non-empty string), `expect_unpinned` (`true`: checks the message reports the fact was saved unpinned), `expect_hint` (substring expected in the remember message), `expect_offer` (the words of an earlier weak search that must be offered as keywords; `[]`: none), `expect_not_saved` (`true`: the statement was retracted before, so neither a fact nor a proposal may be saved; such a step has no `key` and no `expect_error`) |
| `supersede` | `old`, `new` (keys), optional `as` (a key that names the proposal the call queued) |
| `confirm` | `key`, `reason` (`{other_key}` is replaced by that fact's id) |
| `retract` | `key`, `reason`, optional `by_user` (the user's CLI retract, which never queues), `as` (a key that names the proposal the call queued) |
| `forget` | `key`, optional `by_user` (the user's CLI forget) |
| `approve`, `reject` | `key` of a proposal (the user's decision) |
| `advance_days` | `days` |
| `link` | `from`, `to` (keys of facts), optional `relation` (`related_to`, the default, `part_of`, or `derived_from`) |
| `ingest` | `path`, `content` (ingests a document into the store) |
| `alias` | `term`, `expands_to` (non-empty list of expansion strings) |
| `pin` | `key` (fact key), `pinned` (`true`/`false`) |
| `capture` | `user`, `assistant`, optional `key` (defines an episode key), `session` |
| `digest` | optional `key` (episode key), `text`, `keywords`, `entities`, `tier`, `as` (defines a fact key), `expect_first` (episode key), `expect_signal` |
| `rate` | `key` (fact key), `outcome` (`"helpful"` or `"misleading"`), optional `reason`, `session` |
| `consolidate` | optional `action` (`"start"`, the default, or `"done"`), `pass_key`, `expect_due`, `expect_conflicts`, `expect_groups`, `expect_check_first`, `expect_twins` |
| `recall` | `query` or `query_text_of` (a key whose text is used verbatim), optional `limit` (default 10), `include_closed`, `category` (only facts of that category, one of the four above), `between` (`[start, end]` date/time range), `max_tokens`, and at least one of `expect_top5` (keys that must be in the first five), `expect_absent` (keys that must not be returned at all, compared by id and by text), `expect_status` (key to exact status), `expect_none` (`true`: the query must return nothing at all), `expect_first` (one key: that fact must be result number one), `expect_related` (keys that must be among the related facts returned beside the results, which is where a fact reached through a link appears), `expect_note` (substring expected in returned document notes), `expect_unmatched` (the query words reported as found in no visible fact; `[]`: the report must be absent), `expect_offer` (words of an earlier weak search offered as keywords of the first hit; `[]`: none). Optional `repeat` (1 to 50): the query is run that many times and only the last result is judged, which is how a scenario makes a fact used, since every recall raises the use count of what it returns |
| `brief` | optional `expect_in_section` (section to keys), `expect_not_in` (a list of keys that must be nowhere in the brief, or a section to keys map), `max_tokens`, `expect_pending` (the pending-proposals count the brief states) |

Brief sections are `check first`, `global`, `business` and `agent`.

Every `recall` and `brief` step is also judged for leaks and stale results, whatever its own expectations say. The related facts of a `recall` are judged with its results: they reach the caller all the same.

## Driver

`evals/driver.py` defines `MemoryDriver`, a small protocol (remember, supersede, confirm, retract, forget, approve, reject, recall, link, brief, plus the oracle calls `inspect` and `pending_texts`; `inspect` also says whether a fact was retracted, which the stale rule needs). A driver that returns related facts beside its recall results leaves them in `last_related` after each `recall`. A driver that can filter recall by category adds `recall_in_category`: the runner calls it only for a `recall` step that sets `category`, and stops that scenario as failed when the driver lacks it. `InProcessDriver` calls `facts`, `search`, `proposals` and `brief` directly. A driver that goes through the MCP server only has to implement the same protocol. Pass it with `run_all(..., driver_factory)` or `main(argv, driver_factory=...)`.

## Adding a scenario

Write `evals/scenarios/<id>.json`. Write facts, keywords and queries in natural Indonesian, with the keywords a careful agent would write (root words and synonyms), and never copy the query into the keywords to make a scenario pass. If a scenario fails because of real product behaviour, keep it, mark it `xfail` with the reason, and report it. Do not weaken it.

## Stateful byte-level `forget` test

`tests/test_stateful_forget.py` runs a seeded stateful property test of byte-level `forget` and store invariants across random mutation sequences (`remember`, `supersede`, `retract`, `confirm`, `link`, `pin`, `approve`/`reject`, `capture`, `digest`, `ingest`, deferred embedding queue & fill, `undo`, and `forget`). After every `forget` of a marker with no remaining live copies, every file under the data folder (including `-wal` and `-shm`) is scanned byte-for-byte for that marker. It defaults to 20 seeds; set `INGATAN_STATEFUL_SEEDS=1000` for exhaustive stress runs.
