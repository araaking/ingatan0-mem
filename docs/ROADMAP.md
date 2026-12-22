# Roadmap

Status: planned, unless an item says otherwise. This page records what was agreed as worth
building next, why, and the constraints each item has to respect. An item becomes a
changelog entry when it ships and is removed from this page. The task-level plan that once went with it
(`docs/ROADMAP_PLAN.md`) was completed and removed; it is in the git history.

Every item is bound by the invariants in [AGENTS.md](../AGENTS.md). The ones that shape
this roadmap most:

- Every core feature works offline with no API key. Anything that needs a model or a
  network call is optional and off by default.
- One SQLite file per business plus `global.db`. No second index file, no cross-business
  search.
- `forget` removes the bytes. Nothing added here may keep a trace of a forgotten fact.
- No model call inside a write transaction, and the server never downloads a model.
- A claim in `README.md` is backed by a number in `evals/reports/` or `docs/RAM.md`.

## Suggested order

| Order | Item | Why here |
|---|---|---|
| 2 | [Deferred embedding](#2-deferred-embedding-on-write) | Built & measured on Linux x86-64 (`remember` -45.6% to -53.6% with `xenova/multilingual-e5-small`); opt-in |
| 3 | [Shared model process](#1-shared-model-process) | Built & measured on Linux x86-64 (3 sessions -53.9%, 2.17x smaller RAM); remains opt-in unless default flips |
| 6 | [LLM fact extraction](#7-llm-fact-extraction-optional) | Built and measured once, with a hosted model on short synthetic cases; not yet with a local model |
| 9 | [Static embedding model](#6-static-embedding-model) | Runtime-free `static_vec.py` engine built (`STATIC_PROFILE` uncalibrated); awaiting a calibrated multilingual table |
| 10 | [Facts tied to a source file](#10-facts-tied-to-a-source-file) | Idea from cognee (`lesson_stamps.py`), not started; needs a false-flag measurement first |

The numbers in the headings below are the ones the items were first discussed under; the
table above is the order to build them in.

## 10. Facts tied to a source file

Today a fact becomes `check first` through time, feedback, conflicts or a changed source fact, never
because the file it describes changed. The idea: when a fact names a file that exists in the project,
store the relative path and a hash, and mark the fact `check first` once the file differs. It needs a
migration, a known project folder (not available over HTTP), and removal of the stamp by `forget`.
Done when an eval category for stale code facts passes and the share of false flags on files that
change often is known.

## Shipped in 0.2.0: features adopted from peer projects

Seventeen features that came out of reading the source of fifteen other agent-memory
projects shipped together in 0.2.0: capture hygiene, read-only access, provenance of
derived facts, date-aware recall, a consolidation pass run by the connected agent, and
others. They are in the [changelog](../CHANGELOG.md). Their designs, with a note wherever
the built feature differs, stay in [FEATURE_PLAN.md](FEATURE_PLAN.md) as the record. One
item of that plan is still open: smaller vectors (F18), deferred until a measurement says
it is needed.

## 1. Shared model process

**Status.** Built and measured: `[embeddings] shared = true` (see the changelog,
[RAM.md](RAM.md), and [EMBEDDINGS.md](EMBEDDINGS.md)). The two open decisions were settled
as loopback TCP with a token that is proved, never sent, and a process that the first server
starts by itself (`ingatan embeddings serve` runs it by hand). It stays **opt-in**
(`default = false`) unless the maintainer decides to make `shared` the default for the local
provider.

**Measured (Linux x86-64, Python 3.13.5, commit `152c836`, `xenova/multilingual-e5-small`).**
`scripts/measure_embed_ram.py --sessions 3` (matches [RAM.md](RAM.md) and [EMBEDDINGS.md](EMBEDDINGS.md)):

| Mode | Session 1 | Session 2 | Session 3 | Shared proc | Total |
|---|---:|---:|---:|---:|---:|
| separate | 242.9 MB | 242.9 MB | 242.9 MB | — | **728.7 MB** |
| `--shared` | 31.0 MB | 30.8 MB | 31.0 MB | 243.3 MB | **336.1 MB** |

Saving: **-392.6 MB (-53.9%, 2.17x smaller)**; each added session costs ~30.9 MB instead
of ~242.9 MB. (A prior `237262f` run on the same host measured `723.5 → 331.9 MB`, `-54.1%`.)

**What is left.** Owner decision on whether `shared` becomes the default for `provider = "local"`.

## 2. Deferred embedding on write

**Status.** Built and measured: `[embeddings] defer = true` (see the changelog and
[EMBEDDINGS.md](EMBEDDINGS.md)). Every fact gets its vector without a manual `reindex`, and
a conflict found late is visible in `recall` and `ingatan conflicts`; both are covered by
tests with a stand-in model.

**Measured (Linux x86-64, Python 3.13.5, commit `237262f`, `xenova/multilingual-e5-small`, load avg 3.21).**
`scripts/bench_scale.py --embeddings local [--defer] 500 1000`:

| Mode | 800 facts (`remember` / `recall` / `fill`) | 1,300 facts (`remember` / `recall` / `fill`) |
|---|---|---|
| sync | 23.3 / 23.3 / — ms | 26.1 / 28.5 / — ms |
| `--defer` | **10.8** / 23.3 / 18.2 ms | **14.2** / 27.5 / 21.7 ms |

Defer cuts `remember` latency by **-53.6% (2.16x)** at 800 facts and **-45.6% (1.84x)** at
1,300 facts (matching the 14.6 ms FTS5-only baseline on the same host), with recall unchanged.

**What is left.** Optionally run `python -m evals --embeddings local --defer` on a machine
with the model on disk and record the deferred figures in [EMBEDDINGS.md](EMBEDDINGS.md).

## 6. Static embedding model

**Status.** Engine built, awaiting a calibrated multilingual table.
`src/ingatan/search/static_vec.py` implements a runtime-free `ISTV` v1 `int8` token-vector
lookup table using Python stdlib (`array`, `memoryview`, zero NumPy/ONNX Runtime/SentencePiece)
with opt-in `[embeddings] provider = "static"` and trusted-only `[embeddings] static_table`
(never downloaded by the server; fails open to FTS5 when absent or corrupt).

**Why it stays opt-in.** Its quality is expected to sit below `xenova/multilingual-e5-small`,
and its bundled `STATIC_PROFILE` (`recall_floor = 0.35`, `conflict = 0.82`,
`conflict_strict = None`) is explicitly **uncalibrated**.

**Constraints.** A production table gets its own `SimilarityProfile` from
`scripts/calibrate_embeddings.py`; no cut-off is carried over from another model. It stays an
opt-in local provider, not the default, unless calibration numbers justify changing it.

**Done when.** A calibrated multilingual `ISTV` table is evaluated with
`scripts/calibrate_embeddings.py` and [EMBEDDINGS.md](EMBEDDINGS.md) / [RAM.md](RAM.md) hold
its measured numbers next to `multilingual-e5-small`.

## 7. LLM fact extraction (optional)

**Status.** Built: `ingatan extract`, off by default, switched on under `[llm]` (see the
changelog). The two open decisions were settled like this: an extracted fact is always a
proposal, whatever `require_approval` says, and no model is prescribed (an Ollama model or
any OpenAI-compatible endpoint, named by the user).

**Measured** (2026-12-22, claude-haiku-5-5 through `claude -p`, 47 synthetic cases run three times,
report in `evals/reports/latest-extraction.md`): of 132 proposals 125 were correct (94.7%), 4 had a
wrong detail (3.0%) and 3 were invented (2.3%); none of the 105 required facts was missed, and no
secret, private block or injected instruction came out. The 14 held-out cases gave 37 of 40
correct. The first scoring of the same answers said 86.4% correct: the case lists rejected true
statements in four cases, which were corrected and the saved answers judged again. The prompt and
the admission gate were not changed.

Two weaknesses are real. A value corrected in a later turn is still proposed as it stood in the
earlier one (3 of 3 runs), because every turn is read on its own. A one-off remark ("I will be away
tomorrow") is sometimes proposed although the prompt asks for durable facts.

**What is left.** The same run with the local models people would use (`llm.provider = "ollama"`),
which are smaller than the one measured; longer and messier conversations than the one or two
short turns of these cases; and then the figures with model names in the README. After that,
decide whether an extracted fact may ever be written directly. With these numbers it may not:
about one proposal in twenty was not right.

**Done when.** An eval measures how many extracted facts are correct and how many are
invented, on scenarios with a known answer, and the README states that number.
