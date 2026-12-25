# Semantic search (optional)

Ingatan works without an embedding model, and that is the default: `provider = "none"`,
pure SQLite FTS5. This document says what switching a model on gives you, what it costs, and
where the numbers come from. The calibration and initial timing tables below were measured on
one Windows 11 laptop (x86-64, 16 logical CPUs, Python 3.14.3, onnxruntime 1.32.0); later Linux
measurements (`defer`, `shared`, matrix cache, and LoCoMo `-e5`) are labelled with their host,
date, and commit inline.

## Switching it on

```bash
# Three packages, into the environment Ingatan runs in. From a checkout:
uv tool install --editable /path/to/ingatan \
  --with numpy --with onnxruntime --with sentencepiece
# (in a plain virtual environment: pip install numpy onnxruntime sentencepiece)

ingatan embeddings enable   # model (123 MB, once), provider = "local", vectors, a check
```

The three packages are the `vector` extra of the package (`pip install -e '.[vector]'` in a
checkout does the same). From PyPI, `uv tool install "ingatan[vector]"` installs Ingatan with
the three.

`ingatan embeddings enable` does the rest in one step and stops at the first thing it cannot
do: it refuses to start when a package is missing (nothing is downloaded or changed), downloads
the model if it is not on disk, writes `provider = "local"` under `[embeddings]` in
`.ingatan.toml` (in `config.toml` of the data folder with `--global`, or when the folder has
no project file) without touching anything else in that file, embeds the facts that already
exist (`--no-reindex` skips that), and embeds one sentence as a proof. It exits non-zero when
an environment variable or another config file overrides what it wrote. `ingatan setup` runs
the same steps when you answer yes to semantic search.

By hand it is still three steps: `ingatan embeddings pull`, then in `.ingatan.toml` or in
`config.toml` of the data folder

```toml
[embeddings]
provider = "local"
```

and `ingatan reindex` to embed the facts that already exist. `ingatan doctor` reports
anything that is still missing, with the command that fixes it.

Only `ingatan embeddings pull` downloads anything, and the two commands that run it for you,
`embeddings enable` and `setup` (a remote provider, if you configure one, sends text to the
endpoint you name). The server never downloads anything: with the provider set to `local` and no model on disk it answers
from the word index and `doctor` says why. Each file is pinned to a repository revision and
a SHA-256 sum; a download that does not match is discarded. `HF_ENDPOINT` points the
command at a mirror.

| Provider | Model runs in | Notes |
|---|---|---|
| `none` (default) | nowhere | FTS5 only |
| `local` | the Ingatan process | ONNX Runtime + SentencePiece, offline after `pull` |
| `static` | the Ingatan process | stdlib-only `ISTV` v1 int8 lookup table (`static_vec.py`); zero ML packages, offline, uncalibrated |
| `ollama` | your Ollama daemon | one copy of the model for every agent session |
| `openai` | any OpenAI-compatible endpoint | the fact text leaves the machine |
| `gemini` | Google's API | the fact text leaves the machine |

A project `.ingatan.toml` may choose only `none` or `local`, because a repository someone else
wrote must not send text off the machine with your key (for `ollama`, `openai` and `gemini`)
or load a local table path you did not approve (for `static`). `static`, `ollama`, `openai` and
`gemini` are set under `[embeddings]` in `config.toml` of the data folder or with
`INGATAN_EMBED_PROVIDER`, and `static_table`, `api_base` and `api_key_env` come from the same two
places only (as `INGATAN_STATIC_TABLE`, `INGATAN_EMBED_API_BASE` and `INGATAN_EMBED_API_KEY_ENV`).
In a project file a disallowed provider is ignored with a warning on stderr, together with that
file's `model`, unless the data folder's config already names the same provider. A remote request
never follows a redirect, and a loopback or private address (a local Ollama) is reached directly,
not through the proxy set in the environment.

### Local models

| `model` | Download | Loaded | Notes |
|---|---|---|---|
| `xenova/multilingual-e5-small` (default) | 123 MB | about 200 MB | int8 quantized, 384 dims, 100+ languages |
| `intfloat/multilingual-e5-small` | 475 MB | about 530 MB | the same model with float32 weights |

The two rank the calibration set the same (the right fact first for 52 and 50 of 66
questions) and share one set of cut-offs. The local provider runs these two only. For any
other model use `ollama` or `openai`.

The files live in `<INGATAN_HOME>/models/` unless `model_dir` under `[embeddings]` in
`config.toml` of the data folder, or `INGATAN_MODEL_DIR`, says otherwise. A project
`.ingatan.toml` cannot set it (a warning says so), so a repository cannot make Ingatan load
model files it ships. Memory figures are in [RAM.md](RAM.md).

### Runtime-free static token vectors (`static`, uncalibrated)

`src/ingatan/search/static_vec.py` implements an optional `model2vec`-style lookup-table provider
(`provider = "static"`, default model name `static-bilingual-int8`). It imports neither `numpy`,
`onnxruntime`, nor `sentencepiece` — everything runs on Python's stdlib (`array`, `memoryview`,
`math`, `re`, `struct`) with IDF-weighted mean pooling and L2 normalization.

- **Binary format (`ISTV` v1):** 16-byte header (`<4sHHII`: magic `b"ISTV"`, version `1`, `dims`,
  `vocab_size`, `flags = 0`), `vocab_bytes_len` (`<I`), `uint32` token offsets, UTF-8 token bytes,
  `float32` IDF weights, `float32` per-token quantization scales, and contiguous signed `int8`
  vectors (`MAX_TABLE_BYTES = 256 MiB`).
- **Path & trust boundary:** resolved from `static_table` / `INGATAN_STATIC_TABLE` (must be an
  absolute path) or `<model_dir>/<model_name>.istv` (`<INGATAN_HOME>/models/` by default). Both
  `provider = "static"` and `static_table` are trusted-only (`<INGATAN_HOME>/config.toml` or env
  vars); project `.ingatan.toml` values are ignored with a warning.
- **Fail-open & no downloads:** the server never downloads a table. If the file is missing or
  corrupt, `embed_text` returns `None` and callers fall back to SQLite FTS5.
- **Uncalibrated cut-offs:** `STATIC_PROFILE` uses tentative thresholds (`recall_floor = 0.35`,
  `conflict = 0.82`, `conflict_strict = None` so entity-free conflict warnings stay off). Run
  `scripts/calibrate_embeddings.py` against a real table and record the distributions here before
  relying on those thresholds in production.

## What it does, and what it does not

**Recall.** A fact can be found although it shares no word with the question. This is the
weaker of the two effects with a model this small: see the numbers below.

**Conflicts.** A new fact that says something else about the same entity is flagged
`possible conflict` even when it is worded differently from the fact it contradicts. The word
rules alone miss such a pair.

**It never merges.** A fact is treated as a repeat only when its text is the same after
ignoring case, spacing and trailing punctuation. Closeness in meaning is never enough,
because a changed value looks more alike than a paraphrase does (30 of 33 cases below).
Merging on a score would drop exactly the updates a memory exists to keep.

## The numbers behind the cut-offs

Cosine scores are not comparable between model families. One model scores two unrelated
sentences 0.15, the E5 family scores them 0.85. Ingatan therefore keeps a profile of cut-offs
per family (`ingatan.search.embed.SimilarityProfile`) instead of one constant.

`python scripts/calibrate_embeddings.py` embeds 33 facts, each with a paraphrase, a version
whose value changed and two questions, plus 24 questions about subjects no fact covers.
For `xenova/multilingual-e5-small`:

| Fact against fact | Pairs | Lowest | Median | Highest |
|---|---|---|---|---|
| Same fact, value changed | 33 | 0.893 | 0.964 | 0.984 |
| Same fact, other words | 33 | 0.874 | 0.932 | 0.962 |
| Same topic, different fact | 33 | 0.787 | 0.857 | 0.904 |
| Different topic | 495 | 0.735 | 0.841 | 0.899 |

| Question against fact | Questions | Lowest | Median | Highest |
|---|---|---|---|---|
| A question and its own fact | 66 | 0.804 | 0.851 | 0.921 |
| ... of those, sharing no word with the fact | 13 | 0.804 | 0.824 | 0.853 |
| A question and the best other fact | 66 | 0.787 | 0.832 | 0.873 |
| An off-topic question and the best fact | 24 | 0.740 | 0.805 | 0.831 |

### Recall floor: 0.83

A fact that matches a question only semantically must score at least this to be returned.

| Floor | Right fact still returned | Off-topic question answered with nothing |
|---|---|---|
| 0.80 | 100.0% | 33.3% |
| 0.81 | 95.5% | 54.2% |
| 0.82 | 90.9% | 75.0% |
| **0.83** | **83.3%** | **91.7%** |
| 0.84 | 74.2% | 100.0% |

No floor separates the two groups, and the store-relative scores that were tried (z-score,
distance from the store's mean) separate them worse than the raw cosine. 0.83 favours
silence: a store of a few thousand facts has more near misses than these 33, so a lower
floor returns unrelated facts more often than the table suggests.

The honest limit of this model is the second row of the question table. Of the 13 questions
that share no word with their fact, the ones only a model can answer, the right fact ranks
first for 5 and clears the floor for 4. Most of what semantic recall finds, the word index
finds too. Keywords written by the agent (synonyms, root words) remain the main way a fact
is found in other words.

The eval scenarios show the same edge. `paraphrase-01-jam-tutup-operasional` scores 0.832, just
over the floor, and is found. `paraphrase-02-pengiriman-luar-kota` scores 0.815, just under it,
and is not (measured 2026-12-06, with the `query: ` and `passage: ` prefixes). It is an
expected failure with the model; the floor is changed only with numbers from the calibration
script.

### Conflict: 0.90, and only with a shared entity

| Cut-off | Value changed | Other words | Same topic | Different topic |
|---|---|---|---|---|
| 0.88 | 100.0% | 97.0% | 12.1% | 3.0% |
| **0.90** | **97.0%** | **93.9%** | **3.0%** | **0.0%** |
| 0.92 | 97.0% | 63.6% | 0.0% | 0.0% |

Among 26 pairs of different facts about one entity (five facts about a person, five about
a warehouse, four about a supplier) one scores 0.90 or more and four score 0.88 or more.

A score alone is never treated as a conflict for this family, and the reason is this
measurement of facts written on one template:

| Pair | Score |
|---|---|
| "Stok gula di gudang tinggal 20 karung" / "Stok tepung di gudang tinggal 20 karung" | 0.978 |
| "Ongkir ke Bandung Rp 15.000 ..." / "Ongkir ke Surabaya Rp 21.000 ..." | 0.954 |
| "Cabang timur buka pukul 08.00" / "Cabang barat buka pukul 10.00" | 0.939 |
| "Stok gula ... tinggal 20 karung" / "Stok gula ... tinggal 5 karung" (a real update) | 0.952 |
| "Toko tutup setiap hari Minggu" / "Toko tutup setiap hari Senin" (a real update) | 0.964 |

Two facts about different things score as high as an update of one fact (0.92 to 0.98
against 0.94 to 0.98, seven pairs each). Only the entities the agent supplies say
whether two facts are about one thing, so a semantic conflict needs a shared specific
entity. Two facts that name different external resources (two sheet ids, two URLs) are
never a conflict unless their wording is nearly identical. Two `volatile` periodic snapshots
(daily logs, updates, worklogs) with distinct calendar dates or weeks are likewise not flagged
as conflicts, while standing effective-date updates (`mulai ...`, `berlaku ...`) and same-date
updates still are.

When more facts qualify than `remember` reports (three), they are ordered by word overlap and
by cosine separately, and the two orders are fused by rank (reciprocal rank fusion with the
`k` that `recall` uses). A cosine and a word-overlap share are never compared as numbers,
because they are on different scales; the ordering adds no cut-off.

### Tuning and other models

```toml
[embeddings]
recall_floor = 0.81                 # more recall, more unrelated results
conflict_similarity = 0.88
conflict_strict_similarity = 0.95   # allow a conflict on similarity alone (off for E5)
```

A model outside the E5 family gets generic cut-offs (0.35, 0.82, 0.88) that suit models
whose scores spread over most of the range. They are a starting point, not a measurement.
Run the script against your own model and set the three values from what it prints:

```bash
python scripts/calibrate_embeddings.py --provider ollama --model embeddinggemma
```

Whether a larger model does better on Indonesian paraphrases has not been measured here.

## Saving first, embedding afterwards (`defer`)

By default `remember` waits for the model: it embeds the new fact before it saves it, uses
the vector for the meaning-based conflict check, and stores it with the fact. In HTTP mode
that call also holds up every other request for as long as the model runs.

```toml
[embeddings]
provider = "local"
defer = true        # or INGATAN_EMBED_DEFER=1
```

With `defer` on, `remember` does not call the model at all. The fact is saved at once, with
one row in `embed_queue` (migration 0004) that says a vector is owed, and a background
thread of the server (stdio and HTTP alike) does the rest a moment later: it embeds the fact
outside any transaction, stores the vector, and runs the conflict check that needed it.

What changes for the agent, in the words of the roadmap this came from: with `defer` on,
`remember` no longer reports a meaning-only conflict in its own result. The word-based check
still runs at write time and is reported as before. A pair that only the model can see is
recorded when the vector arrives: it then shows as `possible conflict` in `recall`, in
`ingatan conflicts list` and in the conflict report, and it has a log entry of its own (op
`conflict`), which `ingatan undo` reverses. `remember` says so in its message.

The rest of what is worth knowing:

- `remember(check_conflicts=false)` is remembered too: such a fact gets its vector and no
  check.
- A fact the server finds with no vector at all for any other reason (saved while the
  provider was `none`, imported) is embedded as well, so `ingatan reindex` is no longer
  needed after switching `defer` on. Those facts get no conflict scan; that is still
  `ingatan conflicts scan` (which reuses stored vectors from `fact_embeddings` and writes
  `conflict` audit log entries). Legacy false-positive open conflicts can be dismissed without
  linking via `ingatan conflicts prune [--dry-run]` or `ingatan conflicts review` (`d`/`dismiss`).
- `ingatan reindex` (and the same step inside `embeddings enable` and `setup`) fills the queue first: a fact that was saved without a vector gets its vector and its delayed conflict check, loses its queue row and is embedded once, not twice. The output then starts with "Filled N fact(s) that were waiting in the embedding queue."
- A fact that holds a vector of another model is left as it is. After a change of model
  nothing is embedded again unasked (with a paid provider that would be a bill): `ingatan
  reindex` replaces those vectors when you decide to, and `ingatan doctor` counts them.
  Two servers of one data folder that are configured for different models each give the
  facts they fill their own model's vector, and a search reads only vectors of its own
  model: give them the same model.
- The late conflict check looks with the eyes of the agent that wrote the fact, whichever
  agent's server does the fill: it sees the writer's private facts and nobody else's, as the
  check inside `remember` does.
- A pass that fails as a whole (the database is locked, the provider gives no answer) is run
  again 5 seconds later, at most three times. After that the rows wait for the next
  `remember` or the next server start. A server that is shutting down ends its pass after
  the batch it is in.
- A queued `global` fact is filled by whichever server of the data folder gets to it first,
  and its late check then compares it with that server's business and the global facts. A
  contradicting fact in another business is found by `ingatan conflicts scan` there.
- A process that runs no server (a CLI command) leaves the row queued. Nothing is lost: the
  fact is found by words in the meantime, and the next server start picks the row up.
- A vector is stored only while its fact still exists. A `forget` that lands between the
  model call and the write leaves no vector and no queue row.
- In approval mode (`require_approval = true`) a proposal is not deferred: nothing is saved
  yet, and the similar facts shown to the approver are worked out when it is proposed.
- `ingatan doctor` shows `defer: on` and counts the facts that still wait.

Measured with `scripts/bench_scale.py --embeddings local [--defer] --model-dir ... 500 1000`
on Linux (2026-12-21, commit `237262f`, Linux 6.12.122+deb13-cloud-amd64 x86_64, Python 3.13.5,
8 logical CPUs, `xenova/multilingual-e5-small`, load avg 3.21):

| Facts | Mode | `remember` ms (median) | `recall` ms (median) | `fill` ms / fact |
|---:|---|---:|---:|---:|
| 800 | sync | 23.3 | 23.3 | - |
| 800 | `--defer` | **10.8** (-53.6%, 2.16x) | 23.3 | 18.2 |
| 1300 | sync | 26.1 | 28.5 | - |
| 1300 | `--defer` | **14.2** (-45.6%, 1.84x) | 27.5 | 21.7 |

With `--defer` on, `remember` latency at 1,300 facts (14.2 ms) matches the FTS5-only baseline
measured on the same commit (14.6 ms) while `recall` latency is unchanged. Commands to rerun:

```bash
python scripts/bench_scale.py 1000
python scripts/bench_scale.py --embeddings local 1000
python scripts/bench_scale.py --embeddings local --defer 1000
python -m evals --embeddings local --defer     # writes evals/reports/latest-semantic-defer.md
```

## One model for several sessions (`shared`)

Each stdio server loads its own copy of the local model, so three agent sessions hold three
copies ([RAM.md](RAM.md)). With

```toml
[embeddings]
provider = "local"
shared = true        # or INGATAN_EMBED_SHARED=1
```

the servers of one data folder ask a single process for vectors instead, and none of them
loads the model itself.

- **Who starts it.** The first server that needs a vector starts it (`ingatan embeddings
  serve`, detached, nothing attached to its output). The command is `INGATAN_BIN` when that
  is set; otherwise the caller's own Python when a fresh process of it finds Ingatan,
  `numpy`, `onnxruntime` and `sentencepiece` (checked once per caller process); otherwise the
  `ingatan` command on `PATH`, if there is one. A caller that runs inside another
  application (the Hermes plugin) therefore starts the installed tool. The process gets only
  Ingatan's own variables
  (`INGATAN_*`), `LC_*` and what an interpreter and the operating system need to start, not
  the caller's API keys, and it runs in the data folder, so a module file in the caller's
  working folder is never imported. `ingatan embeddings serve` also runs it by hand in the
  foreground, and `ingatan embeddings stop` asks it to leave. It leaves on its own after
  `idle_unload_seconds` without a request (0 keeps it), and a server starts a new one at once
  when it next needs a vector. Only a process that fails to start is tried again no sooner
  than 30 seconds later. It also leaves when its state file is deleted or names another
  process; a file that cannot be read for a moment does not count. Leaving, it stops
  accepting, removes the state file, and lets the requests it already accepted finish.
- **Where it listens.** On 127.0.0.1 only, on a port the operating system picks. The port, the
  process id and a random token are written to `<data folder>/run/embed.json`, readable by
  the user alone. That file never holds fact text, and the process writes nothing else. On
  POSIX systems (Linux, macOS) a caller uses the file only when it is a regular file, not a
  symbolic link, owned by the user and closed to everyone else, in a folder of the user that
  nobody else can write to; otherwise another local user could point it at a listener of
  their own.
- **Who may talk to it.** A caller always connects to 127.0.0.1, whatever the file says, and
  before it sends any text the listener has to prove that it holds the token (an HMAC over
  random bytes from both sides; the token itself is never sent). A port that some other
  program took over after a crash gets a few random bytes and nothing more. At most 32
  connections that have not yet proved the token are open at once; past that the process
  waits before it accepts the next, and running short of file descriptors for a moment does
  not end it.
- **When it cannot be reached.** The tool call does not fail and does not wait forever: the
  handshake and the request each have one time limit for the whole of it, not for each read,
  and the server answers from the word index, exactly as it does when the model is missing.
  It does not load the model itself as a fallback, because that would quietly bring back
  the memory this setting saves. `ingatan doctor` shows whether the process runs, and the
  reason for the last failure.
- **What a health check does.** `ingatan doctor`, `setup` and `embeddings enable` embed one
  sentence to see that the model works. For that sentence they load the model in their own
  process, also with `shared` on: a check that started the shared process would leave it
  holding the model long after the command is gone. Embedding the facts that already exist
  (`ingatan reindex`, and the same step inside `embeddings enable`) is ordinary work and
  does go through the shared process.
- **What it never does.** It downloads nothing: `ingatan embeddings pull` (or `embeddings
  enable`, or `setup`) stays the only download, and a process without the model files says
  so in its answer.
- **Together with `defer`.** The first request after the process starts waits for the model
  to load. With `defer = true` that wait happens in the background worker instead of inside
  `remember`.

One limit to know: one process holds one model. Servers of the same data folder that are
configured for different local models make it load them in turn.

Measured on Linux (2026-12-21, commit `30c4d53`, Linux 6.12.122+deb13-cloud-amd64 x86_64,
Python 3.13.5, 8 logical CPUs, `xenova/multilingual-e5-small`; see [RAM.md](RAM.md)):

| Mode | Session 1 MB | Session 2 MB | Session 3 MB | Shared process MB | Total MB |
|---|---:|---:|---:|---:|---:|
| separate (`--sessions 3`) | 242.9 | 242.9 | 242.9 | - | **728.7** |
| `--shared` (`--sessions 3 --shared`) | 31.0 | 30.8 | 31.0 | 243.3 | **336.1** |

Sharing one model process cuts total RSS by **392.6 MB (-53.9%, 2.17x smaller)** across three
sessions; each additional session costs ~30.9 MB instead of 242.9 MB. (A prior run on `237262f`
on the same host measured `723.5 MB -> 331.9 MB`, `-54.1%`.)

```bash
python scripts/measure_embed_ram.py --sessions 3            # three copies
python scripts/measure_embed_ram.py --sessions 3 --shared   # one shared process
```

HTTP mode (one process for every token) and the `ollama` provider already share one copy without
this setting.

## How vectors are made and kept

- One text per forward pass. The quantized model computes its activation ranges over its
  whole input, so in a batch a text's vector depends on its neighbours (cosine 0.997 against
  the same text alone). Alone it is exact and repeatable, and for this model also faster.
- The text is embedded before any write lock is taken, once per `remember`.
- Vectors are L2-normalized BLOBs in the same SQLite file as the fact, stored with the model
  name: dual format supporting both legacy float32 (`scale = NULL`) and quantized int8 (`scale`
  float, migration `0025`). `forget` removes them with the fact. Vectors of another model are
  ignored, and `ingatan doctor` counts the facts that still need `ingatan reindex`.
- Long texts are split with sliding-window chunking (`EMBED_CHUNK_CHARS = 1200`,
  `EMBED_CHUNK_OVERLAP = 200`, `MAX_EMBED_CHUNKS = 8`) and combined with top-2 pooling
  (`pool_chunk_scores`: `0.80 * s1 + 0.20 * ((s1 + s2) / 2.0)`). On LoCoMo (`30c4d53`,
  2026-12-21; see [benchmarks/RESULTS.md](../benchmarks/RESULTS.md)), `locomo-session-e5`
  recovered from `0.870 / 0.755` (`0.724` MRR) on `3ce5aa0` to **`0.926 / 0.806` (`0.797` MRR)**
  (surpassing the word index `0.919 / 0.804`), and `locomo-turn-e5` rose from `0.890 / 0.777`
  (`0.750` MRR) to **`0.906 / 0.791` (`0.786` MRR)** (surpassing the word index `0.895 / 0.780`).
  On 2026-12-25 (`38753cc`) they stand at `0.924 / 0.806` and `0.911 / 0.796`, against `0.920 / 0.806`
  and `0.899 / 0.787` for the word index.
- A vector is written only while its fact or note row exists, in `ingatan reindex` too: a
  fact or note forgotten, or a note replaced by a new ingest, while the model ran gets no vector.
- **Contiguous vector matrix cache** (`src/ingatan/search/embed.py`): when `numpy` is installed,
  fact/note vectors are decoded once into a contiguous `float32` matrix held in a bounded LRU
  cache (`MATRIX_CACHE_MAX_BYTES = 64 MiB`, `MATRIX_CACHE_MAX_ENTRIES = 16`), keyed on
  `(id(conn), model, dims, data_version, total_changes, table)` with a live connection identity
  check and auto-pruning of closed connections. Every query still runs a fresh SQL visibility and
  validity filter (`validity_sql`, `visible_sql`, category, date window) against the matched IDs
  before hydrating rows, so expired, retracted, superseded, or cross-agent/business rows are
  never returned. Matrices exceeding the byte cap (or runs without `numpy`) fall back to the
  `SCAN_CHUNK_ROWS = 1024` streaming scan. Measured on `30c4d53` via
  `pytest -s tests/search/test_embed_matrix_cache.py -k test_matrix_cache_benchmark_1000_facts_384d`
  (`1000x384` int8): `cold = 5.61 ms`, `warm = 0.59 ms`, **`9.54x`** speedup.
- Quantized arithmetic can differ slightly between CPU families. The cut-offs were measured
  on x86-64; `tests/search/test_real_model.py` and the calibration script show whether they
  hold on another machine.

### 4-bit rotated scalar quantization helper (`rotsq`)

`src/ingatan/search/rotsq.py` provides an opt-in RaBitQ-family core helper (seeded ±1 diagonal
sign flip + orthonormal Fast Walsh-Hadamard Transform + per-vector 4-bit nibble quantization +
exact code-expansion inner-product estimator). It does not change the `0025` storage schema, and
loads `numpy` lazily via `local.load_numpy()` only when available.

- Compression vs raw float32:
  - 384 dims (`1536 B` float32, padded to `512`) -> `256 B` codes + `12 B` metadata = **`268 B`
    (`5.73x`)**, or `276 B` with the 20-byte `RSQ4` self-describing header (`5.57x`).
  - 768 dims (`3072 B` float32, padded to `1024`) -> `512 B` codes + `12 B` metadata = **`524 B`
    (`5.86x`)**, or `532 B` with the 20-byte `RSQ4` header (`5.77x`).

### Optional cross-encoder reranker (`rerank`)

`src/ingatan/search/rerank.py` adds an opt-in cross-encoder reranking stage for the top-24 head
pool (`MAX_RERANK_POOL = 24`; tail rows stay in original RRF order), disabled by default
(`reranker = "none"`). It imports no ML packages at module load time, downloads nothing, writes
no DB state, and is skipped inside active DB transactions.

All five keys are **trusted-only** (read from `<INGATAN_HOME>/config.toml` or env vars; project
`.ingatan.toml` values are ignored with a warning on stderr):

| Config key (`[embeddings]`) | Env var | Default | Notes |
|---|---|---|---|
| `reranker` | `INGATAN_RERANKER` | `"none"` | `"none"` or `"local"` (programmatic callers may also pass a `callable`) |
| `reranker_model` | `INGATAN_RERANKER_MODEL` | `""` | Safe directory name under `reranker_model_dir` (no path traversal) |
| `reranker_model_dir` | `INGATAN_RERANKER_MODEL_DIR` | `""` | Must be an absolute path |
| `reranker_multilingual` | `INGATAN_RERANKER_MULTILINGUAL` | `false` | Disables the English-only language guard when `true` |
| `reranker_timeout_ms` | `INGATAN_RERANKER_TIMEOUT_MS` | `150` | Integer `1..10000`; hard fail-open wall-clock timeout |

Safety guards:
- **Fail-open timeout & concurrency cap:** runs on a daemon thread capped at 4 concurrent slots
  (`_MAX_INFLIGHT_RERANKS = 4`); timeouts, errors, length mismatches, or non-finite/bool scores
  preserve the original retrieval order.
- **Strict output shape guard:** `_extract_cross_encoder_score` accepts only `(1,)`, `(1, 1)`, or
  `(1, 2)` outputs and rejects embedding-shaped tensors.
- **Bilingual guard (`rerank_cannot_read_query`):** when `reranker_multilingual = false`, skips
  queries/candidates with non-Latin scripts or common Indonesian markers so an English-only
  reranker cannot demote valid bilingual matches.

## Checking it yourself

```bash
python scripts/calibrate_embeddings.py                 # the tables above
python scripts/measure_embed_ram.py                    # memory, stage by stage
python -m evals --embeddings local                     # every eval scenario with the model on
INGATAN_TEST_MODEL_DIR=~/.ingatan/models python -m pytest tests/search/test_real_model.py
```

`python -m evals --embeddings local` writes `evals/reports/latest-semantic.md`. Like the
default run it fails if anything opens a socket. A scenario marked `xfail_embeddings` is an
expected failure in this run only, for a limit of the model its reason names. Two do:
`graph-01-dua-lompatan` (a fact the query does not ask about scores just above
`recall_floor`, so it comes back as a result rather than as a related fact) and
`paraphrase-02-pengiriman-luar-kota` (the right fact scores 0.815, just under the floor, so
it is not found); see [evals/README.md](../evals/README.md).
