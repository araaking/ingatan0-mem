# Public-benchmark harness

Dev tooling next to `evals/`. It runs the public LongMemEval and LoCoMo question sets
against Ingatan's retrieval and scores them. `run` and `metrics` call no model; only `qa --yes`
does (see "Question answering"). Nothing
needs a network except `fetch` and `qa --yes`.

## Published results

The first results are in [RESULTS.md](RESULTS.md); the files they are computed from are in
[`results/retrieval/`](results/retrieval/) and [`results/qa/`](results/qa/), each with a
`.manifest.json`. `tests/benchmarks/test_published_results.py` fails when `RESULTS.md` or the
README's figures disagree with those files, so rerun with the commands below and never edit a
figure by hand.

The published question-answering runs use the unit that answered best for each dataset, with
the same 24,000-character budget: `session` for LoCoMo (its sessions are short, so about seven whole
sessions fit) and `turn` for LongMemEval-S (its sessions are long, so only about three chunks fit
and the turn unit reaches more sessions). Both units were run for both datasets; see
[RESULTS.md](RESULTS.md) for all of them.

## What is measured, and what is not

For each question the harness stores the question's conversation(s) in a throwaway
Ingatan data folder, asks the question through `ingatan.search.recall`, and checks
whether the **gold evidence sessions** come back. That is retrieval only. No answer is
generated and none is judged, so these numbers are not the question-answering accuracy
the benchmarks' papers report.

Ingatan is a fact store that an agent normally feeds with short, curated facts. This
harness hands it raw turns or raw sessions instead, with **no keywords and no
entities**: it measures the floor of what Ingatan finds when nobody curated anything.
Every fact is saved as stable, with conflict and duplicate checks off, and with the
session's date as `valid_from`. The question's date (LongMemEval) or the day after the
conversation's last session (LoCoMo) is passed as `as_of`, so "last month" resolves
against the conversation's own present. LongMemEval stamps some evidence sessions
after the question's own timestamp, and `as_of` would hide them as not yet valid, so
the reference time is the later of the question's date and the last session's date.
When a haystack has an undated session, `as_of` is left out for it.

## Units

- `--unit turn` (default): every turn is one fact, `"<speaker>: <text>"`.
- `--unit session`: every session is one fact, its lines joined by newlines.

Ingatan refuses a fact over 8,000 characters, so a longer text is split (never
truncated) into pieces of at most 7,500 characters, cut after a newline, else after
whitespace.

## Metrics

The ranked session list is the sessions of the returned facts in rank order, first
appearance wins. A question with no gold session is left out of the scores and counted.
Per question:

- `recall_any@k`: 1 when at least one gold session is in the top k.
- `recall_all@k` (strict): 1 when every gold session is in the top k.
- `coverage@k`: the share of the gold sessions that are in the top k.
- `ndcg_any@k`: binary relevance; DCG over the top k divided by the ideal DCG for
  min(number of gold sessions, k).
- `mrr`: 1 / rank of the first gold session, 0 when none is ranked.

Reported per question type (answerable questions) and as three aggregates, each with its
question count: answerable, not answerable (LongMemEval abstention ids ending `_abs`,
LoCoMo category 5), and all.

LoCoMo category names follow EverOS `benchmarks/adapters/locomo.py`: 1 multi-hop,
2 temporal, 3 open-domain, 4 single-hop, 5 adversarial.

## Get the data

The datasets are not redistributed here and have their own licences: LongMemEval is MIT,
LoCoMo is CC BY-NC 4.0.

```
py -3 -m benchmarks fetch longmemeval-s        # 277,383,467 bytes
py -3 -m benchmarks fetch longmemeval-oracle   # 15,388,478 bytes
py -3 -m benchmarks fetch locomo               # 2,805,274 bytes
```

`fetch` prints the URL and the expected size first, saves into `benchmarks/data/`
(`--dest` to change it) and prints the sha256. The oracle variant holds only the
evidence sessions, so its retrieval numbers mean nothing; use it as a format check.
The whole file is read into memory when a run starts (the S file needs a few GB).

## Run and score

```
py -3 -m benchmarks run locomo --data benchmarks/data/locomo10.json \
    --out benchmarks/results-local/locomo-turn.jsonl
py -3 -m benchmarks metrics benchmarks/results-local/locomo-turn.jsonl [--k 1,3,5,10] [--json]
```

`metrics` also prints a latency summary of `recall_ms` (`latency_ms` in `--json`): count,
p50, p95, p99, mean and max over every row that has the field; the section is left out when
no row has it. Percentiles are nearest-rank: the value at index `ceil(p/100 * n) - 1` of the
sorted list, so each is one of the measured values. The numbers depend on the machine (and a
CI runner is not comparable to a laptop); they are reported, never gated.

Options of `run`: `--unit turn|session`, `--top N` (facts asked for, default and maximum
50), `--limit N` (first N haystacks), `--shard I/N` (every Nth haystack, I counted from
0, applied after `--limit`), `--resume` (skip question ids already in `--out`),
`--embeddings none|local` (`local` needs the model already pulled; see
`docs/EMBEDDINGS.md`), `--work-dir` (default: the system temp folder), `--keep` (do not
delete each haystack's data folder), `--save-context PATH`. Progress goes to stderr.

Every haystack gets its own data folder, passed explicitly; the real `~/.ingatan` is
never touched.

## Result files

`--out PATH.jsonl` has one row per question, ids and numbers only, so it can be
committed without redistributing a dataset: `id`, `type`, `answerable`, `gold_sessions`,
`ranked_sessions`, `hits` (facts returned), `sessions` (sessions in the haystack),
`facts` (facts stored for it), `recall_ms`.

`PATH.manifest.json` next to it records the dataset name, the data file's name, sha256
and size, unit, embeddings provider and model, top, limit, shard, question count, how
many dates were missing or unparseable (such a date becomes null, never a guess), how many
facts were stored and how many Ingatan refused (`facts_stored`, `facts_refused`, for this call),
Ingatan version, git commit, Python version, platform, and start and end time.

`--save-context PATH` writes a second file with the returned fact text in rank order,
for a later question-answering layer. It holds dataset text: it is local only, keep it
under `benchmarks/contexts/` (git-ignored) and do not commit it.

## Question answering (`qa`)

The retrieval harness above stops at "did the gold sessions come back". The `qa` layer
goes on: a model **answers** each question from the context, a second model **judges** the
answer against the gold answer, and `qa-metrics` reports accuracy.

**A result always names both models.** The accuracy depends on the answering model and on
the judge; the same answers can score several points apart under another judge. Never quote
a number without the answerer, the judge, the context mode and the prompt hash (all in the
manifest).

### Context modes (`--context`)

- `none`: no context. The floor: what the model answers from its own knowledge and guesses.
- `oracle`: the full text of the question's gold evidence sessions, with their dates.
  "Perfect retrieval": the ceiling of each answering model. Not limited by the budget.
- `ingatan`: what Ingatan recalled (a `--contexts` file written by
  `run --save-context`), in rank order with each fact's date, packed whole facts until
  `--max-context-chars` (default 24000). A fact is never cut; a first fact that alone is
  over the budget goes in whole and is counted.

Memory's contribution is the distance from `none` towards `oracle`. A small gap between a
cheap and an expensive answering model on `ingatan` means memory left little work to the
model. The question's date goes into the prompt when there is one (for LoCoMo that is the
day after the last session, the same reference time retrieval uses).

The answer prompt is ours (`prompts.py`). It tells the model to use only the excerpts,
to give a likely answer when the excerpts support one without stating it (many LoCoMo
questions ask for such an inference) and to say what it rests on, and to say it does not
know only when nothing in the excerpts bears on the question. The manifest records a hash
of the prompt texts, so runs made with different prompts are told apart. The judge prompts are the benchmarks' own, with
the attributions in `prompts.py`: LoCoMo's CORRECT/WRONG judge, LongMemEval's judge with
its per-type rules (temporal reasoning allows off-by-one, knowledge update accepts an old
value next to the new one, preference is graded on a rubric), and the abstention rule for
a question that cannot be answered (LongMemEval ids ending `_abs`, LoCoMo category 5):
correct only when the model declines.

### Signing in

```
pip install -r benchmarks/requirements.txt   # the official `anthropic` SDK
ant auth login                               # or set ANTHROPIC_API_KEY in your own shell
```

The key is never a file or a command-line argument here: the SDK finds it itself and
this harness never reads, prints or writes it. For a non-Claude model use
`--answerer-provider openai|ollama` with `--answerer-api-base URL` and
`--answerer-key-env NAME`, where NAME is the *name* of an environment variable that holds
the key (the same three flags exist as `--judge-...`). That path uses Ingatan's stdlib
client, has no structured output (the judge reply is parsed leniently) and reports no
token counts.

No model has a default: `--answerer` and `--judge` are required.

### The spending guard

Every call to a model costs money. **Without `--yes` the command only prints a plan** and
exits 0: dataset, question count, context mode, models, effort and the estimated input
tokens per role (characters / 4; output tokens are not estimated). `--dry-run` also writes
the prompts of the first three questions to stderr and never calls a model. Only `--yes`
calls models. `--limit N` and `--ids FILE` (one id per line) pick the questions.

### Commands

A 20-question pilot, cheap answerer, stronger judge:

```
py -3 -m benchmarks qa --dataset locomo --data benchmarks/data/locomo10.json \
    --context ingatan --contexts benchmarks/contexts/locomo.jsonl \
    --answerer claude-haiku-5-5 --judge claude-sonnet-5-5 --judge-effort high \
    --limit 20 --out benchmarks/results-local/qa-pilot.jsonl \
    --save-answers benchmarks/answers/qa-pilot.jsonl          # add --yes to run
```

The full run, and the same questions with the other contexts and models:

```
py -3 -m benchmarks qa --dataset locomo --data benchmarks/data/locomo10.json \
    --context ingatan --contexts benchmarks/contexts/locomo.jsonl \
    --answerer claude-haiku-5-5 --judge claude-sonnet-5-5 --judge-effort high \
    --workers 4 --out benchmarks/results-local/qa-locomo-haiku.jsonl --yes
py -3 -m benchmarks qa-metrics benchmarks/results-local/qa-locomo-haiku.jsonl [--json]
```

Swap `--context oracle` or `--context none`, or `--answerer claude-opus-5-5`, to fill the
comparison table. `--effort low|medium|high` (default medium) is the answerer's;
`--judge-effort` overrides it for the judge. `--workers` (default 4) is the thread count.
`--resume` keeps the rows that are CORRECT or WRONG and asks every other question again
(refused, truncated and failed ones included).

### Files

- `--out PATH.jsonl`: per question ids, labels and numbers only, so it can be committed:
  `id`, `type`, `answerable`, `outcome` (`CORRECT`, `WRONG`, `REFUSED`, `TRUNCATED`,
  `ERROR`), `failed_role` (which model failed, or null), `context_chars`,
  `context_facts`, `context_oversize`, and the tokens `answer_in`, `answer_out`,
  `judge_in`, `judge_out`.
- `--save-answers PATH`: **local only** (keep it under `benchmarks/answers/`, which is
  git-ignored): the model's answer, the judge's reason and an error detail per question.
  It holds dataset-derived text; do not commit it.
- `PATH.manifest.json`: dataset name and data file sha256, context mode and contexts file
  sha256, `max_context_chars`, answerer and judge (provider, model, effort, endpoint
  host, key variable name), a hash of all prompt texts, SDK version, workers, question
  count, outcome counts, token totals per role, Ingatan version, git commit, start and end.
  It never holds a key.

`qa-metrics` reports accuracy (CORRECT over all questions of the group) overall for
answerable questions, per type, and separately for not-answerable ones. REFUSED,
TRUNCATED and ERROR are not correct and are listed with their counts.

### No fallbacks

The requests never send the API's `fallbacks` parameter, nor `temperature`, `top_p`,
`top_k` or `thinking`. In a benchmark the named model must be the one that answers: a
refusal is recorded as `REFUSED` and counted, never silently answered by another model.
A response cut at the output limit is `TRUNCATED`. An API error is an `ERROR` row; the
SDK has already retried it (5 times) and the run goes on.
