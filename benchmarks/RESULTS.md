# Public-benchmark results

First results of Ingatan on two public long-term-memory benchmarks, LongMemEval-S and
LoCoMo. Everything here was run by us, once, on one machine. The files behind every number are in
[`results/`](results/); the harness and the exact commands are in [README.md](README.md).
Nothing on this page was copied from another project, except the clearly labelled
orientation tables at the end.

Every figure in the retrieval and question-answering tables below is recomputed from the result
files by `tests/benchmarks/test_published_results.py`, which fails when this page and the files
disagree.

## What was run

All runs: 2026-12-06, Windows 11, Python 3.14.3, Ingatan source at git commit `3ce5aa0`.

| dataset | data file | sha256 | questions |
|---|---|---|---|
| LongMemEval-S (cleaned) | `longmemeval_s_cleaned.json` | `d6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442` | 500: 470 answerable, 30 abstention |
| LoCoMo | `locomo10.json` | `79fa87e90f04081343b8c8debecb80a9a6842b76a7aa537dc9fdf651ea698ff4` | 1,986: 1,540 answerable (4 of them have no evidence and are left out of retrieval scoring, leaving 1,536), 446 adversarial |

**Retrieval** (`results/retrieval/`). Each question's conversation is stored in a throwaway
data folder and the question is asked through `ingatan.search.recall` (top 50 facts). The
score is whether the gold evidence sessions come back. No LLM is involved anywhere.

- `turn`: every conversation turn is one fact.
- `session`: every session is stored as chunks of at most 7,500 characters.
- Files ending in `-e5` use the optional local embedding model `xenova/multilingual-e5-small`.
  The others use the word index only, which is the default.
- Facts carry no keywords and no entities. Ingatan is a fact store that an agent normally feeds with
  short curated facts; this is the floor without curation.

**Question answering** (`results/qa/`). A Claude model answers from the retrieved context and a
second Claude model judges the answer against the gold answer.

- The answerer is `claude-haiku-5-5` or `claude-sonnet-5-5`; the judge is `claude-sonnet-5-5` in every run.
  Effort is medium for both. No fallback model is ever used.
- Context: `none` (no context), `ingatan` (the word-index retrieval of the files above, no embedding
  model, whole facts packed up to 24,000 characters), or `oracle` (the full text of the gold evidence
  sessions, the ceiling for the same answerer).
- The judge prompts are the benchmarks' own established ones (attributions in
  [`prompts.py`](prompts.py)); an abstention question counts as correct only when the answerer
  declines.
- Accuracy = CORRECT / questions of the group. A refusal counts as not correct.
- `locomo-none-haiku` covers the first 400 questions only (329 answerable, 71 adversarial).

Metric definitions: [README.md](README.md#metrics).

## Retrieval

Answerable questions only. Gold sessions are those the benchmark marks as evidence.

| file | n | recall_any@5 | recall_all@5 | coverage@5 | ndcg@5 | recall_any@10 | mrr | unit | embedding model |
|---|---|---|---|---|---|---|---|---|---|
| `longmemeval-s-turn` | 470 | 0.953 | 0.830 | 0.901 | 0.859 | 0.977 | 0.882 | turn | none |
| `longmemeval-s-turn-rerun` | 470 | 0.955 | 0.830 | 0.901 | 0.859 | 0.977 | 0.882 | turn | none |
| `longmemeval-s-session` | 470 | 0.949 | 0.819 | 0.893 | 0.854 | 0.979 | 0.882 | session | none |
| `longmemeval-s-turn-e5` | 470 | 0.981 | 0.874 | 0.937 | 0.917 | 0.989 | 0.940 | turn | xenova/multilingual-e5-small |
| `locomo-turn` | 1536 | 0.876 | 0.765 | 0.817 | 0.727 | 0.938 | 0.735 | turn | none |
| `locomo-session` | 1536 | 0.893 | 0.779 | 0.834 | 0.753 | 0.950 | 0.765 | session | none |
| `locomo-turn-e5` | 1536 | 0.890 | 0.777 | 0.831 | 0.743 | 0.947 | 0.750 | turn | xenova/multilingual-e5-small |
| `locomo-session-e5` | 1536 | 0.870 | 0.755 | 0.810 | 0.714 | 0.945 | 0.724 | session | xenova/multilingual-e5-small |

`recall_any@5`: at least one gold session in the top 5. `recall_all@5`: every gold session in the
top 5. `coverage@5`: share of the gold sessions in the top 5. `ndcg@5` and `mrr` are defined in the
harness README.

Per type, `recall_any@5 / recall_all@5`:

LongMemEval-S

| file | knowledge-update (72) | multi-session (121) | single-session-assistant (56) | single-session-preference (30) | single-session-user (64) | temporal-reasoning (127) |
|---|---|---|---|---|---|---|
| `longmemeval-s-turn` | 1.000 / 0.986 | 0.967 / 0.653 | 1.000 / 1.000 | 0.700 / 0.700 | 1.000 / 1.000 | 0.929 / 0.780 |
| `longmemeval-s-turn-rerun` | 1.000 / 0.986 | 0.975 / 0.653 | 1.000 / 1.000 | 0.700 / 0.700 | 1.000 / 1.000 | 0.929 / 0.780 |
| `longmemeval-s-session` | 1.000 / 0.986 | 0.967 / 0.653 | 1.000 / 1.000 | 0.667 / 0.667 | 0.984 / 0.984 | 0.929 / 0.756 |
| `longmemeval-s-turn-e5` | 1.000 / 0.986 | 0.983 / 0.736 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 | 0.945 / 0.795 |

LoCoMo

| file | multi-hop (282) | open-domain (92) | single-hop (841) | temporal (321) |
|---|---|---|---|---|
| `locomo-turn` | 0.762 / 0.270 | 0.674 / 0.467 | 0.935 / 0.935 | 0.879 / 0.841 |
| `locomo-session` | 0.787 / 0.280 | 0.685 / 0.457 | 0.950 / 0.950 | 0.897 / 0.863 |
| `locomo-turn-e5` | 0.791 / 0.284 | 0.674 / 0.457 | 0.938 / 0.938 | 0.913 / 0.879 |
| `locomo-session-e5` | 0.791 / 0.280 | 0.685 / 0.446 | 0.911 / 0.911 | 0.885 / 0.854 |

Without the model, the weak LongMemEval-S type is single-session-preference (0.700 at 5 for the turn
unit); the model lifts it to 1.000. Multi-session questions need every gold session, so
`recall_all@5` is lowest there (0.653 without the model, 0.736 with it). On LoCoMo, multi-hop has
the lowest `recall_all@5` (0.270 to 0.284).

### Reproducibility

`longmemeval-s-turn` and `longmemeval-s-turn-rerun` are two runs of the same code on the same
data. Their rankings differ for 4 of 500 questions, and one question (multi-session) changes its
`recall_any@5` outcome: 0.953 against 0.955. The cause has not been traced; a tie-break between
equally scored facts is suspected. Results are stable to about one question in 500, not
bit-identical. A difference of that size between two runs means nothing.

### What the embedding model does to retrieval

- With the model, LongMemEval-S turn-unit `recall_any@5` goes from 0.953 to 0.981 and
  `recall_all@5` from 0.830 to 0.874.
- On LoCoMo the turn unit goes from 0.876 to 0.890 and `recall_all@5` from 0.765 to 0.777.
- On LoCoMo the session unit gets worse with the model: `recall_any@5` 0.893 to 0.870 (`recall_all@5`
  0.779 to 0.755). The likely reason is that the small model reads only the first part of a long
  chunk. That is a guess; it was not tested.

The model is optional; the word index alone is the default and needs no download.

## Question answering

Answerable questions, with the abstention result next to them.

LoCoMo (1,540 answerable, 446 adversarial)

| file | context | answerer | judge | answerable correct | accuracy | abstention declined |
|---|---|---|---|---|---|---|
| `locomo-none-haiku` | none | claude-haiku-5-5 | claude-sonnet-5-5 | 0/329 | 0.0% | 71/71 |
| `locomo-turn-haiku` | ingatan, turn | claude-haiku-5-5 | claude-sonnet-5-5 | 1038/1540 | 67.4% | 414/446 |
| `locomo-session-haiku` | ingatan, session | claude-haiku-5-5 | claude-sonnet-5-5 | 1250/1540 | 81.2% | 410/446 |
| `locomo-session-sonnet` | ingatan, session | claude-sonnet-5-5 | claude-sonnet-5-5 | 1268/1540 | 82.3% | 407/446 |
| `locomo-oracle-haiku` | oracle | claude-haiku-5-5 | claude-sonnet-5-5 | 1356/1540 | 88.1% | 414/446 |

LongMemEval-S (470 answerable, 30 abstention)

| file | context | answerer | judge | answerable correct | accuracy | abstention declined |
|---|---|---|---|---|---|---|
| `longmemeval-s-turn-haiku` | ingatan, turn | claude-haiku-5-5 | claude-sonnet-5-5 | 369/470 | 78.5% | 29/30 |
| `longmemeval-s-session-haiku` | ingatan, session | claude-haiku-5-5 | claude-sonnet-5-5 | 333/470 | 70.9% | 29/30 |
| `longmemeval-s-session-sonnet` | ingatan, session | claude-sonnet-5-5 | claude-sonnet-5-5 | 339/470 | 72.1% | 28/30 |
| `longmemeval-s-oracle-haiku` | oracle | claude-haiku-5-5 | claude-sonnet-5-5 | 446/470 | 94.9% | 29/30 |

Per type, `correct/questions (accuracy)`.

LoCoMo

| file | multi-hop | open-domain | single-hop | temporal |
|---|---|---|---|---|
| `locomo-turn-haiku` | 122/282 (43.3%) | 50/96 (52.1%) | 635/841 (75.5%) | 231/321 (72.0%) |
| `locomo-session-haiku` | 152/282 (53.9%) | 59/96 (61.5%) | 770/841 (91.6%) | 269/321 (83.8%) |
| `locomo-session-sonnet` | 162/282 (57.4%) | 64/96 (66.7%) | 778/841 (92.5%) | 264/321 (82.2%) |
| `locomo-oracle-haiku` | 227/282 (80.5%) | 56/96 (58.3%) | 787/841 (93.6%) | 286/321 (89.1%) |

LongMemEval-S

| file | knowledge-update | multi-session | single-session-assistant | single-session-preference | single-session-user | temporal-reasoning |
|---|---|---|---|---|---|---|
| `longmemeval-s-turn-haiku` | 68/72 (94.4%) | 67/121 (55.4%) | 53/56 (94.6%) | 22/30 (73.3%) | 63/64 (98.4%) | 96/127 (75.6%) |
| `longmemeval-s-session-haiku` | 67/72 (93.1%) | 56/121 (46.3%) | 55/56 (98.2%) | 14/30 (46.7%) | 63/64 (98.4%) | 78/127 (61.4%) |
| `longmemeval-s-session-sonnet` | 69/72 (95.8%) | 59/121 (48.8%) | 54/56 (96.4%) | 14/30 (46.7%) | 63/64 (98.4%) | 80/127 (63.0%) |
| `longmemeval-s-oracle-haiku` | 72/72 (100.0%) | 106/121 (87.6%) | 56/56 (100.0%) | 25/30 (83.3%) | 63/64 (98.4%) | 124/127 (97.6%) |

### Runs and cost

| file | questions | CORRECT | WRONG | REFUSED | answerer in | answerer out | judge in | judge out | approx. cost |
|---|---|---|---|---|---|---|---|---|---|
| `locomo-none-haiku` | 400 | 71 | 329 | 0 | 107,980 | 15,704 | 368,306 | 22,798 | $0.98 |
| `locomo-turn-haiku` | 1986 | 1452 | 534 | 0 | 5,937,930 | 436,644 | 1,900,284 | 135,912 | $5.97 |
| `locomo-session-haiku` | 1986 | 1660 | 326 | 0 | 15,909,597 | 435,239 | 1,899,041 | 135,124 | $6.96 |
| `locomo-session-sonnet` | 1986 | 1675 | 311 | 0 | 15,909,597 | 150,515 | 1,918,625 | 137,278 | $38.53 |
| `locomo-oracle-haiku` | 1986 | 1770 | 215 | 1 | 3,261,179 | 328,319 | 1,885,054 | 134,163 | $5.60 |
| `longmemeval-s-turn-haiku` | 500 | 398 | 101 | 1 | 4,025,713 | 118,985 | 496,067 | 31,658 | $1.77 |
| `longmemeval-s-session-haiku` | 500 | 362 | 137 | 1 | 3,758,572 | 121,197 | 495,031 | 31,478 | $1.74 |
| `longmemeval-s-session-sonnet` | 500 | 367 | 130 | 3 | 3,758,572 | 42,749 | 504,522 | 31,846 | $9.27 |
| `longmemeval-s-oracle-haiku` | 500 | 475 | 24 | 1 | 4,712,294 | 131,420 | 497,438 | 31,950 | $1.85 |

Cost is computed from the token totals in the manifests at the rates of the day of the runs:
$0.10 / $0.50 per million input / output tokens for `claude-haiku-5-5` and $2 / $10 for
`claude-sonnet-5-5`; answerer and judge calls are both included. All nine runs together cost
about $73.

### Reading the numbers

- **Without memory the answerer fails.** With no context, `claude-haiku-5-5` gets 0 of 329
  answerable LoCoMo questions right. The questions cannot be answered from the model's own
  knowledge.
- **The best unit differs per dataset.** On LoCoMo the session unit answers far more than the turn
  unit (81.2% against 67.4%); on LongMemEval-S the turn unit does (78.5% against 70.9%).
  Retrieval recall at session level does not show this. What the contexts held, mean per question
  (from the `ingatan` result files): LoCoMo session 7.3 facts, 22,008 characters; LoCoMo turn 45.6 facts, 7,454 characters;
  LongMemEval-S session 3.1 facts, 21,170 characters; LongMemEval-S turn 19.0 facts, 22,848 characters.
  Our reading, not tested by a separate run: LoCoMo's sessions are short, so about seven whole
  sessions fit in the 24,000-character budget and the answerer sees each turn with its neighbours,
  while a LoCoMo turn context is at most 50 isolated turns (the retrieval asks for 50 facts) and
  stays far under the budget; LongMemEval-S's sessions are long, so only about three chunks fit,
  and the turn unit reaches more sessions in the same space.
- **The gap to the ceiling is what retrieval and the context budget lose.** Against the same answerer
  with perfect evidence (oracle): LoCoMo 81.2% of 88.1% (session unit), LongMemEval-S 78.5% of 94.9%
  (turn unit). On LongMemEval-S, 67 of the 77 questions between the turn unit and the oracle are
  multi-session (39) and temporal-reasoning (28). On LoCoMo, 75 of the 106 between the session unit
  and the oracle are multi-hop.
- **The answering model is not the bottleneck here.** On the same Ingatan context, LoCoMo goes from
  81.2% (`claude-haiku-5-5`) to 82.3% (`claude-sonnet-5-5`), and LongMemEval-S with the session unit
  from 70.9% to 72.1%, at about five times the cost ($6.96 against $38.53, $1.74 against $9.27).
- **Abstention.** The answerer declined 91% to 93% of the 446 LoCoMo adversarial questions with
  `ingatan` or `oracle` context, and 28 or 29 of the 30 LongMemEval-S ones in every run.

## Limits

- Self-run, one run each, on one machine. The harness stores raw turns or session chunks with no
  keywords or entities; a deployment where an agent writes short curated facts is a different
  setting, and is not what is measured here.
- Question-answering accuracy depends on the answering model, the judge and the judge prompt. The
  judge prompts used here are the lenient established ones; numbers judged another way are not
  comparable. Every figure on this page names both models.
- LoCoMo's answer key has known errors; no audit corrections were applied.
- LoCoMo is CC BY-NC 4.0 and LongMemEval is MIT. Neither dataset is redistributed here, and the result
  files hold ids, labels and numbers only: no question, answer or conversation text.
- Retrieval was run with the word index and with `xenova/multilingual-e5-small` only. No other
  model was measured.

## For orientation only: other projects' own figures

These were **not run by us**. They are the figures other projects publish for themselves, read from
the Uteke repository (`benchmarks/longmemeval/COMPARISON.md` and `benchmarks/locomo/RESULTS.md`,
<https://github.com/codecoradev/uteke>). Their harnesses, units and settings may differ from ours in
ways we have not checked, so the rows are not a ranking. Our rows are the turn unit.

LongMemEval-S retrieval, the same 470 answerable questions, `recall_any@5` / `recall_all@5`:

| system | recall_any@5 | recall_all@5 |
|---|---|---|
| Uteke v0.24.0, local embedding model | 98.3% | 87.9% |
| MemPalace, raw mode | 96.6% | 85.7% |
| agentmemory, BM25 only | 96.2% | 84.7% |
| Ingatan, word index only (`longmemeval-s-turn`) | 95.3% | 83.0% |
| Ingatan, with the local model (`longmemeval-s-turn-e5`) | 98.1% | 87.4% |

LoCoMo retrieval, the same 1,536 questions, `recall_any@5` / `recall_all@5`:

| system | recall_any@5 | recall_all@5 |
|---|---|---|
| Uteke, default fusion | 0.840 | 0.716 |
| Uteke, FTS5 only | 0.829 | 0.710 |
| Ingatan, word index only (`locomo-turn`) | 0.876 | 0.765 |
| Ingatan, with the local model (`locomo-turn-e5`) | 0.890 | 0.777 |

## Recompute every number

Each result file has a `.manifest.json` next to it with the dataset hash, models, dates and token
totals. From the repository root:

```
py -3 -m benchmarks metrics benchmarks/results/retrieval/longmemeval-s-turn.jsonl --k 5,10
py -3 -m benchmarks qa-metrics benchmarks/results/qa/locomo-session-haiku.jsonl
```

Give `metrics` any file in `results/retrieval/` and `qa-metrics` any file in `results/qa/`;
add `--json` for the raw numbers. To rerun, fetch the data and follow
[README.md](README.md) ("Get the data", "Run and score", "Question answering"); the QA runs need
an Anthropic account and cost money (about $73 for all nine on the day of the runs).
