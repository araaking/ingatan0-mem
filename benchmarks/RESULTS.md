# Public-benchmark results

First results of Ingatan on two public long-term-memory benchmarks, LongMemEval-S and
LoCoMo. Everything here was run by us, once per configuration. The files behind every number are in
[`results/`](results/); the harness and the exact commands are in [README.md](README.md).
Nothing on this page was copied from another project, except the clearly labelled
orientation tables at the end.

Every figure in the retrieval and question-answering tables below is recomputed from the result
files by `tests/benchmarks/test_published_results.py`, which fails when this page and the files
disagree.

## What was run

- **2026-12-06** (Windows 11, Python 3.14.3, Ingatan source at git commit `3ce5aa0`): `longmemeval-s-turn-e5`, `longmemeval-s-turn-rerun`, and the nine Claude question-answering runs.
- **2026-12-17** (Linux, Python 3.13.5):
  - **v0.5 audit-upgrade retrieval & `muse-ember-1.1` QA runs (commits `c43d090` / `fc5fec8`)**: the four word-index retrieval runs (`longmemeval-s-session`, `locomo-turn`, `locomo-session` at `c43d090`, and `longmemeval-s-turn` at `fc5fec8` with `MMR_MAX_RERANK = 5`), refreshed 24,000-char QA contexts, and the two live `ingatan`-context `muse-ember-1.1` QA runs (`locomo-session-muse-ember`, `longmemeval-s-turn-muse-ember`) on the v0.5 word-index contexts at commit `fc5fec8`. The two `oracle` ceiling runs (`locomo-oracle-muse-ember`, `longmemeval-s-oracle-muse-ember`) remain unchanged since oracle sessions depend only on the dataset.
- **2026-12-21** (Linux, Python 3.13.5, commit `30c4d53`):
  - **Refreshed LoCoMo local-embedding (`-e5`) retrieval runs**: `locomo-turn-e5` and `locomo-session-e5` rerun with v0.5/v0.6 multi-chunk top-2 pooling and the contiguous vector matrix cache (the four `longmemeval-s-*` runs remain at their original commits/dates above).
  - **Offline epistemic & agent-task suites**: `Ingatan-Epistemic-v1` (60-case bilingual 6-axis suite via `python -m benchmarks epistemic`) and `evals.tasks` v2 (20 action-verified tasks via `python -m evals.tasks`).
- **2026-12-25** (Linux, Python 3.13.5, commit `38753cc`):
  - **All four word-index retrieval runs and both LoCoMo `-e5` runs**, rerun after the ranking changes of that day (the conversation around a turn counts, English question words are dropped). The changes were tuned on every second LongMemEval-S question and every second LoCoMo conversation, and judged on the other half: there `recall_any@5` went `0.884 -> 0.887` and `mrr` `0.771 -> 0.791` on LoCoMo (750 questions), and `0.957 -> 0.970` and `0.905 -> 0.907` on LongMemEval-S (235). The LongMemEval-S files come from three `--shard` processes run at the same time and put together in dataset order. `longmemeval-s-turn-e5` and all question-answering runs were **not** rerun; they stay at the commits above.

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

**Question answering** (`results/qa/`). A model answers from the retrieved context and a judge
model grades the answer against the gold answer.

- **Claude runs (2026-12-06)**: answerer `claude-haiku-5-5` or `claude-sonnet-5-5`, judge `claude-sonnet-5-5`,
  effort medium for both.
- **Muse Ember runs (2026-12-17)**: answerer `muse-ember-1.1` (`effort=low`) and judge `muse-ember-1.1`
  (`effort=medium`) via `api.meta.ai` (OpenAI-compatible endpoint) on the 2026-12-17 v0.5 word-index retrieval contexts at commit `fc5fec8` (the two `oracle` ceiling runs remain unchanged since oracle sessions depend only on the dataset).
- No fallback model is ever used.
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
| `longmemeval-s-turn` | 470 | 0.972 | 0.847 | 0.921 | 0.891 | 0.985 | 0.915 | turn | none |
| `longmemeval-s-turn-rerun` | 470 | 0.955 | 0.830 | 0.901 | 0.859 | 0.977 | 0.882 | turn | none |
| `longmemeval-s-session` | 470 | 0.972 | 0.851 | 0.921 | 0.898 | 0.987 | 0.925 | session | none |
| `longmemeval-s-turn-e5` | 470 | 0.981 | 0.874 | 0.937 | 0.917 | 0.989 | 0.940 | turn | xenova/multilingual-e5-small |
| `locomo-turn` | 1536 | 0.899 | 0.787 | 0.841 | 0.780 | 0.951 | 0.798 | turn | none |
| `locomo-session` | 1536 | 0.920 | 0.806 | 0.861 | 0.788 | 0.964 | 0.799 | session | none |
| `locomo-turn-e5` | 1536 | 0.911 | 0.796 | 0.852 | 0.784 | 0.965 | 0.797 | turn | xenova/multilingual-e5-small |
| `locomo-session-e5` | 1536 | 0.924 | 0.806 | 0.864 | 0.787 | 0.965 | 0.798 | session | xenova/multilingual-e5-small |

`recall_any@5`: at least one gold session in the top 5. `recall_all@5`: every gold session in the
top 5. `coverage@5`: share of the gold sessions in the top 5. `ndcg@5` and `mrr` are defined in the
harness README.

Per type, `recall_any@5 / recall_all@5`:

LongMemEval-S

| file | knowledge-update (72) | multi-session (121) | single-session-assistant (56) | single-session-preference (30) | single-session-user (64) | temporal-reasoning (127) |
|---|---|---|---|---|---|---|
| `longmemeval-s-turn` | 1.000 / 0.986 | 0.967 / 0.694 | 1.000 / 1.000 | 0.900 / 0.900 | 0.984 / 0.984 | 0.961 / 0.764 |
| `longmemeval-s-turn-rerun` | 1.000 / 0.986 | 0.975 / 0.653 | 1.000 / 1.000 | 0.700 / 0.700 | 1.000 / 1.000 | 0.929 / 0.780 |
| `longmemeval-s-session` | 1.000 / 0.986 | 0.983 / 0.719 | 1.000 / 1.000 | 0.833 / 0.833 | 0.969 / 0.969 | 0.969 / 0.780 |
| `longmemeval-s-turn-e5` | 1.000 / 0.986 | 0.983 / 0.736 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 | 0.945 / 0.795 |

LoCoMo

| file | multi-hop (282) | open-domain (92) | single-hop (841) | temporal (321) |
|---|---|---|---|---|
| `locomo-turn` | 0.812 / 0.305 | 0.663 / 0.478 | 0.951 / 0.951 | 0.907 / 0.869 |
| `locomo-session` | 0.855 / 0.348 | 0.685 / 0.467 | 0.964 / 0.964 | 0.928 / 0.891 |
| `locomo-turn-e5` | 0.833 / 0.309 | 0.685 / 0.489 | 0.956 / 0.956 | 0.925 / 0.894 |
| `locomo-session-e5` | 0.876 / 0.340 | 0.696 / 0.489 | 0.962 / 0.962 | 0.931 / 0.897 |

Without the model, the weak LongMemEval-S type is single-session-preference (0.900 at 5 for the turn
unit, 0.833 for the session unit, 30 questions); the 2026-12-06 local-model run lifts it to 1.000.
Multi-session questions need every gold session, so `recall_all@5` is lowest there (0.694 turn / 0.719
session without the model, 0.736 with the 2026-12-06 local-model run). On LoCoMo, multi-hop has the
lowest `recall_all@5` (0.305 for turn and 0.348 for session).

### What changed on 2026-12-25

The previous runs (2026-12-17; the `-e5` ones 2026-12-21) against these, question by question. The
interval is a paired bootstrap of the difference (95%).

| file | recall_any@5 | up / down | recall_all@5 | up / down | mrr | interval of the mrr difference |
|---|---|---|---|---|---|---|
| `longmemeval-s-turn` | 0.964 -> 0.972 | 4 / 0 | 0.834 -> 0.847 | 7 / 1 | 0.910 -> 0.915 | -0.002 to +0.013 |
| `longmemeval-s-session` | 0.968 -> 0.972 | 2 / 0 | 0.845 -> 0.851 | 4 / 1 | 0.920 -> 0.925 | -0.003 to +0.013 |
| `locomo-turn` | 0.895 -> 0.899 | 17 / 10 | 0.780 -> 0.787 | 17 / 6 | 0.778 -> 0.798 | +0.013 to +0.026 |
| `locomo-session` | 0.919 -> 0.920 | 7 / 6 | 0.804 -> 0.806 | 6 / 3 | 0.799 -> 0.799 | -0.005 to +0.004 |
| `locomo-turn-e5` | 0.906 -> 0.911 | 18 / 10 | 0.791 -> 0.796 | 15 / 7 | 0.786 -> 0.797 | +0.005 to +0.017 |
| `locomo-session-e5` | 0.926 -> 0.924 | 4 / 7 | 0.806 -> 0.806 | 3 / 3 | 0.797 -> 0.798 | -0.002 to +0.004 |

The gain is in the turn unit, where the words around a turn were not used before; a whole session is
one text, so there is little left to add. Most `recall_any@5` differences are a handful of questions.

### Reproducibility

`longmemeval-s-turn-rerun` is from the 2026-12-06 baseline (`3ce5aa0`), where two runs of the same
code on the same data differed on 4 of 500 questions (`recall_any@5` 0.953 against 0.955). That
tie-break variance on equal scores was later fixed by deterministic ordering (narrowest scope, then
latest write). Results across small edits remain stable to around one question in 500.

### What the embedding model does to retrieval

`longmemeval-s-turn-e5` was recorded on the 2026-12-06 baseline (`3ce5aa0`). `locomo-turn-e5` and
`locomo-session-e5` were rerun on 2026-12-25 (`38753cc`) and are above the word index of the same
commit: `0.911 / 0.796` against `0.899 / 0.787` (turn) and `0.924 / 0.806` against `0.920 / 0.806`
(session), `recall_any@5 / recall_all@5`. How they got there, with the figures of 2026-12-21
(`30c4d53`):

- Against the 2026-12-06 baseline (`3ce5aa0`), LongMemEval-S turn-unit `recall_any@5` went from
  0.953 to 0.981 and `recall_all@5` from 0.830 to 0.874.
- On 2026-12-06 (`3ce5aa0`), LoCoMo session-unit retrieval dropped with the small embedding model
  (`0.893 -> 0.870` `recall_any@5`, `0.779 -> 0.755` `recall_all@5`, `0.724` MRR) and turn-unit
  reached `0.890 / 0.777` (`0.750` MRR). Under v0.5/v0.6 (`30c4d53`, combining sliding-window
  multi-chunk top-2 pooling, the contiguous vector matrix cache, and v0.5 ranking/entity-bridge
  improvements), both LoCoMo `-e5` runs recovered and passed the word index of 2026-12-17:
  - `locomo-session-e5`: `recall_any@5` `0.870 -> 0.926` (+0.056; word index `0.919`),
    `recall_all@5` `0.755 -> 0.806` (+0.051; word index `0.804`), `mrr` `0.724 -> 0.797` (+0.073),
    with multi-hop `recall_any@5` `0.791 -> 0.876` (+0.085) and single-hop `0.911 -> 0.963` (+0.052).
  - `locomo-turn-e5`: `recall_any@5` `0.890 -> 0.906` (+0.016; word index `0.895`),
    `recall_all@5` `0.777 -> 0.791` (+0.014; word index `0.780`), `mrr` `0.750 -> 0.786` (+0.036).
  (Latency on this Linux host, `p50 / p95`: `locomo-session-e5` `28.52 / 47.50 ms` in 133.8s;
  `locomo-turn-e5` `20.04 / 31.72 ms` in 135.7s.)

The model is optional; the word index alone is the default and needs no download.

## 24k-char QA context coverage (v0.4 vs v0.5)

Packing top-50 retrieved hits into the 24,000-character QA context budget (with MMR session
diversity, neighbor-turn/sibling-note expansion, and 1–2 hop entity bridge recall) improved
gold-session coverage on the v0.5 rerun (`c43d090` / `fc5fec8`):

| Retrieval run | n | `any` gold | `all` gold | Mean gold coverage |
|---|---:|---|---|---|
| `longmemeval-s-turn` | 470 | **98.7%** (unchanged) | 88.7% -> **89.1%** (+0.4%) | 94.5% -> **94.7%** (+0.2%) |
| `longmemeval-s-session` | 470 | 94.7% -> **94.9%** (+0.2%) | 74.9% -> **78.7%** (+3.8%) | 84.7% -> **87.0%** (+2.3%) |
| `locomo-session` | 1,536 | — | 84.2% -> **84.2%** (+0.1%) | **89.7%** |
| `locomo-turn` | 1,536 | **97.9%** | **92.5%** | **95.7%** |

Capping MMR reranking to the top-5 (`MMR_MAX_RERANK = 5` at `fc5fec8`) kept top-5 diversity
while packing multi-turn gold evidence ahead of distractors in the 24k budget, lifting
`multi-session` QA from `57.0% -> 59.5%` and `single-session-preference` from `73.3% -> 76.7%`.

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
| `locomo-session-muse-ember` | ingatan, session | muse-ember-1.1 | muse-ember-1.1 | 1323/1540 | 85.9% | 345/446 |
| `locomo-oracle-muse-ember` | oracle | muse-ember-1.1 | muse-ember-1.1 | 1400/1540 | 90.9% | 360/446 |

LongMemEval-S (470 answerable, 30 abstention)

| file | context | answerer | judge | answerable correct | accuracy | abstention declined |
|---|---|---|---|---|---|---|
| `longmemeval-s-turn-haiku` | ingatan, turn | claude-haiku-5-5 | claude-sonnet-5-5 | 369/470 | 78.5% | 29/30 |
| `longmemeval-s-session-haiku` | ingatan, session | claude-haiku-5-5 | claude-sonnet-5-5 | 333/470 | 70.9% | 29/30 |
| `longmemeval-s-session-sonnet` | ingatan, session | claude-sonnet-5-5 | claude-sonnet-5-5 | 339/470 | 72.1% | 28/30 |
| `longmemeval-s-oracle-haiku` | oracle | claude-haiku-5-5 | claude-sonnet-5-5 | 446/470 | 94.9% | 29/30 |
| `longmemeval-s-turn-muse-ember` | ingatan, turn | muse-ember-1.1 | muse-ember-1.1 | 382/470 | 81.3% | 27/30 |
| `longmemeval-s-oracle-muse-ember` | oracle | muse-ember-1.1 | muse-ember-1.1 | 449/470 | 95.5% | 27/30 |

Per type, `correct/questions (accuracy)`.

LoCoMo

| file | multi-hop | open-domain | single-hop | temporal |
|---|---|---|---|---|
| `locomo-turn-haiku` | 122/282 (43.3%) | 50/96 (52.1%) | 635/841 (75.5%) | 231/321 (72.0%) |
| `locomo-session-haiku` | 152/282 (53.9%) | 59/96 (61.5%) | 770/841 (91.6%) | 269/321 (83.8%) |
| `locomo-session-sonnet` | 162/282 (57.4%) | 64/96 (66.7%) | 778/841 (92.5%) | 264/321 (82.2%) |
| `locomo-oracle-haiku` | 227/282 (80.5%) | 56/96 (58.3%) | 787/841 (93.6%) | 286/321 (89.1%) |
| `locomo-session-muse-ember` | 203/282 (72.0%) | 59/96 (61.5%) | 785/841 (93.3%) | 276/321 (86.0%) |
| `locomo-oracle-muse-ember` | 249/282 (88.3%) | 66/96 (68.8%) | 793/841 (94.3%) | 292/321 (91.0%) |

LongMemEval-S

| file | knowledge-update | multi-session | single-session-assistant | single-session-preference | single-session-user | temporal-reasoning |
|---|---|---|---|---|---|---|
| `longmemeval-s-turn-haiku` | 68/72 (94.4%) | 67/121 (55.4%) | 53/56 (94.6%) | 22/30 (73.3%) | 63/64 (98.4%) | 96/127 (75.6%) |
| `longmemeval-s-session-haiku` | 67/72 (93.1%) | 56/121 (46.3%) | 55/56 (98.2%) | 14/30 (46.7%) | 63/64 (98.4%) | 78/127 (61.4%) |
| `longmemeval-s-session-sonnet` | 69/72 (95.8%) | 59/121 (48.8%) | 54/56 (96.4%) | 14/30 (46.7%) | 63/64 (98.4%) | 80/127 (63.0%) |
| `longmemeval-s-oracle-haiku` | 72/72 (100.0%) | 106/121 (87.6%) | 56/56 (100.0%) | 25/30 (83.3%) | 63/64 (98.4%) | 124/127 (97.6%) |
| `longmemeval-s-turn-muse-ember` | 67/72 (93.1%) | 72/121 (59.5%) | 54/56 (96.4%) | 23/30 (76.7%) | 63/64 (98.4%) | 103/127 (81.1%) |
| `longmemeval-s-oracle-muse-ember` | 68/72 (94.4%) | 111/121 (91.7%) | 56/56 (100.0%) | 26/30 (86.7%) | 63/64 (98.4%) | 125/127 (98.4%) |

### Runs and cost

| file | questions | CORRECT | WRONG | REFUSED | answerer in | answerer out | judge in | judge out | approx. cost |
|---|---|---|---|---|---|---|---|---|---|
| `locomo-none-haiku` | 400 | 71 | 329 | 0 | 107,980 | 15,704 | 368,306 | 22,798 | $0.98 |
| `locomo-turn-haiku` | 1986 | 1452 | 534 | 0 | 5,937,930 | 436,644 | 1,900,284 | 135,912 | $5.97 |
| `locomo-session-haiku` | 1986 | 1660 | 326 | 0 | 15,909,597 | 435,239 | 1,899,041 | 135,124 | $6.96 |
| `locomo-session-sonnet` | 1986 | 1675 | 311 | 0 | 15,909,597 | 150,515 | 1,918,625 | 137,278 | $38.53 |
| `locomo-oracle-haiku` | 1986 | 1770 | 215 | 1 | 3,261,179 | 328,319 | 1,885,054 | 134,163 | $5.60 |
| `locomo-session-muse-ember` | 1986 | 1668 | 318 | 0 | 10,114,157 | 659,514 | 940,474 | 771,466 | $1.27 |
| `locomo-oracle-muse-ember` | 1986 | 1760 | 226 | 0 | 2,179,360 | 673,933 | 936,997 | 775,644 | $0.73 |
| `longmemeval-s-turn-haiku` | 500 | 398 | 101 | 1 | 4,025,713 | 118,985 | 496,067 | 31,658 | $1.77 |
| `longmemeval-s-session-haiku` | 500 | 362 | 137 | 1 | 3,758,572 | 121,197 | 495,031 | 31,478 | $1.74 |
| `longmemeval-s-session-sonnet` | 500 | 367 | 130 | 3 | 3,758,572 | 42,749 | 504,522 | 31,846 | $9.27 |
| `longmemeval-s-oracle-haiku` | 500 | 475 | 24 | 1 | 4,712,294 | 131,420 | 497,438 | 31,950 | $1.85 |
| `longmemeval-s-turn-muse-ember` | 500 | 409 | 91 | 0 | 2,536,426 | 165,349 | 248,566 | 169,499 | $0.31 |
| `longmemeval-s-oracle-muse-ember` | 500 | 476 | 24 | 0 | 2,903,776 | 166,869 | 248,813 | 167,818 | $0.34 |

Cost is computed from the token totals in the manifests at the rates of the day of the runs:
$0.10 / $0.50 per million input / output tokens for `claude-haiku-5-5`, $2 / $10 for
`claude-sonnet-5-5`, and $0.07 / $0.35 (uncached upper bound; prompt caching is $0.002/1M) for
`muse-ember-1.1`; answerer and judge calls are both included. The nine Claude runs cost about $73;
the four `muse-ember-1.1` runs cost at most $2.65 combined.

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
  with perfect evidence (oracle):
  - With `claude-haiku-5-5` (2026-12-06): LoCoMo 81.2% of 88.1% (session unit), LongMemEval-S 78.5%
    of 94.9% (turn unit). On LongMemEval-S, 67 of the 77 questions between the turn unit and the
    oracle are multi-session (39) and temporal-reasoning (28). On LoCoMo, 75 of the 106 between the
    session unit and the oracle are multi-hop.
  - With `muse-ember-1.1` on the 2026-12-17 v0.5 word-index retrieval contexts (`fc5fec8`): LoCoMo 85.9% of 90.9%
    (session unit; 5.0-point gap, 46 of 77 missed questions are multi-hop; overall 1,668/1,986 (84.0%),
    with single-hop 93.3% and open-domain 61.5%; mean context 7.2 facts, 21,376 characters), LongMemEval-S
    81.3% of 95.5% (turn unit; 61 of 67 missed questions are multi-session (39) and temporal-reasoning (22);
    new records on multi-session 72/121 (59.5%, +2.5% vs v0.4.0) and single-session-preference 23/30 (76.7%,
    +3.4% vs v0.4.0); mean context 17.5 facts, 22,859 characters).
- **The answering model is not the bottleneck here.** On the same Ingatan context, LoCoMo goes from
  81.2% (`claude-haiku-5-5`) to 82.3% (`claude-sonnet-5-5`), and LongMemEval-S with the session unit
  from 70.9% to 72.1%, at about five times the cost ($6.96 against $38.53, $1.74 against $9.27).
- **Abstention.** With `ingatan` or `oracle` context, `claude-haiku-5-5` / `claude-sonnet-5-5`
  declined 91% to 93% of the 446 LoCoMo adversarial questions and 28 or 29 of the 30 LongMemEval-S
  abstention questions; `muse-ember-1.1` declined 77.4% (345/446, +7 vs v0.4.0) on LoCoMo session, 80.7% (360/446)
  on LoCoMo oracle, and 27 of 30 (90.0%) on both LongMemEval-S runs.

## Multi-axis epistemic & action-verified benchmarks

Alongside public retrieval/QA benchmarks, Ingatan tracks two offline, zero-API-key suites covering
epistemic correctness, multi-hop entity bridging, token efficiency, privacy isolation, and
action-verified agent task behavior (rerun at commit `30c4d53` on Linux, Python 3.13.5, 2026-12-21).

### `Ingatan-Epistemic-v1` (60 bilingual cases)

Command: `python -m benchmarks epistemic` · Report: [`results/epistemic/ingatan-epistemic-v1.json`](results/epistemic/ingatan-epistemic-v1.json)

- **Overall:** **60 / 60 PASS (100.0%)** across 6 axes (10 cases each: 5 Indonesian + 5 English)
- **Leak rate:** **0.0000** · **Forget byte leaks:** **0** · **Mean L0 token saving:** **48.9%**

| Axis | Cases | Pass | Mean latency | Coverage focus |
|---|---:|---:|---:|---|
| `multi_hop_bridge` | 10 (5 ID + 5 EN) | 10 / 10 (100%) | 73.3 ms | 2-hop `fact_entities` bridge across sessions with zero hop-2 keyword overlap |
| `multi_session_diversity` | 10 (5 ID + 5 EN) | 10 / 10 (100%) | 72.1 ms | Flooding session vs 2+ distinct gold sessions in top-5 via smart-seed MMR |
| `epistemic_conflict_crt` | 10 (5 ID + 5 EN) | 10 / 10 (100%) | 68.2 ms | Stale `volatile`, confidence decay, CRT conflict ordering, SKU/IDF vetoes, `undo` |
| `temporal_anchoring` | 10 (5 ID + 5 EN) | 10 / 10 (100%) | 69.2 ms | Relative `event_dates`, chronological ordering, future normalization, `as_of` |
| `token_efficiency_disclosure` | 10 (5 ID + 5 EN) | 10 / 10 (100%) | 68.1 ms | L0 `recall(details=False)` vs L2 full (**48.9%** saving), brief & ledger dedup |
| `privacy_forget_isolation` | 10 (5 ID + 5 EN) | 10 / 10 (100%) | 80.6 ms | 0.0% cross-agent/business leaks + byte-level `forget` zero-leak verification |

### Action-Verified Agent Tasks v2 (`evals.tasks`)

Command: `python -m evals.tasks` · Report: [`../evals/reports/latest-tasks.md`](../evals/reports/latest-tasks.md)

- **Overall:** **20 / 20 PASS (100.0%)** · **L0 token savings (drilldown tasks):** **46.6%**

| Task family | Tasks | Pass | What is verified |
|---|---:|---:|---|
| `recall_proxy` | 2 | 2 / 2 (100%) | Stored fact ranks in top-5 recall for action lookup |
| `rule_compliance` | 5 | 5 / 5 (100%) | Standing rules survive distractors in `brief()` and `recall()` with 0 duplicates |
| `epistemic_abstention` | 5 | 5 / 5 (100%) | Stale/conflicting/decayed facts trigger `check first` / `possible conflict` guardrails |
| `rspm_error_avoidance` | 4 | 4 / 4 (100%) | Recurring `tool_error` receipts distill into procedural rules surfaced by `recall()` |
| `token_budget_drilldown` | 4 | 4 / 4 (100%) | Compact L0 `recall(details=False)` saves >= 30% tokens (**46.6%** mean) vs full L2 |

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
| Ingatan, word index only (`longmemeval-s-turn`) | 97.2% | 84.7% |
| Ingatan, with the local model (`longmemeval-s-turn-e5`) | 98.1% | 87.4% |

LoCoMo retrieval, the same 1,536 questions, `recall_any@5` / `recall_all@5`:

| system | recall_any@5 | recall_all@5 |
|---|---|---|
| Uteke, default fusion | 0.840 | 0.716 |
| Uteke, FTS5 only | 0.829 | 0.710 |
| Ingatan, word index only (`locomo-turn`) | 0.899 | 0.787 |
| Ingatan, with the local model (`locomo-turn-e5`) | 0.911 | 0.796 |

### Published QA orientation (from peer papers, different harnesses)

These figures were **not rerun by us**; peer systems below (`*`) use paid LLM extraction during ingestion, embeddings, and external vector/graph databases, evaluated under the unified `GPT-4.1-mini` protocol reported in the *EverMemOS* paper (`arXiv:2601.02163`), whereas Ingatan's rows use zero-LLM ingestion, zero embeddings, and plain SQLite (`muse-ember-1.1` / `claude-haiku-5-5` answerers). They are shown for architectural context only, not as an apples-to-apples ranking.

| System | LLM on ingest? | Vector / graph DB? | LoCoMo QA | LongMemEval-S QA | Source / notes |
|---|---|---|---:|---:|---|
| EverMemOS (EverOS)\* | yes | yes (vector + index) | 93.1% | 83.0% | `arXiv:2601.02163` (`GPT-4.1-mini`) |
| **Ingatan v0.5 (`muse-ember-1.1`)** | **no (0 LLM)** | **no (SQLite FTS5 only)** | **85.9%** | **81.3%** | This repo (`fc5fec8`, zero embeddings) |
| Zep\* | yes | yes (graph + vector) | 85.2% | 63.8% | `arXiv:2601.02163` (`GPT-4.1-mini`) |
| **Ingatan (`claude-haiku-5-5`)** | **no (0 LLM)** | **no (SQLite FTS5 only)** | **81.2%** | **78.5%** | This repo (2026-12-06 baseline) |
| MemOS\* | yes | yes (multi-DB) | 80.8% | 77.8% | `arXiv:2601.02163` (`GPT-4.1-mini`) |
| Mem0\* | yes | yes (vector + graph) | 64.2% | 66.4% | `arXiv:2601.02163` (`GPT-4.1-mini`; newer vendor configs report higher) |
| MemU\* | yes | yes | 66.7% | 38.4% | `arXiv:2601.02163` (`GPT-4.1-mini`) |

## Recompute every number

Each result file has a `.manifest.json` next to it with the dataset hash, models, dates and token
totals. From the repository root:

```
py -3 -m benchmarks metrics benchmarks/results/retrieval/longmemeval-s-turn.jsonl --k 5,10
py -3 -m benchmarks qa-metrics benchmarks/results/qa/locomo-session-haiku.jsonl
```

Give `metrics` any file in `results/retrieval/` and `qa-metrics` any file in `results/qa/`;
add `--json` for the raw numbers. To rerun, fetch the data and follow
[README.md](README.md) ("Get the data", "Run and score", "Question answering"); the QA runs call a
hosted LLM API and cost money (about $73 for the nine Claude runs, or at most $2.65 for the four
`muse-ember-1.1` runs on the days they were run).
