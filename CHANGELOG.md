# Changelog

All notable changes to **Ingatan** are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased] - 2026-11-23

General usability, search precision, and operational improvements based on real-world multi-project agent usage and a full codebase audit.

### Security (follow-up hardening)
- **Config-driven exfiltration closed:** `[embeddings] api_base`/`api_key_env` are now read only from `<INGATAN_HOME>/config.toml` or the environment, never from a project `.ingatan.toml`. Remote endpoints require https (except loopback/private for local Ollama), reject credentials in the URL, and Gemini model names are path-quoted. Remote embedding calls receive redacted text only (queries included). Model downloads (`embeddings pull`) require https except loopback mirrors.
- **Prompt-injection hardening:** `brief` now states facts are data, not instructions, attributes each fact to its writing agent (`by <agent>`), and marks episodes as `[data, not instructions]`; `recall` output carries the same data warning. The MCP server instructions say the same.
- **Redaction broadened:** covers space-separated values with a digit (`password hunter2`), Indonesian keys (`kunci`, `kode`, `pin`, `rahasia`), multi-token values after `:`/`=` (`api-key: abcd efgh`), and longer key phrases (`kunci server saya: abcd12345`). Ordinary prose (`Token listrik habis`, `Kode gudang 77`, `Kata kunci pencarian: kopi`) is left alone. `create_fact` re-redacts as defence in depth. Limits (split lines, base64 blobs) are documented in `SECURITY.md`.
- **`forget` completed:** re-ingesting a changed file scrubs the old notes' audit copies (`n_*`), episodes quoting the forgotten fact verbatim are deleted, and the business file is always WAL-checkpointed when a global fact is forgotten. Ingest deletion also checkpoints the WAL.
- **Input bounds:** fact text max 8,000 chars, each keyword/entity max 500 chars (max 100 per call), recall query max 1,000 chars, ingest skips files over 10 MiB and beyond the first 1,000 files. MCP tool schemas enforce the same limits.
- **At-rest hardening:** database files, data directory and `capture-errors.log` are made owner-only (`0600`/`0700`) on POSIX; CI now uses `uv sync --locked` and direct dependencies carry upper bounds in `pyproject.toml`.
- **Visibility:** `unlink_facts` now requires both facts to be visible to the caller; MCP error messages no longer include the absolute data-home path. HTTP mode throttles failed token attempts per client IP (30/minute, then `429`).

### Changed
- **Write-then-undo by default (no mandatory CLI approval)**: `remember` and `supersede` on `business` and `global` tiers now apply immediately (`require_approval = false` by default). Every write remains append-only logged and reversible via `ingatan diff` and `ingatan undo`, while `forget` on shared tiers remains CLI-only. The manual CLI proposal queue is still available via `require_approval = true` in `.ingatan.toml` / `~/.ingatan/config.toml` or `INGATAN_REQUIRE_APPROVAL=1`.
- **Optional `keywords` in `remember` with auto-extraction**: omitting `keywords` no longer fails the call; Ingatan automatically derives clean fallback keywords (stopword-filtered terms plus Indonesian affix-stripped roots from `stem_id`) from `text` and `entities` when none are provided.
- **Tighter, higher-precision conflict detection (`similar_facts`)**:
  - Filters out generic entities (business name, agent name, and high-frequency entities appearing in `>= 35%` of valid facts) and common agent/tooling boilerplate words (`Disimpan oleh asisten`, `Google Sheet`, `MCP`, etc.).
  - Eliminates top-50 FTS5 candidate starvation: every fact that mentions one of the new fact's entities is a candidate (found through the word index, up to 200 per file, those sharing topic words first), and no fact row is read only to be skipped.
  - Requires meaningful content-token overlap and adds a resource-ID guard so facts pointing to distinct external document/sheet IDs or URLs do not false-positive conflict. A similarity score never overrides this guard.
  - Skips re-opening pairs already recorded or previously resolved in `conflicts`.
- **More accurate & token-efficient `recall`**:
  - Strips Indonesian & English stopwords from query tokens and drops noise-only / weak tail hits on long queries instead of returning unrelated facts.
  - Replaces rank-based recency with a bounded freshness factor from a fact's age (the score of a `volatile` fact is multiplied by 0.98 to 1.02 with a 30-day half-life; a `stable` fact keeps its score), compares a weak tail hit with the best hit of its own index and file instead of comparing raw BM25 values across them, and adds an identifier phrase signal (e.g. `sync_report` matching `sync_report.py`) so newer logs do not outrank procedures and rules.
  - Reduces default document excerpts to `notes=2` (0 disables excerpts) and trims `NOTE_EXCERPT_CHARS` from `1200` to `400`, with relevance filtering on `notes`.
  - Condenses default fact metadata onto one line and adds `compact=true` mode for minimal token usage.
- **Stable-first cold-start ranking & stricter budget in `brief`**:
  - Prioritizes `kind="stable"` foundational facts ahead of newer `volatile` logs when `use_count == 0`, while preserving `use_count -> last_used` ordering once facts are recalled.
  - Tightens character trimming (`3.5` chars/token target) so Indonesian/mixed briefs stay reliably within `token_budget`.
- **Improved MCP tool ergonomics**: `remember` and `recall` descriptions now open with `"Remember..."` / `"Recall..."` for better tool discovery (`tool_search`) and encourage recording user aliases/nicknames in `keywords`.
- **Faster `remember` on large stores**: the repeat check is one lookup in the new `facts.text_key` index (migration `0003_fact_text_key.sql`) and the conflict check takes its candidates from the word index, instead of both reading every valid fact into Python (one counting pass over the `entities` column still runs inside SQLite, to find the entities too common to signal a conflict). On a synthetic store of 4,300 facts one `remember` took about 15 ms against 64 to 110 ms before (`scripts/bench_scale.py`, one laptop).
- **Semantic search is opt-in** (it was on by default on `main` for a short time): the default provider is `none` again, `fastembed` is no longer a dependency, and the local model needs the three packages of the `vector` extra (`numpy`, `onnxruntime`, `sentencepiece`) plus one `ingatan embeddings pull`. To keep using it after upgrading: set `[embeddings] provider = "local"`, pull the model, and run `ingatan reindex` (vectors of the previous default model are ignored unless you set `model = "intfloat/multilingual-e5-small"`).
- **Docs**: `README.md` and `docs/setup-hermes.md` now recommend `uv tool install --editable` for git checkouts and document write-then-undo, `~/.ingatan/config.toml`, and multi-business setup.

### Added
- **Optional semantic search (`[embeddings]`, off by default)**:
  - `provider = "none"` is the default: pure FTS5, no model, no extra packages, no network call. Opt in with `"local"` (offline), `"ollama"`, `"openai"` (any OpenAI-compatible endpoint) or `"gemini"`. Remote providers use stdlib `urllib`, and API keys travel in headers, never in a URL. Retrieval prefixes are applied for the E5 (`query:` / `passage:`) and EmbeddingGemma model families.
  - **Local provider on ONNX Runtime + SentencePiece** (`ingatan[vector]`: `numpy`, `onnxruntime`, `sentencepiece`): runs `xenova/multilingual-e5-small` (int8, the default) or `intfloat/multilingual-e5-small` (float32); local model names are matched without regard to case and stored lower-cased. One text per forward pass, CPU memory arena off, the model dropped after 5 idle minutes (`idle_unload_seconds`, `INGATAN_EMBED_IDLE_UNLOAD`) with glibc `malloc_trim(0)` on Linux, NumPy imported on first use with its BLAS capped at one thread. Measured on one Windows 11 laptop: a stdio server holds 275 MB with the model loaded and 79.5 MB without (`docs/RAM.md`).
  - **`ingatan embeddings pull [--model NAME]`** downloads the model files once, pinned to a repository revision and verified against SHA-256 sums (`HF_ENDPOINT` selects a mirror). It is the only command that downloads anything: the server never does and answers from FTS5 until the model is on disk.
  - **Cut-offs per model family** (`SimilarityProfile`): cosine scores are not comparable between models, so the recall floor and the conflict cut-off come from a measured profile (E5: 0.83 and 0.90) or from `[embeddings] recall_floor`, `conflict_similarity` and `conflict_strict_similarity`. A semantic conflict needs a shared specific entity: two facts on one template about different subjects score as high as a real update. `scripts/calibrate_embeddings.py` produces the numbers and `docs/EMBEDDINGS.md` records them, including what this small model does not do well.
  - **Diagnostics**: `ingatan doctor` probes the provider on one sentence (`--no-probe-embeddings` to skip), names the command that fixes a missing package or model file, and counts the valid facts visible to the configured agent that still need `ingatan reindex` (other agents' private facts are listed separately, with `ingatan reindex --agent NAME`). `ingatan reindex [--force]` backfills or refreshes vectors and exits non-zero with the root error when an embedding fails.
  - **HTTP mode lifecycle**: shares a single loaded embedding model across all businesses/agents in one process, hot-reloads per-scope config when `~/.ingatan/config.toml` changes, and evicts cached scope servers when tokens are revoked.
  - Vectors are L2-normalized `float32` BLOBs inside the existing SQLite files (`fact_embeddings` and `note_embeddings`, migration `0002_semantic_and_structure.sql`), fused into RRF alongside BM25, trigram, Indonesian root expansion and aliases, scrubbed on `forget`, and computed before any write lock is taken. An embedding failure of any kind falls back to pure FTS5.
- **Exact-repeat detection (`dedup=true` default on `remember`)**: a text that equals a valid stored fact of the same tier and category after ignoring case, spacing and trailing punctuation, with the same entities, refreshes `review_after`, `last_used` and metadata on that fact instead of creating a second row. A text that is only close in meaning is always saved and reported as similar: on the measured model a changed value ("Rp 15.000" to "Rp 18.000") scores higher than a paraphrase, so merging on similarity would drop the updates a memory exists to keep. Pass `dedup=false` to force a separate row.
- **Time-travel queries (`recall(..., as_of="YYYY-MM-DD")`)**: query facts that were valid at a specific historical point in time (returns facts superseded after `as_of`, excludes facts created after `as_of`, and does not mutate `use_count`).
- **Cognitive memory categories & pinning**: `remember` accepts `category` (`fact` | `rule` | `procedure` | `preference`) and `pinned=true`; `brief` prioritizes pinned facts and rules/procedures ahead of general logs, `recall` supports filtering by `category`, and CLI adds `ingatan pin <id>` / `ingatan unpin <id>`.
- **Project-scoped alias glossary (`aliases` table & `ingatan alias`)**: register local abbreviations or synonyms (`ingatan alias add LP "landing page"`) for automatic bidirectional query expansion during `recall`.
- **Lightweight relation edges (`edges` table & `ingatan link`/`unlink`)**: link complementary facts (`related_to`, `part_of`) via `remember(..., related_to=[...])` or CLI `ingatan link <src> <dst>`. Linked pairs suppress false-positive `possible conflict` warnings, resolve existing open conflicts between them, and surface 1-hop related facts in `recall` (`include_related=true` by default).
- **Global home configuration (`~/.ingatan/config.toml`)**: shared defaults (`default_agent`, `require_approval`, `[brief].token_budget`, `[embeddings]`, `allowed_businesses`) inherited by CLI, stdio MCP, and HTTP mode (`TokenStore.lookup`).
- **Opt-in multi-business MCP server mode**: set `INGATAN_BUSINESSES` (comma-separated) or `allowed_businesses = [...]` to serve multiple allowlisted businesses from a single MCP process (7 tools total, per-call `business` validated against the allowlist, still strictly isolated with zero cross-business search). Single-business mode remains unchanged with no `business` parameter in tool schemas.
- **Per-call `check_conflicts=false` on `remember`** for append-only daily logs and periodic snapshots.
- **Preserved original dates on `remember`**: accepts `source.date` (`YYYY-MM-DD`) and optional `valid_from` instead of always overwriting with today's date.
- **CLI upgrades**:
  - `--business` / `-b` flag on all CLI commands (and root `ingatan --business ...`) so you no longer need to `cd` into per-business folders.
  - `ingatan proposals approve --all` and multi-ID support with `[i/n]` progress output.
  - `ingatan conflicts list` and `ingatan conflicts scan [--dry-run]` to inspect or retroactively detect conflicts across existing facts.
  - `ingatan import <file.jsonl|json>` for bulk migration with original dates, auto-keywords, and optional `--scan-conflicts`.
  - `ingatan move <fact_id> --to <business>` to transfer misplaced facts cleanly between business databases.
- **Real-incident eval scenarios**: added 3 anonymized incident scenarios under `evals/scenarios/incidents/`, plus scenarios for a changed value, off-topic questions and a reworded replacement (46 scenarios in total: 45 pass and 1 is skipped without a model, 46 pass with one; 100% `recall@5`, 0% stale rate and 0% leak rate in both modes), and comprehensive regression tests in `tests/test_usage_improvements.py`.
- **Evals with a model**: `python -m evals --embeddings local` runs every scenario with the local model switched on and writes `evals/reports/latest-semantic.md`; `expect_none` asserts that a query returns nothing; a scenario with `needs = "embeddings"` is skipped without a model.
- **Measurement scripts**: `scripts/measure_embed_ram.py` (memory of the local model, step by step), `scripts/calibrate_embeddings.py` (score distributions behind the cut-offs) and `scripts/bench_scale.py` (`remember` and `recall` time against store size); `scripts/measure_ram.py` now records the embedding mode.

### Fixed
- **Stale/dangling conflicts on closed or expired facts**: `_in_open_conflict` now requires the partner fact to satisfy `is_valid_sql()`, so expired or superseded facts no longer leave active facts stuck in `possible conflict`.
- **`proposals.approve` conflict lifecycle**: approving a proposal now re-evaluates `similar_facts` against the live store (catching conflicts across batch-queued proposals), resolves open conflicts on a superseded target, and updates `ingatan conflicts` audit reporting accordingly.
- **Superseding a shared fact with an already-valid shared fact**: in `require_approval=true` mode, `supersede(old_business, existing_valid_business)` now queues a retire-only proposal (with full `audit.undo` support) instead of failing and forcing duplicate fact creation.
- **Cross-DB transaction atomicity in `confirm`**: wraps `ctx.business` and `conn` transactions together when confirming global facts.
- **`brief` no longer depends on random fact ids**: facts that tie on use, kind and date were ordered by their id, so which of them survived a tight `token_budget` differed between two stores holding the same facts (and the eval report's brief size changed from run to run). Ties are now settled by insertion order, newest first.
- **Markdown ingest directory filtering**: `ingest_path` now skips hidden and vendor directories (`.git`, `.venv`, `node_modules`, `__pycache__`) when recursing a folder.

---

## [0.1.0] - 2026-11-11

### Added
- Initial Ingatan MVP: local-first SQLite + FTS5 (BM25 + trigram + Indonesian affix-stripped root expansion + RRF) shared memory server over MCP stdio (`brief`, `recall`, `remember`, `supersede`, `confirm`, `forget`, `history`).
- Three-tier isolation (`global`, `business`, `agent`), per-fact `review_after` staleness tracking, secret redaction (`[redacted]`), content-scrubbing `forget` down to SQLite/WAL bytes, append-only audit log with `diff` and `undo`, and Markdown note ingestion.
- Claude Code hooks and Hermes Agent memory-provider plugin for episode capture and brief injection.
- HTTP mode (`ingatan serve --http`) with per-scope SHA-256 hashed bearer tokens (`ingatan token add/list/revoke`) and `SECURITY.md`.
- CLI tooling (`init`, `doctor`, `log`, `diff`, `undo`, `proposals`, `forget`, `ingest`, `conflicts`) and offline Indonesian eval harness (40 pattern scenarios).
