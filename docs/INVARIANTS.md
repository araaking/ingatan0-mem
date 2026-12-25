# Ingatan Invariants

Each section below maps an invariant from [AGENTS.md](../AGENTS.md) to the tests and eval
scenarios that guard it, plus known gaps. [tests/test_invariants_page.py](../tests/test_invariants_page.py)
parses this document and fails if any referenced test file, test function, or eval scenario is
removed or renamed.

## 1. Strict Scope Isolation

**Invariant.** One SQLite file per business (`<business>.db`) plus `global.db`; never search
across businesses. Single-business MCP servers expose no `business` or `agent` field on any
tool schema; opt-in multi-business servers validate `business` against an explicit allowlist.
Another agent's private (`agent`-tier) facts, episodes, and consolidation items are invisible.

**Guarded by.**
- `tests/facts/test_isolation.py`
- `tests/scope/test_scope.py`
- `tests/scope/test_audit3_project_choice.py`
- `tests/mcp/test_server.py`
- `tests/mcp/test_http.py`
- `tests/facts/test_slots.py::test_slot_isolation_across_tiers_and_agents`
- `tests/facts/test_consolidate.py::test_budget_limits_work_list_and_agents_are_strictly_isolated`
- `tests/audit/test_pass_scope.py::test_pass_log_and_undo_stay_inside_their_business`
- `tests/search/test_assemble.py::test_http_sessions_do_not_share_recall_ledger`
- `evals/scenarios/leak-agent-04-konsolidasi-privat.json`

**Known gaps.**
- Cross-host reverse-proxy header spoofing depends on the operator binding HTTP mode to loopback
  or authenticating upstream (documented in [HTTP_MODE.md](HTTP_MODE.md)).

## 2. Write-Then-Undo Default & Opt-In Approval Queue

**Invariant.** `require_approval` defaults to `False` (`remember` and `supersede` apply
immediately, logged to an append-only audit log and reversible via `ingatan undo`). Enabling
`require_approval = true` queues business/global mutations as proposals. `forget` on `business`
and `global` tiers is always CLI-only (`by_user=True`).

**Guarded by.**
- `tests/facts/test_write_paths_are_logged.py`
- `tests/audit/test_audit.py`
- `tests/audit/test_undo.py`
- `tests/audit/test_audit3_undo_order.py`
- `tests/audit/test_audit3c_ord.py`
- `tests/audit/test_undo_out_of_order.py`
- `tests/test_stateful_undo.py`
- `tests/proposals/test_proposals.py`
- `tests/facts/test_derived_from.py`
- `tests/facts/test_feedback.py::test_misleading_ratings_mark_check_first_appear_in_review_and_undo_reverses`
- `tests/facts/test_consolidate.py::test_work_list_items_derived_from_enforcement_and_undo_pass`
- `tests/audit/test_pass_scope.py::test_undo_pass_stops_with_a_report_and_can_be_resumed`
- `tests/audit/test_pass_scope.py::test_undo_pass_skips_proposals_and_reports_them`
- `tests/mcp/test_read_only.py`

**Known gaps.**
- Multi-process concurrent `undo` on interleaved cross-file (`business.db` + `global.db`) chains
  is tested serially; lock contention under simultaneous `undo` calls relies on SQLite
  `BEGIN IMMEDIATE` + `busy_timeout`.

## 3. Byte-Level `forget` Guarantee

**Invariant.** Forgetting a fact (or note) removes all content bytes from disk (`PRAGMA
secure_delete = ON`, FTS5 `secure-delete`, `optimize`, `PRAGMA wal_checkpoint(TRUNCATE)`),
including `fact_dates`, `fact_feedback`, `fact_embeddings`, `embed_queue`, audit payloads,
same-text proposals, and episodes. Consolidation passes (`passes`) keep only hashes, fact ids,
counts and seq numbers, so no entity or slot name remains there; the log entry of a pin-cap
note holds only numbers, never the text of other facts. The guarantee holds once `forget`
reports success. While another process still reads an older snapshot the write-ahead log
cannot be emptied: after a few seconds `forget` says the scrub is pending, and the next
forget, server start or `ingatan` command completes it. The same marker is written before the
delete commits, so a process killed right after the commit leaves the scrub to be completed
too. Each database file commits on its own: a process killed in a `forget` of a `global` fact
can leave the business file cleaned and the fact still there, and running `forget` again
finishes it.

**Guarded by.**
- `tests/facts/test_forget.py`
- `tests/crash/test_kill_forget_undo.py`
- `tests/facts/test_audit3_forget.py`
- `tests/cli/test_audit3b_forget_same_text.py`
- `tests/facts/test_forget_episode.py`
- `tests/facts/test_feedback.py::test_forget_removes_feedback_rows_and_global_single_agent_cannot_promote`
- `tests/facts/test_consolidate_pass_fixes.py::test_forget_leaves_no_entity_or_slot_name_in_passes`
- `tests/facts/test_pin_cap_approve.py::test_pin_cap_note_keeps_no_fact_text_in_the_log_after_forget`
- `tests/test_stateful_forget.py::test_stateful_forget_leaves_zero_bytes_and_preserves_invariants`
- `tests/db/test_perf_pragmas_and_indexes.py::test_migration_0026_creates_indexes_and_is_idempotent`
- `tests/db/test_perf_pragmas_and_indexes.py::test_optimize_fts_indexes_merges_skips_read_only_and_fails_open`
- `tests/db/test_perf_pragmas_and_indexes.py::test_byte_level_forget_remains_intact_with_perf_pragmas_and_fts_merge`
- `tests/facts/test_delete_fence.py`
- `tests/ingest/test_ingest.py`
- `tests/benchmarks/test_epistemic_suite.py`
- `tests/db/test_health.py::test_forget_with_a_reader_returns_soon_and_scrubs_later`
- `tests/test_file_stamps.py::test_forget_leaves_no_byte_of_the_stamp`

**Known gaps.**
- Physical SSD wear-leveling / filesystem journaling beneath SQLite is outside application
  control (documented in [SECURITY.md](../SECURITY.md)).
- Free-text copies that an agent paraphrased into a separate `derived_from` fact are flagged as
  `check first` and returned in `ForgetResult.derived_facts` rather than silently deleted unless
  the user runs `ingatan forget --cascade`.

## 4. Optional Semantic Search & Offline-First Core

**Invariant.** Default embedding provider is `none`. Neither `numpy`, `onnxruntime`, nor
`sentencepiece` is imported at module import time. The server never downloads a model, never
computes embeddings inside a write transaction, and degrades cleanly to the FTS5 word index
when a remote or shared model is unreachable.

**Guarded by.**
- `tests/test_packaging.py`
- `tests/search/test_local_embed.py`
- `tests/search/test_shared.py`
- `tests/search/test_shared_spawn.py`
- `tests/search/test_int8_vectors.py`
- `tests/search/test_chunk_pooling.py`
- `tests/search/test_static_vec.py::test_static_vec_import_does_not_load_optional_packages`
- `tests/search/test_rotsq.py::test_rotsq_import_does_not_load_optional_packages`
- `tests/search/test_rerank.py::test_rerank_import_does_not_load_optional_packages`
- `tests/search/test_embed_matrix_cache.py::test_matrix_cache_never_leaks_invisible_expired_retracted_or_superseded`
- `tests/search/test_embed_matrix_cache.py::test_matrix_cache_cross_business_isolation_and_invalidation`
- `tests/test_wave1_3_integration.py::test_drop_and_clear_caches_flush_embed_matrix_and_targeted_df`
- `tests/facts/test_backfill.py`
- `tests/facts/test_audit3b_failed_embedding_queue.py`
- `tests/evals/test_run.py::test_a_scenario_that_needs_embeddings_is_skipped_without_a_model`
- `tests/search/test_real_model.py`

**Known gaps.**
- `tests/search/test_real_model.py` requires a downloaded ONNX model on disk (`INGATAN_TEST_MODEL_DIR`)
  and is skipped in offline CI environments.

## 5. No Bare Similarity Constants & No Silent Merging

**Invariant.** Cosine cut-offs live in a calibrated `SimilarityProfile` (`src/ingatan/search/embed.py`).
Two facts are never merged automatically because they look similar (nor because they share a slot
key); conflicts are surfaced for explicit `supersede` or `confirm`.

**Guarded by.**
- `tests/search/test_semantic_profiles.py`
- `tests/search/test_static_vec.py::test_static_profile_is_shared_and_uncalibrated_strict_none`
- `tests/search/test_phase2_retrieval.py`
- `tests/search/test_audit3_lexical_conflict.py`
- `tests/search/test_conflict_order.py`
- `tests/search/test_entity_bridge.py`
- `tests/search/test_mmr_diversity.py`
- `tests/search/test_vocab_idf.py`
- `tests/search/test_entity_drift.py::test_honorific_drift_hints_without_rewriting`
- `tests/facts/test_slots.py::test_same_slot_surfaces_first_opens_conflict_and_never_auto_closes`
- `tests/evals/test_tasks_v2.py`
- `evals/scenarios/conflict-08-ejaan-entitas-berbeda.json`
- `evals/scenarios/conflict-09-slot-tiga-nilai.json`
- `evals/scenarios/conflict-10-konsolidasi-bersihkan-toko.json`

**Known gaps.**
- Lexical string heuristics (`ENTITY_DRIFT_JACCARD`, `LEXICAL_MIN_OVERLAP_RATIO`) are calibrated
  on synthetic Indonesian/English corpora; new language families may need additional unit tables.

## 6. Module Layering

**Invariant.** Modules may import only from earlier modules in:
`timeutil -> errors -> db -> redact -> scope -> tokens -> audit -> search -> facts -> proposals -> episodes -> brief -> ingest -> extract -> mcp -> cli -> integrations`.

**Guarded by.**
- `tests/test_invariants_page.py::test_module_layering_has_no_upward_imports`

**Known gaps.**
- Dynamic imports via `importlib.import_module` inside function bodies are not checked by the
  static AST import scanner (currently only `evals/` uses dynamic imports).

## 7. Private Blocks, Read-Only Mode & Default MCP Schema Budget

**Invariant.** `<private>...</private>` and `<ingatan-context>...</ingatan-context>` blocks are
stripped before persistence; read-only servers and tokens leave the data folder byte-for-byte
unchanged; optional MCP tools (`rate`, `consolidate`, `consolidate_done`) are not registered
by default so the default tool schema stays within its size budget.

**Guarded by.**
- `tests/redact/test_tags.py`
- `tests/mcp/test_read_only.py::test_hidden_tools_equal_writes_and_match_annotations`
- `tests/mcp/test_read_only.py::test_read_only_session_leaves_data_folder_byte_for_byte_unchanged`
- `tests/mcp/test_read_only.py::test_default_tool_schema_size_is_within_budget`
- `tests/mcp/test_read_only.py::test_env_read_only_makes_http_read_only_for_an_ordinary_token`
- `tests/mcp/test_read_only.py::test_env_read_only_zero_overrides_home_config_but_not_a_read_only_token`
- `tests/facts/test_feedback.py::test_mcp_rate_tool_registered_only_when_feedback_enabled`
- `tests/facts/test_consolidate.py::test_mcp_consolidate_tools_opt_in_and_cli_log_undo_pass`
- `tests/integrations/test_hook_inject_recall.py::test_user_prompt_injects_hits_skips_short_brief_and_repeats_and_prevents_tag_escape`
- `tests/integrations/test_multi_harness.py`
- `tests/cli/test_setup.py`
- `tests/cli/test_studio_cli.py`
- `tests/ingest/test_dialogue_chunking.py`

**Known gaps.**
- Hook latency on Windows (process startup + SQLite open) is measured manually during real
  sessions rather than gated in unit tests.

## 8. Borrowed-DB Opening & Fail-Open Hook Deadlines

**Invariant.** Short-lived hook processes open databases with `borrowed=True`: brand-new empty
files (`PRAGMA user_version == 0`) migrate normally, existing databases at
`1 <= user_version < LATEST_VERSION` stay at their current `user_version` without running
migrations or backfills ahead of a running MCP server, and databases newer than the running code
(`user_version > LATEST_VERSION`) raise `SchemaError`, which hooks log to `capture-errors.log`
and handle fail-open (returning `0` with `noop` output). Hook execution runs under a
cross-platform wall-clock deadline (`[hooks] deadline_ms` / `INGATAN_HOOK_DEADLINE_MS`, default
`1800` ms, clamped to `[100, 10000]`) that exits `0` with zero bytes written to stdout and logs
one `hook-timeout` breadcrumb before stdout is ever flushed.

**Guarded by.**
- `tests/integrations/test_hook_deadline_and_borrowed_db.py`
- `tests/cli/test_hook_fastpath.py::test_hook_fastpath_runs_in_subprocess_without_importing_typer`

**Known gaps.**
- POSIX main-thread deadlines use `SIGALRM` + `setitimer`; non-main threads and Windows fall back
  to a daemon `threading.Timer`, which cannot interrupt a blocked C-level syscall.

## 9. Trusted Config Boundaries, Reranker Guards, Read-Only Lessons & ACT-R Brief Budget

**Invariant.** Project `.ingatan.toml` files cannot enable `[embeddings] provider = "static"`,
set `static_table`, change any reranker setting (`reranker`, `reranker_model`,
`reranker_model_dir`, `reranker_multilingual`, `reranker_timeout_ms`), or override
`[recall] touch_throttle_seconds` (capped to `[0.0, 3600.0]`); the embedding/reranker
keys are trusted-only from `<INGATAN_HOME>/config.toml` or environment variables, and
`touch_throttle_seconds` is read only from `<INGATAN_HOME>/config.toml`. Local cross-encoder reranking
reads `reranker_model_dir` (never `model_dir`), rejects path traversal/escaping symlinks,
accepts only `(1,)`, `(1, 1)`, or `(1, 2)` output shapes, and fails open outside SQLite
transactions. `ingatan lessons` runs with `read_only=True` (zero DB writes) and obeys strict
visibility over facts, conflicts, feedback, and retractions. Opt-in `[brief] actr_alpha`
(capped to `[0.0, 10.0]`, default `0.0`) re-ranks only overflowing regular facts while
preserving pinned, `rule`, and `procedure` priority and the brief character budget.

**Guarded by.**
- `tests/search/test_rerank.py::test_cross_encoder_output_shape_rejects_embedding_shapes`
- `tests/search/test_rerank.py::test_local_onnx_reranker_fails_open_on_embedding_shape_output`
- `tests/test_wave1_3_integration.py::test_static_provider_and_wave3_config_validation`
- `tests/test_wave1_3_integration.py::test_recall_reranker_wiring_fail_open_and_transaction_guard`
- `tests/facts/test_lessons_and_feedback_signals.py::test_lessons_strict_scope_isolation_and_read_only`
- `tests/test_wave1_3_integration.py::test_lessons_cli_is_read_only_and_strictly_isolated`
- `tests/brief/test_actr.py::test_select_by_actr_alpha_zero_matches_pure_recency`
- `tests/brief/test_actr.py::test_select_by_actr_preserves_recency_head_and_promotes_reinforced_tail`
- `tests/test_wave1_3_integration.py::test_focus_helper_and_actr_brief_opt_in`
- `tests/test_wave1_3_integration.py::test_has_superseded_uses_facts_live_superseded_and_pre_0026_fallback`

**Known gaps.**
- In `ingatan lessons`, the `recall_misses` table has no `agent` column, so **Known dead ends**
  are business-shared across agents of the same business (only redacted, stopword-stripped
  content words are stored when `[stats] record_misses = true`).
- `STATIC_PROFILE` in `src/ingatan/search/static_vec.py` is uncalibrated
  (`conflict_strict = None`) until measured with `scripts/calibrate_embeddings.py`.
- Read-write WAL connections use `PRAGMA synchronous = NORMAL` (process-crash safe, while a
  power cut or OS crash can roll back every commit since the last WAL sync, not only the newest
  one; `forget` runs `PRAGMA wal_checkpoint(TRUNCATE)` explicitly).

## 10. A Damaged or Lost Memory Is Never Hidden or Replaced

**Invariant.** A database that was initialised once and is now missing or empty raises
`StoreDamagedError`; it is not recreated as an empty memory. Damage is recorded in
`<INGATAN_HOME>/damaged.json`, the MCP server stays up and says that nothing is being saved,
and `ingatan repair` copies only live rows, so deleted facts do not come back. `repair` and
`restore` hold `store.lock` exclusively and refuse while another process uses the store.
Database files are never opened or read by other means in a process that may hold a connection
to them. A file that is moved or replaced while a server has it open, or whose `-wal` is deleted,
is noticed before the next tool call and before every commit: nothing is read from or saved to a
file that is no longer the memory.

**Guarded by.**
- `tests/cli/test_repair.py::test_a_lost_database_is_not_replaced_by_an_empty_one`
- `tests/cli/test_repair.py::test_table_damage_is_salvaged_and_deleted_rows_stay_deleted`
- `tests/cli/test_repair.py::test_repair_and_restore_refuse_while_another_process_uses_the_store`
- `tests/mcp/test_damaged_server.py::test_serve_on_a_damaged_store_answers_and_recovers`
- `tests/concurrency/test_reopen_keeps_locks.py`
- `tests/db/test_replaced_store.py`
- `tests/mcp/test_replaced_store_server.py`

**Known gaps.**
- On a file system without advisory locks the store is not locked at all.
- A copy written over the same file (`cp backup.db tokoku.db`) keeps its inode and cannot be told
  from SQLite's own writes. `ingatan restore` is the safe way to put a copy back.
- When a `-wal` was deleted and another process has already started a new one, the commits of one
  of the two logs are lost.
- A server started by an Ingatan older than the store lock is noticed only on Linux (through
  `/proc`).
