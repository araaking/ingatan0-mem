# Audit Remediation & Improvement Plan

**Status:** Completed (2026-12-05) — all four phases implemented and verified.

> **For agentic workers:** Implement this plan phase-by-phase (or task-by-task within a phase where files do not overlap). Steps use checkbox (`- [ ]`) syntax for tracking. Confirm the open design decisions in [Decisions for the maintainer](#decisions-for-the-maintainer) before starting any task marked **Gate**.

**Goal:** Resolve all correctness bugs (`B1`–`B5`), security & HTTP reliability gaps (`S1`–`S4`), structural/performance cleanups (`R1`–`R7`), and scoped feature additions (`F1`–`F4`) identified in [AUDIT.md](AUDIT.md).

**Architecture:** Four phases ordered by risk: correctness bugs first, then SSRF/timeout/lifecycle hardening, then refactoring and query performance, and finally opt-in user-facing features. Every task preserves the offline FTS5 core, single-business database isolation, and byte-level `forget` guarantees.

**Tech Stack:** Python 3.10+, stdlib `sqlite3` (FTS5), `urllib`, `ipaddress`, `typer`, `mcp`, `pydantic`, `uvicorn`, `pytest`, `ruff`, `pyright`, `uv`; optional `numpy`, `onnxruntime`, `sentencepiece`. No new runtime dependency is introduced.

**Spec:** [docs/AUDIT.md](AUDIT.md) (1:1 mapping by finding ID), bound by [AGENTS.md](../AGENTS.md).

---

## Global Constraints

- **Public open-source hygiene:** Use only generic placeholders (`tokoku`, `toko-a`, `toko-b`, `Budi`, `sync_report.py`) in code, tests, docs, and `CHANGELOG.md`. Tests must never touch real `~/.ingatan` (always rely on the isolated `INGATAN_HOME` fixture in `tests/conftest.py`).
- **Module layering:** A module imports only from modules earlier in:
  `timeutil -> errors -> db -> redact -> scope -> tokens -> audit -> search -> facts -> proposals -> episodes -> brief -> ingest -> extract -> mcp -> cli -> integrations`
  Keep `mcp/` and `cli/` thin; business logic stays in lower modules.
- **Strict scope isolation:** One SQLite file per business (`<business>.db`) plus `global.db`. Never query across businesses; never expose `business` or `agent` in single-business MCP schemas (`build_server`).
- **Byte-level `forget`:** Keep `PRAGMA secure_delete = ON`, FTS5 `secure-delete`, `optimize`, and `PRAGMA wal_checkpoint(TRUNCATE)` intact.
- **Optional embeddings & no model calls in write transactions:** Never import `numpy`, `onnxruntime`, or `sentencepiece` at module import time; never call an embedding model inside `db.transaction(...)`; never introduce bare similarity constants outside `SimilarityProfile` (`src/ingatan/search/embed.py`).
- **Python 3.10+ compatibility:** Every `.py` file begins with `from __future__ import annotations`.

**CHECK** (verification suite at the end of every task; include `python -m evals` whenever `search/`, `facts/create.py`, `facts/retract.py`, or ranking/conflict logic changes):

```bash
uv run python -m pytest -q
uv run ruff check .
uv run ruff format --check .
uv run python -m pyright
uv run python -m evals          # required for B2, B3, B4, R3, R4, F1 (and verify evals/reports/latest.md)
```

Each user-visible change adds a concise entry under `## [Unreleased]` in `CHANGELOG.md` using Keep a Changelog categories (`Added`, `Changed`, `Fixed`).

---

## Order and Dependencies

| Phase | Findings | Depends on | Gate |
|---|---|---|---|
| **Phase 1 — Critical Correctness & Bug Fixes** | `B1`–`B5` | nothing | `D-B3` (before `B3`), `D-B4` (before `B4`) |
| **Phase 2 — Security Hardening & HTTP Reliability** | `S1`–`S4` | nothing (`S2` builds cleanly on `S1`'s `scope` helper) | none |
| **Phase 3 — Refactoring, Performance & Cleanup** | `R1`–`R7` | `R1` before `F2`; `B1` before `R6` (extract split); `B3` before `R4` (entity merge) | none |
| **Phase 4 — New Features** | `F1`–`F4` | `F2` after `R1`; `F3` after `R7` | `D-F2` (before `F2`), `D-F3` (before `F3`), `D-F4` (before `F4`) |

---

## Decisions for the Maintainer

Confirm the recommended choices before implementing gated tasks (`B3`, `B4`, `F2`, `F3`, `F4`):

| ID | Finding | Question | Options & Trade-offs | Recommendation |
|---|---|---|---|---|
| `D-B3` | `B3` | Should `state="retracted"` tombstones in `_find_duplicate` ignore `entities`, and what should `state="open"` do? | **Option A:** `retracted` matches on `text_key` + normalized text + `tier` + `category` + visibility *regardless of `entities`* (requires updating `docs/RETRACTION.md` and `tests/facts/test_retract.py` line 141); `open` keeps exact `row_ents == ent_set` (avoiding false dedup of short generic facts across entities) and removes dead `merged_ent` in `_refresh_duplicate`.<br>**Option B:** `retracted` matches when `ent_set <= row_ents` or `not ent_set` (catches omitted entities, still misses extra entities).<br>**Option C:** Keep `row_ents == ent_set` everywhere and delete dead `merged_ent`. | **Option A.** Entity tags are indexing metadata, not truth conditions; an extracted fact with omitted or extra entity tags must not resurrect a retracted statement. |
| `D-B4` | `B4` | How should `remember` handle the concurrency window between `similar_facts` and `create_fact`? | **Option A:** Under the write lock in `remember`, run a fast delta conflict scan on rows with `seq > snapshot_max_seq` using lexical overlap plus already-computed `new_vec` against stored `fact_embeddings` (zero model calls).<br>**Option B:** Document the TOCTOU window and rely on `ingatan conflicts scan`. | **Option A.** Closes the multi-agent HTTP race without violating the no-embedding-in-transaction invariant. |
| `D-B1` | `B1` | Should `ExtractReport` count retracted items under `known` or a new `withdrawn: int = 0` field? | **Option A:** Add `withdrawn: int = 0` (defaulting to `0`) and surface it in `ingatan extract` output.<br>**Option B:** Increment `known += 1` without changing `ExtractReport`. | **Option A** (mirrors `ingatan import`'s distinct `withdrawn` counter while keeping positional fields unchanged). |
| `D-F2` | `F2` | Should `part_of` be added to MCP `remember` with the same `list[str] \| None` shape as `related_to`, while keeping `source`, `valid_from`, `as_proposal`, and proposal review CLI-only? | **Option A:** Add `part_of` alongside `related_to` in both `build_server` and `build_multi_server`; document OQ-9 rationale explicitly.<br>**Option B:** Keep `part_of` CLI/extract-only. | **Option A.** Lets MCP agents structure part-whole facts directly while preserving OQ-9 trust boundaries. |
| `D-F3` | `F3` | Should `gc` be a subcommand (`ingatan gc`) or a flag (`ingatan doctor --fix`)? | **Option A:** `ingatan doctor --deep` for read-only diagnostics + `ingatan gc [--dry-run] [--yes]` for safe orphan `edges`/`conflicts` cleanup.<br>**Option B:** `ingatan doctor --deep --fix`. | **Option A.** Keeps `doctor` strictly read-only (`test_doctor_does_not_create_files_or_migrate`) and makes mutations explicit. |
| `D-F4` | `F4` | Default export visibility and tombstone round-trip on `import`? | **Option A:** `ingatan export` defaults to caller-visible facts (`agent` + `business` + `global`, filterable by `--tier`/`--category`/`--entity`) and includes retracted tombstones by default (`--include-retracted/--no-include-retracted`); `ingatan import` gains opt-in `--import-retracted` to restore tombstones.<br>**Option B:** Export `business` tier only by default and omit tombstones. | **Option A.** Produces a portable snapshot that preserves retraction protection across environments without leaking other agents' private facts. |

---

## Phase 1 — Critical Correctness & Bug Fixes (`B1`–`B5`)

### Task 1.1 (`B1`): Handle retracted `RememberResult`, `dry_run` tombstones, and `seen.add(key)` ordering in `extract_pending`

**Audit Finding:** `B1`

**What is wrong today (`src/ingatan/extract/__init__.py` lines 376–423):**
1. When `facts.remember(...)` hits a retracted tombstone, it returns `RememberResult(fact_id=None, proposal_id=None, ...)` without raising `IngatanError`. Lines 416–419 unconditionally increment `kept`, `proposed`, `linked`, and append `clean` to `texts`.
2. `_is_stored(ctx, key)` (lines 143–154) only checks `is_valid_sql()`, so in `dry_run=True` mode (where `facts.remember` is skipped at line 395), retracted statements are counted as `proposed` and listed in `ExtractReport.texts`.
3. `seen.add(key)` runs at line 392 *before* `facts.remember(...)` (lines 397–412). If `facts.remember(...)` raises `IngatanError` (caught at line 413), the key stays poisoned in `seen` for the rest of the pass.

**Files:**
- Modify: `src/ingatan/extract/__init__.py` (`ExtractReport`, `extract_pending` / `read_one`)
- Modify: `src/ingatan/cli/commands.py` (`extract` command summary line if `withdrawn` field is added)
- Test: `tests/extract/test_extract.py`

**Concrete steps:**
- [x] **Step 1: Add `withdrawn: int = 0` to `ExtractReport`** (if adopting `D-B1` Option A; default `0` at the end of the dataclass preserves positional compatibility) and update its docstring.
- [x] **Step 2: Write failing tests in `tests/extract/test_extract.py`:**
  - `test_retracted_fact_is_not_counted_as_proposed`: save and retract a `business`-tier fact, run `extract_pending` with a fake model returning that exact statement (and a `relations` entry referencing a known fact). Assert `report.proposed == 0`, `report.relations == 0`, `report.texts == ()`, `report.withdrawn == 1`, `proposals.pending(ctx) == []`, and the episode is marked `processed`.
  - `test_dry_run_skips_retracted_statement`: same setup with `dry_run=True`; assert `report.proposed == 0`, `report.texts == ()`, `report.withdrawn == 1`.
  - `test_failed_remember_does_not_poison_seen_keys`: monkeypatch `facts.remember` to raise `IngatanError` on its first call and succeed on its second call for an identical item in the same or subsequent episode; assert the second call succeeds (`report.proposed == 1`, `report.rejected == 1`).
- [x] **Step 3: Fix `read_one` in `src/ingatan/extract/__init__.py`:**
  - After `if key in seen or _is_stored(ctx, key): known += 1; continue`, check:
    ```python
    ents = _strings(item.get("entities"))
    if facts.withdrawn_statement(ctx, clean, tier="business", entities=ents) is not None:
        withdrawn += 1
        continue
    ```
    (Note: `facts.withdrawn_statement` is re-exported from `facts.create.withdrawn_statement` in `src/ingatan/facts/__init__.py`; importing `facts` respects `facts -> ... -> extract`. Do **not** call `seen.add(key)` on retracted skips: `withdrawn_statement` is an indexed O(1) `text_key` lookup, so leaving `key` out of `seen` ensures repeated mentions of a retracted sentence across two episodes are both counted consistently under `withdrawn` rather than 1 `withdrawn` + 1 `known`, and stays safe even if `D-B3` Option C is chosen.)
  - Keep the `if kept >= MAX_FACTS_PER_EPISODE:` check before writing, and **remove** `seen.add(key)` before `if not dry_run:`.
  - In the `not dry_run` branch, capture `res = facts.remember(...)`:
    - If `res.proposal_id is None` (e.g., a concurrent retraction landed under the lock): increment `withdrawn += 1`, and `continue` without calling `seen.add(key)` or incrementing `kept`, `proposed`, `linked`, or `texts`.
    - Otherwise (remember succeeded): `seen.add(key)`, `kept += 1`, `proposed += 1`, `linked += len(item_links)`, `texts.append(clean)`.
  - In the `dry_run` branch: `seen.add(key)`, `kept += 1`, `proposed += 1`, `linked += len(item_links)`, `texts.append(clean)`.
- [x] **Step 4: Update `extract` CLI output in `src/ingatan/cli/commands.py`** (around lines 948–1020) to mention `{report.withdrawn} retracted before (skipped)` when `report.withdrawn > 0`.
- [x] **Step 5: Run CHECK, update `CHANGELOG.md` (`Fixed`), commit.**

**Acceptance criteria:** Retracted facts never appear as proposed or dry-run candidates, never increment `proposed` or `relations`, and a transient `IngatanError` in `facts.remember` never poisons `seen` for later items.

---

### Task 1.2 (`B2`): Run `_newer_of_a_pair_first` before `[:limit]` truncation in `search.recall`

**Audit Finding:** `B2`

**What is wrong today (`src/ingatan/search/core.py` lines 890–892):**
```python
ordered = sorted(pool, key=lambda i: (-round(scores[i], 12), -recency[i], i))[:limit]
if doubted:
    ordered = _newer_of_a_pair_first(ctx, ordered, pool, doubted)
```
When `limit=1` (or when the older conflict fact ranks inside `[:limit]` and the newer fact sits just past `limit`, e.g. rank 5 vs rank 6 with `limit=5`), `[:limit]` drops the newer fact before `_newer_of_a_pair_first` can promote it.

**Files:**
- Modify: `src/ingatan/search/core.py` (lines 890–893)
- Test: `tests/search/test_conflict_order.py`

**Concrete steps:**
- [x] **Step 1: Write failing regression tests in `tests/search/test_conflict_order.py`:**
  - `test_the_newer_fact_wins_even_at_limit_one`: using `_pair(ctx, insert_fact)` and `_conflict(ctx, old, new)`, assert `[h.id for h in search.recall(ctx, "ongkir surabaya", limit=1, touch=False).facts] == [new]`.
  - `test_the_newer_fact_just_beyond_limit_five_is_promoted`: insert 4 higher-scoring facts (matching `"ongkir surabaya"` in both `text` and `entities` / `keywords`), plus `old` (rank 5) and `new` (rank 6) with `_conflict(ctx, old, new)`. Assert `hits = search.recall(ctx, "ongkir surabaya", limit=5, touch=False).facts` contains `new` and not `old` (or `new` ahead of `old` within the 5 results).
- [x] **Step 2: Fix `src/ingatan/search/core.py` lines 890–893 (and bound `_newer_of_a_pair_first`):**
  ```python
  ordered = sorted(pool, key=lambda i: (-round(scores[i], 12), -recency[i], i))
  if doubted:
      ordered = _newer_of_a_pair_first(ctx, ordered, pool, doubted)
  ordered = ordered[:limit]
  ```
  Because `_newer_of_a_pair_first` now runs over the full `pool` (up to ~150–250 candidates rather than `<= 50`), update its swap loop (`core.py:960-966`) to maintain a `pos: dict[str, int]` position map (or bound passes by `len(newer_older)` instead of `len(order) ** 2`) so worst-case reordering avoids `O(N^3)` `order.index(...)` overhead when many pairs exist.
- [x] **Step 3: Run full CHECK including `uv run python -m evals`** (verify `evals/reports/latest.md` remains at 100.0% recall@5 and 0.0% stale rate; check `tests/test_eval_charts.py`). Update `CHANGELOG.md` (`Fixed`), commit.

**Acceptance criteria:** At `limit=1` and `limit=5` boundaries, when both facts of an open conflict pair are in the candidate pool, the newer fact is always preferred over the older one, with no regression in `evals/`.

---

### Task 1.3 (`B3` — Gate `D-B3`): Align `_find_duplicate` semantics for `retracted` vs `open` and remove dead entity merge

**Audit Finding:** `B3`

**Codebase analysis (`src/ingatan/facts/create.py` lines 222–265 and 370–386):**
1. `_find_duplicate` currently checks `normalize_fact_text(str(row["text"])) == norm_new and row_ents == ent_set` for every `state` (`"open"`, `"retracted"`, `"superseded"`).
2. In `_refresh_duplicate` (lines 371–373), `merged_ent = clean_list([*old_ent, *entities])` is dead code for entity addition because `row_ents == ent_set` guaranteed no new entity could ever be present in `entities` (at most casing could differ).
3. In `tests/facts/test_retract.py` lines 137–156, `test_a_changed_value_other_entities_tier_or_category_is_saved` explicitly asserts that changing `entities` (from `["kopi susu"]` to `["kopi susu", "botol"]`) bypasses the tombstone and saves the retracted text, matching `docs/RETRACTION.md` lines 80 and 150. However, in real extraction (`extract_pending`) and multi-agent sessions, an agent reading the same wrong source frequently omits or adds an entity tag, letting retracted wrong statements back into memory.

**Files:**
- Modify: `src/ingatan/facts/create.py` (`_find_duplicate`, `withdrawn_statement`, `_refresh_duplicate`, `remember` docstring)
- Modify: `docs/RETRACTION.md` (if `D-B3` Option A or B is chosen — update lines 80, 150, and `Built differently` note)
- Modify / add tests: `tests/facts/test_retract.py`, `tests/facts/test_remember.py`, `tests/cli/test_import.py`

**Concrete steps (assuming `D-B3` Option A; adjust per maintainer gate answer):**
- [x] **Step 1: Confirm `D-B3` with maintainers.**
- [x] **Step 2: Update `_find_duplicate` in `src/ingatan/facts/create.py` (lines 222–265):**
  - For `state == "retracted"`: match on `text_key`, `tier`, `category`, visibility, and `normalize_fact_text(str(row["text"])) == norm_new` **without** requiring `row_ents == ent_set`.
  - Keep `row_ents == ent_set` for `state == "open"` (and `state == "superseded"` unless Option A extends there too; keeping `open` exact prevents accidentally deduplicating short generic statements such as `"Diskon 10%"` tagged to two different products).
  - Update docstrings of `_find_duplicate`, `withdrawn_statement`, and `remember` to state the exact distinction (`open` matches text + entities + tier + category; `retracted` matches text + tier + category regardless of entities).
- [x] **Step 3: Clean up dead `merged_ent` in `_refresh_duplicate` (`src/ingatan/facts/create.py` lines 370–409):**
  - Remove `old_ent`, `merged_ent`, the `entities = ?` column update, and `"entities"` from the `"confirm"` audit `before`/`after` dicts.
  - Verified backward-compatible with `src/ingatan/audit/_undo.py:432-459`: `_undo_confirm` gates restoration on `restore = [key for key in ("keywords", "entities", "pinned") if key in before]`, so omitting `"entities"` from new dedup entries preserves full `undo` support for both historical and new entries.
- [x] **Step 4: Update `docs/RETRACTION.md` and tests:**
  - Update `tests/facts/test_retract.py` line 137–156 (`test_a_changed_value_other_entities_tier_or_category_is_saved` -> remove `{"entities": ...}` from saved cases and add `test_retracted_statement_is_blocked_even_with_different_or_empty_entities`).
  - Add `tests/cli/test_import.py` case verifying `import --dry-run` counts a retracted text with different entities as `withdrawn`.
- [x] **Step 5: Run CHECK including `uv run python -m evals`, update `CHANGELOG.md`, commit.**

**Acceptance criteria:** Remembering a previously retracted statement in the same tier and category is refused regardless of entity list differences; `open` dedup preserves entity-set isolation without dead merge logic; `undo` of dedup refresh remains lossless.

---

### Task 1.4 (`B4` — Gate `D-B4`): Close the concurrency race between `similar_facts` and `create_fact`

**Audit Finding:** `B4`

**What is wrong today (`src/ingatan/facts/create.py` lines 581–669):**
`similar_facts(...)` runs before `with transaction(ctx.business), transaction(conn):` (line 641) so that `embed_text` never executes under a write lock. Between those two points, another writer can commit a conflicting fact. Under the lock (lines 645–650), `remember` re-checks `withdrawn()` and `refresh_repeat()`, so exact duplicates and retractions are caught, but a newly committed *non-identical* conflicting fact is missed.

**Files:**
- Modify: `src/ingatan/search/core.py` (add lightweight `similar_facts_after_seq(...)` helper that accepts `min_seq_by_conn` and precomputed `query_vec` and runs no model call)
- Modify: `src/ingatan/facts/create.py` (`remember`)
- Modify: `src/ingatan/proposals/__init__.py` (`approve` lines 143–180, reusing the same delta check under the lock)
- Test: `tests/facts/test_remember.py`, `tests/proposals/test_proposals.py`

**Concrete steps (assuming `D-B4` Option A):**
- [x] **Step 1: Confirm `D-B4` with maintainers.**
- [x] **Step 2: Write failing tests in `tests/facts/test_remember.py`** (mirroring the `monkeypatch.setattr(create, "similar_facts", ...)` race pattern at lines 221–243 and 654–675):
  - `test_conflicting_fact_saved_meanwhile_by_another_process_is_paired_under_lock`: Process 2 saves `"Supplier Budi kirim Selasa"` (`entities=["Budi"]`) during `similar_facts`. Process 1 saving `"Supplier Budi kirim Senin"` (`entities=["Budi"]`) commits, opens a `conflicts` row between both facts, and includes Process 2's fact in `result.similar`.
  - `test_under_lock_delta_conflict_check_never_calls_embedding_model`: with `embeddings=EmbeddingConfig(provider="local")` and `_embed_raw` asserting `not ctx.business.in_transaction and not ctx.glob.in_transaction`, simulate a concurrent write that already stored its vector in `fact_embeddings`; verify conflict detection succeeds under lock without calling `_embed_raw`.
- [x] **Step 3: Capture snapshot watermarks before `similar_facts`:**
  - In `remember` (`src/ingatan/facts/create.py`, when `not needs_approval and check_conflicts`) and in `proposals.approve` (`src/ingatan/proposals/__init__.py` lines 143–175, before `fresh_similar`), record `max_seqs = {id(c): int(c.execute("SELECT coalesce(max(seq), 0) FROM facts").fetchone()[0]) for c in ctx.connections()}`.
- [x] **Step 4: Run delta conflict check under the write lock in `remember` and `proposals.approve`:**
  - Implement a shared helper `similar_facts_after_seq(ctx, text, entities, keywords, *, min_seq_by_conn, exclude_id=None, linked_ids=(), query_vec=(), kind="volatile", limit=3)` in `src/ingatan/search/core.py` (reusing the exact filtering/scoring predicate of `similar_facts` by extracting `_score_similar_candidates(...)` so there is zero duplicated conflict logic).
  - It queries ONLY `WHERE f.seq > :min_seq AND {is_valid_sql('f')} AND {ctx.visible_sql(conn, alias='f')}` (typically 0 rows, or 1–2 rows on a real race), reads any already-stored `fact_embeddings` via `embed.fact_similarities(..., query_vec)` if `query_vec` is non-empty, and **never** calls `embed_text`.
  - In `remember` (`facts/create.py` lines 641–651): run `similar_facts_after_seq` under `with transaction(ctx.business), transaction(conn):`, merge/dedup the `list[FactHit]` by `hit.id` (preserving order and capping at `limit=3`) into `similar` before populating `new_fact["similar"]`, refreshing `note`, and returning `RememberResult`.
  - In `proposals.approve` (`proposals/__init__.py` lines 175–180): after `_claim(conn, proposal_id)` inside `with transaction(ctx.business), transaction(conn):`, run `similar_facts_after_seq` using `vector or []`, filter out `proposal.supersedes`, and merge into `merged_similar` (also filtering `extracted` `wanted_links` if a newly discovered conflict targets a model-suggested link) before `create_fact(...)`.
  - Add a companion test in `tests/proposals/test_proposals.py` verifying a concurrent `remember` during `approve`'s `similar_facts` step is still paired in `conflicts`.
- [x] **Step 5: Run CHECK including `uv run python -m evals`, update `CHANGELOG.md` (`Fixed`), commit.**

**Acceptance criteria:** Concurrent non-identical conflicting `remember` calls pair reliably in `conflicts` and `RememberResult.similar`, zero embedding model calls occur inside any SQLite transaction, and existing single-process `remember` latency is unchanged (one `SELECT max(seq)` indexed lookup).

---

### Task 1.5 (`B5`): Remove redundant `ctx.business` write lock on `remember` global-tier proposal path

**Audit Finding:** `B5`

**What is wrong today (`src/ingatan/facts/create.py` lines 671–697):**
```python
with transaction(ctx.business), transaction(conn):
    refused = withdrawn()
    ...
    proposal_id = insert_proposal(...)
    audit.write(...)
    if mark_episode and conn is ctx.business:
        _mark_episode(ctx, episode)
if mark_episode and conn is not ctx.business:
    _mark_episode(ctx, episode)
```
When `tier == "global"` and `needs_approval` is True, `conn` is `ctx.glob`, yet `transaction(ctx.business)` is still entered for the entire block even though nothing writes to `ctx.business` (except `_mark_episode` when `episode is not None`). Worse, if `withdrawn()` triggers while `conn is ctx.glob`, calling `_mark_episode` inside `withdrawn()` would nest or depend on that lock.

**Files:**
- Modify: `src/ingatan/facts/create.py` (lines 518–540 and 671–698)
- Test: `tests/facts/test_remember.py`

**Concrete steps:**
- [x] **Step 1: Write failing tests in `tests/facts/test_remember.py`:**
  - `test_global_proposal_does_not_lock_business_db`: open a second connection to the same business DB and execute `BEGIN IMMEDIATE` (holding the write lock on `business.db`). Call `facts.remember(ctx, "Aturan global baru", tier="global", as_proposal=True)` (with `episode=None`). Assert it succeeds and writes to `ctx.glob` without raising `sqlite3.OperationalError: database is locked`.
  - `test_global_proposal_retracted_marks_episode_cleanly`: retract a `global` fact, record an episode, call `facts.remember(ctx, ..., tier="global", as_proposal=True, episode=ep_id)`. Assert `proposal_id is None` and the episode is marked `processed`.
- [x] **Step 2: Refactor the proposal transaction block in `src/ingatan/facts/create.py`:**
  - Split `withdrawn()` into a pure lookup `_find_withdrawn(ctx, conn, ...)` (returning `sqlite3.Row | None`) plus `_mark_episode(ctx, episode)` called *outside* `transaction(conn)` whenever `conn is not ctx.business` (and inside `transaction(ctx.business)` when `conn is ctx.business`).
  - On the proposal branch (`needs_approval == True`):
    - Use `with contextlib.ExitStack() as stack:` — enter `stack.enter_context(transaction(ctx.business))` ONLY if `conn is ctx.business`, then enter `stack.enter_context(transaction(conn))`.
    - Check `tombstone = _find_withdrawn(...)`; if found, exit the lock cleanly (or only mark episode if `conn is ctx.business`) and call `_mark_episode(ctx, episode)` after exiting `transaction(ctx.glob)` when `conn is not ctx.business`!
    - Otherwise insert proposal + write audit log; mark episode in `ctx.business` after `transaction(ctx.glob)` exits (lines 694–697 pattern).
- [x] **Step 3: Run CHECK, update `CHANGELOG.md` (`Fixed`), commit.**

**Acceptance criteria:** Queueing a `global` proposal never acquires a write lock on `ctx.business` unless `episode` must be marked, and `_mark_episode` never nests inside a `ctx.glob`-only transaction.

---

## Phase 2 — Security Hardening & HTTP Reliability (`S1`–`S4`)

### Task 2.1 (`S1`): Unify loopback and private IP validation in `scope` (excluding `is_link_local` for HTTP SSRF guards)

**Audit Finding:** `S1`

**What is wrong today:**
Four separate host helpers exist across the codebase with inconsistent security properties:
1. `src/ingatan/scope/__init__.py` (line 376): excludes `addr.is_link_local`, handles `localhost`, does not handle `*.localhost`, IPv6 brackets `[::1]`, or IPv4-mapped IPv6 `::ffff:169.254.169.254`.
2. `src/ingatan/search/embed.py` (line 346): checks `addr.is_loopback or addr.is_private` **without** excluding `addr.is_link_local`. Because `ipaddress.ip_address("169.254.169.254").is_private` is `True` in Python, `_validate_remote_url` allows plain `http://169.254.169.254/...` (cloud instance metadata SSRF).
3. `src/ingatan/extract/llm.py` (line 187): `is_local_host` includes `addr.is_link_local` for proxy bypass.
4. `src/ingatan/mcp/http.py` (line 60) and `src/ingatan/search/local.py` (line 236): separate loopback-only checks.

**Files:**
- Create: `src/ingatan/scope/_net.py` (or add directly to `src/ingatan/scope/__init__.py`)
- Modify: `src/ingatan/scope/__init__.py` (export `is_loopback_host`, `is_private_or_loopback_host`; use in `validate_api_base`)
- Modify: `src/ingatan/search/embed.py` (replace `_is_loopback_or_private` with `is_private_or_loopback_host`)
- Modify: `src/ingatan/extract/llm.py` (delegate `is_local_host` to `is_private_or_loopback_host(..., allow_link_local=False)`)
- Modify: `src/ingatan/mcp/http.py` (delegate `is_loopback` to `is_loopback_host`)
- Modify: `src/ingatan/search/local.py` (reuse `is_loopback_host` in `_check_download_url`)
- Test: `tests/scope/test_scope.py`, `tests/search/test_local_embed.py` (or `tests/test_audit_fixes.py`), `tests/extract/test_llm.py`, `tests/mcp/test_http.py`

**Concrete steps:**
- [x] **Step 1: Write failing tests:**
  - `tests/scope/test_scope.py`: test `is_loopback_host` and `is_private_or_loopback_host` against `"localhost"`, `"sub.localhost"`, `"localhost."`, `"127.0.0.1"`, `"::1"`, `"[::1]"`, `"10.0.0.1"`, `"192.168.1.10"`, `"169.254.169.254"` (`False`), `"fe80::1"` (`False`), `"::ffff:169.254.169.254"` (`False`), `"::ffff:127.0.0.1"` (`True` for loopback/private), `"0.0.0.0"` (`False`), `"100.64.0.7"` (`False` for loopback; check Python's `is_private` on CGNAT `100.64.0.0/10` and `0.0.0.0`!), `""`, `None`.
  - `tests/test_audit_fixes.py` (or `tests/search/test_local_embed.py`): assert `embed._validate_remote_url("http://169.254.169.254/latest/meta-data")` and `"http://[::ffff:169.254.169.254]/"` raise `IngatanError`.
  - `tests/extract/test_llm.py`: add `("169.254.169.254", False)` to `test_which_hosts_skip_the_proxy`.
- [x] **Step 2: Implement `is_loopback_host` and `is_private_or_loopback_host` in `src/ingatan/scope/_net.py` (re-exported in `scope/__init__.py`):**
  - Normalize host: `(host or "").strip().rstrip(".").strip("[]").casefold()` (handle `[::1]` cleanly).
  - Unwrap IPv4-mapped IPv6 addresses (`ipv4_mapped = getattr(addr, "ipv4_mapped", None); if ipv4_mapped is not None: addr = ipv4_mapped`).
  - `is_loopback_host(host)`: `True` iff `name == "localhost" or name.endswith(".localhost")` or `addr.is_loopback`.
  - `is_private_or_loopback_host(host, *, allow_link_local: bool = False)`: `True` iff `is_loopback_host(host)` or (`addr` is valid and `not addr.is_unspecified` and `(addr.is_loopback or (addr.is_private and (allow_link_local or not addr.is_link_local)))`). Explicitly guard `not addr.is_unspecified` (`0.0.0.0`, `::`) because `is_private` on `0.0.0.0` is `True` in Python!
- [x] **Step 3: Wire callers cleanly respecting module layering (`scope` -> `search`, `extract`, `mcp`):**
  - Keep `llm.is_local_host` and `mcp.http.is_loopback` exported as thin wrappers so existing tests/callers keep working.
  - Delete `_is_loopback_or_private` from `src/ingatan/scope/__init__.py` and `src/ingatan/search/embed.py`.
- [x] **Step 4: Run CHECK, update `CHANGELOG.md` (`Fixed`), commit.**

**Acceptance criteria:** Link-local (`169.254.0.0/16`, `fe80::/10`), unspecified (`0.0.0.0`, `::`), and IPv4-mapped metadata addresses are rejected by all plain-HTTP SSRF guards across `scope`, `search/embed.py`, and `extract/llm.py`, while `mcp/http.is_loopback` continues rejecting non-loopback LAN IPs.

---

### Task 2.2 (`S2`): Add total-call `_Deadline` and `RecursionError` protection to `search/embed.py`

**Audit Finding:** `S2`

**What is wrong today (`src/ingatan/search/embed.py` lines 404–443):**
Unlike `extract/llm.py` (`_Deadline` + `RecursionError` guard in `_post_json` at lines 109–239), `search/embed.py`'s `_http_post_json` only passes `timeout=timeout` to `urllib`'s per-read socket timeout. A slow-loris / trickle response sending 1 byte per interval keeps an MCP request thread stalled past `cfg.timeout`, and deeply nested JSON (`"[" * 200_000`) raises an uncaught `RecursionError` instead of falling back gracefully to FTS5.

**Files:**
- Modify: `src/ingatan/scope/_net.py` (or `src/ingatan/scope/__init__.py` — share `Deadline`, `RedirectRefused`, and `build_no_redirect_opener` so `search` does NOT import `extract`)
- Modify: `src/ingatan/extract/llm.py` (reuse shared `Deadline` / opener from `scope._net`, preserving `llm.RedirectRefused` and `llm._post_json` symbols)
- Modify: `src/ingatan/search/embed.py` (`_open`, `_http_post_json`)
- Test: `tests/search/test_local_embed.py` (or `tests/test_audit_fixes.py`), `tests/extract/test_llm.py`

**Concrete steps:**
- [x] **Step 1: Write failing tests in `tests/search/test_local_embed.py` (using a local `ThreadingHTTPServer` pattern like `tests/extract/test_llm.py` lines 254–354):**
  - `test_remote_embed_cuts_off_trickle_response_at_total_timeout`: server writes 1 byte every `0.05s` with `timeout=0.3`; assert `embed_text` returns `None` within `< 2.0s` (not hanging for `200 * 0.05s`), sets `last_embed_error()`, and `recall` falls back to FTS5.
  - `test_remote_embed_deeply_nested_json_falls_back_gracefully`: server returns `b"[" * 200_000`; assert `embed_text` catches it cleanly (no `RecursionError` crash), returns `None`, and sets `last_embed_error()`.
- [x] **Step 2: Move `_Deadline`, `_shut`, `_watched`, `_HTTPHandler`, `_HTTPSHandler`, `_RefuseRedirects` (and `RedirectRefused`) into `src/ingatan/scope/_net.py`** (pure Python stdlib: `http.client`, `socket`, `threading`, `urllib.request`, `urllib.parse`, `contextlib`, `types`).
  - Provide `post_json_with_deadline(url, payload, headers, timeout, *, max_bytes, no_proxy)` or `Deadline` + `build_opener(url, deadline, *, skip_proxy)`.
  - Preserve `embed.py`'s `except TypeError: raw = resp.read()` fallback for test doubles that mock `resp.read` with zero arguments (line 437 of `src/ingatan/search/embed.py`), and preserve `embed.py`'s `HTTPError` / `RedirectRefused` handling in `_EMBED_ERRORS` (`IngatanError`, `ValueError`, `OSError` — note `TimeoutError` is an `OSError`, so `embed_text` catches it and sets `last_embed_error()`).
- [x] **Step 3: Catch `RecursionError` in `search/embed.py` `_http_post_json`:**
  ```python
  try:
      parsed = json.loads(raw.decode("utf-8"))
  except RecursionError as exc:
      raise ValueError("Remote embedding response is nested too deeply to parse.") from exc
  ```
- [x] **Step 4: Update `src/ingatan/extract/llm.py` to reuse the shared `Deadline` & handlers from `scope._net`**, keeping `llm.RedirectRefused`, `llm._post_json`, and all error messages identical for `tests/extract/test_llm.py`.
- [x] **Step 5: Run CHECK, update `CHANGELOG.md` (`Fixed`), commit.**

**Acceptance criteria:** Remote embedding calls are bounded by total wall-clock `cfg.timeout` even on trickle responses, deeply nested JSON degrades cleanly to FTS5 fallback, and `extract/llm.py` behavior and tests pass unchanged.

---

### Task 2.3 (`S3`): Proactive eviction of revoked and idle `_ScopeServer` instances in `mcp/http.py`

**Audit Finding:** `S3`

**What is wrong today (`src/ingatan/mcp/http.py` lines 115–375):**
`_evict_revoked_scopes()` runs **only** on a `401` (`if who is None:` at line 344).
- If a token is revoked via `ingatan token revoke` and no subsequent `401` arrives, the revoked `(business, agent)` `_ScopeServer` stays alive indefinitely, holding open SQLite handles, WAL locks, and memory.
- Conversely, an attacker sending invalid tokens on `401` forces `self.tokens.active_scopes()` to re-read `tokens.json` on every unauthenticated request (up to 30 times/min/IP).

**Files:**
- Modify: `src/ingatan/tokens/__init__.py` (expose read-only `signature` property on `TokenStore` for `self._signature`, lines 307–322)
- Modify: `src/ingatan/mcp/http.py` (`_ScopeServer`, `HTTPApp`)
- Test: `tests/mcp/test_http.py`

**Concrete steps:**
- [x] **Step 1: Write failing tests in `tests/mcp/test_http.py`:**
  - `test_revoked_scope_is_evicted_by_background_sweep_without_401`: add two tokens (`toko-a`, `toko-b`), call `tools/list` on `toko-a`, revoke `toko-a`'s token, trigger sweep (with short monkeypatched `EVICT_INTERVAL_SECONDS = 0.05`) without sending any `401` request -> `("toko-a", ...)` is removed from `app._servers` and its `Context` is closed.
  - `test_revoked_scope_evicted_on_subsequent_valid_request`: revoke `toko-a`, send a valid request for `toko-b` after `tokens.json` changes -> `toko-a` is evicted promptly without waiting for a `401`.
  - `test_idle_scope_server_evicted_after_ttl`: with short `IDLE_TTL_SECONDS = 0.05` and `active_requests == 0`, idle `_ScopeServer` is evicted and lazily restarted on the next valid request.
- [x] **Step 2: Enhance `TokenStore`, `_ScopeServer`, and `HTTPApp`:**
  - Add a read-only `signature` property on `TokenStore` (`src/ingatan/tokens/__init__.py:307-322`) returning `self._signature` so `HTTPApp` reuses `TokenStore`'s existing `(st_mtime_ns, st_size, st_ino)` signature instead of duplicating `stat()` tracking.
  - Add `last_used: float = field(default_factory=time.monotonic)` to `_ScopeServer`, updated in `_get_or_start` and `_release_server`.
  - Add class constants on `HTTPApp`: `EVICT_INTERVAL_SECONDS = 30.0` and `IDLE_TTL_SECONDS = 1800.0` (30 minutes), plus `self._last_seen_sig` and a `self._sweep_wake: asyncio.Event` created in `lifespan()`.
  - Start a single tracked `asyncio.Task` `_sweep_loop` inside `HTTPApp.lifespan()` (cancelled and awaited cleanly in `finally` before closing remaining servers) that waits on `asyncio.wait_for(self._sweep_wake.wait(), timeout=self.EVICT_INTERVAL_SECONDS)` and runs `_evict_stale_scopes(force_token_check=True)`.
  - On authenticated requests, if `self.tokens.signature != self._last_seen_sig`, signal `self._sweep_wake.set()` (or `await self._maybe_evict_scopes()` directly only when the signature changed) — never spawning unreferenced fire-and-forget `asyncio.create_task` calls.
  - On `401` responses, run `_maybe_evict_scopes()` only when `self.tokens.signature != self._last_seen_sig` or `EVICT_INTERVAL_SECONDS` elapsed (avoiding disk churn on `401` bursts).
  - Evict both:
    1. Revoked scopes (`key not in active`) — preserving `_evict_revoked_scopes()` method name for existing tests in `tests/mcp/test_http.py` lines 565 and 685.
    2. Idle expired scopes (`server.active_requests == 0` and `now - server.last_used >= self.IDLE_TTL_SECONDS`).
- [x] **Step 3: Run CHECK, update `CHANGELOG.md` (`Fixed`), commit.**

**Acceptance criteria:** Revoked scope servers are closed promptly even with zero `401` traffic; idle scopes expire cleanly and re-open on demand; `401` bursts do not repeatedly re-read `tokens.json`; in-flight requests still drain before close.

---

### Task 2.4 (`S4`): Reuse `open_with_retry` in `mcp/http.py` (`_start`)

**Audit Finding:** `S4`

**What is wrong today (`src/ingatan/mcp/http.py` line 241 vs `src/ingatan/mcp/server.py` lines 834–847):**
`mcp/server.py` wraps `open_context(scope)` with `_open_with_retry` (retrying `"locked"` / `"busy"` `sqlite3.OperationalError`s while another process creates/migrates DBs). `mcp/http.py`'s `_start` calls `open_context(scope)` directly without retry, so concurrent startup or migration returns `503` immediately.

**Files:**
- Modify: `src/ingatan/scope/__init__.py` (or `src/ingatan/mcp/server.py` — export `open_context_with_retry` / `open_with_retry`)
- Modify: `src/ingatan/mcp/server.py` (use shared helper)
- Modify: `src/ingatan/mcp/http.py` (`_start` uses shared helper)
- Modify / add tests: `tests/mcp/test_http.py`

**Concrete steps:**
- [x] **Step 1: Extract `open_context_with_retry` into `src/ingatan/scope/__init__.py`** (or keep `open_with_retry` in `mcp/server.py` and import in `mcp/http.py`; placing it in `scope/__init__.py` lets any CLI/HTTP/stdio caller reuse it without cross-importing `mcp/server.py`):
  ```python
  def open_context_with_retry(
      scope: Scope,
      *,
      attempts: int = 40,
      delay: float = 0.25,
      opener: Callable[[Scope], Context] = open_context,
  ) -> Context: ...
  ```
  Wait: pass `opener=open_context` from `mcp/http.py` so `monkeypatch.setattr("ingatan.mcp.http.open_context", ...)` in `tests/mcp/test_http.py` line 591 continues to intercept `_start`!
- [x] **Step 2: Watch out for `test_scope_open_error_returns_503_json` (`tests/mcp/test_http.py` lines 580–602):**
  That test raises `sqlite3.OperationalError("simulated lock")` from `broken_open`. With `attempts=40, delay=0.25`, retrying 40 times would make that test sleep 10 seconds! Add `OPEN_ATTEMPTS = 40` and `OPEN_DELAY_SECONDS = 0.25` class attributes on `HTTPApp` (passed to `open_context_with_retry`), and update `test_scope_open_error_returns_503_json` to set `app.OPEN_ATTEMPTS = 2; app.OPEN_DELAY_SECONDS = 0.0` (and verify retry behavior in a new test!).
- [x] **Step 3: Write failing test `test_scope_start_retries_transient_lock_and_succeeds` in `tests/mcp/test_http.py`:**
  Monkeypatch `ingatan.mcp.http.open_context` to raise `sqlite3.OperationalError("database is locked")` on the first 2 calls and succeed on the 3rd; assert the `/mcp` request returns `200` and `open_context` was called 3 times.
- [x] **Step 4: Run CHECK, update `CHANGELOG.md` (`Fixed`), commit.**

**Acceptance criteria:** Transient SQLite `"locked"` / `"busy"` errors during HTTP scope initialization are retried identically to stdio mode; persistent lock errors still return `503` JSON; `tests/mcp/test_http.py` remains fast.

---

## Phase 3 — Refactoring, Performance & Cleanup (`R1`–`R7`)

### Task 3.1 (`R1`): Deduplicate `build_server` and `build_multi_server` in `mcp/server.py`

**Audit Finding:** `R1`

**What is wrong today (`src/ingatan/mcp/server.py` lines 292–814):**
All 8 tool definitions, `Annotated[..., Field(...)]` schemas, and call bodies are copy-pasted between `build_server` and `build_multi_server` (~500 lines), differing only in a leading `business` parameter and `gate` vs `_run_business`.

**Files:**
- Modify: `src/ingatan/mcp/server.py`
- Test: `tests/mcp/test_server.py`

**Concrete steps:**
- [x] **Step 1: Define module-level `Annotated[..., Field(...)]` parameter type aliases** (`BusinessArg`, `QueryArg`, `LimitArg`, `NotesArg`, `CompactArg`, `IncludeClosedArg`, `AsOfArg`, `CategoryFilterArg`, `IncludeRelatedArg`, `TextArg`, `KeywordsArg`, `EntitiesArg`, `TierArg`, `KindArg`, `CategoryArg`, `PinnedArg`, `ReviewAfterArg`, `EpisodeArg`, `CheckConflictsArg`, `RelatedToArg`, `DedupArg`, `FactIdArg`, `OldFactIdArg`, `NewFactIdArg`, `ReasonArg`, `HistoryTargetArg`).
  - Verify with `MCPServer` / `pydantic` that `from __future__ import annotations` + module-level aliases produces the exact same `tool.input_schema` JSON schema (`description`, `maxLength`, `minimum`, `maximum`, `enum`, `required`).
- [x] **Step 2: Extract shared synchronous execution helpers** (`_exec_recall`, `_exec_remember`, `_exec_history`, etc.) called inside `_run_ctx` (single-business) and `_run_business` (multi-business).
- [x] **Step 3: Keep static parameter lists on each `@server.tool(...)` function** (`build_server` tools have NO `business` parameter; `build_multi_server` tools have `business: BusinessArg` first), with 1-line bodies calling the shared `_exec_*` helpers.
- [x] **Step 4: Add schema-parity test in `tests/mcp/test_server.py`:**
  - `test_single_and_multi_server_tool_schemas_match_except_business`: list tools from both `build_server` and `build_multi_server`; for each of the 8 tools, assert `multi_props` equals `single_props | {"business"}` (with identical property schemas) and `multi_required == ["business", *single_required]` (preserving `test_no_schema_has_a_business_or_agent_field` and `test_every_tool_of_both_servers_bounds_its_text_arguments`).
- [x] **Step 5: Run CHECK, commit.**

**Acceptance criteria:** Zero duplicated schema/field definitions or execution logic in `src/ingatan/mcp/server.py`; JSON schemas for all 8 tools are unchanged; `pyright` passes cleanly.

---

### Task 3.2 (`R2`): Remove dead helper `fact_fields` in `facts/_util.py`

**Audit Finding:** `R2`

**Files:**
- Modify: `src/ingatan/facts/_util.py` (delete lines 86–87: `def fact_fields(...)`)

**Concrete steps:**
- [x] **Step 1: Confirm zero callers** (`rg -n "fact_fields" src tests evals`), delete `fact_fields` from `src/ingatan/facts/_util.py`, and run CHECK.

---

### Task 3.3 (`R3`): Lazy / single-pass term coverage in `recall` noise gate

**Audit Finding:** `R3`

**What is wrong today (`src/ingatan/search/core.py` lines 777–808):**
`recall` runs `_term_coverage(blob, target_terms, extra)` for every candidate in `pool` (line 785), then in the noise gate (line 797) unconditionally calls `_matched_term_count(blobs[fact_id], tokens, extra)` — re-tokenizing `blob` and re-stemming `tokens` — even when `specific_hits >= 1` or a strong signal (`entity_counts`, `phrase_bm`, `sem_scores`, `alias_word_bm`, `alias_tri_bm`) already passes the `if` condition via short-circuit!

**Files:**
- Modify: `src/ingatan/search/core.py` (lines 526–560 and 777–808)
- Test: `tests/search/test_search_hardening.py` (or `tests/search/test_ranking.py`)

**Concrete steps:**
- [x] **Step 1: Make the second coverage check lazy and skip it when `tokens == target_terms`:**
  ```python
  same_terms = len(target_terms) == len(tokens)
  for fact_id, cand in pool.items():
      if (
          specific_counts[fact_id] >= 1
          or fact_id in entity_counts
          or fact_id in phrase_bm
          or fact_id in sem_scores
          or fact_id in alias_word_bm
          or fact_id in alias_tri_bm
      ):
          kept[fact_id] = cand
      elif not same_terms and _matched_term_count(blobs[fact_id], tokens, extra) >= 2:
          kept[fact_id] = cand
  ```
- [x] **Step 2: Optionally pass pre-split `words` (`{w.casefold() for w in _WORD.findall(blob)}`) into `_term_coverage`** (if `words` is passed as an optional kwarg) so even the fallback branch avoids re-running `_WORD.findall(blob)`.
- [x] **Step 3: Write regression test in `tests/search/test_search_hardening.py`:**
  - `test_noise_gate_does_not_recompute_coverage_when_specific_hit_exists`: spy on `core._term_coverage` during a 3-token `recall` where every token is non-noise (`tokens == target_terms`), and assert `_term_coverage` is called once per candidate in `pool` (not twice).
  - Also test a mixed noise + non-noise 3-token query (`tokens != target_terms`) where `all_hits >= 2` rescues a noise-only match so behavior is verified identical.
- [x] **Step 4: Run CHECK including `uv run python -m evals`** (confirm eval outputs/scores are bit-identical), commit.

**Acceptance criteria:** `_term_coverage` runs at most once per candidate when `tokens == target_terms` and lazily otherwise; `evals/` scores are unchanged.

---

### Task 3.4 (`R4`): Cap merged `keywords` in `_refresh_duplicate` and name magic thresholds in `search/core.py`

**Audit Finding:** `R4`

**Files:**
- Modify: `src/ingatan/facts/create.py` (`_refresh_duplicate` around line 372)
- Modify: `src/ingatan/search/core.py` (module constants lines 45–126 and call sites at lines 673–675, 793, 812, 829, 1028, 1041–1042, 1051, 1318, 1342–1347)
- Test: `tests/facts/test_remember.py`

**Concrete steps:**
- [x] **Step 1: Cap `merged_kw` at `MAX_FIELDS_PER_CALL` (100) in `_refresh_duplicate` (`src/ingatan/facts/create.py`):**
  ```python
  merged_kw = clean_list([*old_kw, *keywords])[:MAX_FIELDS_PER_CALL]
  ```
  (Preserving existing keywords first so repeated refreshes cannot evict original search terms.)
- [x] **Step 2: Write test `test_repeated_refresh_caps_merged_keywords_at_max_fields` in `tests/facts/test_remember.py`:**
  Refresh the same fact across multiple `remember` calls supplying >100 total distinct keywords; assert `len(json.loads(row["keywords"])) == MAX_FIELDS_PER_CALL` and `audit` reflects the capped list.
- [x] **Step 3: Name inline structural/lexical thresholds in `src/ingatan/search/core.py`:**
  - `MAX_QUERY_CHARS = 1000`, `MAX_RECALL_LIMIT = 50` (lines 673, 675)
  - `MIN_NOISE_GATE_QUERY_TOKENS = 3` (lines 793, 812, 1028, 1041)
  - `MIN_CORPUS_FOR_TAIL_GATE = 8` (lines 812, 829)
  - `MIN_NOTES_FOR_TAIL_GATE = 4` (lines 1042, 1051)
  - `RESOURCE_ID_OVERRIDE_RATIO = 0.75` (line 1318)
  - `MIN_CONFLICT_SHARED_TOKENS = 2`, `SHORT_FACT_MAX_TOKENS = 4`, `MIN_GENERIC_SHARED_TOKENS = 3` (lines 1342–1347)
  *(Keep calibrated embedding cut-offs strictly inside `SimilarityProfile` in `embed.py`, never as bare constants.)*
- [x] **Step 4: Run CHECK including `uv run python -m evals`, commit.**

**Acceptance criteria:** Repeated dedup refreshes cannot grow `keywords` past `MAX_FIELDS_PER_CALL`; structural thresholds in `search/core.py` are named constants with doc comments; evals are unchanged.

---

### Task 3.5 (`R5`): Optimize `facts.history._by_entity` using `facts_fts` and align `$.after.affects` inclusion

**Audit Finding:** `R5`

**What is wrong today (`src/ingatan/facts/history.py` lines 51–67):**
1. `_by_entity` executes `SELECT id, entities FROM facts WHERE {ctx.visible_sql(conn)}` — a full table scan of all facts in both DBs, JSON-decoding `entities` for every row.
2. `_by_entity` calls `audit.entries(ctx, fact_ids=ids)`, which checks only `log.fact_id IN (...)` and omits log entries that reference one of those facts via `$.after.affects` (unlike `_by_id` at lines 27–36).

**Files:**
- Modify: `src/ingatan/facts/history.py`
- Modify: `src/ingatan/search/core.py` (optionally expose `fts_quote` / `_quoted` or keep a 3-line helper in `facts/history.py`; `facts` sits above `search` so importing `fts_quote` from `ingatan.search` or `search.core` is valid!)
- Test: `tests/facts/test_supersede_confirm.py` (or new `tests/facts/test_history.py`)

**Concrete steps:**
- [x] **Step 1: Write failing tests in `tests/facts/test_history.py` (or `tests/facts/test_supersede_confirm.py`):**
  - `test_history_by_entity_includes_affects_entries`: in `approval_ctx`, create and approve a `business` fact `old` with `entities=["Budi"]`, then queue a `supersede` with `new` and approve it (the `approve` entry is on `new` and names `old` in `after.affects`). Assert `facts.history(ctx, "Budi")` includes that `approve` entry, sorted `(ts, id)`.
  - `test_history_by_entity_uses_index_and_handles_unicode_punctuation_and_symbolic`: test accented `"Café"`, hyphenated `"toko-a"` (without matching `"toko-a-2"`), quotes `"Kopi \"A\""`, and symbolic `"++"`, plus another agent's private fact with the same entity (must stay invisible).
- [x] **Step 2: Optimize `_by_entity` in `src/ingatan/facts/history.py`:**
  - If `re.search(r"[^\W_]+", name, re.UNICODE)` matches, query `facts_fts` with `facts_fts MATCH :q` (`q = f"entities : {_quoted(name)}"`), joining `facts f ON f.seq = facts_fts.rowid` with `ctx.visible_sql(conn, alias="f")`, then filter exact casefolded membership (`wanted in {e.casefold().strip() for e in loads_list(r["entities"])}`) in Python.
  - Otherwise (purely symbolic entity like `"++"`), fall back to `EXISTS (SELECT 1 FROM json_each(f.entities) j WHERE trim(j.value) = :name)` + exact casefolded check.
- [x] **Step 3: Extract shared `_entries_by_fact_ids(ctx, ids)` helper used by both `_by_id` and `_by_entity`:**
  - Fetch `audit.entries(ctx, fact_ids=ids)` plus any log row where `EXISTS (SELECT 1 FROM json_each(json_extract(change, '$.after.affects')) WHERE value IN (SELECT value FROM json_each(:ids)))` and `ctx.visible_sql(conn, owner_column="owner")`, deduplicated by `entry.id` and sorted by `(e.ts, e.id)`.
- [x] **Step 4: Run CHECK, update `CHANGELOG.md` (`Changed` / `Fixed`), commit.**

**Acceptance criteria:** `history(ctx, entity)` avoids full-table scans on `facts`, safely handles symbolic/Unicode/punctuation entity names, and includes `$.after.affects` log entries consistently with `history(ctx, fact_id)`.

---

### Task 3.6 (`R6`): Split `extract_pending` and modularize `cli/commands.py` (2,033 lines)

**Audit Finding:** `R6`

**Files:**
- Modify: `src/ingatan/extract/__init__.py` (split `extract_pending` into `_ExtractStats`, `_select_readings`, `_process_item`, `_read_one`)
- Create under `src/ingatan/cli/`:
  - `src/ingatan/cli/_shared.py` (`AgentOption`, `BusinessOption`, `cli_command`, `_pick_business`, `_open`, `_import`, `_is_interactive`, `app` root state)
  - `src/ingatan/cli/cmd_server.py` (`serve`, `init`, `setup`, `doctor`, `hook`, `_log_hook_failure`)
  - `src/ingatan/cli/cmd_tokens.py` (`token_app` commands: `add`, `list`, `revoke`)
  - `src/ingatan/cli/cmd_audit.py` (`log`, `diff`, `undo`, `retract`, `forget`, `_forget_episode`, `_forget_note`)
  - `src/ingatan/cli/cmd_proposals.py` (`proposals_app` commands: `list`, `approve`, `reject`, `purge`)
  - `src/ingatan/cli/cmd_ingest.py` (`extract`, `ingest`, `import_facts`, `move` + import validation helpers)
  - `src/ingatan/cli/cmd_conflicts.py` (`conflicts_app` commands: `conflicts_main`, `list`, `scan`, `prune`, `review`)
  - `src/ingatan/cli/cmd_semantic.py` (`reindex`, `embeddings_app`, `alias_app`, `link`, `unlink`, `pin`, `unpin`)
- Modify: `src/ingatan/cli/commands.py` (thin assembly module creating `app` & sub-Typers, importing/registering the `cmd_*` modules, and re-exporting public/test-patched symbols)
- Test: `tests/cli/test_init_and_entry.py`, `tests/extract/test_extract.py`

**Concrete steps:**
- [x] **Step 1: Split `extract_pending` in `src/ingatan/extract/__init__.py`:**
  - Replace the nested `read_one` closure and 5 `nonlocal` variables with a private mutable `@dataclass class _ExtractState` and pure module-level helpers (`_select_readings`, `_process_extracted_item`, `_read_one`).
  - Keep `__all__` (`ExtractReport`, `extract_pending`, `numbers`, constants) unchanged; run `tests/extract/test_extract.py`.
- [x] **Step 2: Preserve existing test monkeypatch hooks before splitting `src/ingatan/cli/commands.py`!**
  - Codebase check shows existing tests monkeypatch:
    - `ingatan.cli.commands._is_interactive` (`tests/cli/test_setup.py`, `test_init_and_entry.py`, `test_terminal_safety.py`, `test_review_queue.py`)
    - `ingatan.cli.commands._open` (`tests/test_audit_fixes.py` line 695)
  - **CRITICAL:** If `cmd_*.py` binds `from ingatan.cli._shared import _open, _is_interactive` directly, monkeypatching `ingatan.cli.commands._open` will NOT affect `cmd_*.py`! Solve this cleanly by having `_shared.py` call through a registered hook or having `cmd_*.py` invoke `commands._open` / `commands._is_interactive` (or import `ingatan.cli.commands as cli_mod` lazily/at call time, OR update those 5 test lines cleanly if preferred; keeping `commands._open` / `commands._is_interactive` working preserves 100% backward compatibility with zero test churn).
- [x] **Step 3: Move each command group into its `cmd_*.py` module** with a `register(app, ...)` (or `@sub_app.command`) function, keeping `src/ingatan/cli/__init__.py` (`from ingatan.cli.commands import app`) and `pyproject.toml` (`ingatan = "ingatan.cli:main"`) completely unchanged.
- [x] **Step 4: Add CLI smoke test in `tests/cli/test_init_and_entry.py`:**
  Assert `ingatan --help` exits 0 and lists every top-level command and sub-app (`serve`, `init`, `setup`, `doctor`, `token`, `log`, `diff`, `undo`, `retract`, `proposals`, `forget`, `extract`, `ingest`, `import`, `move`, `conflicts`, `reindex`, `embeddings`, `alias`, `link`, `unlink`, `pin`, `unpin`, `hook`).
- [x] **Step 5: Run CHECK, commit.**

**Acceptance criteria:** `extract_pending` has flat, single-purpose helpers; `src/ingatan/cli/commands.py` is <150 lines; every existing CLI test and monkeypatch passes without modification; `ingatan --help` exposes all commands identically.

---

### Task 3.7 (`R7`): Document cross-business orphan `edges`/`conflicts` on `global` `forget` & tidy `search/core.py` caches

**Audit Finding:** `R7`

**Codebase reality verified:**
- `src/ingatan/facts/forget.py` deletes `conflicts` and `edges` only in `ctx.business`, never in other `<other_business>.db` files (honoring strict single-business isolation). If a `global` fact had edges or conflicts in `toko-b.db` and is forgotten from `toko-a`, `toko-b.db` keeps orphan ID references (harmless to queries because missing targets are filtered out, and zero content leaks because only `f_...` IDs are stored, though metadata accumulates until `F3`'s `gc`).
- `src/ingatan/search/core.py` `_generic_cache` (max 16) and `_usage_writes` (max 64) hold strong references to `sqlite3.Connection` objects (`sqlite3.Connection` does not support `weakref.ref` in Python 3.10–3.14).

**Files:**
- Modify: `src/ingatan/facts/forget.py` (docstring comment on cross-business global `forget` scope)
- Modify: `docs/ARCHITECTURE.md` (document the global-`forget` orphan `edges`/`conflicts` trade-off and pointer to `conflicts prune` / `F3` `gc`)
- Modify: `src/ingatan/search/core.py` (add `clear_caches()` / `drop_connection_caches(conn)` and evict closed connections detected via `sqlite3.ProgrammingError`)
- Modify: `src/ingatan/mcp/http.py` and `src/ingatan/mcp/server.py` (call `drop_connection_caches` when closing a context / `clear_caches` on shutdown)
- Test: `tests/search/test_search.py`

**Concrete steps:**
- [x] **Step 1: Add `drop_connection_caches(conn: sqlite3.Connection)` and `clear_caches()` to `src/ingatan/search/core.py`** (exported in `search/__init__.py` or kept on `search.core` and `search/__init__.py`):
  - `drop_connection_caches(conn)` removes `_usage_writes` entries for `id(conn)` (if `entry[0] is conn`) and `_generic_cache` entries whose `conns` tuple contains `conn`.
  - In `_change_marker` / `_generic_entities`, if a cached connection raises `sqlite3.ProgrammingError` (already closed), purge it from `_generic_cache` / `_usage_writes`.
- [x] **Step 2: Call `search.drop_connection_caches` in `HTTPApp._close_server` (`mcp/http.py`) and `search.clear_caches()` in `HTTPApp.lifespan()` & `mcp/server.py` `run()` `finally` blocks.**
- [x] **Step 3: Document the cross-business orphan `edges`/`conflicts` behavior** in `src/ingatan/facts/forget.py` and `docs/ARCHITECTURE.md`.
- [x] **Step 4: Write test in `tests/search/test_search.py`** verifying `drop_connection_caches` and `clear_caches` evict entries cleanly for closed contexts.
- [x] **Step 5: Run CHECK, commit.**

**Acceptance criteria:** Closed `Context` connections are released immediately on HTTP scope eviction and server shutdown; cross-business `global` `forget` behavior is explicitly documented.

---

## Phase 4 — New Features (`F1`–`F4`)

### Task 4.1 (`F1`): `ingatan recall --explain` (per-signal ranking breakdown in `search/core.py` + CLI)

**Audit Finding:** `F1`

**Codebase note:** `ingatan` currently has **no** CLI `recall` command (only MCP `recall` and Python `search.recall`). Adding `ingatan recall QUERY [--explain]` exposes diagnostic search visibility to developers and eval debugging without bloating MCP tool output or session token budgets.

**Files:**
- Modify: `src/ingatan/search/core.py` (add `SignalDetail`, `RecallExplain`, `explain: bool = False` on `recall(...)`, `explanations: dict[str, RecallExplain]` and `dropped: dict[str, str]` on `RecallResult`)
- Modify: `src/ingatan/search/__init__.py` (export `RecallExplain`, `SignalDetail`)
- Create / Modify: `src/ingatan/cli/cmd_search.py` (or `cmd_recall.py`) and register `recall` in `src/ingatan/cli/commands.py`
- Test: `tests/search/test_explain.py`, `tests/cli/test_recall_command.py`

**Concrete steps:**
- [x] **Step 1: Add frozen dataclasses in `src/ingatan/search/core.py`:**
  - `SignalDetail(rank: int | None, raw_score: float, weight: float, rrf_delta: float)`
  - `RecallExplain(fact_id: str, final_score: float, signals: dict[str, SignalDetail], coverage_bonus: float, role_boost: float, freshness_factor: float, overdue_factor: float, usage_factor: float, conflict_reordered: bool)`
  - Add `explanations: dict[str, RecallExplain] = field(default_factory=dict)` and `dropped: dict[str, str] = field(default_factory=dict)` (mapping filtered candidate IDs to drop reason: `"noise_gate"`, `"off_topic_collision"`, `"tail_ratio"`, `"category_filter"`) to `RecallResult`.
- [x] **Step 2: Instrument `recall(..., explain: bool = False)`:**
  - When `explain=False` (the default, used by MCP and `evals`), populate nothing extra (`explanations={}`, `dropped={}`) — zero allocation overhead.
  - When `explain=True`, record each signal's rank/raw/RRF delta, coverage bonus, role boost, freshness/overdue/usage multipliers, gate drop reasons, and whether `_newer_of_a_pair_first` moved the hit.
- [x] **Step 3: Add `ingatan recall` CLI command:**
  - Signature: `ingatan recall QUERY [--limit N] [--notes N] [--include-closed] [--as-of DATE] [--category CAT] [--no-related] [--explain] [--json] [--touch/--no-touch] [--business NAME] [--agent NAME]` (default `--no-touch` so CLI diagnostics don't mutate `use_count`).
  - With `--explain`, print each hit's `final_score`, active signals sorted by contribution, multipliers, and `[reordered: newer conflict pair]` tag when applicable; with `--json`, emit deterministic JSON.
  - Leave MCP `recall_tool` (`src/ingatan/mcp/server.py`) untouched so MCP remains lean.
- [x] **Step 4: Write tests in `tests/search/test_explain.py` and `tests/cli/test_recall_command.py`:**
  - Verify `explain=False` produces empty `explanations` and identical `FactHit` scores/ordering.
  - Verify `explain=True` populates signal ranks, coverage bonus, `freshness_factor`, `overdue_factor`, `usage_factor`, and `conflict_reordered=True` when `_newer_of_a_pair_first` promotes a fact.
  - Verify `ingatan recall "kopi" --explain` and `--json` exit 0 and sanitize terminal output via `cli.render.safe`.
- [x] **Step 5: Run CHECK including `uv run python -m evals`, update `CHANGELOG.md` (`Added`), commit.**

**Acceptance criteria:** `search.recall(..., explain=True)` and `ingatan recall --explain` explain every hit's score breakdown deterministically; MCP `recall` schema and `evals/` metrics are unchanged.

---

### Task 4.2 (`F2` — Gate `D-F2`): Add `part_of` to MCP `remember` tool and document OQ-9 boundaries

**Audit Finding:** `F2`

**What exists today:** `facts.remember` (`src/ingatan/facts/create.py` line 436) already supports `part_of: Sequence[str] | None = None`, and `ingatan import` / `extract_pending` already pass it, but MCP `remember_tool` (`src/ingatan/mcp/server.py`) exposes only `related_to`.

**Files:**
- Modify: `src/ingatan/mcp/server.py` (`PartOfArg`, `REMEMBER_DOC`, `remember_tool` in both `build_server` and `build_multi_server` via `R1` shared helper)
- Modify: `docs/PRD.md` or `docs/ARCHITECTURE.md` (explicitly record why `source`, `valid_from`, `as_proposal`, and proposal review stay CLI/internal-only per OQ-9)
- Test: `tests/mcp/test_server.py`, `tests/mcp/test_http.py`

**Concrete steps:**
- [x] **Step 1: Confirm `D-F2` with maintainers.**
- [x] **Step 2: Add `part_of: PartOfArg = None` to `remember_tool` in both `build_server` and `build_multi_server`** (`Field(description="Optional list of parent/whole fact ids this fact is part of (prevents false conflicts).")`), forwarded to `facts.remember(..., part_of=part_of)`.
- [x] **Step 3: Update `REMEMBER_DOC` concisely** (preserving `"Remember(text,"` prefix and existing assertions in `tests/test_audit_fixes.py` line 494 and `tests/mcp/test_server.py` line 113).
- [x] **Step 4: Document OQ-9 MCP surface boundaries in `docs/ARCHITECTURE.md`** (and cross-link from `src/ingatan/mcp/server.py`):
  - Why `source` stays server-derived (`agent` cannot spoof another agent's identity; `episode` links captured turns).
  - Why `valid_from` stays CLI-only (`ingatan import` backdating vs live-session recency/conflict integrity).
  - Why `as_proposal` and `proposals.{list,approve,reject,purge}` stay CLI/internal-only (agents cannot self-approve or inspect pending human review queues per OQ-9).
- [x] **Step 5: Write tests in `tests/mcp/test_server.py` and `tests/mcp/test_http.py`:**
  - `test_remember_links_part_of_in_single_and_multi_server`: verify `edges` row `relation='part_of'` is created, and unknown `part_of` ID returns `ToolError` without saving the fact.
  - Re-verify `test_no_schema_has_a_business_or_agent_field` and `test_every_tool_of_both_servers_bounds_its_text_arguments`.
- [x] **Step 6: Run CHECK, update `CHANGELOG.md` (`Added`), commit.**

**Acceptance criteria:** Both single- and multi-business MCP `remember` tools accept `part_of` and create `part_of` edges (or queue them in `links` when `require_approval=true`); OQ-9 exclusions are explicitly documented.

---

### Task 4.3 (`F3` — Gate `D-F3`): Memory hygiene diagnostics (`ingatan doctor --deep`) and safe orphan cleanup (`ingatan gc`)

**Audit Finding:** `F3`

**Files:**
- Create: `src/ingatan/facts/hygiene.py` (`HygieneReport`, `GcReport`, `inspect_hygiene(ctx)`, `collect_garbage(ctx, *, dry_run=True)`)
- Modify: `src/ingatan/facts/__init__.py` (export `HygieneReport`, `GcReport`, `inspect_hygiene`, `collect_garbage`)
- Modify: `src/ingatan/cli/doctor.py` (`run_checks(..., deep: bool = False)`, `_check_hygiene(scope)`)
- Modify: `src/ingatan/cli/cmd_server.py` (or `commands.py` — add `--deep` to `doctor`, add `ingatan gc [--dry-run] [--yes] [--business NAME] [--agent NAME]`)
- Test: `tests/facts/test_hygiene.py`, `tests/cli/test_doctor.py`

**Concrete steps:**
- [x] **Step 1: Confirm `D-F3` with maintainers.**
- [x] **Step 2: Implement `src/ingatan/facts/hygiene.py`** (purely single-business + `global.db`, never cross-business):
  - `inspect_hygiene(ctx: Context) -> HygieneReport`:
    - `orphan_edges`: `edges` rows in `ctx.business` where `src_id` or `dst_id` is absent from BOTH `ctx.business` `facts` and `ctx.glob` `facts` (e.g., left behind after a `global` `forget` from another business).
    - `orphan_conflicts`: unresolved/resolved `conflicts` rows in `ctx.business` where `fact_a` or `fact_b` is absent from BOTH `ctx.business` `facts` and `ctx.glob` `facts`.
    - `stale_open_conflicts`: `conflicts` rows with `resolved_at IS NULL` where at least one endpoint exists and is closed (`superseded_by IS NOT NULL`, expired, or `retracted_at IS NOT NULL`).
    - `overdue_facts`: count of valid visible volatile facts where `review_after < now`.
    - `retracted_tombstones`: count of visible facts with `retracted_at IS NOT NULL`.
    - `left_out_episodes` / `left_out_notes`: counts with `extract_failures >= 3` (matching `extract.MAX_READ_FAILURES`).
    *(Note: blocked `remember` attempts against retracted tombstones are not logged as events today, so `doctor --deep` reports active tombstone count rather than inventing a block counter unless a future migration adds one.)*
  - `collect_garbage(ctx: Context, *, dry_run: bool = False) -> GcReport`:
    - Deletes **only** truly dangling `orphan_edges` and `orphan_conflicts` (where the referenced fact row no longer exists in `ctx.business` or `ctx.glob`) inside `transaction(ctx.business)` and runs `facts.forget.purge_freed_bytes(ctx.business, what="Orphan metadata")` if any rows were deleted (never touches `facts`, `log`, or `proposals`, and never touches `conflicts` whose facts still exist so `undo` remains intact).
- [x] **Step 3: Wire `ingatan doctor --deep` and `ingatan gc`:**
  - `ingatan doctor` without `--deep` stays unchanged (fast, zero behavior change to `tests/cli/test_doctor.py`).
  - `ingatan doctor --deep` **must preserve `doctor`'s strict read-only invariant** (`src/ingatan/cli/doctor.py:345` and `test_doctor_does_not_create_files_or_migrate`): never call `open_context` (which runs `PRAGMA journal_mode = WAL`, `migrate`, `_fill_text_keys`, and `_seed_global_log_ids`). Instead, check that both DB files exist and have `PRAGMA user_version == db.LATEST_VERSION` (skipping the `hygiene` check if either is missing or outdated), then open strictly read-only URI connections (`sqlite3.connect(f"file:{path}?mode=ro", uri=True)` with `row_factory = sqlite3.Row`), pass a read-only `Context(scope, business_conn, glob_conn)` to `inspect_hygiene`, close both connections in `finally`, and append a `hygiene` `Check` pointing to `ingatan gc` / `ingatan conflicts prune` / `ingatan brief`.
  - `ingatan gc` previews counts with `--dry-run`, asks `typer.confirm` unless `--yes` is passed, and prints removed counts.
- [x] **Step 4: Write tests in `tests/facts/test_hygiene.py` and `tests/cli/test_doctor.py`:**
  - Simulate a `global` fact linked/conflicted in `toko-a`, then `forget(..., by_user=True)` it from `toko-b` -> `inspect_hygiene(toko_a)` detects the orphan edge/conflict, `collect_garbage(toko_a)` removes it without touching valid facts or `log`.
  - Verify `ingatan doctor` without `--deep` does not run hygiene queries, and `doctor --deep` reports overdue facts, tombstones, and orphans cleanly.
- [x] **Step 5: Run CHECK, update `CHANGELOG.md` (`Added`), commit.**

**Acceptance criteria:** `doctor --deep` surfaces orphan metadata, overdue facts, and tombstones without modifying databases; `gc` safely prunes dangling `edges`/`conflicts` while preserving all facts, tombstones, and audit logs.

---

### Task 4.4 (`F4` — Gate `D-F4`): Portable filtered export/snapshot preserving tombstones + ADR for global-to-global graph

**Audit Finding:** `F4`

**Files:**
- Create: `src/ingatan/facts/export.py` (`export_facts(ctx, *, tiers=..., categories=..., entities=..., include_retracted=True, include_closed=False) -> list[dict[str, Any]]`)
- Modify: `src/ingatan/facts/__init__.py` (export `export_facts`)
- Modify: `src/ingatan/cli/cmd_ingest.py` (or `commands.py` — add `ingatan export PATH [--tier ...] [--category ...] [--entity ...] [--include-retracted/--no-include-retracted] [--include-closed] [--format jsonl|json] [--business NAME] [--agent NAME]`, and add opt-in `--import-retracted` support to `ingatan import`)
- Create: `docs/ADR-global-graph.md` (Architecture Decision Record for global-to-global `edges` and `conflicts`)
- Test: `tests/facts/test_export.py`, `tests/cli/test_export_import.py`

**Concrete steps:**
- [x] **Step 1: Confirm `D-F4` with maintainers.**
- [x] **Step 2: Implement `src/ingatan/facts/export.py`:**
  - Query only rows satisfying `ctx.visible_sql(conn)` (never leaks another agent's private facts or another business's DB).
  - Support filters: `tiers` (`agent`, `business`, `global`), `categories`, `entities` (case-insensitive membership), `include_retracted: bool = True`, `include_closed: bool = False`.
  - Output schema aligns with `ingatan import` (`id`, `text`, `entities`, `keywords`, `tier`, `kind`, `category`, `pinned`, `valid_from`, `review_after`, `source`, plus `status` (`"open"` | `"retracted"` | `"superseded"` | `"expired"`), `retracted_at`, `retract_reason`, and visible `related_to` / `part_of` links from `edges`).
  - Explicitly strip `_INTERNAL_COLUMNS` (`seq`, `text_key`) and never include forgotten facts (already gone from `facts`).
- [x] **Step 3: Add `ingatan export` CLI command & `--import-retracted` option on `ingatan import`:**
  - `ingatan export out.jsonl` writes JSONL (default) or JSON array (`--format json`) atomically (`write_text` / UTF-8).
  - In `ingatan import`, when `--import-retracted` is passed and a record carries `retracted_at` + `retract_reason`, it runs as CLI (`by_user=True`, bypassing the proposal approval queue): skip any statement already matched by `withdrawn_statement`, otherwise create and retract it in a single transaction while **preserving the original `retracted_at`** timestamp (falling back to `now_iso()` only if `retracted_at` is omitted) so exported snapshots preserve exact withdrawal dates. Without `--import-retracted`, skip/report `retracted` records clearly instead of importing them as open facts.
- [x] **Step 4: Write `docs/ADR-global-graph.md`:**
  - Document the current asymmetry: `global.db` runs migrations `0001`–`0008` (so `edges` and `conflicts` tables exist in `global.db`), yet `facts.links` and `facts._util.record_conflicts` always write to `ctx.business`, never `ctx.glob` (`test_a_pair_with_a_global_fact_lives_in_the_business_file` asserts `count(ctx.glob, "conflicts") == 0`).
  - Evaluate options: (1) keep all `edges`/`conflicts` per-business (status quo), (2) store global↔global pairs/edges in `global.db` and mixed global↔business in `business.db`, (3) split read-merge across both DBs. Detail locking order (`ctx.business` vs `ctx.glob`), `forget` purge scope, and migration impact, and record recommended path.
- [x] **Step 5: Write tests in `tests/facts/test_export.py` and `tests/cli/test_export_import.py`:**
  - `test_export_respects_agent_and_business_isolation`
  - `test_export_preserves_retracted_tombstones_and_excludes_forgotten_facts`
  - `test_export_import_round_trip_with_retracted_tombstones` (export from `toko-a`, import into `toko-b` with `--import-retracted`, verify subsequent `remember` of the retracted text is refused).
- [x] **Step 6: Run CHECK, update `CHANGELOG.md` (`Added`), commit.**

**Acceptance criteria:** `ingatan export` produces portable, filtered JSON/JSONL snapshots that respect agent/business isolation and preserve retracted tombstones across import round-trips; `docs/ADR-global-graph.md` documents the global graph decision clearly.
