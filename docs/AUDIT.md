# Ingatan Technical Audit

Audit date: 2026-12-05  
Codebase snapshot: `v0.1.0` (`725c5a2`), `18,204` lines of Python under `src/ingatan/`, 8 SQLite migrations (`0001_initial.sql`–`0008_retraction.sql`), 57 offline eval scenarios ([evals/reports/latest.md](../evals/reports/latest.md)), and 1,263 test functions under `tests/`.

---

## 1. Executive Summary & Scope

This audit reviews Ingatan's core storage, search/ranking, retraction/deduplication, LLM episode extraction, MCP stdio/HTTP servers, and CLI modules for correctness, concurrency safety, security boundaries, maintainability, and incremental feature gaps.

### Architecture Health

Ingatan's foundational invariants are well enforced in code:

- **Strict module layering**: lower layers (`timeutil`, `errors`, `db`, `redact`, `scope`, `tokens`, `audit`, `search`) remain free of upward imports; cross-layer table updates (such as `_mark_episode` in `facts/create.py` or `audit/_undo.py`) use explicit SQL rather than circular dependencies.
- **Scope isolation & fail-closed boundaries**: single-business MCP mode (`build_server`) exposes zero `business` or `agent` parameters, multi-business mode (`build_multi_server`) validates against an explicit allowlist, HTTP mode binds scope exclusively to hashed bearer tokens (`tokens.json`), and project `.ingatan.toml` files cannot enable remote LLM/embedding providers or weaken `require_approval`.
- **Byte-level deletion (`forget`)**: `PRAGMA secure_delete = ON`, FTS5 `secure-delete`, index `optimize`, and `PRAGMA wal_checkpoint(TRUNCATE)` are wired consistently, and retraction tombstones intentionally reuse the `facts` row so `forget` leaves zero trace.
- **Measured ranking baseline**: [evals/reports/latest.md](../evals/reports/latest.md) (2026-12-02) records 56/57 passing FTS5 scenarios (1 semantic scenario skipped without local model), `100.0%` recall@5 (62 checks), `0.0%` stale rate (88 checks), and `0.0%` leak rate (128 results).

### Finding Counts

| Group | IDs | Count | Severity / Priority Distribution |
|---|---|---|---|
| Verified Non-Bugs & Boundaries | `V1`–`V5` | 5 | Informational (intentional design / false alarms cleared) |
| Priority Bugs | `B1`–`B5` | 5 | 2 High (`B1`, `B2`), 2 Medium (`B3`, `B4`), 1 Low-Medium (`B5`) |
| Security & HTTP Reliability | `S1`–`S4` | 4 | 2 Medium (`S1`, `S2`), 2 Low-Medium (`S3`, `S4`) |
| Refactoring & Maintainability | `R1`–`R7` | 7 | 4 Medium (`R1`, `R3`, `R5`, `R6`), 3 Low (`R2`, `R4`, `R7`) |
| Feature Opportunities | `F1`–`F4` | 4 | Scoped incremental roadmap enhancements |

---

## 2. Verified Non-Bugs & Deliberate Design Boundaries (`V1`–`V5`)

Several patterns that appear suspicious at first glance were verified against the implementation and schema and confirmed to be intentional, safe, or deliberate trade-offs.

### `V1`: Nested Dual-DB Transactions (`transaction(ctx.business), transaction(conn)`)

- **Locations**: `src/ingatan/db/__init__.py:283-301`, `src/ingatan/facts/create.py:357,641,671`, `src/ingatan/facts/change.py:163,219,374`, `src/ingatan/facts/retract.py:74`, `src/ingatan/facts/backfill.py:139`, `src/ingatan/proposals/__init__.py:175,262,291`, `src/ingatan/audit/_undo.py:69`, `src/ingatan/cli/conflicts.py:224`.
- **Verification**: `transaction(conn)` checks `if conn.in_transaction: yield conn; return` (`src/ingatan/db/__init__.py:290-292`). When `tier` is `"agent"` or `"business"`, `conn is ctx.business`, so the inner `transaction(conn)` is a re-entrant no-op governed by the outer `BEGIN IMMEDIATE` / `COMMIT` / `ROLLBACK`. When `tier == "global"`, `conn is ctx.glob`, and every dual-DB write path across the entire codebase acquires `ctx.business` before `ctx.glob` (`business` -> `glob`), preventing AB-BA lock-order deadlocks across concurrent processes.
- **Nuance**: Python exits `with a, b:` in LIFO order, so `conn` (`global.db`) commits before `ctx.business`. In `remember`'s direct-save path (`src/ingatan/facts/create.py:641-661`), `link_facts` and `_mark_episode` run *before* `conn` exits, so an exception inside either rolls back both databases. Only a failure in `ctx.business`'s final `COMMIT` after `global.db` already committed (e.g., disk full on one filesystem) could leave the two databases momentarily out of sync.

### `V2`: `_neighbor_map` Queries Only `ctx.business`

- **Locations**: `src/ingatan/search/core.py:562-580`, `src/ingatan/db/migrations/0002_semantic_and_structure.sql:38-49`, `src/ingatan/facts/links.py:19-30,41,62-67,170-177`, `src/ingatan/facts/_util.py:109-135`.
- **Verification**: `_neighbor_map` queries `edges` solely on `ctx.business`. By schema and module contract (`facts/links.py` and `facts/_util.py`), all `edges` and `conflicts` rows live in `<business>.db`—even when one or both endpoints are `global` facts. (`global.db` receives empty `edges` and `conflicts` tables during `migrate`, which are never written.)
- **Trade-off**: Strict single-business isolation is preserved—links and conflict resolutions made while working in `toko-a` never leak into `toko-b`. The deliberate trade-off is that a link between two `global` facts created in `toko-a` is not visible when querying from `toko-b` (addressed further as an explicit ADR item in `F4`).

### `V3`: Seven Lexical BM25 Signal Calls in `search.recall`

- **Location**: `src/ingatan/search/core.py:340-370,703-752`.
- **Verification**: `recall` invokes `lexical()` up to seven times (`word_bm`, `tri_bm`, `phrase_bm`, `alias_word_bm`, `alias_tri_bm`, `exp_word_bm`, `exp_tri_bm`).
  1. **Short-circuiting**: `lexical()` returns `{}` immediately when `terms` is empty (`lines 706-707`), so queries without identifier phrases, project aliases, or Indonesian root expansions incur zero SQLite calls for those signals.
  2. **Serial execution constraint**: `Context` holds one `sqlite3.Connection` per file protected by `ctx.lock` (`RLock`, `src/ingatan/scope/__init__.py:875-888`) and per-context `asyncio.Lock` (`src/ingatan/mcp/server.py:167-184`), so SQLite queries on a `Context` cannot parallelize anyway.
  3. **Ranking semantics**: `_bm25_scores` (`lines 360-370`) normalizes raw `bm25()` per index (`facts_fts` vs `facts_tri`) and per file (`business` vs `global`) as a share of that query's best hit (`abs(bm) / top`), then `_competition_ranks` ranks each signal independently with distinct RRF weights (`1.0`, `PHRASE_WEIGHT = 1.0`, `ALIAS_WEIGHT = 0.85`, `EXPANDED_WEIGHT = 0.25`). Merging these into fewer `OR` queries would mix `facts_fts` and `facts_tri` BM25 scales and let root expansions/aliases distort exact-match normalization.

### `V4`: `extract_pending` In-Batch Deduplication

- **Location**: `src/ingatan/extract/__init__.py:128-140,350,385-392`.
- **Verification**: `seen = _known_keys(ctx)` preloads `fact_text_key` values for all `pending` proposals and all `rejected` proposals with `$.source.extracted_by IS NOT NULL`. Inside `read_one`, `if key in seen or _is_stored(ctx, key):` skips duplicates across the batch and against already-open facts, and `seen.add(key)` prevents proposing the same text twice in a single `extract_pending` pass. (See `B1` for the ordering defect when `facts.remember()` fails or refuses a retracted tombstone.)

### `V5`: MCP Trust Boundaries (`OQ-9`, Single/Multi Schema, `/healthz`)

- **Locations**: `src/ingatan/proposals/__init__.py:1-5`, `src/ingatan/mcp/server.py:1-5,292-293,521-535`, `src/ingatan/mcp/http.py:45-52,320-346`, `tests/mcp/test_server.py:88-100`.
- **Verification**:
  - **Proposal queue (`OQ-9`)**: `pending`, `approve`, `reject`, and `purge` are strictly CLI-only; MCP exposes only the eight tools (`brief`, `recall`, `remember`, `supersede`, `confirm`, `retract`, `forget`, `history`), and `brief` surfaces only `pending_count`, never pending proposal payloads.
  - **Scope isolation**: Single-business `build_server` exposes no `business`/`agent` schema fields; `build_multi_server` validates `business` against `allowed_set` (`server.py:544-550`) without cross-business search.
  - **HTTP `/healthz` and `/mcp`**: `/healthz` intentionally responds unauthenticated (`200 {"status": "ok"}` on `GET`/`HEAD`, `405` otherwise) with no version, scope, or DB metadata. `/mcp` requires `Authorization: Bearer <token>`, returns uniform `401` on missing/malformed/unknown tokens, and throttles failed auth per client IP (`MAX_FAILED_AUTH_PER_MINUTE = 30`). `TRANSPORT_SECURITY` disables Host/Origin DNS-rebinding checks intentionally (`http.py:45-52`) because every `/mcp` call is token-authenticated and reverse-proxy/Tailscale hostnames vary.

---

## 3. Priority Bugs (`B1`–`B5`)

### `B1` [High]: `extract_pending` Ignores Retracted Tombstone Refusals, Misses `dry_run` Tombstones, and Mutates `seen` Early

- **Locations**: `src/ingatan/extract/__init__.py:385-420`, `src/ingatan/facts/create.py:268-294,537-539,642-644,672-674`.
- **Root Cause**:
  1. `facts.remember(...)` at `src/ingatan/extract/__init__.py:397-412` does not raise when a candidate matches a retracted tombstone; instead it returns `RememberResult(fact_id=None, proposal_id=None, similar=[...], message="Not saved...")` (`src/ingatan/facts/create.py:297-307`). `extract_pending` discards the return value and unconditionally executes `kept += 1`, `proposed += 1`, `linked += len(item_links)`, and `texts.append(clean)` (`lines 416-419`).
  2. In `dry_run=True`, `facts.remember()` is skipped (`line 395`), and `_is_stored(ctx, key)` (`lines 143-154`) only checks `is_valid_sql()` (open facts). It never calls `facts.withdrawn_statement(...)`, so `dry_run` counts retracted statements as items that would be proposed.
  3. `seen.add(key)` executes at `line 392` *before* `facts.remember()` at `line 397`. If `facts.remember()` raises `IngatanError` (`lines 413-415`, e.g., an invalid link target or `ValidationError`) or refuses a tombstone, `key` remains in `seen` for the rest of the pass.
- **Reproduction & Impact**:
  - Suppose `Budi` retracts `"Harga grosir kopi susu literan Rp 85.000 per botol"`. A later episode mentioning that wrong sentence is processed by `ingatan extract`.
  - Actual DB effect: `facts.remember()` refuses to create a proposal (`proposals` table remains unchanged).
  - Reported effect: `ExtractReport` reports `proposed=1`, includes the retracted text in `texts`, adds any model-emitted relations to `relations`, and consumes 1 slot of `MAX_FACTS_PER_EPISODE` (`8`). Under `--dry-run`, the operator sees a misleading `proposed=1` preview for a statement that real extraction will refuse.
- **Recommended Fix**:
  - Capture `res = facts.remember(...)`; when `res.proposal_id is None` (retracted tombstone), count it under `known += 1` (or a dedicated `retracted` / `skipped` counter if desired, keeping `proposed`, `kept`, `relations`, and `texts` untouched).
  - In `dry_run`, check `facts.withdrawn_statement(ctx, clean, tier="business", entities=_strings(item.get("entities")))` (subject to the `B3` decision on entity matching) before counting the item as proposed.
  - Move `seen.add(key)` to run only after `facts.remember()` succeeds (or in `dry_run` after the tombstone check passes).

---

### `B2` [High]: `_newer_of_a_pair_first` Runs After `[:limit]` Truncation in `search.recall`

- **Location**: `src/ingatan/search/core.py:890-892,929-969`.
- **Root Cause**:
  ```python
  ordered = sorted(pool, key=lambda i: (-round(scores[i], 12), -recency[i], i))[:limit]
  if doubted:
      ordered = _newer_of_a_pair_first(ctx, ordered, pool, doubted)
  ```
  `_newer_of_a_pair_first` ensures that when two facts form an open conflict pair, the newer correction always precedes the older conflicting fact even if the older fact achieved a higher lexical or semantic score (`lines 932-940`). Because `[:limit]` slices `ordered` *before* `_newer_of_a_pair_first` runs:
  - When `limit=1`, `len(shown) < 2` (`line 942`) always triggers and returns immediately.
  - When `limit=5` (the default) and the older conflicting fact ranks inside `#1`–`#5` while the newer correction ranks `#6` or lower among matching candidates, the newer fact is discarded before `_newer_of_a_pair_first` sees it.
- **Reproduction & Impact**:
  - Save `OLD = "Ongkir Surabaya: ongkir Rp 12.000 per kg."` (`2026-11-01`), then save conflicting `NEW = "Mulai bulan ini tarif kirim paket reguler ke kota Surabaya naik menjadi Rp 14.000 per kg..."` (`2026-11-03`). Both share an open conflict pair.
  - Calling `search.recall(ctx, "ongkir surabaya", limit=1)` returns `[OLD]` alone—surfacing the stale/wrong price first despite `NEW` being the newer correction in an unresolved conflict pair. Similarly, with 5 higher-scoring distractor/older facts in a store, `limit=5` can return `OLD` while dropping `NEW`.
- **Recommended Fix**:
  - Run `_newer_of_a_pair_first` on the full sorted candidate list *before* slicing `[:limit]`:
    ```python
    ordered = sorted(pool, key=lambda i: (-round(scores[i], 12), -recency[i], i))
    if doubted:
        ordered = _newer_of_a_pair_first(ctx, ordered, pool, doubted)
    ordered = ordered[:limit]
    ```
  - Because `order` expands from `<= limit` to `len(pool)` (up to ~150–250 candidates), keep the reordering loop (`core.py:960-966`) bounded/indexed cleanly (e.g. tracking positions in an index map or bounding passes by `len(newer_older)`) to avoid worst-case `O(N^3)` `order.index(...)` overhead when many pairs exist.
  - Add regression tests in [tests/search/test_conflict_order.py](../tests/search/test_conflict_order.py) for `limit=1` and the `limit=5` boundary, and re-run `python -m evals` to confirm no metric regressions.

---

### `B3` [Medium]: `_find_duplicate` Requires Exact `row_ents == ent_set`, Enabling Tombstone Bypass and Rendering Entity Merging Dead

- **Locations**: `src/ingatan/facts/create.py:222-265,268-294,357-386`, `docs/RETRACTION.md:79-88,150-151`, `tests/facts/test_retract.py:137-156`.
- **Root Cause**:
  `_find_duplicate` (`src/ingatan/facts/create.py:261-264`) checks:
  ```python
  row_ents = {e.casefold() for e in loads_list(str(row["entities"]))}
  if normalize_fact_text(str(row["text"])) == norm_new and row_ents == ent_set:
      return row
  ```
  Two distinct issues follow from `row_ents == ent_set`:
  1. **Retracted tombstone bypass**: If a retracted fact was stored with `entities=["kopi susu"]`, calling `remember` later with the *exact same statement text* in the same tier and category—but with `entities=None` (omitted) or `entities=["kopi susu", "botol"]`—does not match `row_ents == ent_set`, so the withdrawn falsehood is saved as a new open fact. (Similarly, `withdrawn_statement` at `lines 268-294` passes `entities` to `_find_duplicate`.)
  2. **Dead entity-merging logic in `_refresh_duplicate`**: `_refresh_duplicate` (`lines 358-373`) calls `_find_duplicate` (requiring `row_ents == ent_set`) and then computes `merged_ent = clean_list([*old_ent, *entities])`, persisting `merged_ent` to `facts.entities` (`line 382`) and the `confirm` audit entry (`lines 398, 405`). Because `row_ents == ent_set` already succeeded, `merged_ent` can never introduce a new entity. Open-fact deduplication also creates duplicate fact rows whenever the exact same sentence is saved again without repeating the exact entity set.
- **Contract / Spec Tension (Requires Explicit Decision)**:
  - `docs/RETRACTION.md:80,150-151` and `tests/facts/test_retract.py:137-156` explicitly specify and assert that remembering the same text with *different entities* (`{"entities": ["kopi susu", "botol"]}`) **is saved**.
  - Changing `state="retracted"` to ignore `entities` (matching on `text_key` + normalized text + `tier` + `category` + visibility alone) closes the tombstone bypass (especially for `ingatan extract` or agents omitting `entities`), but intentionally alters that tested contract in `tests/facts/test_retract.py:141`.
  - Leaving `state="open"` strict (`row_ents == ent_set`) vs relaxing it (e.g., matching on normalized text + `tier` + `category`, or subset) determines whether `merged_ent` in `_refresh_duplicate` becomes live functionality or should be removed.
- **Recommended Fix**:
  - Separate `state="retracted"` and `state="open"` matching policy explicitly in `_find_duplicate` (recommended: for `state="retracted"`, match by normalized text + `tier` + `category` + visibility without requiring exact `row_ents == ent_set`, updating `docs/RETRACTION.md` and `tests/facts/test_retract.py:141`; for `state="open"`, decide whether to match regardless of entities so `_refresh_duplicate` actually merges new entities, or keep `row_ents == ent_set` and remove the dead `merged_ent` merge/diff logic).

---

### `B4` [Medium]: Race Window Between `similar_facts` (Outside Lock) and `create_fact` (Inside Lock)

- **Locations**: `src/ingatan/facts/create.py:581-596,641-661`, `src/ingatan/proposals/__init__.py:143-158,175-239`.
- **Root Cause**:
  `remember` runs `similar_facts(...)` at `src/ingatan/facts/create.py:581-596` *before* acquiring `with transaction(ctx.business), transaction(conn):` at `line 641`. While `remember` re-checks `withdrawn()` (`line 642`) and `refresh_repeat()` (`line 648`) inside the write lock, it never re-checks for conflicting facts inserted by another process between `line 581` and `line 641`. (`proposals.approve` has the analogous window between `fresh_similar` at `proposals/__init__.py:143-158` and `with transaction(ctx.business), transaction(conn):` at `line 175`.)
- **Reproduction & Impact**:
  - Process A calls `remember(ctx_a, "Ongkir Surabaya Rp 15.000", entities=["Surabaya"], tier="business")` while Process B concurrently calls `remember(ctx_b, "Ongkir Surabaya Rp 18.000", entities=["Surabaya"], tier="business")`.
  - Both processes execute `similar_facts` before either commits, both observe `similar == []`, and both commit under `transaction(...)`. Neither fact receives a `conflicts` row, `possible conflict` status, or `_newer_of_a_pair_first` ordering.
- **Recommended Fix**:
  - Inside `with transaction(ctx.business), transaction(conn):` (before `create_fact`), run an incremental conflict check restricted to facts written/opened since `similar_facts` began (e.g., querying facts with `seq > max_seen_seq` or `created_at >= check_started_at`, reusing `new_vec` already computed outside the lock—zero extra model calls inside the transaction—so newly committed concurrent siblings are still paired in `conflicts`).

---

### `B5` [Low-Medium]: Redundant `ctx.business` Write Lock and Split Episode Transaction on `global` Proposal Path

- **Location**: `src/ingatan/facts/create.py:518-534,671-698`.
- **Root Cause**:
  In `remember`'s `needs_approval` branch (`line 671`):
  ```python
  with transaction(ctx.business), transaction(conn):
      refused = withdrawn()
      if refused is not None:
          return refused
      proposal_id = insert_proposal(...)
      audit.write(...)
      if mark_episode and conn is ctx.business:
          _mark_episode(ctx, episode)
  if mark_episode and conn is not ctx.business:
      _mark_episode(ctx, episode)
  ```
  When `tier == "global"`, `conn` is `ctx.glob`. Acquiring `transaction(ctx.business)` on `line 671` holds an exclusive `BEGIN IMMEDIATE` write lock on `<business>.db` for the entire `global.db` proposal write even though nothing inside `lines 672-695` writes to `ctx.business` on the normal path—and then `lines 696-697` acquire a *second* `transaction(ctx.business)` afterward for `_mark_episode`.
- **Lock-Order Subtlety**:
  `withdrawn()` (`lines 518-533`) calls `_mark_episode(ctx, episode)` if a tombstone is found. If `transaction(ctx.business)` is dropped when `conn is ctx.glob`, `withdrawn()` must **not** call `_mark_episode` while still inside `with transaction(conn):` (`ctx.glob`), because that would acquire `ctx.business` while holding `ctx.glob` (`glob` -> `business`), reversing the repo's `business` -> `glob` lock order!
- **Recommended Fix**:
  - For `needs_approval` when `conn is not ctx.business` (`tier == "global"`), acquire only `with transaction(conn):`, run `withdrawn()` without marking the episode inside the lock, and run `_mark_episode(ctx, episode)` *after* `with transaction(conn):` exits (for both refused-tombstone and created-proposal outcomes).

---

## 4. Security Hardening & HTTP Reliability (`S1`–`S4`)

### `S1` [Medium]: Link-Local SSRF Inconsistency in `search/embed.py` and Duplicated Host Helpers

- **Locations**:
  - `src/ingatan/search/embed.py:346-352,355-372,411-413`
  - `src/ingatan/scope/__init__.py:362-367,376-381`
  - `src/ingatan/extract/llm.py:187-198`
  - `src/ingatan/mcp/http.py:60-68`
  - `src/ingatan/search/local.py:236`
- **Root Cause**:
  `scope.validate_api_base` (`src/ingatan/scope/__init__.py:376-381`) blocks `http://` to link-local addresses using `addr.is_loopback or (addr.is_private and not addr.is_link_local)`. By contrast, `search/embed.py`'s defense-in-depth helper `_is_loopback_or_private` (`lines 346-352`) checks only:
  ```python
  return bool(addr and (addr.is_loopback or addr.is_private)) or host == "localhost"
  ```
  In Python's `ipaddress` module, IPv4 link-local `169.254.0.0/16` (including cloud instance metadata `169.254.169.254`), IPv6 `fe80::/10`, and unspecified addresses (`0.0.0.0`, `::`, where `addr.is_unspecified` is True) all report `addr.is_private == True`, and IPv4-mapped IPv6 addresses (`::ffff:169.254.169.254`) bypass naive IPv4-only checks unless `addr.ipv4_mapped` is unwrapped. Consequently, `_validate_remote_url` in `embed.py` permits plain `http://169.254.169.254/...` (and both `scope` and `embed` permit `0.0.0.0` / `::` / `::ffff:169.254.169.254`) whenever `EmbeddingConfig` is instantiated directly or via config (explicitly noted as a supported defense-in-depth boundary in `embed.py:358-359`).
  Additionally, five separate host-classification helpers exist across `scope`, `embed`, `llm`, `http`, and `local`, with subtle differences (`.localhost` handled only in `llm.py:192`; `is_link_local` excluded in `scope` but allowed in `embed` and `llm`).
- **Recommended Fix**:
  - Centralize canonical host classifiers in `src/ingatan/scope/` (e.g. `scope/_net.py`: `is_loopback_host(host)` and `is_local_or_private_http_target(host)` excluding `is_link_local` and `is_unspecified` and unwrapping `ipv4_mapped` for SSRF URL guards, plus proxy-bypass semantics where appropriate) and reuse them from `search/embed.py`, `extract/llm.py`, `search/local.py`, and `mcp/http.py` (respecting `scope -> search -> extract -> mcp` layering).

---

### `S2` [Medium]: Missing Total-Call `_Deadline` and `RecursionError` Guard in `search/embed.py`

- **Locations**: `src/ingatan/search/embed.py:404-443,571-579`, contrasted with `src/ingatan/extract/llm.py:109-185,220-238`.
- **Root Cause**:
  1. `_http_post_json` (`src/ingatan/search/embed.py:423-443`) enforces `timeout` only via `urllib`'s `open(request, timeout=timeout)`, which bounds individual socket reads rather than total call duration. A slow-drip remote embedding endpoint sending 1 byte per read interval can hang a `recall`, `remember`, or `backfill` worker thread indefinitely (holding `ctx.lock` and `asyncio.Lock` in the MCP server!).
  2. `json.loads(raw.decode("utf-8"))` at `embed.py:441` has no `except RecursionError` guard, and `RecursionError` is absent from `_EMBED_ERRORS` (`lines 571-579`). A deeply nested JSON response (`[[[[...]]]]` under the 1 MB cap) from a remote embedding endpoint raises an unhandled `RecursionError` out of `embed_text()`, crashing `recall()` or `remember()` instead of falling back to lexical search.
- **Recommended Fix**:
  - Because `search` sits below `extract` in module layering and cannot import `extract`, extract `_Deadline`, `_RefuseRedirects`, and the watched HTTP/HTTPS opener into `scope` (e.g. `src/ingatan/scope/_net.py`) and share them across `search/embed.py` and `extract/llm.py` to bound total request wall-clock duration.
  - Catch `RecursionError` around `json.loads` in `_http_post_json` and convert it to `ValueError` (or `IngatanError`), matching `extract/llm.py:237-238`, so `embed_text` degrades gracefully to `None`.

---

### `S3` [Low-Medium]: Revoked Scope Servers in `mcp/http.py` Are Evicted Only on `401`

- **Location**: `src/ingatan/mcp/http.py:339-346,364-374`.
- **Root Cause**:
  `_evict_revoked_scopes()` is invoked only at `line 344`, inside the unauthenticated/invalid-token branch (`if who is None:` and not throttled).
- **Impact**:
  If an operator runs `ingatan token revoke <id>` and the decommissioned client simply stops connecting, its cached `_ScopeServer` (`StreamableHTTPSessionManager`, dedicated `run_manager()` asyncio task, and open `business.db` + `global.db` SQLite connections holding WAL handles) remains open in `self._servers` until an unrelated unthrottled `401` request happens to arrive or the HTTP process restarts.
- **Recommended Fix**:
  - Evict revoked scopes proactively without scanning `tokens.json` on every valid request: e.g. check `tokens.json` mtime (or a lightweight periodic/TTL check on request entry, e.g., every 30–60 s or when `TokenStore` reloads on mtime change, plus an optional background sweep inside `lifespan()`).

---

### `S4` [Low-Medium]: `HTTPApp._start` Opens Contexts Without Retry on Transient SQLite Lock

- **Location**: `src/ingatan/mcp/http.py:238-241`, contrasted with `src/ingatan/mcp/server.py:563,834-847,888`.
- **Root Cause**:
  `HTTPApp._start` runs `context = await asyncio.to_thread(open_context, scope)` directly. Unlike stdio mode (`_open_with_retry` in `mcp/server.py:834-847`, which retries `"locked"`/`"busy"` `OperationalError` up to 40 × 0.25 s), HTTP mode immediately fails `_start` and returns `503 {"error": "service unavailable"}` (`http.py:349-352`) if a concurrent CLI command (`ingatan forget`, `ingatan init`, `ingatan doctor`) is migrating or checkpointing the same database during first scope open.
- **Recommended Fix**:
  - Reuse a shared retry helper (e.g., `open_context_with_retry` in `scope` or importing `_open_with_retry` from `mcp/server.py` into `mcp/http.py`) inside `asyncio.to_thread` in `HTTPApp._start`.

---

## 5. Refactoring, Performance & Maintainability (`R1`–`R7`)

### `R1` [Medium]: Tool Definition Duplication in `src/ingatan/mcp/server.py`

- **Location**: `src/ingatan/mcp/server.py:292-515` (`build_server`) and `lines 521-813` (`build_multi_server`).
- **Observation**: Both builders register the exact same eight tools (`brief`, `recall`, `remember`, `supersede`, `confirm`, `retract`, `forget`, `history`), duplicating ~220 lines of `Annotated[..., Field(...)]` schemas and delegation logic. Adding a parameter like `part_of` (`F2`) requires editing both blocks in lockstep.
- **Constraint**: The `mcp` SDK inspects static function signatures and `Annotated[..., Field(...)]` metadata to build Pydantic JSON schemas, and `tests/mcp/test_server.py:88-100` strictly asserts that single-business schemas contain zero `business`/`agent`/`tenant`/`scope` properties. Any refactor must preserve exact static tool schemas (e.g., shared `Annotated` type aliases + shared dispatch helpers, rather than dynamic `*args/**kwargs` wrappers).

---

### `R2` [Low]: Verified Dead Code (`fact_fields`)

- **Location**: `src/ingatan/facts/_util.py:86-87`.
- **Observation**: `fact_fields(row: sqlite3.Row, *names: str) -> dict[str, Any]` has zero callers across `src/`, `tests/`, and `evals/`.
- **Action**: Remove `fact_fields`.

---

### `R3` [Medium]: Redundant Double Tokenization in `recall` Noise Gate

- **Location**: `src/ingatan/search/core.py:782-808`.
- **Observation**:
  Lines 782-790 run `_term_coverage(blob, target_terms, extra)` for every candidate in `pool`. Then inside the multi-term noise gate (`if pool and len(tokens) >= 3 and non_noise:`, `lines 793-808`), line 797 unconditionally calls `_matched_term_count(blobs[fact_id], tokens, extra)`, which invokes `_term_coverage` a **second** time (re-running `_WORD.findall(blob)` and `stem_id.candidates`) even when `specific_hits >= 1` or `fact_id in entity_counts / phrase_bm / sem_scores / alias_*` already satisfies the condition at `lines 798-806`.
- **Recommended Fix**: Evaluate `_matched_term_count` lazily only when `specific_hits == 0` and none of the strong signals matched, preserving identical filtering semantics and eval scores.

---

### `R4` [Low]: Unbounded Merged Metadata in `_refresh_duplicate` and Inline Thresholds in `search/core.py`

- **Locations**: `src/ingatan/facts/create.py:42,370-385`, `src/ingatan/search/core.py:673,675,793,812,829,1028,1041-1042,1051,1318,1342-1347`.
- **Observation**:
  1. `_refresh_duplicate` (`facts/create.py:372-373`) computes `merged_kw = clean_list([*old_kw, *keywords])` without enforcing `MAX_FIELDS_PER_CALL` (`100`, `line 42`), allowing repeated deduplicated `remember` calls with distinct keywords to grow a single row's `keywords` JSON array indefinitely. (Meanwhile `merged_ent` is dead per `B3`.)
  2. `search/core.py` names primary tuning constants at lines 45-129, while leaving several secondary thresholds inline: query cap `1000` (`line 673`), max recall limit `50` (`line 675`), multi-term gate min tokens `3` (`lines 793, 812, 1028, 1041`), min store size `8` for facts (`lines 812, 829`) and `4` for notes (`lines 1042, 1051`), resource-ID guard overlap ratio `0.75` (`line 1318`), and conflict overlap thresholds `2`, `4`, `3` (`lines 1342, 1343, 1347`).

---

### `R5` [Medium]: `facts.history._by_entity` Full-Table Scan and `$.after.affects` Parity Gap

- **Location**: `src/ingatan/facts/history.py:21-40,51-67`.
- **Observation**:
  1. `_by_entity` runs `SELECT id, entities FROM facts WHERE {ctx.visible_sql(conn)}` (`line 58`), scanning every visible fact in both `business.db` and `global.db` and running `json.loads` (`loads_list`) on every row in Python—even though `facts_fts` indexes `entities` (`0001_initial.sql:36-38`) and `search/core.py:_shared_entity_rows` (`lines 1159-1203`) already narrows candidates via `facts_fts` (`entities : ...`) before exact comparison.
  2. `_by_id` (`lines 27-36`) collects audit entries whose `change -> '$.after.affects'` names the fact (capturing proposal approvals, rejections, queued retractions, promotions, and undos across `proposals/__init__.py:222,334,397`, `facts/retract.py:181`, `facts/change.py:196`, `audit/_undo.py:325,386`), whereas `_by_entity` (`line 67`) calls only `audit.entries(ctx, fact_ids=ids)` and misses those `affects` entries.

---

### `R6` [Medium]: Monolithic Functions / Files (`extract_pending` and `cli/commands.py`)

- **Locations**: `src/ingatan/extract/__init__.py:319-470`, `src/ingatan/cli/commands.py` (2,033 lines).
- **Observation**:
  - `extract_pending` (`152` lines) nests a 60-line closure `read_one` (`lines 363-422`) coupling LLM response parsing, numeric grounding, dedup, `facts.remember` dispatch, and retry/unreachable accounting.
  - `src/ingatan/cli/commands.py` (`2,033` lines) mixes Typer CLI definitions with bulk JSON import validation/dry-run logic (`lines 1051-1447`), `move` (`lines 1450-1512`), `proposals`, `forget`, `conflicts`, `embeddings`, `alias`, and `hook`, whereas `doctor.py`, `conflicts.py`, `render.py`, `review.py`, and `setup.py` are already cleanly separated. Splitting `commands.py` by command group and extracting `import` logic into a lower testable module improves maintainability while preserving `ingatan.cli:main` entrypoints.

---

### `R7` [Low]: Cross-Business Orphan `edges`/`conflicts` After `global` `forget` & Strong-Ref Connection Caches

- **Locations**: `src/ingatan/facts/forget.py:59-63`, `src/ingatan/search/core.py:1069-1095`.
- **Observation**:
  1. `forget(ctx, global_fact_id, by_user=True)` deletes `conflicts` and `edges` referencing `fact_id` only in `ctx.business` (`lines 59-63`). Any *other* `<other-business>.db` in `$INGATAN_HOME` that had linked or conflicted with that `global` fact retains orphan IDs in `edges` / `conflicts`. This does not leak content or break `recall`/`status_of` (missing IDs are ignored by `_rows_by_id` and `_open_conflict_ids`), and `ingatan conflicts prune` cleans unresolved conflicts per business, but no equivalent prune exists for `edges` (see `F3`).
  2. `_generic_cache` (LRU max 16) and `_usage_writes` (LRU max 64) in `search/core.py:1071-1075` store strong references to `sqlite3.Connection` objects to avoid `id(conn)` reuse hazards. In long-lived HTTP processes or test suites opening/closing many short-lived contexts, closed connections remain pinned until evicted by 16/64 newer entries. (`sqlite3.Connection` does not support `weakref.ref` in Python 3.10–3.14, and `scope` sits below `search`, so `Context.close()` cannot import `search` directly.) Instead, expose explicit `search.drop_connection_caches(conn)` / `search.clear_caches()` helpers invoked from higher layers (`mcp/http.py`, `mcp/server.py`) on context teardown, paired with a `sqlite3.ProgrammingError` closed-connection guard in `_change_marker`.

---

## 6. Feature Opportunities (`F1`–`F4`)

All four opportunities align with Ingatan's core principles (offline/free first, explicit doubt, auditability, measured impact):

### `F1`: `recall --explain` / Ranking Trace (CLI & Python API)

- **Motivation**: `search.recall` fuses up to seven lexical signals, semantic cosine, entity match, query-term coverage, pinned/category boost, volatile freshness, overdue discount, usage boost, and conflict-pair reordering (`search/core.py:700-926`), yet the CLI currently has **no** `ingatan recall` command at all (`src/ingatan/cli/commands.py`). When an unexpected fact ranks #1 or is dropped by the noise gate, debugging currently requires reading source or ad-hoc SQLite queries.
- **Scope**: Add an opt-in `explain: bool = False` path in `search.recall` (attaching structured per-hit signal ranks/multipliers and gate drops on `RecallResult` / `FactHit`) and introduce `ingatan recall QUERY [--explain]` in the CLI, leaving default MCP `recall` output unchanged to preserve agent context budgets.

### `F2`: Selective MCP Parity — Expose `part_of` on MCP `remember`

- **Motivation**: `facts.remember` (`src/ingatan/facts/create.py:436`), `extract_pending` (`src/ingatan/extract/__init__.py:411`), and `ingatan link --relation part_of` (`src/ingatan/cli/commands.py:1940`) all support `part_of` hierarchy edges, whereas MCP `remember_tool` in both `build_server` (`mcp/server.py:421-428`) and `build_multi_server` (`lines 715-722`) exposes only `related_to`.
- **Scope**: Add optional `part_of: list[str] | None = None` to both MCP `remember_tool` signatures. Explicitly retain OQ-9 boundaries: `source`, `valid_from`, `as_proposal`, and all proposal-queue inspection/approval operations stay CLI/internal only.

### `F3`: Proactive Memory Hygiene (`ingatan doctor --deep` / `gc`)

- **Motivation**: Over time, stores accumulate structural clutter that basic schema checks in `cli/doctor.py` do not flag: orphan `edges`/`conflicts` left in secondary businesses after `global` `forget` (`R7`), chronically overdue volatile facts, active retracted tombstones (noting that tracking blocked-attempt counts would require a future counter/log event), and episodes/notes stuck at `MAX_READ_FAILURES`.
- **Scope**: Add an opt-in deep audit/cleanup command (e.g. `ingatan doctor --deep` for read-only reporting and `ingatan gc` / `--prune` for explicit user cleanup of orphan `edges`/`conflicts` across businesses).

### `F4`: Portable Filtered Snapshot/Export Preserving Tombstones & Global Link ADR

- **Motivation**: [docs/backup-restore.md](backup-restore.md) covers whole-file SQLite `.backup`, while `ingatan import` imports new/existing JSON records. There is no portable, schema-version-independent export format that filters by tier/business/state while preserving `retract` tombstones (`retracted_at`, `retract_reason`) and `edges` without leaking forgotten facts (forgotten rows simply do not exist, preserving byte-level `forget`).
- **Companion ADR**: Document an explicit Architecture Decision Record on global-to-global `edges` and `conflicts` (`V2`): confirm whether keeping `global` links business-local in `<business>.db` remains permanent policy or whether a `global.db` edge scope should be introduced.

---

## 7. Summary Matrix

| ID | Category | Severity / Priority | Primary File(s) | Effort | Risk |
|---|---|---|---|---|---|
| `V1` | Verified Non-Bug | Info | `src/ingatan/db/__init__.py`, `src/ingatan/facts/create.py` | — | — |
| `V2` | Verified Boundary | Info | `src/ingatan/search/core.py`, `src/ingatan/facts/links.py` | — | — |
| `V3` | Verified Boundary | Info | `src/ingatan/search/core.py` | — | — |
| `V4` | Verified Non-Bug | Info | `src/ingatan/extract/__init__.py` | — | — |
| `V5` | Verified Boundary | Info | `src/ingatan/proposals/__init__.py`, `src/ingatan/mcp/server.py`, `src/ingatan/mcp/http.py` | — | — |
| `B1` | Bug | High | `src/ingatan/extract/__init__.py:385-420`, `src/ingatan/facts/create.py:268-294` | S | Low |
| `B2` | Bug | High | `src/ingatan/search/core.py:890-892,929-969` | S | Low |
| `B3` | Bug | Medium | `src/ingatan/facts/create.py:222-265,370-386`, `docs/RETRACTION.md` | M | Med |
| `B4` | Bug | Medium | `src/ingatan/facts/create.py:581-661`, `src/ingatan/proposals/__init__.py:143-175` | M | Med |
| `B5` | Bug | Low-Med | `src/ingatan/facts/create.py:518-534,671-698` | S | Low |
| `S1` | Security | Medium | `src/ingatan/search/embed.py:346-372`, `src/ingatan/scope/__init__.py:376-381`, `src/ingatan/extract/llm.py:187-198`, `src/ingatan/mcp/http.py:60-68`, `src/ingatan/search/local.py:236` | M | Low |
| `S2` | Security / Reliability | Medium | `src/ingatan/search/embed.py:404-443,571-579` | S | Low |
| `S3` | Reliability | Low-Med | `src/ingatan/mcp/http.py:339-374` | S | Low |
| `S4` | Reliability | Low-Med | `src/ingatan/mcp/http.py:238-241`, `src/ingatan/mcp/server.py:834-847` | S | Low |
| `R1` | Refactoring | Medium | `src/ingatan/mcp/server.py:292-813` | M | Med |
| `R2` | Cleanup | Low | `src/ingatan/facts/_util.py:86-87` | XS | Low |
| `R3` | Performance | Medium | `src/ingatan/search/core.py:782-808` | S | Low |
| `R4` | Maintainability | Low | `src/ingatan/facts/create.py:42,372-373`, `src/ingatan/search/core.py` | S | Low |
| `R5` | Performance / Parity | Medium | `src/ingatan/facts/history.py:21-67` | M | Low |
| `R6` | Maintainability | Medium | `src/ingatan/extract/__init__.py:319-470`, `src/ingatan/cli/commands.py` | L | Med |
| `R7` | Hygiene / Memory | Low | `src/ingatan/facts/forget.py:59-63`, `src/ingatan/search/core.py:1069-1095` | S | Low |
| `F1` | Feature | Enhancement | `src/ingatan/search/core.py`, `src/ingatan/cli/commands.py` | M | Low |
| `F2` | Feature | Enhancement | `src/ingatan/mcp/server.py:367-459,660-752` | XS | Low |
| `F3` | Feature | Enhancement | `src/ingatan/cli/doctor.py`, `src/ingatan/cli/commands.py` | M | Low |
| `F4` | Feature / ADR | Enhancement | `src/ingatan/cli/commands.py`, `docs/` | L | Med |
