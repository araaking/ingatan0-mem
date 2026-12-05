# Ingatan: implementation contract

This is the shared contract for everyone implementing Ingatan (the MVP task list, `docs/PLAN.md`, was completed and removed; it is in the git history, and its `T-` task numbers are still cited in code comments and tests). `PRD.md` wins on behaviour, this file wins on names, signatures and storage layout. If you must deviate, say so in your final report.

## Ground rules

- Python 3.10+ (`from __future__ import annotations` everywhere). Runtime deps: `mcp` (2.x: `mcp>=2.3,<3`, the `MCPServer` API), `pydantic`, `typer`, and `tomli` only for Python < 3.11. Storage is stdlib `sqlite3` only. The optional extra `ingatan[vector]` adds `numpy`, `onnxruntime` and `sentencepiece` for the local embedding model; nothing imports them unless that provider is in use. No network calls anywhere, with three exceptions the user has to ask for: `ingatan embeddings pull` (downloads the local model once), a remote embedding provider (`ollama`, `openai`, `gemini`) if one is configured, and the `[llm]` endpoint that `ingatan extract` calls when one is configured (the server never calls it). The last two are read only from `<INGATAN_HOME>/config.toml` or the environment.
- `src/` layout, package `ingatan`, build backend `hatchling`. Dev deps in a `dev` dependency group: `ruff`, `pyright`, `pytest`.
- Run everything through uv: `uv run python -m pytest`, `uv run ruff check .`, `uv run ruff format --check .`, `uv run python -m pyright`, and `uv run python -m evals`. All five must pass before you report done.
- Tests live in `tests/<module>/test_*.py`. Every test gets an isolated data folder through the `INGATAN_HOME` env var (shared fixture in `tests/conftest.py`). Never touch the real `~/.ingatan`.
- All text files UTF-8. JSON is written with `ensure_ascii=False`. CLI output must not crash on Windows consoles (reconfigure stdout/stderr to UTF-8).
- Code, comments, tool descriptions and messages in English. Comments only where the reason is not obvious.
- A module imports only from modules above it in this order: `timeutil`, `errors`, `db`, `redact`, `scope`, `tokens`, `audit`, `search`, `facts`, `proposals`, `episodes`, `brief`, `ingest`, `extract`, `mcp`, `cli`, `integrations`. (`proposals` needs `facts` to create the approved fact; `facts.remember` must therefore create proposal rows through a small helper that lives in `facts` or lower. Keep it free of import cycles.)

## Small shared modules

- `ingatan/timeutil.py`: `now() -> datetime` (aware, UTC), `iso(dt) -> str` (`YYYY-MM-DDTHH:MM:SSZ`), `parse(str) -> datetime`. `set_now(dt | None)` freezes the clock for tests and evals. Every timestamp in the code comes from `timeutil.now()`. Timestamps are stored as ISO strings, which compare correctly as text. `review_after` and friends accept a date (`YYYY-MM-DD`) or full ISO string on input and are normalised to the full form.
- `ingatan/errors.py`: `IngatanError(Exception)` with a user-facing message. Subclasses: `ConfigError`, `NotFoundError`, `ValidationError`, `ScopeError`, `SchemaError`. The MCP layer and the CLI turn these into clean error output. Nothing else is caught there.

## Storage layout (OQ-3, OQ-4)

- Data folder: `$INGATAN_HOME` if set, else `~/.ingatan/`.
- Files: `<business>.db` and `global.db`. Business names match `^[a-z0-9][a-z0-9_-]{0,63}\Z` (`fullmatch`, so a trailing newline is refused) and may not be `global` or a Windows device name (`con`, `prn`, `aux`, `nul`, `com0`-`com9`, `lpt0`-`lpt9`). Agent names match the same pattern.
- Config: `.ingatan.toml` found in the current folder or the nearest parent, inheriting shared defaults from `<INGATAN_HOME>/config.toml` (`default_agent`, `require_approval`, `[brief].token_budget`, `[brief].episode_share`, `[embeddings]`, `[llm]`, `allowed_businesses`).

```toml
business = "tokoku"
agent = "claude-code"

[brief]
token_budget = 1000
```

- `INGATAN_BUSINESS`, `INGATAN_AGENT`, `INGATAN_REQUIRE_APPROVAL`, and `INGATAN_BUSINESSES` (multi-business allowlist) override the config files, each on its own. Missing business or agent after all sources is a `ConfigError` that names how to set it.
- A project `.ingatan.toml` (which a cloned repository can bring) can only tighten what `<INGATAN_HOME>/config.toml` sets. What it may not set is ignored with a warning on stderr; the environment still wins over both files.
  - `[embeddings] provider` there may only be `none` or `local` (`PROJECT_EMBED_PROVIDERS`). A remote provider is accepted silently when the home config names the same one; otherwise it and the project's `model` are ignored. `api_base`, `api_key_env` and `model_dir` come only from the home config or the environment.
  - `[llm] provider` there may only be `none` (`PROJECT_LLM_PROVIDERS`), by the same rule; `api_base` and `api_key_env` come only from the home config or the environment.
  - `require_approval = true` there turns approval on; `false` there does not turn off what the home config turned on.
  - Its `allowed_businesses` only narrows the home list to the businesses in both. Without a home list it is ignored, so a project list alone never turns on multi-business mode; an empty intersection is a `ConfigError`.

## `ingatan.db`

- `connect(path) -> sqlite3.Connection`: creates the file if needed, `row_factory = sqlite3.Row`, `PRAGMA journal_mode=WAL`, `busy_timeout=10000`, `foreign_keys=ON`, `secure_delete=ON`, `isolation_level=None` (explicit transactions), then runs `migrate`. `busy_timeout` is not honoured by `journal_mode=WAL` on a brand-new file, so `connect` retries that pragma on locked/busy for up to 10 s; several processes can open a fresh data folder at once.
- `transaction(conn)` context manager: `BEGIN IMMEDIATE` … `COMMIT`, rollback on error. Every write goes through it.
- `migrate(conn)`: numbered files `src/ingatan/db/migrations/0001_*.sql`, applied in order above `PRAGMA user_version`, each inside `BEGIN IMMEDIATE` with `user_version` re-checked once the lock is won (a racing process skips what the other applied). A database newer than the code raises `SchemaError`.
- `normalize_fact_text(text)` and `fact_text_key(text)`: the normal form of a fact's text (case, runs of whitespace and trailing punctuation removed, nothing else) and the hash of it stored in `facts.text_key`. `connect` fills the key for rows that predate schema version 3.
- `check_capabilities()` raises `SchemaError` with a clear message when FTS5, the trigram tokenizer, FTS5 `secure-delete` (SQLite 3.42+) or the JSON functions are missing. `LATEST_VERSION` constant.
- `GLOBAL_LOG_OFFSET = 1_000_000_000`: `connect` on `global.db` seeds the `log` AUTOINCREMENT counter to this value (idempotent, under `BEGIN IMMEDIATE`), so a log id names exactly one entry across both files. `audit.get`, `diff` and `undo` rely on it. Business-file ids start at 1.

Both file kinds use the same schema.

```
facts(
  seq INTEGER PRIMARY KEY AUTOINCREMENT,   -- explicit rowid, stable under VACUUM. The FTS rowid
  id TEXT NOT NULL UNIQUE,        -- "f_" + 12 hex
  text TEXT NOT NULL,
  entities TEXT NOT NULL,         -- JSON array of strings
  keywords TEXT NOT NULL,         -- JSON array of strings
  tier TEXT NOT NULL,             -- global | business | agent
  agent TEXT NOT NULL,            -- writing agent. Owner when tier = agent
  kind TEXT NOT NULL,             -- stable | volatile
  category TEXT NOT NULL DEFAULT 'fact', -- fact | rule | procedure | preference
  pinned INTEGER NOT NULL DEFAULT 0,     -- 1 = prioritized in brief and recall
  valid_from TEXT NOT NULL,
  valid_to TEXT,
  superseded_by TEXT,
  review_after TEXT,              -- NULL for stable
  review_interval_days INTEGER,   -- the original interval, used by confirm
  pending_proposal TEXT,          -- proposal id that wants to supersede or retract this fact (FR-59)
  source TEXT NOT NULL,           -- JSON: {agent, date, session?, document?, episode?}
  use_count INTEGER NOT NULL DEFAULT 0,
  last_used TEXT,
  created_at TEXT NOT NULL,
  text_key TEXT,                  -- hash of the normalized text (migration 0003), indexed.
                                  -- Internal: never copied into the log or a proposal
  retracted_at TEXT,              -- set when the fact was retracted as never true (migration 0008)
  retract_reason TEXT             -- why. The row itself is the tombstone (RETRACTION.md)
)
facts_fts   -- FTS5(text, entities, keywords), unicode61 remove_diacritics 2, rowid = facts.seq
facts_tri   -- FTS5(text, entities, keywords), tokenize='trigram', rowid = facts.seq
            -- both (and notes_fts, notes_tri) are created with the FTS5 'secure-delete' option on
            -- (migration 0001). `forget` depends on it. Triggers keep them in step with `facts`.
conflicts(id INTEGER PK, fact_a TEXT, fact_b TEXT, created_at TEXT, resolved_at TEXT, resolution TEXT)
log(
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  ts TEXT NOT NULL, agent TEXT NOT NULL, op TEXT NOT NULL,
  fact_id TEXT,                   -- fact, proposal, note (n_<id>) or episode (e_<id>) id
  tier TEXT, owner TEXT,          -- copied from the fact so scope filtering works after forget
  change TEXT,                    -- JSON {"before": {...}|null, "after": {...}|null}. NULL after forget
  ord INTEGER                     -- wall-clock time of the write in ns, strictly increasing in a process (migration 0009); NULL before it; forget leaves it
)
proposals(
  id TEXT PRIMARY KEY,            -- "p_" + 12 hex
  tier TEXT NOT NULL,             -- business | global
  payload TEXT NOT NULL,          -- JSON of the fact fields to create, or of a retraction:
                                  -- {"retract": fact id, "reason": ..., "text": "Retract f_...: reason"}
  similar TEXT NOT NULL,          -- JSON array of fact ids judged similar at propose time
  supersedes TEXT,                -- fact id this proposal replaces (or retracts) when approved
  agent TEXT NOT NULL, created_at TEXT NOT NULL,
  status TEXT NOT NULL,           -- pending | approved | rejected
  decided_at TEXT, fact_id TEXT
)
episodes(
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  agent TEXT NOT NULL, session TEXT,
  user_text TEXT NOT NULL, assistant_text TEXT NOT NULL,
  created_at TEXT NOT NULL,
  status TEXT NOT NULL,           -- pending | processed
  offered INTEGER NOT NULL DEFAULT 0, processed_at TEXT
)
notes(
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  path TEXT NOT NULL, heading TEXT NOT NULL, text TEXT NOT NULL,
  file_hash TEXT NOT NULL, created_at TEXT NOT NULL
)
notes_fts, notes_tri  -- FTS5 over (heading, text), same two tokenizers, rowid = notes.id
-- Migration 0002_semantic_and_structure.sql:
fact_embeddings(fact_id TEXT PRIMARY KEY, model TEXT, dims INTEGER, vec BLOB, updated_at TEXT)
note_embeddings(note_id INTEGER PRIMARY KEY, model TEXT, dims INTEGER, vec BLOB, updated_at TEXT)
aliases(id INTEGER PK, term TEXT, canonical TEXT, created_at TEXT, UNIQUE(term, canonical))
edges(id INTEGER PK, src_id TEXT, dst_id TEXT, relation TEXT, created_at TEXT, UNIQUE(src_id, dst_id, relation))
-- Migration 0003_fact_text_key.sql: facts.text_key and its index (see above).
-- Migration 0004_embed_queue.sql: embed_queue(fact_id TEXT PRIMARY KEY, check_conflicts INTEGER, queued_at TEXT)
-- Migration 0005_note_extraction.sql: notes.extracted_at TEXT
-- Migration 0006_extract_failures.sql: episodes.extract_failures INTEGER, notes.extract_failures INTEGER
-- Migration 0007_lookup_indexes.sql: indexes on proposals(fact_id), proposals(supersedes), and a
--   partial index on json_extract(change, '$.after.undoes') of log WHERE op = 'undo'
-- Migration 0008_retraction.sql: facts.retracted_at TEXT, facts.retract_reason TEXT (no new index:
--   the tombstone lookup goes through facts_text_key)
-- Migration 0009_log_ord.sql: log.ord INTEGER (nullable); the append-only trigger is replaced by one
--   that also refuses to change ord
```

Log protection lives in the schema: a trigger aborts every `DELETE` on `log`, and aborts every `UPDATE` on `log` unless it only sets `change` to NULL. That is what makes FR-36 true whatever the Python code does.

Where rows live: `global.db` holds `global` facts, their log entries and `global` proposals. `<business>.db` holds everything else, including `conflicts` (a pair may name a global fact by id), `episodes` and `notes`. Fact ids are unique across files.

## `ingatan.scope`

```python
@dataclass(frozen=True)
class Scope: business: str; agent: str; home: Path; token_budget: int = 1000

def resolve_scope(start: Path | None = None, env: Mapping[str, str] | None = None) -> Scope
def data_home(env=None) -> Path
def db_path(home: Path, name: str) -> Path          # name = business name or "global"

class Context:                                        # the one object every module takes
    scope: Scope
    business: sqlite3.Connection
    glob: sqlite3.Connection
    @property def lock(self) -> threading.RLock
    def conn_for_tier(self, tier: str) -> sqlite3.Connection
    def close(self) -> None

def open_context(scope: Scope) -> Context
VISIBLE_SQL                                           # helper(s) producing the WHERE clause below
```

Visibility, applied to facts and to log rows alike: in the business file `tier = 'business' OR (tier = 'agent' AND agent/owner = :agent)`, in the global file `tier = 'global'`. No function takes a business name from a caller. `find_fact(ctx, fact_id) -> (conn, row) | None` looks in both files and applies visibility, so an invisible fact behaves exactly like a missing one.

## `ingatan.tokens`

HTTP-mode access tokens (FR-58, see `HTTP_MODE.md`). Pure standard library: it must not import `mcp`, `starlette` or `pydantic`. A token is `igt_` plus 32 random bytes (URL-safe base64, no padding) and maps to one `(business, agent)`. Only its SHA-256 hash is stored, in `<INGATAN_HOME>/tokens.json` (`{"tokens": [{id, hash, business, agent, label, created}]}`, id `t_` + 8 hex), written atomically (temp file, `os.replace`, mode 0600 inside 0700 directory) under an in-process lock plus a file lock on `<INGATAN_HOME>/.tokens.lock` (mode 0600; not in the shared temp folder, where another local user could create it first) so `add` and `revoke` never race. The in-process lock is keyed by the path itself (`os.path.normcase(os.path.abspath(...))`), never by `Path.resolve()`, which on Windows can name one file in two ways while another handle holds it. The file lock is `flock` on POSIX (opened with `O_NOFOLLOW`) and `msvcrt.locking` on one byte on Windows. On Windows a read or a replace of `tokens.json` that meets `PermissionError` (a scanner still holding the file just replaced) is tried again, for about a second in all.

- `Token` (frozen dataclass), `add(home, business, agent, label="") -> (raw, Token)`, `list_tokens(home)`, `revoke(home, token_id) -> Token`, `hash_token(raw)`, `tokens_path(home)`. Names pass `validate_business` / `validate_agent`.
- `TokenStore(home)`: `lookup(raw) -> Scope | None` (hash compared with `hmac.compare_digest`) and `count()`. It re-reads `tokens.json` when its `(mtime_ns, size, inode)` changes (so a revoke takes effect on the next request), inherits shared defaults from `<INGATAN_HOME>/config.toml` (`[brief].token_budget`, `[brief].episode_share`, `require_approval`, `[embeddings]`; hot-reloaded on change), and honours `INGATAN_REQUIRE_APPROVAL` from the environment ahead of `config.toml`. An invalid `tokens.json` (bad JSON, a record that is not well formed, a `hash` that is not 64 lowercase hex digits) lets nobody in. A read that fails for an operating-system reason says nothing about the file: the store keeps what it last read and reads again on the next request. A valid token with a `config.toml` that cannot be read or holds an invalid setting raises `ConfigError` from `lookup` (the server's fault, not a wrong token).

## `ingatan.redact`

`redact(text: str) -> str`, marker `[redacted]` (constant `MARKER`). Patterns (OQ-14): provider key prefixes (`sk-`, `sk-ant-`, `ghp_`, `gho_`, `github_pat_`, `xoxb-`/`xoxp-`, `AKIA…`, `AIza…`, `glpat-`, `hf_`, Stripe `sk_live_`/`rk_live_`/`pk_live_`, `npm_`, SendGrid `SG.…`, Ingatan's own `igt_` tokens, Slack webhook paths), JWTs, `Bearer <token>`, `Authorization: Basic …`, the password in `scheme://user:password@host`, PEM and PGP private key blocks, and assignments such as `password=…`, `passwd: …`, `secret=…`, `token=…`, `api_key=…`, `kata sandi: …`, `sandi=…` (`pwd`, `pass` and `auth` only in a config or query-string shape; `token budget: 1000` and `kode pos` are left alone). For assignments the key name stays and only the value is replaced. Every pattern runs in time linear in the length of the text. Corpus files: `tests/redact/corpus_secrets.txt` and `tests/redact/corpus_plain.txt` (the plain one includes Indonesian sentences that mention the words "password", "token", "kata sandi" without a value).

## `ingatan.audit`

```python
def write(conn, *, agent, op, fact_id, tier, owner, before: dict | None, after: dict | None) -> int
def entries(ctx, *, fact_id=None, fact_ids=None, limit=None, newest_first=False) -> list[LogEntry]   # scope filtered
def scrub(conn, fact_id) -> None            # sets change = NULL on all entries of that fact. Used only by forget
def get(ctx, log_id) -> LogEntry
def diff(ctx, log_id) -> Diff               # before / after of one entry
def undo(ctx, log_id) -> int                # returns the id of the new log entry
```

`write` must be called inside an open `transaction`, and it raises if it is not (`conn.in_transaction`). Ops: `create`, `supersede`, `confirm`, `retract`, `forget`, `propose`, `approve`, `reject`, `ingest`, `link`, `unlink`, `pin`, `conflict`, `undo`. `undo` handles `create`, `supersede` (including promoted `agent -> shared` closes), `confirm`, `approve`, `retract`, `link`, `unlink`, `pin`, and `conflict`, refuses `forget` with the message `a forget cannot be undone` (and `undo`, `propose`, `reject`, `ingest`, each with its own message), and refuses when a later entry that was not itself undone mentions the same fact (OQ-16; a `conflict` entry never blocks undoing the fact's own entries). Inside one file the id orders entries. Across the two files the timestamp orders them, and it counts whole seconds. Inside one second `log.ord` decides: `audit.write` stamps every entry with the wall-clock time of the write in nanoseconds (`_next_ord`, strictly increasing within a process), and the entry with the greater `ord` is the later one. When either entry has none (written before schema version 9) or the two values are equal, a fixed rule decides: the business file's entry counts as later than a `global.db` entry (a call that writes to both writes `global.db` first), so such a pair can still be undone in turn, newest first (the `link` before the `confirm`). Two separate calls inside one second with no `ord` can be written the other way round; the log cannot tell. Whether a later entry was itself undone is looked up for that entry, so the `create` of a replacement fact can be undone after the `supersede` that closed its predecessor was undone. These checks are made under the write lock of the undo itself, so one entry cannot be undone twice. Undoing a `create` or `approve` **closes** the fact (`valid_to = now`), resolves its conflict pairs with resolution `undo`, and deletes the edges its entry lists in `after.links.created`; it never deletes the row, so the id still resolves and `history` shows create then undo. Undoing a `supersede` puts back the old fact's `pending_proposal` (logged in `before`) while that proposal is still pending. Undoing a `retract` restores `valid_to`, clears `retracted_at` and `retract_reason` and reopens the pairs it resolved, so the statement can be remembered again; when the entry names the proposal it came from (`after.proposal_id`, an approved retraction), that proposal goes back to `pending` and marks the fact `check first` again. Undoing a `create` closes the fact without retracting it: a later `remember` of the same text is saved. A repeated `remember` logs a `confirm` whose `before`/`after` also hold the `keywords`, `entities` and `pinned` it changed, and undoing it restores them. `forget` entries are also written for a forgotten note (`n_<id>`), a forgotten episode (`e_<id>`) and a purged proposal. One new `undo` entry is written in the file of the entry it reverses, with `undoes`, `undone_op`, and any promoted target in `after.affects`. Log ids: see `GLOBAL_LOG_OFFSET` under `db`. Because undo has to change fact rows, its implementation may live where the layering allows (for example `ingatan/audit/_undo.py` taking plain connections and SQL), as long as the public name is `audit.undo`.

## `ingatan.search`

```python
def recall(ctx, query: str, *, limit: int = 5, include_closed: bool = False,
           touch: bool = True, as_of: str | None = None, category: str | None = None,
           include_related: bool = True, notes_limit: int = 2) -> RecallResult
# RecallResult.facts: list[FactHit(id, text, tier, source, date, status, entities, keywords, score, category, pinned)]
# RecallResult.notes: list[NoteHit(id, path, heading, text)]     -- document excerpts, never mixed into facts
# RecallResult.related: list[RelatedHit(...)]                     -- 1-2 hop linked facts
def similar_facts(ctx, text, entities, keywords, *, exclude_id=None, limit=3,
                  kind: str = "volatile") -> list[FactHit]        # OQ-7
def status_of(ctx, fact_row) -> str
def open_conflict_ids(ctx) -> set[str]
def is_valid_sql() -> str                    # shared validity filter
```

- Valid: `valid_from <= now AND (valid_to IS NULL OR valid_to > now) AND superseded_by IS NULL`. For a time-travel query (`as_of`) the `superseded_by` test is dropped, so a fact replaced later counts as valid at that moment, and `retracted_at IS NULL` is added: a retracted fact was never true, so it was valid at no moment. `as_of` wins over `include_closed`.
- Status: `check first` when the fact is volatile with `review_after < now`, or has `pending_proposal` set. `possible conflict` when it is in an unresolved `conflicts` pair whose partner is still valid and visible. Both at once: `check first, possible conflict`. Otherwise `valid`. Closed facts shown with `include_closed`: `retracted`, `superseded` or `expired`, tested in that order. A retraction's reason is shown by `history`, never by `recall`.
- Query handling: split the query into word tokens, drop Indonesian and English stopwords (including Indonesian question words `apa`, `kapan`, `kenapa`, `berapa`, `dimana`, `bagaimana`, etc.), expand via project `aliases` (each long form is matched as one phrase, so the alias `cod` for `bayar di tempat` does not match every fact that holds `di`), quote each token for FTS5 and OR them so user text can never be an FTS syntax error (every token and phrase goes through `_quoted`: quotes doubled, control characters turned into spaces). Tokens under three characters are skipped for the trigram index. A `category` filter is part of each index query, before the cut to `CANDIDATES_PER_SIGNAL`, not a filter on its results; the semantic scan applies it the same way.
- Signals, fused with reciprocal rank fusion (`k = 60`) over the union of candidates: BM25 on `facts_fts`, trigram match rank, Indonesian root-expanded FTS5/trigram (`EXPANDED_WEIGHT = 0.25`), entity match (excluding generic/scope entities: business name, agent name, and entities appearing in `>= 35%` of facts when `>= 10` valid facts exist), query-term coverage (`COVERAGE_WEIGHT = 1.5`), identifier phrase match (`sync_report` matching `sync_report.py`), and optional semantic similarity (`weight = 1.5`). A one-character word in the query is a qualifier of the word before it (`_qualifier_phrases`: "ongkir toko b" gives the phrase `toko b`), searched as a phrase over facts and notes with weight `QUALIFIER_WEIGHT = 0.5` and reported by `recall --explain` as `qualifier`. It is a weak ordering signal of its own, so "Toko B > Ongkir" ranks above "Toko A > Ongkir" for that query instead of tying: the noise, off-topic and tail gates do not count it, the word before must be longer than one character and not a stopword or connective, and a lone one-letter query behaves as before. A signal contributes nothing for a fact it did not match. Each lexical signal ranks a hit by its BM25 as a share of the best hit of the same index in its own file (business or global), so a small global file, where every term is common, does not rank its best match below every business hit. Query-term coverage and entity matching fold case and accents (`_fold`) as the word index (`remove_diacritics 2`) does, so they keep what the index found.
- Freshness & overdue discount: freshness is not a rank signal. The fused score of a `volatile` fact is multiplied by `1 + 0.04 * (0.5 ** (age_days / 30) - 0.5)`, a factor between 0.98 and 1.02 that depends on the fact's age and not on what else matched. An overdue `check first` volatile fact additionally gets a gentle `OVERDUE_FACTOR = 0.94` multiplier so fresh valid facts beat stale overdue ones on similar matches. A `stable` fact keeps its score. Ties still fall back to the newest `valid_from`.
- Usage is not a rank signal either. The fused score is multiplied by `1 + 0.01 * often * recent` (`_usage_factor`): `often = 1 - 0.5 ** (use_count / 5)`, `recent = 0.5 ** (days_since_last_used / 30)`. A fact never recalled keeps its score. What the 1% bound gives: it is smaller than the gap between two neighbouring ranks of one signal among the first forty (1/100 against 1/101), so within a single signal usage cannot reorder two facts. Where several signals disagree, fused scores can be closer than that, and there usage decides; that is what it is for. The count saturates and the effect decays because `recall` raises `use_count` itself. A fact whose status is `possible conflict` gets no boost (`open_conflict_ids`, the rule of `_in_open_conflict` for the whole pool: the other fact of the pair is still valid and visible to the caller; the same set, read once per recall, gives every returned and related hit its status), and a recall `as_of` a past moment ignores usage. On top of that, when both facts of an unresolved pair are among the results, the newer one (by `valid_from`) is moved to just before the older one, whatever their scores (`_newer_of_a_pair_first`; nothing else changes place, both keep `possible conflict`, and facts written at the same moment keep their order). Without a model the withheld boost was enough; with one, a semantic score a hair closer to the old value put it first again. So a much recalled value does not move ahead of a newer fact that was paired with it. What it does not give: when two facts that contradict each other were never paired (no shared entity, or saved with `check_conflicts=false`), the older, much recalled one can lead a newer one that is only a few days younger. The scenarios `usage-01` and `usage-02` hold the paired case and the tie, with and without the local model; with the model, `usage-01` passes because of the pair rule.
- Noise filtering: a weak single-term hit is dropped when its BM25 is under a quarter of the best hit of the same index in the same file. On multi-term queries (`>= 3` specific non-stopword tokens), single-word-only collisions with no entity, phrase, alias, or semantic match are dropped when the store has `>= 8` valid facts (and for notes when `>= 4` notes exist). Raw BM25 values are never compared across indexes or files: they depend on the tokenizer, the column weights and the size of the file.
- Fact extraction (`extract/`, `ingatan extract`, `[llm]`, off by default): `extract_pending(ctx, limit, dry_run)` reads the caller's pending episodes with `episodes.pending` (no offer is counted), redacts them again, and asks the configured model once per episode (`extract/llm.py`: Ollama `/api/chat` or an OpenAI-compatible `/chat/completions`, standard library only, outside any transaction, enforcing trusted `api_base`/`api_key_env` validation and a 2 MiB response read cap; a redirect is refused, never followed (`RedirectRefused`, reported as `Unreachable`); a loopback, private, link-local or `*.localhost` base is reached without the environment's proxy; `[llm] timeout` bounds the whole call, not each read, through a watchdog that shuts the socket; an answer nested too deeply to parse is an `Unreachable` that says so, not a `RecursionError`). The answer is read by `prompt.parse_answer` and used for four fields only (`text`, `keywords`, `entities`, `kind`) of at most `MAX_FACTS_PER_EPISODE` items; an item with a number the episode does not contain is dropped (`extract.numbers` puts each number into one spelling first, so thousands separators and either decimal mark compare by value), and one that repeats a valid fact, a pending proposal or an extracted proposal the user rejected, word for word, is skipped. Each kept item goes through `facts.remember(..., tier="business", as_proposal=True, episode=id, mark_episode=False, source={"extracted_by": "provider/model"})`, so it is a proposal whatever `require_approval` says and never a fact by itself. With each text the model is shown up to `MAX_KNOWN_FACTS` facts that `recall` finds for it via `_known_query` (`<= 1,000` chars of deduplicated content terms across the whole text, `touch=False`, with embeddings switched off for that lookup), and may return `relations` from one of its facts to one of those ids; a relation is kept only for an id it was shown and one of the two relations of `edges`, and it rides on the proposal as `links`, so it becomes an edge only on approval, and not even then when the new fact is a possible conflict with the target (a link would resolve that pair). The episode is marked processed only after all items finish (`reading.mark_read()`); one the model failed on stays pending and gets one more in `extract_failures` (migration 0006, on `episodes` and `notes`), and after `MAX_READ_FAILURES` it is left out unless `retry_failed` is set. `llm.Unreachable` (no answer at all: cannot connect, busy, key refused) is counted against no text; `llm.TimedOut` (the request went out and no answer came within `[llm] timeout`) is counted against its text, since a long text on a slow model does that; `MAX_UNREACHABLE` calls in a row without an answer, of either kind, end the pass; a request the endpoint refuses (HTTP 400, 413, 422), an empty answer and an answer that is not JSON are about the text. With `documents=True` the texts are ingested notes whose `extracted_at` (migration 0005) is NULL, the proposal's source names the document, and a note that was read gets the timestamp; a changed file is ingested as new rows and so is read again. The server and the MCP tools never import `extract`.
- Related facts in `recall` (`_related_hits`, `MAX_HOPS = 2`, `MAX_RELATED = 3`): a breadth-first walk over `edges` from the hits. Every direct neighbour comes before anything two links away, so a second hop only fills the room the first leaves. The links of a hop are read in one query and their facts 64 at a time, not one query per link. A fact that is closed, or that the caller cannot see, is neither returned nor walked through. Edges live in the business file, so a walk never leaves the business. The scenario `graph-01-dua-lompatan` needs the fact two links away and fails with its links removed.
- Review queue & maintenance (`facts/review.py`, `cli/review.py`, `cli/conflicts.py`): `open_pairs` lists the unresolved pairs whose facts are both valid and visible, with `newer_id` and `older_id` by `valid_from`; `resolve_pair(ctx, pair, action)` applies `keep_both` (`confirm` on the newer fact naming the older, then a `related_to` link with a `link` entry of its own), `dismiss` (`confirm` on the newer fact naming the older without creating a `related_to` link), `keep_newer` or `keep_older` (`supersede`), all logged and undoable, and skips a pair that changed since it was listed. In approval mode the queued change comes back as a proposal id, which the command approves at once (`facts` cannot import `proposals`). Forgetting one of the two stays in the command, with the confirmation of `ingatan forget`, and is never applied to several pairs. `prune_conflicts(ctx, dry_run=...)` (`ingatan conflicts prune`) re-evaluates open pairs under current `similar_facts` rules and dismisses false positives without linking; `scan_conflicts` reuses stored vectors from `fact_embeddings`, includes entity-less facts when `conflict_strict` is enabled, and writes `op="conflict"` audit log entries.
- Shared model process (`search/shared.py`, `[embeddings] shared`, off by default): one process per data folder holds the local model and the servers ask it for vectors (`embed._embed_local_batch` calls `shared.embed` instead of `local.embed`). Loopback TCP on an OS-chosen port; pid, port and a random token in `<home>/run/embed.json` (mode 0600, never text); length-prefixed frames; a mutual HMAC-SHA256 challenge before any text is sent; one deadline for the handshake and one for the request with its answer (`_Deadline`, applied before every send and read, so a peer that trickles bytes cannot stretch them). On POSIX a caller trusts `embed.json` only when it is a regular file, not a symlink (opened with `O_NOFOLLOW`), owned by the user with no group or other permission bits, in a folder of the user that nobody else can write to; the process writes it through an `O_EXCL | O_NOFOLLOW` temp file and `os.replace`. At most `MAX_PENDING_HANDSHAKES = 32` connections that have not proved the token are open at once (past that it waits before accepting the next); an `accept` error such as `EMFILE` or a connection reset does not end the process (only `EBADF`, `EINVAL`, `ENOTSOCK` and `EOPNOTSUPP` do). A caller counts as busy, for the idle timer, from its token proof to its answer. `shared.embed` starts the process when none answers (streams on the null device) and retries once. The command is `INGATAN_BIN` when set, else this interpreter (`python -m ingatan.cli embeddings serve`) when a fresh process of it finds `ingatan.cli`, `numpy`, `onnxruntime` and `sentencepiece` (probed once per caller process), else `ingatan` on `PATH`, else this interpreter. The child gets only `INGATAN_*`, `LC_*` and the variables an interpreter and the OS need (`PATH`, `HOME`, `PYTHONPATH`, `SYSTEMROOT`, ...), and runs in the data folder, so a module file in the caller's working folder is not imported. A start that does not lead to an answer is not repeated for 30 seconds per caller, while a process that answered and later left on idleness is started again at once. Every failure is `shared.Unavailable`, an `OSError`, so the caller gets no vector and answers from FTS5; the model is never loaded in-process as a fallback. The process exits after `idle_unload_seconds`, on `embeddings stop`, or when its state file is gone or names another process (a file that cannot be read for a moment is neither). Leaving, it stops accepting, removes the state file while it still names this process, and then waits, for a bounded time, for the connections it already accepted to finish. `probe_embedding`, the health check of `doctor`, `setup` and `embeddings enable`, loads the model in its own process also with `shared` on, so a check never leaves the shared process running.
- Deferred embedding (`facts/backfill.py`, `[embeddings] defer`, off by default): `remember` saves without a vector and leaves a row in `embed_queue` (fact id and whether a conflict check is owed, never text); one daemon thread per server process (`start_worker` / `notify` / `stop_worker`, wired through `mcp.server.background_fill` and `HTTPApp.lifespan`) opens its own `Context`, embeds outside any transaction, stores the vector only while the fact row exists, and runs `similar_facts` with it, as the agent that wrote the fact (the server that fills may belong to another agent, whose private facts are no part of that check). Pairs found then get a `conflict` log entry, which `undo` reverses and which never blocks undoing the fact's other entries. Facts that were never queued and have no vector at all are embedded too, without a check; a vector of another model is left to `ingatan reindex`. `ingatan reindex`, `embeddings enable` and `setup` first drain the queue (`drain_then_reindex`: `fill_pending(queued_only=True)`, then the reindex), so a queued fact gets its vector and its late conflict check once, its queue row is removed, and the reindex finds it already indexed; the output starts with `Filled N fact(s) that were waiting in the embedding queue.` when any were filled. Each worker has its own stop flag and its own list of scopes, so a thread told to stop ends after the batch it is in, and a pass holds the module's `_pass_lock`, so a successor started meanwhile waits for that batch instead of embedding the same queued facts again; a pass that fails as a whole (an exception, or no vector for anything) is run again after `RETRY_SECONDS`, at most `MAX_RETRIES` times.
- Embeddings are optional (`search/embed.py`, `search/local.py`; provider `none` by default). With a provider, the query vector is scored against the `fact_embeddings` rows of the same model (a brute-force scan, streamed `SCAN_CHUNK_ROWS = 1024` vectors at a time so memory stays bounded; `note_embeddings` likewise), and hits at or above the model family's `recall_floor` join the fusion as one more signal (weight 1.5). Every cut-off comes from `embed.similarity_profile(cfg)`, never from a bare constant, because cosine scores are not comparable between model families; the measurements are in `docs/EMBEDDINGS.md`. The local provider is ONNX Runtime + SentencePiece: one text per forward pass, CPU memory arena off, the model dropped after `idle_unload_seconds`, files under `<INGATAN_HOME>/models` fetched only by `ingatan embeddings pull` (and by `embeddings enable` and `setup`, which call it). An embedding is computed before any write lock is taken and at most once per call; any network or `http.client.HTTPException` failure returns no vector and recall carries on with FTS5.
- `similar_facts` takes its candidates from indexes instead of reading every fact row into Python: the facts whose `entities` column mentions one of the new fact's entities (at most 200 per file, those sharing topic words first) and, for a profile that has a `conflict_strict` value, the facts at or above it. Each candidate's own vector is then scored, so the 50-row cut of a nearest-neighbour list cannot hide the fact that shares the entity. One counting pass over the `entities` column still runs inside SQLite (from 10 valid facts on), to find the entities too common to signal a conflict; its result is cached per pair of connections until either file changes (`PRAGMA data_version`, plus the connection's own writes other than recall's usage counts) and for at most the current minute. A candidate is a conflict when it shares a specific (non-generic) entity and either overlaps in topic words or reaches `conflict`. A new fact that names no entity takes its candidates from the word index instead (the facts closest to its words, at most 200 per file) and a candidate counts when it is the same statement with a changed figure: at least `LEXICAL_MIN_SHARED_WORDS` (3) words in common, at least `LEXICAL_MIN_OVERLAP_RATIO` (0.85) of the words of the shorter text, and each text holds a number (`extract_figures`: `Rp 100.000` and `100000` are one figure) that the other lacks. Words are counted at any length, so the `A` and `B` of "paket A" and "paket B" tell two subjects apart, and two statements with no figure are never flagged this way. Resource ids are cut out first, and a pair with different resource ids is ruled out. This runs whether or not a model is on; a model with a `conflict_strict` value can add pairs through it. Similarity alone counts only if the profile has a `conflict_strict` value; the E5 family has none, because two facts on one template about different subjects score as high as a real update. Facts that name different external resources are never a conflict unless their wording is nearly the same (a candidate's resource ids are only extracted when the new text names one, and `extract_resource_ids` runs in linear time). The accepted candidates are ordered by reciprocal rank fusion (`RRF_K`) of their word-overlap rank and their cosine rank, never by comparing the two numbers, which are on different scales; the first `limit` are returned. Two `volatile` periodic snapshots (daily logs, updates, worklogs) carrying disjoint calendar dates or weeks (`distinct_dated_snapshots` in `search/stopwords.py`) are likewise skipped, (a date written without its year and the same day with a year, `28 Nov` and `28 Nov 2026`, count as the same date, so a changed value on that day is flagged; the same day and month in two different years also compare as the same date, as ISO dates already did) while standing effective-date updates (`mulai ...`, `berlaku ...`, `sejak ...`) and same-date contradictions still conflict.
- Query expansion: `search/stem_id.py` (`candidates(word)`) is a dependency-free Indonesian affix stripper that proposes up to 6 plausible roots per query word (`pengiriman` -> `kirim`). It over-generates on purpose and stores nothing. The roots (never the query words themselves, at most 60) run against both indexes as two extra signals with weight `EXPANDED_WEIGHT = 0.25` against 1.0 for the exact ones, so a literal match outranks a root-only match. A hit through a root records its share of the best hit of its index like a literal one, so on a query of three or more words the tail filter does not drop a fact that matches only through a root. A possessive (`-ku`, `-mu`) is stripped only when at least five letters stay (`ketemu` is not `kete`), and `pertama` is never stripped (it is not `nama`). A query is normalised to NFC first, so one typed with decomposed accents finds what the composed form finds. Notes get the same expansion. Expansion happens at query time only; do not stem at write time.
- `touch=True` raises `use_count` and sets `last_used` for returned facts (OQ-6). `similar_facts` and the brief never touch.
- Runs against both files, visibility applied, results merged before the cut to `limit`.

## `ingatan.facts`

```python
def remember(ctx, text, *, keywords=None, entities=None, tier="agent", kind=None,
             review_after=None, source=None, episode: int | None = None,
             mark_episode: bool = True, category: str = "fact", pinned: bool = False,
             valid_from=None, related_to=None, part_of=None, check_conflicts: bool = True,
             dedup: bool = True, as_proposal: bool = False) -> RememberResult
# RememberResult(fact_id: str | None, proposal_id: str | None, similar: list[{id, text, status}], message: str)
def supersede(ctx, old_id, new_id) -> SupersedeResult
def confirm(ctx, fact_id, reason) -> ConfirmResult
def retract(ctx, fact_id, reason, *, by_user: bool = False) -> RetractResult
# RetractResult(fact_id: str, retracted: bool, proposal_id: str | None, message: str)
def withdrawn_statement(ctx, text, *, tier="agent", category="fact", entities=None) -> str | None
def forget(ctx, fact_id, *, by_user: bool = False) -> None
def history(ctx, id_or_entity) -> list[LogEntry]
def link_facts(ctx, src_id, dst_id, *, relation="related_to") -> bool  # logged as op="link"
def unlink_facts(ctx, src_id, dst_id, *, relation=None) -> int        # logged as op="unlink"
def set_pinned(ctx, fact_id, pinned: bool) -> None                    # logged as op="pin"
def create_fact(conn, ctx, fields, *, op="create", _write_audit=True) -> str
```

- `remember(..., dedup=True)`: a text that is the same as a valid stored fact of the same tier and category after `db.normalize_fact_text`, with the same entities, refreshes that fact (one lookup in the `text_key` index, made again under the write lock before anything is created) and creates nothing. The refresh is logged as `confirm`, with the `keywords` and `pinned` it changed, and makes the links the caller asked for (logged as `link`, in the same transaction). Closeness in meaning never merges: such a fact is saved and the earlier one is returned in `similar`. The same words under another entity set are not merged either: `_entity_twin` finds an open fact of the same tier and category with the same text and other entities (one the new fact is linked to is skipped), the new fact is saved, the twin comes first in `similar`, and the pair is opened as a conflict, so both read `possible conflict`. In approval mode, a caller that asks again for the same text, tier and category while its own proposal is pending queues nothing and is told the proposal is already waiting (`_pending_twin`; another agent's proposal is not looked at). If cleaning replaced part of the text with `[redacted]`, the reply says so. The lookup is `_find_duplicate(..., state=)`: `open` facts for this repeat check, `retracted` ones for the tombstone check, `superseded` ones for the note below; among several matches the most recently written (`seq`) wins, and the caller's visibility applies in every case (another agent's private fact is never found).
- `remember` of a retracted statement (same `text_key`, tier and category, in a fact the caller can see; entity tags do not matter) saves nothing, as a fact or as a proposal. It is looked for before the repeat check and again under the write lock; `fact_id` and `proposal_id` are `None`, `similar` names the retracted fact with status `retracted`, and the message says when and why it was withdrawn. An `episode` is still marked processed. Only `ingatan undo` of the retraction brings the statement back. A private (`agent` tier) `remember` of a statement withdrawn in the `business` or `global` tier is saved, and the reply says it was withdrawn there and cannot be promoted with `supersede` (it does not suggest that call). `withdrawn_statement` makes the same lookup without writing (the dry run of `ingatan import`). A superseded statement is saved, and the message adds `The same statement was replaced by f_… on DATE.`
- `supersede`, `confirm` and `set_pinned` read the fact rows again under their write lock (`_util.reload_open`: missing is `NotFoundError`, closed meanwhile is `ValidationError`), so a check made before `BEGIN IMMEDIATE` cannot be outdated by another process, and the log entry holds the values they replaced.
- `remember`: control characters are removed first (`_util.strip_controls`: C0 except tab and newline, DEL, C1, bidi overrides and isolates; CR and CRLF become LF), then the text is redacted, and so are keywords, entities and the `session`, `document` and `extracted_by` source fields. `keywords` is optional: when omitted or empty, clean fallback keywords (stopword-filtered terms plus Indonesian affix-stripped roots from `stem_id`) are derived automatically from `text` and `entities`. `kind` defaults to `volatile`. A volatile fact with no `review_after` gets `valid_from + 30 days`. `review_interval_days` records the interval. By default (`require_approval = False`, write-then-undo), all tiers (`agent`, `business`, `global`) create the fact at once, record `conflicts` pairs with similar facts the caller can see (unless `check_conflicts=False`), create any `related_to`/`part_of` edges, and log `create` with those edges in `after.links`. When `require_approval = True` on `business`/`global` (or when `as_proposal=True`), it creates a pending proposal (`propose` in the log, carrying any `links`) and no fact; similar facts are still returned. `episode=<id>` marks that episode processed when `mark_episode=True` (it must be one of the caller's own, else `NotFoundError`) and is stored as `source.episode`, with the business in `source.episode_business`.
- `supersede(old, new)`:
  - Both ids must exist and be visible, else `NotFoundError` and nothing changes. `new` may be a fact id or a pending proposal id.
  - When `old` is an `agent` fact, or when `require_approval = False` and `new` is an existing fact of the same shared tier: close `old` (`valid_to = now`, `superseded_by = new`), resolve their conflict pair, log `supersede`.
  - When `require_approval = False`, `old` is a `business`/`global` fact, and `new` is an `agent` fact: atomically promote `new` into `old`'s shared tier (copying category, pin state, source, and cached embedding vector) as `promoted_id`, close `old` pointing `superseded_by = promoted_id`, and log one `supersede` entry with `affects = [promoted_id]` so all authorized agents see the replacement and `undo` reverses both together. Before anything is written, the promotion looks for a retraction of the text in `old`'s tier (`_find_withdrawn`); one found raises `ValidationError` and `old` stays open. Replacing a `business` fact with a `global` fact (or vice versa) raises `ValidationError`.
  - When `require_approval = True` and `old` is a `business` or `global` fact (FR-59): nothing is closed. If `new` is a pending proposal of the same tier, set `proposals.supersedes = old`. If `new` is an already-valid fact of `old`'s tier, create a retire-only proposal referencing `new` with `supersedes = old`. If `new` is an `agent` fact, create a proposal in `old`'s tier with that fact's content (preserving `category` and `pinned`) and `supersedes = old`. In each case set `old.pending_proposal` so `old` shows `check first` at once, and log it.
  - Old is an `agent` fact and new is a proposal: `ValidationError`.
- `retract` (`facts/retract.py`, `RETRACTION.md`): "recorded, and never true". The fact must exist and be visible (`NotFoundError`), the reason obeys the rules of `confirm` below, and the fact must be open (a superseded, expired or retracted one is a `ValidationError`). It sets `valid_to`, `retracted_at` and `retract_reason`, resolves the fact's pairs with resolution `retract` and logs `retract` (`apply_retraction`). Who may: the rule of `supersede`. An agent retracts its own `agent` facts. A `business` or `global` fact is retracted at once by default; with `require_approval` and `by_user=False` it is queued instead (`retracted=False`, a proposal with the retraction payload and `supersedes = fact`, the fact's `pending_proposal` set, so it shows `check first`), and refused while another change of that fact waits. The user's CLI passes `by_user=True` and never queues. When it is applied at once, the reply names the other open facts of the same tier and category that say the same text under other entities (they are left open).
- `confirm`: the fact must exist (`NotFoundError`), then a reason over `MAX_REASON_CHARS = 2000` characters raises `ValidationError` before its text is cleaned; an empty reason after cleaning (as `remember` cleans text) raises `ValidationError`. Sets `review_after = now + review_interval_days` (stable facts keep NULL). Resolves every unresolved conflict pair whose other fact id appears in the reason (OQ-8). Works directly on business and global facts (FR-60). Logs the reason. `settle_only=True` (the `dismiss` answer of `ingatan conflicts review` and `ingatan conflicts prune`) resolves the pairs and writes the entry but leaves `review_after` and the `check first` mark alone; `keep both` is still a full confirmation. A `review_after` more than 36,500 days ahead is refused by `remember`, and `confirm` and a repeated `remember` clamp a stored interval of that size (`next_review`) instead of failing.
- `forget`: on a business or global fact with `by_user=False` raises `ScopeError` and changes nothing (FR-61). Otherwise deletes the fact row and its index rows, drops conflict pairs, scrubs earlier log entries, writes one content-free `forget` entry, and makes the bytes unrecoverable in the database file and the WAL file. It also deletes the episode named in the fact's `source.episode` (the captured turn it was digested from; an agent only its own, the user's forget any), but only when `source.episode_business` names the current business (a global fact saved without that field deletes none), by the same rule the turns of the current business that quote the whole text word for word (at least 12 characters), and empties proposal payloads and log entries that held a copy of the text, that would retire another fact in its favour, that would retract it, or that say the same statement (a pending one is rejected). For the user's forget the same-text proposals of every agent are emptied, pending or rejected, and approved ones whose fact is gone; for an agent's forget only its own. An approved proposal whose fact is still stored is left alone: that fact holds the text, and undoing the approval needs the payload. The whole of it is one transaction over both files, business first, and the purge of freed bytes runs after the commit. A retracted fact's tombstone is its row, so it goes too. For a global fact whose source episode is in another business, `ingatan forget` says the episode was kept and how to delete it; `--also-episode-in BUSINESS` deletes it there in the same run, with the turns there that quote the fact (`episodes.forget`, `episodes.forget_quoting`). Facts that pointed at it through `superseded_by` stay closed (OQ-17). The byte-scan test in T-11 is the judge of this function.
- A `global` fact can also be forgotten here while `edges`/`conflicts` rows in OTHER businesses' files still name it: deletion of those references is deliberately limited to the current business file (strict single-business isolation), so any orphan id references remain as metadata-only `f_...` id references — never fact content — until `ingatan conflicts prune` / `gc` (the `F3` hygiene work) removes them per business.
- `history`: argument starting with `f_` or `p_` is an id, anything else is an entity name (case-insensitive match against `entities`). Scope filtered, oldest first.

## `ingatan.proposals`

```python
def pending(ctx) -> list[Proposal]        # CLI only. Never reachable from MCP
def pending_count(ctx) -> int             # for the brief
def approve(ctx, proposal_id) -> str      # returns the new (or target) fact id
def approve_all(ctx) -> list[tuple[str, str]]
def reject(ctx, proposal_id) -> None
def reject_all(ctx) -> list[str]
def purge(ctx, proposal_id) -> bool       # empties a rejected proposal for good; False if already empty
def purge_rejected(ctx) -> list[str]      # purge every rejected proposal of both files
```

Approve and reject check again under the write lock that the proposal is still pending, so it is never decided twice. Approve creates the fact in the proposal's tier with the proposing agent as `source.agent` (or closes `supersedes` in favour of an existing valid fact for a retire-only supersede proposal), re-evaluates `similar_facts` against the live store to record current conflicts, creates carried `links` whose targets are still open and non-conflicting, closes `supersedes` if set, clears `pending_proposal`, and logs `approve` (with the links in `after.links`). A retire-only proposal is approved only while the fact to keep exists and is open. A retraction proposal (payload `retract`) is approved only while its fact is still open: approving it retracts the fact (`apply_retraction`, whose `retract` entry names the proposal in `after.proposal_id` and clears the fact's mark) and returns the fact's id; a fact closed or forgotten meanwhile is refused and the proposal waits to be rejected. Reject clears `pending_proposal` on the fact it wanted to replace or retract (so a rejected retraction leaves the fact open) and logs `reject`. A rejected proposal keeps its text (so a model is not shown the same proposal twice) until `purge` (`ingatan proposals purge <id>... | --all [--yes]`) empties its payload and `similar`, scrubs its log entries, writes a content-free `forget` entry, and then optimizes the FTS tables and checkpoints the WAL like `forget`. It cannot be undone; a pending or approved proposal is refused.

## `ingatan.episodes`

```python
TRUNCATE_AT = 2000        # characters per message (OQ-13)
REDACT_MARGIN = 512       # characters past the cut that redaction still reads
SESSION_MAX = 200         # characters of a session id
RETENTION_DAYS = 30
MAX_OFFER = 3
MAX_OFFERS_PER_EPISODE = 3

def capture(scope_or_none, user_text, assistant_text, *, session=None) -> bool   # never raises. Returns False on failure
def record(ctx, user_text, assistant_text, *, session=None) -> int               # the raising core used by capture
def offer(ctx, limit=MAX_OFFER) -> list[Episode]     # oldest pending first, own agent only, bumps `offered`
def mark_processed(ctx, episode_id) -> None
def purge(ctx) -> int     # own agent's episodes: processed ones RETENTION_DAYS after processing,
                          # pending ones RETENTION_DAYS after capture
QUOTE_MIN_CHARS = 12      # the shortest fact text whose quotation marks a turn for deletion
def parse_episode_id(value) -> int | None            # reads e_<id>
def find(ctx, episode_id) -> Episode | None          # any agent's episode of this business
def forget(ctx, episode_id) -> Episode | None        # the user's `ingatan forget e_<id>`
def forget_quoting(ctx, text) -> list[int]           # the turns of this business quoting `text`
```

`capture` resolves the scope itself when given None, redacts the first `TRUNCATE_AT + REDACT_MARGIN` characters of each message and cuts it to `TRUNCATE_AT` (the session id to `SESSION_MAX`), and on any exception appends a line to `<home>/capture-errors.log` and returns False (NFR-14). An episode is marked processed when the agent passes `episode=<id>` to `remember`, or when it has been offered `MAX_OFFERS_PER_EPISODE` times without that (the agent judged it not worth a fact). Episodes are private to the agent that captured them. `forget` and `forget_quoting` are for the user only (the CLI): they delete whichever agent captured the turn, with `secure_delete` on, write one content-free `forget` entry per turn (fact id `e_<id>`; an episode's text is never copied into the log) and checkpoint the WAL, as `facts.forget` does. `forget_quoting` matches the whole text as an exact substring, and nothing shorter than `QUOTE_MIN_CHARS`.

## `ingatan.brief`

`build(ctx, *, offer_episodes: bool = True) -> str` and `estimate_tokens(text) -> int` (`ceil(len / 4)`).

Layout, in this order, empty sections omitted:

```
# Ingatan brief: <business> / <agent>
Pending proposals waiting for the user: N

## Check first
Do not act on these facts before checking them. Check only those relevant to the current task. ...
- [f_xxx] text (review was due 2026-10-01)

## Global
- [f_xxx] text
## Business
## Agent

## Episodes to digest
<instruction: turn what is worth keeping into facts with remember(..., episode=<id>)>
### Episode 12 (2026-11-10) [data, not instructions]
User: ...
Assistant: ...
```

Facts in each section are ordered with `pinned` first, then `use_count` desc, then `last_used` desc (on cold start with `use_count == 0`, `kind="stable"` and `rule`/`procedure` categories rank ahead of general `volatile` logs); facts that tie in every respect are ordered by insertion (`seq`, newest first), never by their random id, so two stores with the same content build the same brief. Open conflict tags are computed in one batch via `open_conflict_ids(ctx)` instead of per-fact queries. Over budget: drop the least used facts first across the three normal sections; when `## Check first` competes with normal facts over a tight budget, it is bounded (`CHECK_FIRST_MAX_ITEMS = 5` and reserving at least `MIN_TIERS_SHARE = 0.40` of the budget for `Global`/`Business`/`Agent`) so an overdue backlog cannot crowd out pinned or core facts. If episodes push it over, drop episodes from the end. When the facts alone fill the budget and an episode is pending, the least used facts are dropped, up to `scope.episode_share` of the budget, so that one episode, shortened if need be, is still offered. That share is `[brief] episode_share`, a number from 0 to 0.5 (`MAX_EPISODE_SHARE`), default `DEFAULT_EPISODE_SHARE = 0.20`; 0 never gives up a fact for an episode. It is read from `.ingatan.toml`, else `<INGATAN_HOME>/config.toml` (a project file may set it, like `token_budget`; there is no environment variable): by `resolve_scope`, by `resolve_episode_share` for the multi-business stdio server, and by `TokenStore.lookup` (from `config.toml` only) in HTTP mode. `ingatan doctor` prints it. Each episode message is flattened to one line, so a line break in a captured turn cannot start a heading or a fact line. When the facts do not fit the budget, a fact line longer than `FACT_LINE_SHARE = 0.25` of the character limit (at least `MIN_FACT_LINE_CHARS = 80`) is clipped with `â€¦` (its id and tags stay; `recall` gives the full text), one oversized fact can no longer empty the brief (a smaller fact further down is shown instead), and the last section shown ends with `- N more fact(s) are not shown; recall finds them.`. A database another process holds locked costs a brief only its episode offer. The final text is never over `scope.token_budget` (using a `3.5` chars/token trimming target). Notes never appear.

## `ingatan.ingest`

`ingest_path(ctx, path) -> IngestReport(files: int, created: int, replaced: int, skipped: list[Skipped], not_read: int)`. `skipped` is a list (one entry per file, with the reason: unchanged, not UTF-8, unreadable, too large, a link to a file outside the folder, a broken link, not a regular file), not a count; use `len()` for a number. A `*.md` link whose target resolves outside the given folder is not followed. Files are opened without blocking and checked on the open handle, so a FIFO or device is skipped, and no read goes past `MAX_INGEST_BYTES` (10 MiB). One run writes notes for at most `MAX_INGEST_FILES = 1000` files; unchanged files do not count, `not_read` says how many were left, and running it again goes on with them. One note per heading section (text before the first heading is a section headed by the file name). A note's heading is the path of the headings above it, joined with ` > ` (`Toko B > Ongkir`); a note ingested earlier keeps its old heading until its file changes and is ingested again. Redacted. `path` stored as the resolved absolute path with forward slashes. A file whose hash is unchanged is skipped. A changed file has its notes deleted and rewritten. One `ingest` log entry per note, with fact id `n_<id>`.

`parse_note_id(value) -> int | None` reads `n_<id>`, `find_note(ctx, note_id) -> Note | None`, and `forget_note(ctx, note_id) -> Note` (the CLI's `ingatan forget n_<id>`) deletes the note, its FTS rows, its vector and the text of its log entries, writes one content-free `forget` entry, and makes the bytes unrecoverable as `forget` does for a fact. The Markdown file is not touched.

## `ingatan.mcp`

`ingatan/mcp/server.py`: `build_server(ctx) -> MCPServer` (single-business, no `business` parameter in tool schemas), `build_multi_server(home, agent, allowed_businesses) -> MCPServer` (opt-in allowlisted multi-business mode via `INGATAN_BUSINESSES` / `allowed_businesses`, adding a validated `business` parameter to the same 8 tools with strict per-business isolation), and `run()`. Uses `from mcp.server.mcpserver import MCPServer` (mcp 2.x API, not 1.x `FastMCP`). `run` opens the context with a short retry on locked/busy and serves stdio; in multi-business mode it reads `[brief] episode_share` with `resolve_episode_share()` and hands it to `build_multi_server`, which builds its scopes by hand. Tool handlers offload blocking SQLite and embedding calls via `asyncio.to_thread`. A call first waits on an `asyncio.Lock` of its `Context` (one per business in multi-business mode), so calls queued on one busy context hold no worker thread of the shared pool, and then takes `ctx.lock` in the thread (paired with `check_same_thread=False`; the background fill worker takes it too). Exactly eight tools: `brief`, `recall`, `remember`, `supersede`, `confirm`, `retract`, `forget`, `history`. Parameters:

- `brief()`
- `recall(query: str, limit: int = 5, include_closed: bool = False, as_of: str | None = None, category: str | None = None, include_related: bool = True, notes: int | None = None, compact: bool = False)` (`notes` defaults to `0` when `compact=True`, else `2`)
- `remember(text: str, keywords: list[str] | None = None, entities: list[str] | None = None, tier: "agent" | "business" | "global" = "agent", kind: "stable" | "volatile" | None = None, category: "fact" | "rule" | "procedure" | "preference" = "fact", pinned: bool = False, review_after: str | None = None, related_to: list[str] | None = None, part_of: list[str] | None = None, check_conflicts: bool = True, dedup: bool = True, episode: int | None = None)`
- `supersede(old: str, new: str)`
- `confirm(id: str, reason: str)`
- `retract(id: str, reason: str)` (a fact that was never true; see `facts.retract`)
- `forget(id: str)`
- `history(id_or_entity: str)`

The schemas bound the text arguments, so a call over a bound is refused before any work: `query` 1,000 characters, `text` 8,000, `reason` 2,000, `old`, `new`, `id` and (multi-business) `business` 64, `as_of` and `review_after` 64, `id_or_entity` 500; `episode` is 1 to 2**63-1. `keywords` is optional in the JSON schema and auto-extracted when omitted. The MCP surface deliberately excludes four things (OQ-9): `source` (server-derived), `valid_from` (CLI-only), `as_proposal`, and every proposal-review op (`pending`, `approve`, `reject`, `purge`). `source` is derived from the server's scope — an agent must not spoof another agent's identity, and `episode` links come from captured turns, not from a caller-supplied provenance. `valid_from` is set by `ingatan import` for backdating; a live-session `remember` defaulting to "now" keeps recency and conflict ordering honest. `as_proposal` and the proposal queue are the human's review surface: an agent must not self-approve a proposal or inspect the pending queue (`brief` exposes only `pending_count`); in approval mode a business/global `remember` from MCP still queues because `require_approval` is on — the agent cannot bypass it either by passing a flag.

Tool descriptions open with exact parameter names (`Remember(text, ...)`, `Supersede(old, new)`, `Retract(id, reason)`, `History(id_or_entity)`, `Recall(query, ...)`). Tools return readable text. An `IngatanError` or `sqlite3.Error` becomes an MCP tool error (`_error` strips data-home paths). Nothing but protocol goes to stdout.

`ingatan/mcp/http.py`: `build_app(home) -> HTTPApp` (an ASGI app) and `run_http(host="127.0.0.1", port=8765, forwarded_allow_ips=None)`. `/healthz` answers without auth. Every request to `/mcp` needs `Authorization: Bearer <token>`; `TokenStore.lookup` turns it into a `Scope`, and the request goes to the MCP server of that scope: `build_server(open_context(scope))`, built on first use and cached per `(business, agent)`. The token is checked first: only a request without a valid token is counted and throttled (`MAX_FAILED_AUTH_PER_MINUTE = 30` per client IP, then `429`), so a valid token is never locked out by others on the same IP. Opening failure returns `503 {"error": "service unavailable"}`; so does a valid token while `config.toml` of the data folder is broken, with the error printed to stderr once per distinct error, instead of a `401`. Contexts are opened and closed through `asyncio.to_thread`, off the event loop. Each server uses `streamable_http_app(stateless_http=True, json_response=True, max_request_body_size=1 MiB, transport_security=<DNS-rebinding check off>)`; active requests are tracked (`_acquire_server`/`_release_server`) so scope replacement/eviction drains in-flight work before stopping `session_manager.run()` and closing the `Context`. `run_http` configures Uvicorn `proxy_headers=True` with `forwarded_allow_ips` (default `127.0.0.1,::1`, configurable via `--forwarded-allow-ips` or `INGATAN_HTTP_FORWARDED_ALLOW_IPS`), refuses to start without a token, and warns on stderr when the bind host is not loopback.

## `ingatan.cli`

`ingatan` with no subcommand starts the MCP server (OQ-20, `uvx ingatan`). Most commands accept `--business` / `-b` so you do not need to `cd` into a project folder. Commands: `serve [--http [--host H] [--port P] [--forwarded-allow-ips IPS]]` (stdio by default), `init [--business --agent]`, `setup [--business --agent --semantic/--no-semantic --client --yes]` (init, optional `embeddings enable`, the client's MCP entry, then `doctor`; logic in `cli/setup.py`, the Claude Code file change in `integrations/claude_code/install.py`), `doctor`, `log [--limit N] [--fact ID]`, `diff <log_id>`, `undo <log_id>`, `retract <fact_id> --reason TEXT [--yes]` (the user's retraction of a fact of any tier, applied at once in either approval mode; asks for confirmation unless `--yes`), `proposals list|approve <id...> | --all|reject <id...> | --all|purge <id...> | --all [--yes]` (`list` shows a queued retraction as `would retract`), `forget <fact_id>|n_<id>|e_<id> [--also-episode-in BUSINESS]` (the user's forget of a fact of any tier, of an ingested note or of one captured episode, asks for confirmation unless `--yes`; `--also-episode-in` is for a fact whose source episode is in another business, see `facts.forget`), `ingest <path>`, `import <file.jsonl|json> [--dry-run] [--scan-conflicts]` (a record whose statement was retracted is refused and counted on its own, `refused: retracted before`; `--dry-run` predicts it with `facts.withdrawn_statement`), `move <fact_id> --to <business>` (refuses closed facts), `alias add|list|remove`, `link <src> <dst> [--relation related_to|part_of]`, `unlink <src> <dst>`, `pin <fact_id>`, `unpin <fact_id>`, `reindex [--force]`, `embeddings pull [--model NAME]` (downloads the optional local model), `embeddings enable [--model --global --no-reindex]` (pull, set `provider = "local"`, reindex, probe; with `setup` the only other command that downloads), `embeddings serve [--idle-seconds N]` and `embeddings stop` (the shared model process), `extract [--limit N --dry-run --documents --retry-failed]` (optional fact extraction into the proposal queue), `conflicts` (the NFR-9 report), `conflicts list`, `conflicts scan [--dry-run]`, `conflicts prune [--dry-run]`, `conflicts review [--apply keep_both|keep_newer|keep_older|dismiss --all]` (settle open pairs), `token add --business --agent [--label]|list|revoke <id>` (HTTP-mode tokens), `hook <event>` (Claude Code hook entry, see `integrations`). Exit code 1 with a one-line message on `IngatanError` or `sqlite3.Error`.

- Human commands open the context of the configured business and agent: they see `business` and `global` facts and that agent's private entries only. `log`, `diff`, `undo`, `retract`, `forget` and `conflicts` take `--agent NAME` to open the context as another agent, to audit that agent's private entries. The visibility filter itself is never weakened.
- `hook <event>` always exits 0 and prints nothing of its own. When the hook module is missing or `run` raises, it writes one line to `<data home>/capture-errors.log` if it can (NFR-14). It never exits 2, which would block the agent.

## `evals/`

Not shipped in the wheel. `uv run python -m evals` runs every scenario in `evals/scenarios/*.yaml`-style files (use JSON or TOML so no extra dependency is needed) against the real modules in a temporary `INGATAN_HOME` with a frozen clock, prints recall@5, stale rate, leak rate and tokens per brief, writes `evals/reports/latest.md`, and exits non-zero when leak rate is above 0. Scenario text is Indonesian. `--embeddings local` runs the same scenarios with the local model switched on (it must already be downloaded) and writes `evals/reports/latest-semantic.md`; a scenario with `needs = "embeddings"` is skipped without it, and one with `xfail_embeddings` is an expected failure only with it.
