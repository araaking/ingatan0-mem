# Security policy

## Reporting a vulnerability

Please do not open a public issue for a security problem.

Report it privately through GitHub: open the
[Security tab](https://github.com/araaking/ingatan0-mem/security) of this repository and
choose **Report a vulnerability**. Only the maintainer can read the report.

Include what you can of the following:

- the version or commit you tested,
- the mode (local stdio or HTTP mode),
- the steps to reproduce the problem,
- what an attacker could read, change or delete.

## What counts

Ingatan stores private memory, so these are treated as security problems:

- reading or changing facts of another business or another agent,
- getting past the bearer-token check of HTTP mode, or learning a token from a log, an
  error message or a response,
- text that survives `forget` in the database files,
- a secret that the redaction step should have removed and did not,
- any outbound network call made by the server.

## Threat model

- **Memory is data, not instructions (indirect prompt injection).** Any agent
  that can call `remember` (or that captured a turn) can store text that a later
  agent reads in `brief`/`recall`. Ingatan marks facts as data and attributes
  the writing agent, but a downstream model can still be tricked. Do not store
  untrusted third-party text as a fact without review, and treat shared-tier
  facts as untrusted input. Control characters (other than tab and newline) and
  bidirectional overrides are removed from fact text, entities, keywords,
  reasons and ingested notes at write time, captured turns are shown on one line in `brief` so they
  cannot forge its headings or fact lines, and the CLI prints any control
  character left in stored text as a visible escape, so a reviewer sees the text
  they approve. Injected briefs and per-prompt recall blocks from Claude Code
  hooks and Hermes are wrapped in `<ingatan-context>...</ingatan-context>`. In
  those blocks and in every MCP answer, a wrapper tag inside stored text is shown
  in square brackets (`[/system-reminder]`): Ingatan's own tag and those that agent
  hosts use (`redact/tags.py`), with attributes, spaces or look-alike brackets too.
  So stored data cannot end the block it stands in and speak as the host. Document
  excerpts in `recall` come from files that others may have written: every line of
  them starts with `| `, and a file name or heading stays on one line, so an
  excerpt cannot show a fact line or a heading of its own.
- **Private and injected-context blocks are stripped before storage.** Balanced
  `<private>...</private>`, `<ingatan-context>...</ingatan-context>`, and harness
  `<system-reminder>...</system-reminder>` blocks are removed in one linear pass
  (`redact/tags.py`) before pending-file writes, capture, redaction, and
  truncation (case-insensitive; unclosed opening tags stay as ordinary text).
  All-private turns are silently skipped, and `remember` strips
  `<private>...</private>` spans and reports that private text was not stored.
- **A project `.ingatan.toml` is untrusted.** A cloned repository may carry one,
  so it cannot loosen what protects you. It can choose a business and an agent
  (limited and reported, see below) and settings of comfort: budgets, time zone,
  ranking, the similarity cut-offs, the `rate` and `consolidate` tools, and
  `[stats] record_misses`, which stores redacted search words in your own data
  folder. A file over 32 KiB, or one that is not valid TOML, is refused with one
  error. It may choose the `[embeddings]` provider
  `none` or `local` and the `[llm]` provider `none` only; a remote provider,
  `model_dir`, `api_base` and `api_key_env` come only from
  `<INGATAN_HOME>/config.toml` or the environment. It can turn
  `require_approval` on but not off when the home config turned it on, and its
  `allowed_businesses` list only narrows the home list. `[hooks] inject_recall`
  (opt-in per-prompt recall injection) is read only from
  `<INGATAN_HOME>/config.toml` or `INGATAN_INJECT_RECALL` — a project
  `.ingatan.toml` cannot enable it. Likewise, `[embeddings] provider = "static"`,
  `static_table` / `INGATAN_STATIC_TABLE` (must be absolute), all reranker keys
  (`reranker`, `reranker_model`, `reranker_model_dir`, `reranker_multilingual`,
  `reranker_timeout_ms` / `INGATAN_RERANKER*`) are trusted-only from
  `<INGATAN_HOME>/config.toml` or the environment, and
  `[recall] touch_throttle_seconds` (finite float capped to `[0.0, 3600.0]`) is
  read only from `<INGATAN_HOME>/config.toml`, so a cloned
  repository cannot make Ingatan load arbitrary table or model files, stall
  recall, alter language guards, or disable recall usage tracking. Anything set
  aside is reported on stderr.
- **Cross-encoder reranker isolation.** When opt-in `[embeddings] reranker = "local"`
  is enabled in trusted config, it reads `reranker_model_dir` (never `model_dir`),
  rejects `reranker_model` values with path traversal (`..`), separators, drive
  prefixes, NUL bytes, or symlinks escaping `reranker_model_dir`, bounds work to
  `MAX_RERANK_POOL = 24` and `timeout_ms <= 10_000`, validates output tensor shape
  strictly to `(1,)`, `(1, 1)`, or `(1, 2)` (rejecting embedding-shaped models),
  and fails open to retrieval order outside SQLite transactions.
- **A project file's choice of business and agent is limited and reported.** The
  `business` and `agent` names in a project `.ingatan.toml` decide whose facts an
  agent reads and writes, so a cloned repository could name one of your
  businesses. When `<INGATAN_HOME>/config.toml` has `allowed_businesses`, a
  project file may only choose a business on that list; any other is refused.
  The first time a project file is seen choosing a business or agent, and
  whenever that choice changes, a warning on stderr names the file and what it
  chose (`ingatan init` records the file it writes, so it is not reported). The
  choices seen are kept in `<INGATAN_HOME>/projects.json`. A Claude Code hook has
  nobody to show that warning to, so it never acts on a project file whose choice
  has not been recorded: it injects and captures nothing, and writes the reason to
  `capture-errors.log`, until one `ingatan` command has been run in that folder
  (which reports and records the choice). A linked git worktree counts as confirmed when its
  file makes the choice recorded for its main checkout. The worktree's own `.git` file is not
  believed: the repository has to name that folder too. Names set through
  `INGATAN_BUSINESS` and `INGATAN_AGENT` are your own and are not checked.
- **Outbound calls are opt-in and endpoint-pinned.** The server makes no
  network call by default. Optional remote providers (`[embeddings]` and `[llm]`)
  send redacted text only to their configured endpoint, and the API key travels
  in a header. For both `[embeddings]` and `[llm]`, `api_base` and `api_key_env`
  are read only from `<INGATAN_HOME>/config.toml` or the environment — never
  from a project `.ingatan.toml` — so opening an untrusted repository cannot
  redirect keys or transcripts to an attacker host. Endpoints require `https`
  (except non-link-local loopback/private addresses for a local Ollama/vLLM
  server) and refuse embedded credentials or malformed ports. HTTP redirects are
  refused rather than followed (a redirect would carry the key to a host nobody
  validated), loopback and private endpoints are reached without the
  environment's proxy, and the `[llm]` timeout bounds the whole call.
- **The shared embedding process is local-only and trusts only its owner.** It
  listens on 127.0.0.1, and a caller trusts `run/embed.json` only when it is a
  regular, non-symlink file owned by and private to the user, in a folder only
  the user can write. Unauthenticated connections are limited to a few at a time
  and cannot make it exit; when they hold every slot, the oldest silent one is
  closed for the next caller. A caller starts it with Ingatan's own environment
  variables and what an interpreter needs, not its whole environment (a host
  application's API keys stay out), in the data folder rather than the caller's
  project folder.
- **Redaction is pattern matching, not a guarantee.** It covers
  - about 90 key and token formats that name their issuer (`redact/providers.py`:
    cloud, source control, chat, payment, AI, hosting and developer services),
    JWTs, PEM, PGP and PuTTY private keys, and password hashes;
  - assignments (`password: ...`, `API_KEY=...`, `"token": "..."`, `OPENAI_KEY=...`,
    `<password>...</password>`, the line below `Password:`), also with full-width
    signs or Markdown emphasis;
  - spoken forms in English and Indonesian with a digit in the value (`password
    hunter2`, `passwordnya Kopi123`, `kata sandi wifi kantor adalah Kopi123`, `PIN
    ATM saya 482913`, `kode OTP-nya 482913`);
  - passwords in URLs, signed links, webhook addresses, `Authorization` and `Cookie`
    headers, and `curl -u`, `sshpass -p`, `mysql -p...`.

  `kode` counts as a key only with a secret qualifier (`kode akses`, `kode OTP`, …),
  so `kode pos 40115` is kept, and prices, dates and measures are not values
  (`Token listrik 50.000`). Characters that are not drawn (zero-width spaces, tag
  characters, runs of variation selectors) are removed first: one of them inside a
  key would hide it, and text written in tag characters is read by a model but not
  by the person who reviews a fact. Every pattern runs in linear time, and every MCP
  tool argument has a length limit. It cannot detect a secret split across lines,
  base64-encoded, with no known format and no key word near it, or a value with no
  digit introduced only by a space. Never rely on it as the sole control for highly
  sensitive material.
- **Read-only tokens and read-only server.** `ingatan token add --read-only`
  records `"read_only": true`. Whenever any read-only token exists, `tokens.json`
  is written at format version 2 (`"version": 2, "entries": [...]`) so older
  readers fail closed instead of ignoring `"read_only"` and granting write
  access. A read-only server (`ingatan serve --read-only`,
  `[server] read_only = true`, `INGATAN_READ_ONLY=1`, or a read-only HTTP token)
  opens existing databases with `PRAGMA query_only = ON` without creating or
  migrating files, exposes only `brief`, `recall`, and `history` (all writing
  tools are hidden), and forces `touch=False` and `offer_episodes=False`. In HTTP
  mode `INGATAN_READ_ONLY` from the environment overrides `[server] read_only` of
  the home config; a read-only token and `--read-only` always force read-only,
  whatever the environment says.
- **Opt-in recall-miss logging (`[stats] record_misses`) and `ingatan lessons`.** Off by default. When
  enabled, zero-result MCP `recall` queries (also those using `max_tokens`,
  `[recall] token_budget` or `skip_served`) record only redacted, stopword-stripped
  content words in `recall_misses` (500-row cap, 60-day retention), never raw
  unredacted queries. `ingatan gaps --clear` deletes all rows and scrubs freed
  pages. `ingatan lessons` opens databases strictly `read_only=True` and filters
  facts, conflicts, feedback, and retractions through caller visibility; note that
  `recall_misses` has no `agent` column, so its *Known dead ends* section is
  business-shared across agents of that business.
- **Opt-in per-prompt recall injection (`[hooks] inject_recall`).** Off by
  default and configurable only in `<INGATAN_HOME>/config.toml` or via
  `INGATAN_INJECT_RECALL`. It runs word-index recall only (`touch=False`,
  skipping prompts under 20 characters, brief facts, and already-shown hits) and
  neutralizes embedded `<ingatan-context>` tags before wrapping output.
- **HTTP mode.** Only requests without a valid token count toward, and are
  refused by, the limit of 30 failed attempts per minute per client address, so
  a page that sends requests to the local port cannot lock out a valid token. A
  broken home config answers 503, not 401. Connections that are open without a
  request in progress may take at most half of the connection limit; past that the
  oldest of them is closed, so a client without a token cannot use up the
  connections of the others by opening many and sending nothing. A request body
  that is not complete after 30 seconds is answered with 408.
- **Studio (`ingatan studio`) has no login.** It is read-only and binds a loopback
  address unless `--allow-non-loopback` is given. Whoever can connect to the port
  can read the memory of that business and agent: on a shared machine that is every
  local user. A web page cannot: a `Host` header that is not an IP address,
  `localhost`, this machine's name or the `--host` value is refused (DNS
  rebinding), and so is a request that a browser marks as made by another site.
- **At rest and WAL durability.** Database files, `tokens.json`, and Claude Code `pending/` turn
  files are owner-readable only (`0600`, directories `0700`) on POSIX. Windows
  relies on the profile ACL. Read-write WAL connections use
  `PRAGMA synchronous = NORMAL` (safe against process crashes and preserving DB
  integrity; a power cut or OS crash can roll back every commit since the last WAL
  sync, not only the newest one, while `forget` explicitly runs `PRAGMA wal_checkpoint(TRUNCATE)` for byte-level
  scrubbing). The token lock is `<INGATAN_HOME>/.tokens.lock`,
  not a file in the shared temp folder. Backups, sync folders and snapshots are
  not touched by `forget` and remain readable until they are also removed.
- **What stays until you remove it.** The text of a rejected proposal stays
  until `ingatan proposals purge`, or until you forget a fact that says the same text
  (that empties the proposals holding it, rejected ones too). An ingested note stays until
  `ingatan forget n_<id>` (or until its file changes and is ingested again).
  Undigested captured turns are deleted 30 days after capture. Forgetting a
  global fact deletes the captured turn it came from only when that turn is in
  the business the CLI is opened for; a turn in another business's file is left
  there unless you add `--also-episode-in BUSINESS` (which also deletes the turns
  there that quote the fact), or delete it later with
  `ingatan forget e_<id> --business BUSINESS`. `forget` also deletes any
  `fact_dates` and `fact_feedback` rows belonging to the forgotten fact
  alongside its FTS rows, vector, queue row, and scrubbed audit payloads. A
  retracted fact keeps its text and reason in the file, because the fact is its
  own tombstone, until it is forgotten.

## Supported versions

Only the latest release and the `main` branch receive fixes.

## Deployment note

HTTP mode does not encrypt traffic by itself. Run it behind a reverse proxy with TLS or
inside a private network. See [docs/setup-http.md](docs/setup-http.md).
