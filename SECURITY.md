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
  facts as untrusted input.
- **Outbound calls are opt-in and endpoint-pinned.** The server makes no
  network call by default. Optional remote providers (`[embeddings]` and `[llm]`)
  send redacted text only to their configured endpoint, and the API key travels
  in a header. For both `[embeddings]` and `[llm]`, `api_base` and `api_key_env`
  are read only from `<INGATAN_HOME>/config.toml` or the environment — never
  from a project `.ingatan.toml` — so opening an untrusted repository cannot
  redirect keys or transcripts to an attacker host. Endpoints require `https`
  (except non-link-local loopback/private addresses for a local Ollama/vLLM
  server) and refuse embedded credentials or malformed ports.
- **Redaction is pattern matching, not a guarantee.** It covers common
  assignment and provider-key shapes (including space-separated values with a
  digit and Indonesian keys such as `kunci`/`kode`/`pin`). It cannot detect a
  secret split across lines, base64-encoded, or a value with no digit introduced
  only by a space. Never rely on it as the sole control for highly sensitive
  material.
- **At rest.** Database files, `tokens.json`, and Claude Code `pending/` turn
  files are owner-readable only (`0600`, directories `0700`) on POSIX. Windows
  relies on the profile ACL. Backups, sync folders and snapshots are not touched
  by `forget` and remain readable until they are also removed.

## Supported versions

Only the latest release and the `main` branch receive fixes.

## Deployment note

HTTP mode does not encrypt traffic by itself. Run it behind a reverse proxy with TLS or
inside a private network. See [docs/setup-http.md](docs/setup-http.md).
