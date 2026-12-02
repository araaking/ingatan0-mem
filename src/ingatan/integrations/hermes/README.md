# Ingatan Hermes memory provider (hybrid)

Capture turns as episodes, inject the session brief, prefetch per-turn
recall, and mirror built-in `MEMORY.md` / `USER.md` writes into Ingatan.

The seven memory tools (`brief`, `recall`, `remember`, `supersede`,
`confirm`, `forget`, `history`) come from the Ingatan MCP server
(`mcp_servers.ingatan`). The provider adds no tools, so the same SQLite
store is usable from any MCP client — Ingatan is not Hermes-only.

Setup, scope resolution (`INGATAN_BUSINESS` / `INGATAN_AGENT` /
`$HERMES_HOME/ingatan.json`), and the verification checklist live in
`docs/setup-hermes.md` in the Ingatan repository.
