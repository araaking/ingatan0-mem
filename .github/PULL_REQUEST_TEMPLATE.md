## Summary

<!-- What changed and why. -->

## Checklist

- [ ] `uv run python -m pytest -q`
- [ ] `uv run ruff check .`
- [ ] `uv run ruff format --check .`
- [ ] `uv run python -m pyright`
- [ ] `uv run python -m evals` (only if retrieval or eval scenarios changed)
- [ ] CHANGELOG entry under `## [Unreleased]`
- [ ] README metrics synced (only if evals changed)
- [ ] No personal or private data (names, business names, real IDs)
- [ ] Schema change uses a new numbered migration, not an edited one
