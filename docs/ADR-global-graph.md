# ADR: Global-to-global `edges`/`conflicts` graph placement

Status: accepted (documents the shipped behaviour; options evaluated for the record).
Date: 2026-12-05. Related: the finding numbers V2, R7 and F4 of an earlier audit (completed; its report `docs/AUDIT.md` was removed and is in the git history: `git log -- docs/AUDIT.md`), [ARCHITECTURE.md](ARCHITECTURE.md), [tests/facts/test_remember.py](../tests/facts/test_remember.py).

## Context

`global.db` runs migrations 0001–0008, so `edges` and `conflicts` tables exist in
`global.db`. Yet every edge write (`facts.links.link_facts`) and every conflict pair
write (`facts._util.record_conflicts`) goes to `ctx.business` (the caller's
`<business>.db`), never to `ctx.glob`. `test_a_pair_with_a_global_fact_lives_in_the_business_file`
asserts `count(ctx.glob, "conflicts") == 0` for such pairs.

Consequence: a link or conflict between two `global` facts created while working in
`toko-a` is invisible from `toko-b` — even though both facts live in the shared
`global.db`. Each business keeps its own overlay of links and open pairs, which can
disagree about the same global fact. Queries treat missing endpoints as absent, so a
global fact forgotten from one business leaves id-only orphans in other businesses'
files (`facts.forget`, R7, `gc`).

## Options evaluated

1. **Status quo: all `edges`/`conflicts` per business** (shipped). Globals linked in
   one business never collide with another's pairs; locking stays single-file;
   `forget` purges only the current business file; no migration.
2. **Global↔global pairs/edges in `global.db`, mixed global↔business in
   `<business>.db`.** One canonical overlay, but every writer must decide placement
   per tier; dual-file writes need `business → glob` lock order everywhere (the repo's
   rule) and `forget` must purge both files; still no cross-business pair visibility
   for mixed pairs, so the split only helps half the case.
3. **Split read-merge across both DBs.** Union of both files at read time; doubles
   every query and complicates `resolve_conflicts`/`undo` correlation.

## Decision

Option 1 remains the permanent policy. The asymmetry is intentional: strict
single-business isolation is the headline invariant of the product, and a split graph
would trade that away for marginal tidiness. Cleanup happens per business instead
(`conflicts prune`, `gc` from `doctor --deep`), and orphan files are id-only
metadata — no content leaks, and `gc` removes dangling ids.

## Reversal

A migration that relocates global pairs would need the same dual-lock discipline as
`remember`'s write path plus a `forget`-time dual purge; revisit only if a concrete
user need for cross-business global pair visibility appears.
