# ADR: Global-to-global `edges`/`conflicts` graph placement

Status: accepted (documents the shipped behaviour; options evaluated for the record).
Date: 2026-12-05. Related: the finding numbers V2, R7 and F4 of an earlier audit (completed; its report `docs/AUDIT.md` was removed and is in the git history: `git log -- docs/AUDIT.md`), [ARCHITECTURE.md](ARCHITECTURE.md), [tests/facts/test_remember.py](../tests/facts/test_remember.py).

## Context

`global.db` runs migrations 0001–0016, so `edges` (including `derived_from`, added in
migration `0010_derived_from.sql`) and `conflicts` tables exist in `global.db`. Yet every
edge write (`facts.links.link_facts` and `remember(derived_from=...)`) and every conflict
pair write (`facts._util.record_conflicts`) goes to `ctx.business` (the caller's
`<business>.db`), never to `ctx.glob`. `test_a_pair_with_a_global_fact_lives_in_the_business_file`
asserts `count(ctx.glob, "conflicts") == 0` for such pairs.

Consequence: a link (including `derived_from`) or conflict between two `global` facts
created while working in `toko-a` is invisible from `toko-b` — even though both facts live
in the shared `global.db`. Similarly, a `derived_from` edge from a `business` fact to a
`global` source lives in `<business>.db`. Each business keeps its own overlay of links and
open pairs, which can disagree about the same global fact. Queries treat missing endpoints
as absent, so a global fact forgotten from one business leaves id-only orphans in other
businesses' files (`facts.forget`, R7, `gc`).

### Provenance propagation (`derived_from` and `sources_changed_at`)

When a source fact is retracted, superseded, or forgotten, `mark_derived_sources_changed`
queries `ctx.business`'s `edges` table (`dst_id = source_id AND relation = 'derived_from'`)
and inspects each direct open dependant across `ctx.connections()` (`ctx.business` and
`ctx.glob`). If the dependant's `sources_changed_at` is `NULL`, it stamps
`sources_changed_at = now` on the dependant's row in whichever DB holds it (`<business>.db`
or `global.db`), using the repo's `business -> glob` lock order (`transaction(ctx.business),
transaction(conn)`), and `undo` clears `sources_changed_at` back to `NULL` if it still holds
that entry's stamp. Because `edges` are per-business, retracting or superseding a `global`
source in `toko-a` propagates only along `toko-a`'s `derived_from` edges and never reads or
writes `toko-b.db`.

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
