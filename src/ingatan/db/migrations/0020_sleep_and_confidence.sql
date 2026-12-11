-- 0020_sleep_and_confidence: one-shot sleep lease (G8) + confidence/decay (G9).
--
-- `sleep_leases` is the cross-process PID+TTL guard for the ephemeral
-- sleep worker (eling `src/store/schema.rs`). One row per lease key
-- (`sleep:<business>`); a stale lease from a dead PID is reclaimed by
-- liveness check rather than by time alone. No fact text is stored.
--
-- `facts.confidence` (1.0 for new facts) decays when a fact is not
-- recalled (`apply_decay` in `facts/consolidate.py`, x0.85 / 30 idle
-- days). Below 0.35 the fact reads as `check first` but is never
-- auto-closed. `last_accessed_at` is bumped by `recall` alongside
-- `last_used` (already present) so decay can distinguish "seen" from
-- "touched by an unresolved conflict". Both columns default safely for
-- pre-existing rows.

CREATE TABLE IF NOT EXISTS sleep_leases (
  lease_key TEXT PRIMARY KEY,
  owner_pid INTEGER NOT NULL,
  acquired_at TEXT NOT NULL,
  expires_at TEXT NOT NULL
);

ALTER TABLE facts ADD COLUMN confidence REAL NOT NULL DEFAULT 1.0;
ALTER TABLE facts ADD COLUMN last_accessed_at TEXT;
