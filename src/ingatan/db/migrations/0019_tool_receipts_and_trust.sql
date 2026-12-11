-- 0019_tool_receipts_and_trust: tool receipts (G4) + per-(agent,category) trust (G7).
--
-- `episodes.actor_role` separates who produced a record from the turn role
-- (eling: author_id vs actor_role, mapped to Ingatan `agent` + role):
-- `user` (chat turn), `assistant` (reply), `tool` / `tool_error` (receipt).
-- `episodes.verified` / `episodes.receipt` hold the verified-tool flag and
-- the compact receipt JSON `{command, exit_code, error}` (error truncated
-- at write time, never stdout). Old rows default to user/unverified/NULL.
--
-- `facts.evidence` is the verification level used by the CRT score:
-- `unverified` (0.30), `tool_verified` (0.85, from a G4 receipt),
-- `user_confirmed` (1.00, from `confirm`/`approve`). It never hides a fact;
-- it only reorders (VERIFIED_BOOST) and feeds the CRT tie-break.
--
-- `agent_trust` holds one row per (agent, category): the running score
-- (baseline 0.50, clamped 0.05..0.98) with 30-day half-life decay applied
-- at read time by `search/trust.py`. No fact text is stored here, so
-- `forget` has no bytes to scrub in this table.

ALTER TABLE episodes ADD COLUMN actor_role TEXT NOT NULL DEFAULT 'user';
ALTER TABLE episodes ADD COLUMN verified INTEGER NOT NULL DEFAULT 0;
ALTER TABLE episodes ADD COLUMN receipt TEXT;

ALTER TABLE facts ADD COLUMN evidence TEXT NOT NULL DEFAULT 'unverified';

CREATE TABLE IF NOT EXISTS agent_trust (
  agent TEXT NOT NULL,
  category TEXT NOT NULL,
  score REAL NOT NULL DEFAULT 0.5,
  verified INTEGER NOT NULL DEFAULT 0,
  failures INTEGER NOT NULL DEFAULT 0,
  updated_at TEXT NOT NULL,
  PRIMARY KEY (agent, category)
);
