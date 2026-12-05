-- Ingatan schema, version 9: the real order of log entries across the two files.

-- Log ids order entries inside one file only, and `ts` counts whole seconds, so two entries
-- of business.db and global.db written in the same second could not be put in order. `ord`
-- is the wall-clock time of the write in nanoseconds, strictly increasing within a process
-- (see `audit.write`). It is a time and never content, so `forget` leaves it alone. Rows
-- written before this version keep NULL.
ALTER TABLE log ADD COLUMN ord INTEGER;

-- The log stays append-only: the trigger of version 1 did not know the new column, so it is
-- replaced by one that also refuses to change `ord`.
DROP TRIGGER log_no_update;

CREATE TRIGGER log_no_update BEFORE UPDATE ON log
WHEN NOT (
  new.change IS NULL
  AND new.id IS old.id
  AND new.ts IS old.ts
  AND new.agent IS old.agent
  AND new.op IS old.op
  AND new.fact_id IS old.fact_id
  AND new.tier IS old.tier
  AND new.owner IS old.owner
  AND new.ord IS old.ord
)
BEGIN
  SELECT RAISE(ABORT, 'log entries are append-only; only the change can be cleared');
END;
