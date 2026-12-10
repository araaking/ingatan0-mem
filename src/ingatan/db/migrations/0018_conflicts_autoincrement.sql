-- 0018_conflicts_autoincrement: a conflict id is never handed out twice.
--
-- `conflicts.id` was a plain INTEGER PRIMARY KEY, so after the newest pair was deleted (by
-- `forget` or `gc`) the next pair took its id. Log entries keep conflict ids in
-- `resolved_conflicts`, `reopened_conflicts` and `promoted_resolved_conflicts`, and `undo`
-- reopens pairs by them, so a reused id could reopen an unrelated pair. AUTOINCREMENT keeps
-- the counter in `sqlite_sequence` and only ever raises it.
--
-- Rows, ids, columns and indexes are copied as they were. The counter is then seeded above
-- every id still in the table and every conflict id any log entry in this file names, so ids
-- of pairs deleted before this migration are not reused either. (A log entry of global.db can
-- name a pair of a business file; that file cannot be read from here.)
--
-- DROP TABLE runs with `PRAGMA secure_delete = ON` (set by `connect` before migrating), so
-- the freed pages of the old table are zeroed.

CREATE TABLE conflicts_new (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  fact_a TEXT NOT NULL,
  fact_b TEXT NOT NULL,
  created_at TEXT NOT NULL,
  resolved_at TEXT,
  resolution TEXT
);

INSERT INTO conflicts_new (id, fact_a, fact_b, created_at, resolved_at, resolution)
  SELECT id, fact_a, fact_b, created_at, resolved_at, resolution FROM conflicts;

DROP TABLE conflicts;
ALTER TABLE conflicts_new RENAME TO conflicts;

CREATE INDEX conflicts_fact_a ON conflicts (fact_a);
CREATE INDEX conflicts_fact_b ON conflicts (fact_b);
CREATE INDEX conflicts_unresolved ON conflicts (resolved_at);

DELETE FROM sqlite_sequence WHERE name = 'conflicts';
INSERT INTO sqlite_sequence (name, seq)
  SELECT 'conflicts', MAX(
    COALESCE((SELECT MAX(id) FROM conflicts), 0),
    COALESCE((
      SELECT MAX(CAST(t.value AS INTEGER))
      FROM log, json_tree(CASE WHEN json_valid(log.change) THEN log.change ELSE '[]' END) AS t
      WHERE t.type = 'integer'
        AND (t.fullkey GLOB '*_conflicts[[]*' OR t.fullkey GLOB '*_conflicts"[[]*')
    ), 0)
  );
