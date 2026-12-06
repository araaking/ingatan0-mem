-- Ingatan schema, version 10: derived_from provenance edges and fact basis/sources_changed_at (F6).

CREATE TABLE edges_new (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  src_id TEXT NOT NULL,
  dst_id TEXT NOT NULL,
  relation TEXT NOT NULL CHECK (relation IN ('related_to', 'part_of', 'derived_from')),
  created_at TEXT NOT NULL,
  UNIQUE (src_id, dst_id, relation)
);

INSERT INTO edges_new (id, src_id, dst_id, relation, created_at)
  SELECT id, src_id, dst_id, relation, created_at FROM edges;

DROP TABLE edges;
ALTER TABLE edges_new RENAME TO edges;

CREATE INDEX edges_src ON edges (src_id);
CREATE INDEX edges_dst ON edges (dst_id);
CREATE INDEX edges_dst_rel ON edges (dst_id, relation);

ALTER TABLE facts ADD COLUMN basis TEXT NOT NULL DEFAULT 'stated';
ALTER TABLE facts ADD COLUMN sources_changed_at TEXT;
