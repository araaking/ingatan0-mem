-- 0025_int8_chunk_vectors: multi-chunk vectors, int8 symmetric quantization (scale IS NULL => legacy float32), and content_hash.
CREATE TABLE fact_embeddings_v2 (
  fact_id TEXT NOT NULL REFERENCES facts(id) ON DELETE CASCADE,
  chunk_idx INTEGER NOT NULL DEFAULT 0,
  model TEXT NOT NULL,
  dims INTEGER NOT NULL,
  scale REAL,
  vec BLOB NOT NULL,
  content_hash TEXT,
  updated_at TEXT NOT NULL,
  PRIMARY KEY (fact_id, chunk_idx, model)
) WITHOUT ROWID;

INSERT INTO fact_embeddings_v2 (fact_id, chunk_idx, model, dims, scale, vec, content_hash, updated_at)
SELECT fact_id, 0, model, dims, NULL, vec, NULL, updated_at
FROM fact_embeddings
WHERE fact_id IN (SELECT id FROM facts);

DROP TABLE fact_embeddings;
ALTER TABLE fact_embeddings_v2 RENAME TO fact_embeddings;

CREATE TABLE note_embeddings_v2 (
  note_id INTEGER NOT NULL REFERENCES notes(id) ON DELETE CASCADE,
  chunk_idx INTEGER NOT NULL DEFAULT 0,
  model TEXT NOT NULL,
  dims INTEGER NOT NULL,
  scale REAL,
  vec BLOB NOT NULL,
  content_hash TEXT,
  updated_at TEXT NOT NULL,
  PRIMARY KEY (note_id, chunk_idx, model)
) WITHOUT ROWID;

INSERT INTO note_embeddings_v2 (note_id, chunk_idx, model, dims, scale, vec, content_hash, updated_at)
SELECT note_id, 0, model, dims, NULL, vec, NULL, updated_at
FROM note_embeddings
WHERE note_id IN (SELECT id FROM notes);

DROP TABLE note_embeddings;
ALTER TABLE note_embeddings_v2 RENAME TO note_embeddings;
