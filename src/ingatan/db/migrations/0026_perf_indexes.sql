-- Ingatan schema, version 26: partial and covering lookup indexes for recall performance.

-- Partial index for `_has_superseded()` so it avoids scanning live rows in `facts`.
CREATE INDEX IF NOT EXISTS facts_live_superseded
  ON facts (seq)
  WHERE superseded_by IS NOT NULL AND retracted_at IS NULL;

-- Covering lookup indexes for vector scans filtered by `(model, dims)`.
CREATE INDEX IF NOT EXISTS fact_embeddings_model_dims
  ON fact_embeddings (model, dims, fact_id);

CREATE INDEX IF NOT EXISTS note_embeddings_model_dims
  ON note_embeddings (model, dims, note_id);
