-- 0024_turn_and_note_neighbors: session/turn denormalization, note chunk ordering, and fts5vocab.
ALTER TABLE facts ADD COLUMN source_session TEXT;
ALTER TABLE facts ADD COLUMN source_seq INTEGER;
CREATE INDEX IF NOT EXISTS facts_session_seq
  ON facts (source_session, source_seq) WHERE source_session IS NOT NULL;

ALTER TABLE notes ADD COLUMN chunk_ord INTEGER NOT NULL DEFAULT 0;
CREATE INDEX IF NOT EXISTS notes_path_ord ON notes (path, chunk_ord);

CREATE VIRTUAL TABLE IF NOT EXISTS facts_fts_vocab
  USING fts5vocab(facts_fts, row);
CREATE VIRTUAL TABLE IF NOT EXISTS notes_fts_vocab
  USING fts5vocab(notes_fts, row);

UPDATE facts
SET source_session = NULLIF(trim(CAST(json_extract(source, '$.session') AS TEXT)), ''),
    source_seq = COALESCE(
      CASE
        WHEN typeof(json_extract(source, '$.episode')) IN ('integer', 'real')
          THEN CAST(json_extract(source, '$.episode') AS INTEGER)
        ELSE NULL
      END,
      seq
    )
WHERE json_valid(source) AND json_extract(source, '$.session') IS NOT NULL;
