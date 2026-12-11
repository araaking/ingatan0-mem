-- 0021_note_links: wiki wikilinks `[[...]]` from ingested notes (G11).
--
-- One row per (note, raw target) as written in the Markdown. `target_id`
-- stays NULL until a later pass resolves it against stored notes; the raw
-- text is what `forget n_<id>` scrubs (deleting the row removes both).
-- No fact content is duplicated here.

CREATE TABLE IF NOT EXISTS note_links (
  note_id INTEGER NOT NULL REFERENCES notes (id) ON DELETE CASCADE,
  raw TEXT NOT NULL,
  target_id INTEGER,
  PRIMARY KEY (note_id, raw)
);

CREATE INDEX IF NOT EXISTS note_links_target ON note_links (target_id);
