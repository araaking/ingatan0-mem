-- 0017_note_chunk_metadata: dialogue user-chunk tagging and indexed date tokens for notes.

ALTER TABLE notes ADD COLUMN is_user_chunk INTEGER NOT NULL DEFAULT 0;
ALTER TABLE notes ADD COLUMN fts_date_tokens TEXT NOT NULL DEFAULT '';

DROP TRIGGER IF EXISTS notes_ai;
DROP TRIGGER IF EXISTS notes_ad;
DROP TRIGGER IF EXISTS notes_au;
DROP TABLE IF EXISTS notes_fts;

CREATE VIRTUAL TABLE notes_fts USING fts5(
  heading, text, fts_date_tokens,
  tokenize = 'unicode61 remove_diacritics 2'
);
INSERT INTO notes_fts (notes_fts, rank) VALUES ('secure-delete', 1);
INSERT INTO notes_fts (rowid, heading, text, fts_date_tokens)
  SELECT id, heading, text, fts_date_tokens FROM notes;

CREATE TRIGGER notes_ai AFTER INSERT ON notes BEGIN
  INSERT INTO notes_fts (rowid, heading, text, fts_date_tokens)
    VALUES (new.id, new.heading, new.text, new.fts_date_tokens);
  INSERT INTO notes_tri (rowid, heading, text) VALUES (new.id, new.heading, new.text);
END;

CREATE TRIGGER notes_ad AFTER DELETE ON notes BEGIN
  DELETE FROM notes_fts WHERE rowid = old.id;
  DELETE FROM notes_tri WHERE rowid = old.id;
END;

CREATE TRIGGER notes_au AFTER UPDATE OF heading, text, fts_date_tokens ON notes BEGIN
  DELETE FROM notes_fts WHERE rowid = old.id;
  DELETE FROM notes_tri WHERE rowid = old.id;
  INSERT INTO notes_fts (rowid, heading, text, fts_date_tokens)
    VALUES (new.id, new.heading, new.text, new.fts_date_tokens);
  INSERT INTO notes_tri (rowid, heading, text) VALUES (new.id, new.heading, new.text);
END;
