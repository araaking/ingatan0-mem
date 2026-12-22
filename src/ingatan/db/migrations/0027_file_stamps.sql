-- Ingatan schema, version 27: the project files a fact names, to doubt it when they change.

-- JSON: a hash of the project folder and, per file, its relative path, size, mtime and the
-- fact's identifiers and values the file held. No file content. It lives on the fact row,
-- so `forget` removes it with the row.
ALTER TABLE facts ADD COLUMN file_stamps TEXT;
