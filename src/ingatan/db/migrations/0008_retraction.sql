-- Ingatan schema, version 8: retraction, "this was recorded, and it was never true".

-- `retract` closes a fact (`valid_to`) and keeps it in the file as a tombstone: the time it
-- was withdrawn and why. A later `remember` of the same statement (same `text_key`, same
-- entities, tier and category, visible to the caller) is answered and not saved. The
-- tombstone is the fact row itself, so `forget` (which deletes the row with secure_delete
-- on) removes it with everything else, and nothing remembers a forgotten fact. No new
-- index: the lookup goes through `facts_text_key`.
ALTER TABLE facts ADD COLUMN retracted_at TEXT;
ALTER TABLE facts ADD COLUMN retract_reason TEXT;
