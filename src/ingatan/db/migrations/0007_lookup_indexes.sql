-- Ingatan schema, version 7: indexes for lookups that used to read whole tables.

-- `forget` finds the proposals that hold a copy of a fact or that would replace it, and
-- approval and undo look a proposal up by the fact it made. Rejected proposals are kept,
-- so the table only grows.
CREATE INDEX proposals_fact_id ON proposals (fact_id);
CREATE INDEX proposals_supersedes ON proposals (supersedes);

-- `undo` asks whether an entry was already undone. Only `undo` entries carry the id of the
-- entry they reverse; the index holds that id (a number, nothing of any fact's text).
CREATE INDEX log_undoes ON log (json_extract(change, '$.after.undoes')) WHERE op = 'undo';
