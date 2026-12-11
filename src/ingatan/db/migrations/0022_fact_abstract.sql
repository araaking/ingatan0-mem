-- 0022_fact_abstract: L0 abstract for progressive disclosure (G12).
--
-- `facts.abstract` holds a heuristik 1-sentence abstract (first sentence of
-- the stored text, <=140 chars) computed at write time in
-- `facts.create.create_fact`. `recall(details=False)` renders it (L0/L1);
-- `details=True` (default) renders the full text as before. Time-travel,
-- `between`, `include_closed` recalls are unaffected. `forget` deletes the
-- row, so the abstract goes with it (it is never copied into the log).

ALTER TABLE facts ADD COLUMN abstract TEXT;
