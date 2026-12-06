-- 0013_fact_slot: exact slot keys for one current value per named thing (F11, D5).

ALTER TABLE facts ADD COLUMN slot TEXT;

CREATE INDEX facts_tier_slot ON facts (tier, slot) WHERE slot IS NOT NULL;
