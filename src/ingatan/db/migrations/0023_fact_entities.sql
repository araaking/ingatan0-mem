-- 0023_fact_entities: normalized bipartite fact <-> entity index for multi-hop bridge recall.
CREATE TABLE IF NOT EXISTS fact_entities (
  fact_seq INTEGER NOT NULL REFERENCES facts(seq) ON DELETE CASCADE,
  entity_norm TEXT NOT NULL,
  PRIMARY KEY (fact_seq, entity_norm)
) WITHOUT ROWID;

CREATE INDEX IF NOT EXISTS fact_entities_norm ON fact_entities (entity_norm, fact_seq);

CREATE TRIGGER IF NOT EXISTS facts_entities_ai AFTER INSERT ON facts BEGIN
  INSERT OR IGNORE INTO fact_entities (fact_seq, entity_norm)
  SELECT new.seq, lower(trim(value))
  FROM json_each(new.entities)
  WHERE typeof(value) = 'text' AND trim(value) != '';
END;

CREATE TRIGGER IF NOT EXISTS facts_entities_ad AFTER DELETE ON facts BEGIN
  DELETE FROM fact_entities WHERE fact_seq = old.seq;
END;

CREATE TRIGGER IF NOT EXISTS facts_entities_au AFTER UPDATE OF entities ON facts BEGIN
  DELETE FROM fact_entities WHERE fact_seq = old.seq;
  INSERT OR IGNORE INTO fact_entities (fact_seq, entity_norm)
  SELECT new.seq, lower(trim(value))
  FROM json_each(new.entities)
  WHERE typeof(value) = 'text' AND trim(value) != '';
END;

INSERT OR IGNORE INTO fact_entities (fact_seq, entity_norm)
SELECT f.seq, lower(trim(j.value))
FROM facts f, json_each(f.entities) j
WHERE json_valid(f.entities) AND typeof(j.value) = 'text' AND trim(j.value) != '';
