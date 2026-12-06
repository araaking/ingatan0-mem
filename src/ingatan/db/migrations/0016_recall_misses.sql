-- 0016_recall_misses: opt-in log of queries that returned no results (F14, D8).

CREATE TABLE recall_misses (
    key      TEXT    PRIMARY KEY,
    words    TEXT    NOT NULL,
    n        INTEGER NOT NULL DEFAULT 1,
    first_at TEXT    NOT NULL,
    last_at  TEXT    NOT NULL
);

CREATE INDEX recall_misses_last ON recall_misses (last_at);
