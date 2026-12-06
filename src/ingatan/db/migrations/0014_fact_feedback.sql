-- 0014_fact_feedback: helpful/misleading feedback ratings on recalled facts (F12, D6).

CREATE TABLE fact_feedback (
    id      INTEGER PRIMARY KEY AUTOINCREMENT,
    fact_id TEXT    NOT NULL,
    outcome TEXT    NOT NULL CHECK (outcome IN ('helpful', 'misleading')),
    reason  TEXT,
    agent   TEXT    NOT NULL,
    session TEXT,
    ts      TEXT    NOT NULL
);

CREATE INDEX fact_feedback_fact ON fact_feedback (fact_id);
