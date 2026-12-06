-- 0015_consolidation_passes: agent-driven consolidation pass tracking (F13, D7).

CREATE TABLE passes (
    id                INTEGER PRIMARY KEY AUTOINCREMENT,
    agent             TEXT    NOT NULL,
    started_at        TEXT    NOT NULL,
    finished_at       TEXT,
    status            TEXT    NOT NULL DEFAULT 'open'
                      CHECK (status IN ('open', 'done', 'abandoned')),
    cursor_seq        INTEGER NOT NULL DEFAULT 0,
    cursor_seq_global INTEGER NOT NULL DEFAULT 0,
    holds             TEXT    NOT NULL DEFAULT '{}',
    counts            TEXT    NOT NULL DEFAULT '{}'
);

CREATE INDEX passes_agent_status ON passes (agent, status, id);
