-- 0011_fact_dates: indexed date mentions extracted from fact text (F8).
-- Stores calendar dates (YYYY-MM-DD, no time zone) [d_start, d_end] for each date or range mentioned in a fact.

CREATE TABLE fact_dates (
    fact_seq INTEGER NOT NULL,
    d_start  TEXT    NOT NULL,
    d_end    TEXT    NOT NULL
);

CREATE INDEX fact_dates_range ON fact_dates (d_start, d_end);
CREATE INDEX fact_dates_seq   ON fact_dates (fact_seq);
