-- 0012_episode_signal: heuristic signal on captured episodes, e.g. 'correction' (F9).

ALTER TABLE episodes ADD COLUMN signal TEXT;
