"""Task-completion eval (G15, from OpenViking DolphinBench).

Each task file in `evals/tasks/*.json` holds `facts` (text+keywords the agent
must know) and `query` (what the agent would ask before acting). A task
passes when the query retrieves its fact in the top 5 — a recall proxy for
the facts an action would need. Reported separately from recall@5 so the
two are never mixed; no LLM is ever called here.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

from ingatan import facts, search
from ingatan.scope import EmbeddingConfig, Scope, open_context

__all__ = ["TaskResult", "run_tasks"]

HERE = Path(__file__).resolve().parent
DEFAULT_TASKS = HERE / "tasks"


@dataclass(frozen=True)
class TaskResult:
    id: str
    passed: bool
    median_seconds: float


def run_tasks(tasks_dir: Path = DEFAULT_TASKS) -> list[TaskResult]:
    results: list[TaskResult] = []
    for path in sorted(tasks_dir.glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        import tempfile

        with tempfile.TemporaryDirectory(prefix="ingat-task-") as tmp:
            ctx = open_context(
                Scope(
                    business="tokoku",
                    agent="asisten",
                    home=Path(tmp),
                    embeddings=EmbeddingConfig(provider="none"),
                )
            )
            try:
                started = time.perf_counter()
                saved = facts.remember(
                    ctx, str(data["fact"]), keywords=list(data.get("keywords", ["x"]))
                )
                assert saved.fact_id is not None
                hits = search.recall(ctx, str(data["query"]), touch=False).facts
                elapsed = time.perf_counter() - started
                passed = any(h.id == saved.fact_id for h in hits[:5])
            finally:
                ctx.close()
        results.append(TaskResult(str(data["id"]), passed, round(elapsed, 4)))
    return results
