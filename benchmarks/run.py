"""Run a dataset: store each haystack in its own folder, ask its questions, write rows."""

from __future__ import annotations

import itertools
import json
import platform
import subprocess
import sys
import tempfile
import time
from collections.abc import Iterator
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path

from ingatan import __version__
from ingatan.scope import EmbeddingConfig
from ingatan.search import embed

from . import fetch
from .datasets import Haystack, LoadStats, Question, load
from .retrieval import MAX_TOP, ask
from .store import open_haystack, remove_folder, store_haystack

__all__ = ["RunOptions", "manifest_path", "parse_shard", "run"]

REPO = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class RunOptions:
    dataset: str
    data: Path
    out: Path
    unit: str = "turn"
    top: int = MAX_TOP
    limit: int | None = None
    shard: tuple[int, int] | None = None  # (index, count), index counted from 0
    resume: bool = False
    embeddings: EmbeddingConfig | None = None
    embeddings_label: str = "none"
    work_dir: Path | None = None
    keep: bool = False
    save_context: Path | None = None


def parse_shard(text: str) -> tuple[int, int]:
    """`I/N` as (I, N) with 0 <= I < N."""
    try:
        index_text, count_text = text.split("/")
        index, count = int(index_text), int(count_text)
    except ValueError:
        raise ValueError(f"--shard wants I/N, for example 0/4 (got {text!r})") from None
    if count < 1 or not 0 <= index < count:
        raise ValueError(f"--shard {text}: I must be from 0 to N-1 and N at least 1")
    return index, count


def manifest_path(out: Path) -> Path:
    return out.with_name(out.stem + ".manifest.json")


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _git_commit() -> str | None:
    try:
        done = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=REPO,
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return done.stdout.strip() or None if done.returncode == 0 else None


def _done_ids(out: Path) -> set[str]:
    done: set[str] = set()
    if out.exists():
        with out.open(encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    done.add(str(json.loads(line)["id"]))
    return done


def reference_time(haystack: Haystack, question: Question) -> str | None:
    """The `as_of` for a question: its date, or the latest session date when that is later.

    LongMemEval stamps some evidence sessions a few hours after the question's own
    timestamp; `as_of` would hide those facts as not yet valid, so the question is asked
    from the moment of the conversation's last session at the earliest.
    """
    dates = [s.date for s in haystack.sessions]
    if question.date is None or any(d is None for d in dates):
        return None
    return max([question.date, *[d for d in dates if d is not None]])


def _selected(haystacks: Iterator[Haystack], options: RunOptions) -> Iterator[Haystack]:
    first = itertools.islice(haystacks, options.limit)
    for position, haystack in enumerate(first):
        if options.shard is None or position % options.shard[1] == options.shard[0]:
            yield haystack


def run(options: RunOptions) -> int:
    """Returns the number of questions asked in this call."""
    started = _now()
    stats = LoadStats()
    done = _done_ids(options.out) if options.resume else set()
    options.out.parent.mkdir(parents=True, exist_ok=True)
    mode = "a" if options.resume else "w"
    work_root = options.work_dir or Path(tempfile.gettempdir())
    work_root.mkdir(parents=True, exist_ok=True)
    asked_count = 0
    facts_stored = facts_refused = 0
    context_handle = None
    if options.save_context is not None:
        options.save_context.parent.mkdir(parents=True, exist_ok=True)
        context_handle = options.save_context.open(mode, encoding="utf-8", newline="\n")
    try:
        with options.out.open(mode, encoding="utf-8", newline="\n") as out:
            for haystack in _selected(load(options.dataset, options.data, stats), options):
                pending = [q for q in haystack.questions if q.id not in done]
                if not pending:
                    continue
                folder = Path(tempfile.mkdtemp(prefix="ingatan-bench-", dir=work_root))
                began = time.perf_counter()
                ctx = open_haystack(folder, options.embeddings)
                try:
                    stored = store_haystack(ctx, haystack, options.unit)
                    facts_stored += stored.facts
                    facts_refused += stored.skipped
                    for question in pending:
                        asked_at = replace(question, date=reference_time(haystack, question))
                        result = ask(ctx, asked_at, top=options.top)
                        row = {
                            "id": question.id,
                            "type": question.type,
                            "answerable": question.answerable,
                            "gold_sessions": list(question.gold_sessions),
                            "ranked_sessions": list(result.ranked_sessions),
                            "hits": result.hits,
                            "sessions": len(haystack.sessions),
                            "facts": stored.facts,
                            "recall_ms": result.recall_ms,
                        }
                        out.write(json.dumps(row) + "\n")
                        out.flush()
                        if context_handle is not None:
                            entry = {"id": question.id, "hits": list(result.context)}
                            context_handle.write(json.dumps(entry, ensure_ascii=False) + "\n")
                            context_handle.flush()
                        asked_count += 1
                finally:
                    ctx.close()
                    if not options.keep:
                        remove_folder(folder)
                print(
                    f"{haystack.id}: {len(pending)} questions, {stored.facts} facts "
                    f"({stored.skipped} refused), {time.perf_counter() - began:.1f}s",
                    file=sys.stderr,
                    flush=True,
                )
    finally:
        if context_handle is not None:
            context_handle.close()
        embed.unload_local_models()
    _write_manifest(options, stats, started, facts_stored, facts_refused)
    return asked_count


def _write_manifest(
    options: RunOptions, stats: LoadStats, started: str, facts_stored: int, facts_refused: int
) -> None:
    with options.out.open(encoding="utf-8") as handle:
        total = sum(1 for line in handle if line.strip())
    cfg = options.embeddings
    provider = cfg.provider if cfg is not None else "none"
    model = embed.effective_model(cfg) if cfg is not None and provider != "none" else None
    manifest = {
        "dataset": options.dataset,
        "data_file": {
            "name": options.data.name,
            "sha256": fetch.sha256_of(options.data),
            "size": options.data.stat().st_size,
        },
        "unit": options.unit,
        "embeddings": {"provider": provider, "model": model},
        "top": options.top,
        "limit": options.limit,
        "shard": None if options.shard is None else f"{options.shard[0]}/{options.shard[1]}",
        "questions": total,
        "date_parse_failures": stats.date_failures,
        # Facts stored and facts Ingatan refused (a text it would not save) by this call.
        "facts_stored": facts_stored,
        "facts_refused": facts_refused,
        "ingatan_version": __version__,
        "git_commit": _git_commit(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "started": started,
        "ended": _now(),
    }
    manifest_path(options.out).write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
