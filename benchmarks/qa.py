"""Question answering on top of retrieval: a model answers from what Ingatan recalled and a
second model judges the answer against the gold answer.

Every run that calls a model costs money, so `execute` only prints a plan unless `yes` is
set. Result rows hold ids, labels and numbers only; the model's answers and the judge's
reasons go to a separate local-only file.
"""

from __future__ import annotations

import json
import re
import sys
import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TextIO

from ingatan import __version__

from . import fetch, llm, prompts
from .datasets import DATASETS, Question, Session, load
from .llm import Caller, ModelSpec, QAError, Reply
from .run import _git_commit, _now  # pyright: ignore[reportPrivateUsage]

__all__ = [
    "CONTEXT_MODES",
    "DEFAULT_MAX_CONTEXT_CHARS",
    "Packed",
    "Prepared",
    "QAOptions",
    "execute",
    "load_contexts",
    "oracle_context",
    "pack_context",
    "parse_verdict",
    "read_ids",
]

CONTEXT_MODES = ("ingatan", "oracle", "none")
DEFAULT_MAX_CONTEXT_CHARS = 24000
CHARS_PER_TOKEN = 4
ASSUMED_ANSWER_CHARS = 400  # for the judge's input estimate only
FACT_SEPARATOR = "\n\n"
_DONE = ("CORRECT", "WRONG")
_FAILED = {"refused": "REFUSED", "truncated": "TRUNCATED", "error": "ERROR"}


@dataclass(frozen=True)
class QAOptions:
    dataset: str
    data: Path
    out: Path
    context: str
    answerer: ModelSpec
    judge: ModelSpec
    contexts: Path | None = None
    max_context_chars: int = DEFAULT_MAX_CONTEXT_CHARS
    workers: int = 4
    limit: int | None = None
    ids: tuple[str, ...] | None = None
    resume: bool = False
    save_answers: Path | None = None


@dataclass(frozen=True)
class Packed:
    text: str
    facts: int
    oversize_first: bool = False  # the first fact alone was over the budget and went in whole

    @property
    def chars(self) -> int:
        return len(self.text)


@dataclass(frozen=True)
class Prepared:
    question: Question
    packed: Packed
    user: str  # the answer prompt's user message


# -- context -------------------------------------------------------------------------------


def _fact_block(hit: dict[str, str]) -> str:
    return f"[{hit.get('date') or 'undated'}] {hit.get('text', '')}"


def pack_context(hits: Sequence[dict[str, str]], budget: int) -> Packed:
    """The recalled facts in rank order, each with its date, packed whole until the budget.

    A fact is never cut. The first fact that would pass the budget ends the list; when the
    first fact alone is over the budget it goes in whole and is flagged.
    """
    blocks: list[str] = []
    used = 0
    oversize = False
    for hit in hits:
        block = _fact_block(hit)
        cost = len(block) + (len(FACT_SEPARATOR) if blocks else 0)
        if used + cost > budget:
            if not blocks:
                blocks.append(block)
                oversize = True
            break
        blocks.append(block)
        used += cost
    return Packed(FACT_SEPARATOR.join(blocks), len(blocks), oversize)


def oracle_context(sessions: Sequence[Session]) -> Packed:
    """The full text of the given (gold evidence) sessions, each with its date."""
    blocks = [
        "\n".join(
            [f"[{s.date or 'undated'}]", *(f"{t.speaker}: {t.text}" for t in s.turns)],
        )
        for s in sessions
    ]
    return Packed(FACT_SEPARATOR.join(blocks), len(blocks))


def load_contexts(path: Path) -> dict[str, list[dict[str, str]]]:
    """`benchmarks run --save-context` rows as {question id: hits in rank order}."""
    found: dict[str, list[dict[str, str]]] = {}
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                row = json.loads(line)
                found[str(row["id"])] = [
                    {k: str(v) for k, v in hit.items()} for hit in row.get("hits", [])
                ]
    return found


def read_ids(path: Path) -> tuple[str, ...]:
    """One question id per line; blank lines and lines starting with # are ignored."""
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return tuple(s for line in lines if (s := line.strip()) and not s.startswith("#"))


def prepare(options: QAOptions) -> list[Prepared]:
    """The selected questions, in dataset order, each with its context and answer prompt."""
    if options.context not in CONTEXT_MODES:
        raise QAError(f"--context must be one of: {', '.join(CONTEXT_MODES)}")
    if options.dataset not in DATASETS:
        raise QAError(f"--dataset must be one of: {', '.join(DATASETS)}")
    if options.max_context_chars < 1:
        raise QAError("--max-context-chars must be at least 1")
    contexts: dict[str, list[dict[str, str]]] = {}
    if options.context == "ingatan":
        if options.contexts is None:
            raise QAError("--context ingatan needs --contexts FILE (from `run --save-context`)")
        contexts = load_contexts(options.contexts)
    wanted = None if options.ids is None else set(options.ids)
    prepared: list[Prepared] = []
    seen: set[str] = set()
    for haystack in load(options.dataset, options.data):
        for question in haystack.questions:
            if options.limit is not None and len(prepared) >= options.limit:
                return prepared
            if wanted is not None and question.id not in wanted:
                continue
            seen.add(question.id)
            if options.context == "ingatan":
                if question.id not in contexts:
                    raise QAError(
                        f"{options.contexts}: no recalled context for question {question.id}; "
                        "write the file with `run --save-context` for the same data"
                    )
                packed = pack_context(contexts[question.id], options.max_context_chars)
            elif options.context == "oracle":
                gold = set(question.gold_sessions)
                packed = oracle_context([s for s in haystack.sessions if s.id in gold])
            else:
                packed = Packed("", 0)
            user = prompts.answer_user(packed.text, question.date, question.text)
            prepared.append(Prepared(question, packed, user))
    if wanted is not None and wanted - seen:
        raise QAError(f"--ids: {len(wanted - seen)} id(s) are not in the dataset")
    return prepared


# -- judge verdict -------------------------------------------------------------------------

_LABEL_KEY = re.compile(r'"label"\s*:\s*"?\s*(CORRECT|WRONG)\b', re.IGNORECASE)
_BARE_LABEL = re.compile(r"\b(CORRECT|WRONG)\b")


def parse_verdict(text: str) -> tuple[str, str] | None:
    """(label, reason) from a judge reply, or None. Lenient: the reply may hold prose or a
    code fence around the JSON object, which may itself be slightly broken."""
    decoder = json.JSONDecoder()
    for start in (i for i, ch in enumerate(text) if ch == "{"):
        try:
            value, _ = decoder.raw_decode(text, start)
        except ValueError:
            continue
        if isinstance(value, dict) and "label" in value:
            label = str(value["label"]).strip().upper()  # pyright: ignore[reportUnknownArgumentType]
            if label in _DONE:
                reason = value.get("reason") or value.get("explanation") or ""  # pyright: ignore[reportUnknownMemberType]
                return label, str(reason)  # pyright: ignore[reportUnknownArgumentType]
    keyed = _LABEL_KEY.search(text)
    if keyed is not None:
        return keyed.group(1).upper(), ""
    bare = {m.group(1) for m in _BARE_LABEL.finditer(text)}
    if len(bare) == 1:
        return bare.pop(), ""
    return None


# -- the run -------------------------------------------------------------------------------


def _process(
    item: Prepared, dataset: str, answerer: Caller, judge: Caller
) -> tuple[dict[str, Any], dict[str, Any]]:
    q = item.question
    row: dict[str, Any] = {
        "id": q.id,
        "type": q.type,
        "answerable": q.answerable,
        "outcome": "ERROR",
        "failed_role": None,
        "context_chars": item.packed.chars,
        "context_facts": item.packed.facts,
        "context_oversize": item.packed.oversize_first,
        "answer_in": 0,
        "answer_out": 0,
        "judge_in": 0,
        "judge_out": 0,
    }
    local: dict[str, Any] = {"id": q.id, "answer": "", "reason": "", "detail": ""}

    def failed(role: str, reply: Reply, outcome: str) -> None:
        row["outcome"] = outcome
        row["failed_role"] = role
        local["detail"] = reply.detail

    try:
        answer = answerer(prompts.ANSWER_SYSTEM, item.user, None)
        row["answer_in"], row["answer_out"] = answer.tokens_in, answer.tokens_out
        if answer.status != "ok":
            failed("answerer", answer, _FAILED[answer.status])
            return row, local
        local["answer"] = answer.text
        verdict = judge(
            prompts.JUDGE_SYSTEM,
            prompts.judge_user(dataset, q, answer.text),
            prompts.JUDGE_SCHEMA,
        )
        row["judge_in"], row["judge_out"] = verdict.tokens_in, verdict.tokens_out
        if verdict.status != "ok":
            failed("judge", verdict, _FAILED[verdict.status])
            return row, local
        parsed = parse_verdict(verdict.text)
        if parsed is None:
            failed("judge", Reply("error", detail="unreadable verdict"), "ERROR")
            return row, local
        row["outcome"], local["reason"] = parsed
    except Exception as exc:  # one bad question must not end a paid run
        failed("answerer" if not local["answer"] else "judge", Reply("error"), "ERROR")
        local["detail"] = f"unexpected {type(exc).__name__}"
    return row, local


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _write_jsonl(handle: TextIO, record: dict[str, Any]) -> None:
    handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    handle.flush()


def _estimate(prepared: Sequence[Prepared], dataset: str) -> tuple[int, int]:
    """Estimated input tokens (characters / 4) for the answerer and for the judge."""
    answer_chars = sum(len(prompts.ANSWER_SYSTEM) + len(p.user) for p in prepared)
    filler = "x" * ASSUMED_ANSWER_CHARS
    judge_chars = sum(
        len(prompts.JUDGE_SYSTEM) + len(prompts.judge_user(dataset, p.question, filler))
        for p in prepared
    )
    return answer_chars // CHARS_PER_TOKEN, judge_chars // CHARS_PER_TOKEN


def _describe(spec: ModelSpec, effort: str) -> str:
    where = (
        f" via {llm.api_base_host(spec) or 'default endpoint'}"
        if spec.provider != "anthropic"
        else ""
    )
    shown = f", effort {effort}" if spec.provider == "anthropic" else ""
    return f"{spec.provider} {spec.model}{where}{shown}"


def plan_text(options: QAOptions, pending: Sequence[Prepared], skipped: int) -> str:
    answer_tokens, judge_tokens = _estimate(pending, options.dataset)
    oversize = sum(1 for p in pending if p.packed.oversize_first)
    lines = [
        "Question-answering plan. No model is called unless --yes is given.",
        f"  dataset:    {options.dataset}, {len(pending)} questions to ask"
        + (f" ({skipped} already done, skipped by --resume)" if skipped else ""),
        f"  context:    {options.context}"
        + (
            f", at most {options.max_context_chars} characters"
            if options.context == "ingatan"
            else ""
        ),
        f"  answerer:   {_describe(options.answerer, options.answerer.effort)}",
        f"  judge:      {_describe(options.judge, options.judge.effort)}",
        f"  workers:    {options.workers}",
        "  estimated input tokens (characters / 4; the judge assumes answers of "
        f"{ASSUMED_ANSWER_CHARS} characters):",
        f"    answerer {answer_tokens:,}   judge {judge_tokens:,}",
        "  output tokens are not estimated; adaptive thinking can make them a large share.",
    ]
    if oversize:
        lines.append(f"  {oversize} question(s) have a first fact over the budget (kept whole).")
    return "\n".join(lines)


def _dry_run_text(options: QAOptions, pending: Sequence[Prepared]) -> str:
    parts: list[str] = []
    for item in pending[:3]:
        judge = prompts.judge_user(options.dataset, item.question, "<the model's answer>")
        parts += [
            f"===== {item.question.id}: answerer system =====",
            prompts.ANSWER_SYSTEM,
            f"===== {item.question.id}: answerer user =====",
            item.user,
            f"===== {item.question.id}: judge system =====",
            prompts.JUDGE_SYSTEM,
            f"===== {item.question.id}: judge user =====",
            judge,
        ]
    return "\n".join(parts)


def execute(
    options: QAOptions,
    *,
    yes: bool = False,
    dry_run: bool = False,
    client: Any = None,
    answerer: Caller | None = None,
    judge: Caller | None = None,
    stdout: TextIO | None = None,
    stderr: TextIO | None = None,
) -> int:
    """Plan, and with `yes` run. `dry_run` never calls a model. `client` stands in for the
    Anthropic SDK client; `answerer` and `judge` replace the callers outright (tests)."""
    out_stream = stdout or sys.stdout
    err_stream = stderr or sys.stderr
    llm.validate_spec("answerer", options.answerer)
    llm.validate_spec("judge", options.judge)
    if options.workers < 1:
        raise QAError("--workers must be at least 1")
    prepared = prepare(options)
    done = _done_ids(options.out) if options.resume else set()
    pending = [p for p in prepared if p.question.id not in done]
    print(plan_text(options, pending, len(prepared) - len(pending)), file=out_stream)
    if dry_run:
        print(_dry_run_text(options, pending), file=err_stream)
        return 0
    if not yes:
        print("  Nothing was called. Add --yes to run it.", file=out_stream)
        return 0
    # The package check comes before any file is touched.
    answer_call = answerer or llm.make_caller(options.answerer, client)
    judge_call = judge or llm.make_caller(options.judge, client)
    _run(options, pending, done, answer_call, judge_call, err_stream)
    print(f"{len(pending)} questions -> {options.out}", file=out_stream)
    return 0


def _done_ids(out: Path) -> set[str]:
    return {str(r["id"]) for r in _read_jsonl(out) if r.get("outcome") in _DONE}


_SYSTEMIC = re.compile(r"^HTTP (4\d\d)$")
_LIKELY_CAUSE = (
    "not signed in (run `ant auth login` or set ANTHROPIC_API_KEY in your shell), "
    "an unknown model id, or no access to that model"
)


def _systemic_failure(options: QAOptions, row: dict[str, Any], local: dict[str, Any]) -> str | None:
    """A message when the probe failed in a way every question will fail too: a client-side
    HTTP status (4xx other than 429) or no connection. None for any other outcome."""
    if row["outcome"] != "ERROR":
        return None
    detail = str(local.get("detail", ""))
    match = _SYSTEMIC.match(detail)
    if not (detail == "connection error" or (match and match.group(1) != "429")):
        return None
    role = str(row["failed_role"] or "answerer")
    spec = options.judge if role == "judge" else options.answerer
    return (
        f"the {role} model {spec.model} failed on the first question ({detail}); "
        f"nothing was written. Likely cause: {_LIKELY_CAUSE}."
    )


def _run(
    options: QAOptions,
    pending: Sequence[Prepared],
    done: set[str],
    answerer: Caller,
    judge: Caller,
    err: TextIO,
) -> None:
    # The first question goes alone: a wrong key or model id stops the run after one call
    # instead of producing an error row per question.
    probe: tuple[dict[str, Any], dict[str, Any]] | None = None
    if pending:
        probe = _process(pending[0], options.dataset, answerer, judge)
        problem = _systemic_failure(options, *probe)
        if problem is not None:
            raise QAError(problem)
    started = _now()
    options.out.parent.mkdir(parents=True, exist_ok=True)
    kept = [r for r in _read_jsonl(options.out) if str(r["id"]) in done] if options.resume else []
    kept_answers: list[dict[str, Any]] = []
    if options.save_answers is not None:
        options.save_answers.parent.mkdir(parents=True, exist_ok=True)
        if options.resume:
            kept_answers = [r for r in _read_jsonl(options.save_answers) if str(r["id"]) in done]
    # Rows that failed are dropped on --resume and asked again; the finished ones stay.
    answers_handle = None
    try:
        with options.out.open("w", encoding="utf-8", newline="\n") as handle:
            for row in kept:
                _write_jsonl(handle, row)
            if options.save_answers is not None:
                answers_handle = options.save_answers.open("w", encoding="utf-8", newline="\n")
                for saved in kept_answers:
                    _write_jsonl(answers_handle, saved)
            finished = 0

            def record(row: dict[str, Any], local: dict[str, Any]) -> None:
                nonlocal finished
                _write_jsonl(handle, row)
                if answers_handle is not None:
                    _write_jsonl(answers_handle, local)
                finished += 1
                print(f"[{finished}/{len(pending)}] {row['id']} {row['outcome']}", file=err)

            if probe is not None:
                record(*probe)
            began = time.perf_counter()
            pool = ThreadPoolExecutor(max_workers=options.workers)
            futures = [
                pool.submit(_process, item, options.dataset, answerer, judge)
                for item in pending[1:]
            ]
            written: set[int] = set()
            try:
                for future in as_completed(futures):
                    result = future.result()
                    written.add(id(future))
                    record(*result)
                pool.shutdown()
            except KeyboardInterrupt:
                # Queued questions are dropped; calls already in flight finish and are kept.
                pool.shutdown(wait=False, cancel_futures=True)
                for future in futures:
                    if future.cancelled() or id(future) in written:
                        continue
                    try:
                        result = future.result()
                    except BaseException:  # not finished: --resume asks it again
                        continue
                    written.add(id(future))
                    _write_jsonl(handle, result[0])
                    if answers_handle is not None:
                        _write_jsonl(answers_handle, result[1])
                    finished += 1
                print(
                    f"interrupted: {len(kept) + finished} of {len(done) + len(pending)} "
                    "questions finished; run again with --resume to continue",
                    file=err,
                )
                raise
            print(f"done in {time.perf_counter() - began:.1f}s", file=err)
    finally:
        if answers_handle is not None:
            answers_handle.close()
        _write_manifest(options, started)


def _write_manifest(options: QAOptions, started: str) -> None:
    rows = _read_jsonl(options.out)
    outcomes = dict.fromkeys(("CORRECT", "WRONG", "REFUSED", "TRUNCATED", "ERROR"), 0)
    for row in rows:
        outcomes[row["outcome"]] = outcomes.get(row["outcome"], 0) + 1

    def describe(spec: ModelSpec) -> dict[str, Any]:
        has_effort = spec.provider == "anthropic" or llm.sends_reasoning_effort(spec)
        return {
            "provider": spec.provider,
            "model": spec.model,
            "effort": spec.effort if has_effort else None,
            "api_base_host": llm.api_base_host(spec),
            "key_env": spec.key_env or None,  # a variable NAME, never a key
        }

    manifest = {
        "dataset": options.dataset,
        "data_file": {
            "name": options.data.name,
            "sha256": fetch.sha256_of(options.data),
            "size": options.data.stat().st_size,
        },
        "context_mode": options.context,
        "contexts_file": None
        if options.contexts is None
        else {"name": options.contexts.name, "sha256": fetch.sha256_of(options.contexts)},
        "max_context_chars": options.max_context_chars,
        "answerer": describe(options.answerer),
        "judge": describe(options.judge),
        "prompt_hash": prompts.prompt_hash(),
        "sdk_version": llm.sdk_version(),
        "workers": options.workers,
        "questions": len(rows),
        "outcomes": outcomes,
        "context_oversize_first_facts": sum(1 for r in rows if r.get("context_oversize")),
        "tokens": {
            "answerer_in": sum(int(r.get("answer_in", 0)) for r in rows),
            "answerer_out": sum(int(r.get("answer_out", 0)) for r in rows),
            "judge_in": sum(int(r.get("judge_in", 0)) for r in rows),
            "judge_out": sum(int(r.get("judge_out", 0)) for r in rows),
        },
        "ingatan_version": __version__,
        "git_commit": _git_commit(),
        "started": started,
        "ended": _now(),
    }
    path = options.out.with_name(options.out.stem + ".manifest.json")
    path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")
