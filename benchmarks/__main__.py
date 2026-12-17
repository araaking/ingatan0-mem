"""`python -m benchmarks`: run LongMemEval or LoCoMo retrieval, score it, fetch the data."""

from __future__ import annotations

import argparse
import contextlib
import json
import sys
import time
from collections.abc import Sequence
from pathlib import Path

from ingatan.errors import IngatanError

from . import epistemic_suite, metrics, qa, qa_score
from .datasets import DATASETS
from .fetch import SOURCES, fetch
from .llm import PROVIDERS, ModelSpec
from .qa import CONTEXT_MODES, DEFAULT_MAX_CONTEXT_CHARS
from .retrieval import MAX_TOP
from .run import RunOptions, parse_shard, run
from .store import UNITS, local_embeddings

HERE = Path(__file__).resolve().parent
EFFORTS = ("minimal", "low", "medium", "high")


def _utf8_console() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            with contextlib.suppress(OSError, ValueError):
                reconfigure(encoding="utf-8", errors="replace")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m benchmarks", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    run_p = sub.add_parser("run", help="store each haystack, ask its questions, write rows")
    run_p.add_argument("dataset", choices=DATASETS)
    run_p.add_argument("--data", type=Path, required=True, help="the dataset file")
    run_p.add_argument("--out", type=Path, required=True, help="result file (.jsonl)")
    run_p.add_argument("--unit", choices=UNITS, default="turn")
    run_p.add_argument("--top", type=int, default=MAX_TOP, help="facts asked for (maximum 50)")
    run_p.add_argument("--limit", type=int, default=None, help="only the first N haystacks")
    run_p.add_argument("--shard", default=None, metavar="I/N", help="every Nth haystack, I from 0")
    run_p.add_argument("--resume", action="store_true", help="skip questions already in --out")
    run_p.add_argument("--embeddings", choices=("none", "local"), default="none")
    run_p.add_argument("--model", default="", help="local model name with --embeddings local")
    run_p.add_argument("--model-dir", type=Path, default=None)
    run_p.add_argument("--work-dir", type=Path, default=None, help="default: system temp folder")
    run_p.add_argument("--keep", action="store_true", help="keep each haystack's data folder")
    run_p.add_argument(
        "--save-context", type=Path, default=None, help="LOCAL-ONLY file with the returned text"
    )

    score_p = sub.add_parser("metrics", help="score a result file")
    score_p.add_argument("results", type=Path)
    score_p.add_argument("--k", default="1,3,5,10", help="comma-separated cut-offs")
    score_p.add_argument("--json", action="store_true", dest="as_json")

    qa_p = sub.add_parser(
        "qa",
        help="answer each question from its context with one model, judge with another",
        description="Without --yes this only prints a plan and calls no model.",
    )
    qa_p.add_argument("--dataset", choices=DATASETS, required=True)
    qa_p.add_argument("--data", type=Path, required=True, help="the dataset file")
    qa_p.add_argument("--context", choices=CONTEXT_MODES, required=True)
    qa_p.add_argument("--contexts", type=Path, default=None, help="`run --save-context` file")
    qa_p.add_argument("--max-context-chars", type=int, default=DEFAULT_MAX_CONTEXT_CHARS)
    qa_p.add_argument("--out", type=Path, required=True, help="result file (.jsonl)")
    qa_p.add_argument("--save-answers", type=Path, default=None, help="LOCAL-ONLY answers file")
    qa_p.add_argument("--limit", type=int, default=None, help="only the first N questions")
    qa_p.add_argument("--ids", type=Path, default=None, help="file with one question id per line")
    qa_p.add_argument("--workers", type=int, default=4)
    qa_p.add_argument("--effort", choices=EFFORTS, default="medium")
    qa_p.add_argument("--judge-effort", choices=EFFORTS, default=None)
    qa_p.add_argument("--resume", action="store_true", help="skip ids already CORRECT or WRONG")
    qa_p.add_argument("--yes", action="store_true", help="call the models (this costs money)")
    qa_p.add_argument("--dry-run", action="store_true", help="print the first prompts; no call")
    for role in ("answerer", "judge"):
        qa_p.add_argument(f"--{role}", required=True, metavar="MODEL", help=f"the {role} model")
        qa_p.add_argument(f"--{role}-provider", choices=PROVIDERS, default="anthropic")
        qa_p.add_argument(f"--{role}-api-base", default="", help="openai/ollama endpoint")
        qa_p.add_argument(
            f"--{role}-key-env",
            default="",
            help="NAME of the environment variable that holds the key (never the key)",
        )

    qa_score_p = sub.add_parser("qa-metrics", help="accuracy of a `qa` result file")
    qa_score_p.add_argument("results", type=Path)
    qa_score_p.add_argument("--json", action="store_true", dest="as_json")

    fetch_p = sub.add_parser("fetch", help="download a dataset file")
    fetch_p.add_argument("name", choices=sorted(SOURCES))
    fetch_p.add_argument("--dest", type=Path, default=HERE / "data")

    ep_p = sub.add_parser(
        "epistemic",
        help="run the 60-case bilingual multi-axis epistemic benchmark (zero API keys)",
    )
    ep_p.add_argument("--out", type=Path, default=None, help="optional JSON report path")
    ep_p.add_argument("--json", action="store_true", dest="as_json")
    return parser


def _qa_options(args: argparse.Namespace) -> qa.QAOptions:
    def spec(role: str, effort: str) -> ModelSpec:
        return ModelSpec(
            model=getattr(args, role),
            provider=getattr(args, f"{role}_provider"),
            effort=effort,
            api_base=getattr(args, f"{role}_api_base"),
            key_env=getattr(args, f"{role}_key_env"),
        )

    return qa.QAOptions(
        dataset=args.dataset,
        data=args.data,
        out=args.out,
        context=args.context,
        answerer=spec("answerer", args.effort),
        judge=spec("judge", args.judge_effort or args.effort),
        contexts=args.contexts,
        max_context_chars=args.max_context_chars,
        workers=args.workers,
        limit=args.limit,
        ids=qa.read_ids(args.ids) if args.ids else None,
        resume=args.resume,
        save_answers=args.save_answers,
    )


def main(argv: Sequence[str] | None = None) -> int:
    _utf8_console()
    args = _parser().parse_args(argv)
    try:
        if args.command == "fetch":
            fetch(args.name, args.dest)
            return 0
        if args.command == "metrics":
            ks = [int(k) for k in args.k.split(",") if k.strip()]
            result = metrics.score(metrics.read_rows(args.results), ks)
            print(json.dumps(result, indent=2) if args.as_json else metrics.format_report(result))
            return 0
        if args.command == "qa-metrics":
            qa_result = qa_score.score(qa_score.read_rows(args.results))
            print(
                json.dumps(qa_result, indent=2)
                if args.as_json
                else qa_score.format_report(qa_result)
            )
            return 0
        if args.command == "qa":
            return qa.execute(_qa_options(args), yes=args.yes, dry_run=args.dry_run)
        if args.command == "epistemic":
            report = epistemic_suite.run_epistemic_suite(out=args.out)
            print(
                json.dumps(epistemic_suite.epistemic_report_dict(report), indent=2)
                if args.as_json
                else epistemic_suite.format_epistemic_report(report)
            )
            return 0 if report.failed == 0 else 1
        if not 1 <= args.top <= MAX_TOP:
            print(f"benchmarks: --top must be from 1 to {MAX_TOP}", file=sys.stderr)
            return 2
        embeddings = None
        label = "none"
        if args.embeddings == "local":
            embeddings = local_embeddings(args.model, args.model_dir)
            label = f"local ({embeddings.model})"
        options = RunOptions(
            dataset=args.dataset,
            data=args.data,
            out=args.out,
            unit=args.unit,
            top=args.top,
            limit=args.limit,
            shard=parse_shard(args.shard) if args.shard else None,
            resume=args.resume,
            embeddings=embeddings,
            embeddings_label=label,
            work_dir=args.work_dir,
            keep=args.keep,
            save_context=args.save_context,
        )
        began = time.perf_counter()
        asked = run(options)
        print(f"{asked} questions in {time.perf_counter() - began:.1f}s -> {args.out}")
        return 0
    except KeyboardInterrupt:
        return 130  # `qa` has already said how many questions finished
    except IngatanError as exc:
        print(f"benchmarks: {exc.message}", file=sys.stderr)
        return 2
    except (OSError, ValueError) as exc:
        print(f"benchmarks: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
