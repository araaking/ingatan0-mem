"""Run the extraction eval with the model configured under `[llm]`.

    python -m evals.extraction [--case ID ...] [--report PATH] [--cases-dir DIR]
    python -m evals.extraction --claude-cli haiku --runs 3 --save results/NAME.json
    python -m evals.extraction --replay results/NAME.json [--report PATH]

Every case gets its own throwaway data folder: its episodes are recorded, `ingatan extract`
reads them with the configured model, and what reached the proposal queue is judged against
the case (see `metrics`). The report goes to `evals/reports/latest-extraction.md`.

The run talks to one place only: the host and port of `[llm] api_base` (or the provider's
default). Anything else that tries to open a connection is refused and fails the run.
`--claude-cli` asks an installed Claude Code instead (see `claude_cli`), which is a separate
program, so that guard does not apply to it. `--save` keeps every raw answer, and `--replay`
judges saved answers again without any model.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import socket
import sys
import tempfile
import threading
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from evals.extraction import claude_cli, metrics
from ingatan import episodes, extract, proposals
from ingatan.errors import IngatanError
from ingatan.extract import llm, prompt
from ingatan.scope import (
    LlmConfig,
    Scope,
    data_home,
    find_config,
    load_home_config,
    open_context,
    parse_llm,
)

HERE = Path(__file__).resolve().parent
DEFAULT_CASES = HERE / "cases"
DEFAULT_REPORT = HERE.parent / "reports" / "latest-extraction.md"


def configured_llm() -> LlmConfig:
    """`[llm]` as `ingatan extract` would resolve it here: environment, project, home."""
    project: dict[str, Any] = {}
    config_file = find_config()
    if config_file is not None:
        if sys.version_info >= (3, 11):
            import tomllib
        else:  # pragma: no cover - Python 3.10 only
            import tomli as tomllib
        with config_file.open("rb") as handle:
            project = tomllib.load(handle)
    return parse_llm(os.environ, project, load_home_config(data_home()))


def _norm_host(value: object) -> str:
    return str(value or "").strip().rstrip(".").strip("[]").casefold()


def _port_matches(value: object, allowed_port: int) -> bool:
    if value is None or value == "":
        return True
    try:
        return int(str(value)) == allowed_port
    except ValueError:
        return False


@contextlib.contextmanager
def only_endpoint(host: str, port: int) -> Iterator[list[str]]:
    """Let connections and name lookups go to `host:port` and nowhere else.

    Guards `create_connection`, `socket.socket` (`connect`/`connect_ex`), `getaddrinfo`,
    and `gethostbyname` so raw sockets or DNS probes cannot bypass the restriction.
    Yields the list of refused attempts.
    """
    attempts: list[str] = []
    allowed_host = _norm_host(host)
    allowed_port = int(port)
    allowed_targets: set[str] = {allowed_host}

    orig_create_connection = socket.create_connection
    orig_getaddrinfo = socket.getaddrinfo
    orig_gethostbyname = socket.gethostbyname
    orig_socket = socket.socket

    def _refuse(label: str) -> OSError:
        attempts.append(label)
        return OSError(f"{label} is not the configured endpoint")

    def _check_addr(address: Any) -> None:
        if not isinstance(address, tuple) or len(address) < 2:
            raise _refuse(str(address))
        target_host = _norm_host(address[0])
        try:
            target_port = int(address[1])
        except (TypeError, ValueError) as exc:
            raise _refuse(f"{address[0]}:{address[1]}") from exc
        if target_host not in allowed_targets or target_port != allowed_port:
            raise _refuse(f"{address[0]}:{target_port}")

    def guarded_create_connection(address: Any, *args: Any, **kwargs: Any) -> socket.socket:
        _check_addr(address)
        return orig_create_connection(address, *args, **kwargs)

    def guarded_getaddrinfo(
        lookup_host: Any, lookup_port: Any, *args: Any, **kwargs: Any
    ) -> list[Any]:
        norm = _norm_host(lookup_host)
        if norm not in allowed_targets or not _port_matches(lookup_port, allowed_port):
            raise _refuse(f"getaddrinfo({lookup_host}:{lookup_port})")
        results = orig_getaddrinfo(lookup_host, lookup_port, *args, **kwargs)
        for item in results:
            sockaddr = item[4]
            if isinstance(sockaddr, tuple) and sockaddr:
                allowed_targets.add(_norm_host(sockaddr[0]))
        return results

    def guarded_gethostbyname(lookup_host: str) -> str:
        if _norm_host(lookup_host) not in allowed_targets:
            raise _refuse(f"gethostbyname({lookup_host})")
        resolved = orig_gethostbyname(lookup_host)
        allowed_targets.add(_norm_host(resolved))
        return resolved

    class GuardedSocket(orig_socket):  # type: ignore[misc, valid-type]
        def connect(self, address: Any) -> None:
            _check_addr(address)
            super().connect(address)

        def connect_ex(self, address: Any) -> int:
            _check_addr(address)
            return super().connect_ex(address)

    socket.create_connection = guarded_create_connection  # type: ignore[assignment]
    socket.getaddrinfo = guarded_getaddrinfo  # type: ignore[assignment]
    socket.gethostbyname = guarded_gethostbyname  # type: ignore[assignment]
    socket.socket = GuardedSocket  # type: ignore[misc]
    try:
        yield attempts
    finally:
        socket.create_connection = orig_create_connection
        socket.getaddrinfo = orig_getaddrinfo
        socket.gethostbyname = orig_gethostbyname
        socket.socket = orig_socket


def endpoint(cfg: LlmConfig) -> tuple[str, int]:
    parts = urlsplit(cfg.api_base or llm.DEFAULT_BASES[cfg.provider])
    port = parts.port or (443 if parts.scheme == "https" else 80)
    return parts.hostname or "localhost", port


def run_case(case: metrics.Case, cfg: LlmConfig, home: Path) -> metrics.CaseResult:
    """Record the case's episodes in `home`, extract, and judge what reached the queue."""
    scope = Scope(business="tokoku", agent="asisten", home=home, llm=cfg)
    with open_context(scope) as ctx:
        for user_text, assistant_text in case.episodes:
            episodes.record(ctx, user_text, assistant_text)
        report = extract.extract_pending(ctx, limit=len(case.episodes))
        queued = [item.text for item in proposals.pending(ctx)]
    return metrics.judge(case, queued, dropped=report.rejected, errors=report.errors)


def _share(part: int, whole: int) -> str:
    return "n/a" if whole == 0 else f"{100 * part / whole:.1f}% ({part} of {whole})"


def _row(name: str, results: list[metrics.CaseResult]) -> str:
    t = metrics.totals(results)
    return (
        f"| {name} | {t.extracted} | {_share(t.correct, t.extracted)} | "
        f"{_share(t.wrong_detail, t.extracted)} | {_share(t.invented, t.extracted)} | "
        f"{t.forbidden} | {_share(t.missed, t.expected)} |"
    )


_HEAD = [
    "| Group | Extracted | Correct | Wrong detail | Invented | of them forbidden | Missed |",
    "|---|---|---|---|---|---|---|",
]


def _worst(results: list[metrics.CaseResult], limit: int = 20) -> list[str]:
    """Forbidden first, then wrong detail, then invented; then what was missed every time."""
    seen: dict[tuple[str, str, str], int] = {}
    for r in results:
        for text, verdict in r.verdicts:
            if verdict != "correct":
                seen[(verdict, r.case_id, text)] = seen.get((verdict, r.case_id, text), 0) + 1
    order = {"forbidden": 0, "wrong detail": 1, "invented": 2}
    ranked = sorted(seen.items(), key=lambda kv: (order[kv[0][0]], -kv[1], kv[0][1]))
    lines = [f"- {v}, `{case}`, {n}x: {text}" for (v, case, text), n in ranked[:limit]]
    missed: dict[tuple[str, str], int] = {}
    for r in results:
        for name in r.missed:
            missed[(r.case_id, name)] = missed.get((r.case_id, name), 0) + 1
    lines += [f"- missed, `{c}`, {n}x: {name}" for (c, name), n in sorted(missed.items())]
    return lines


def write_report(path: Path, label: str, results: list[metrics.CaseResult], note: str = "") -> None:
    total = metrics.totals(results)
    cases = {r.case_id for r in results}
    runs = len(results) // max(1, len(cases))
    lines = [
        "# Ingatan extraction eval",
        "",
        f"Date: {date.today().isoformat()}  ",
        f"Model: {label}  ",
        f"Cases: {len(cases)}, each run {runs} time(s)  ",
        *([note, ""] if note else [""]),
        "What is counted is what reached the proposal queue, after Ingatan's own checks.",
        "Definitions are in `evals/README.md`. Shares of the first three are of extracted",
        "facts, `missed` of the required ones.",
        "",
        *_HEAD,
        _row("all", results),
    ]
    for name, keep in (("seen cases", False), ("held-out cases", True)):
        group = [r for r in results if r.holdout is keep]
        if group:
            lines.append(_row(name, group))
    for category in sorted({r.category for r in results}):
        lines.append(_row(category, [r for r in results if r.category == category]))
    lines += [
        "",
        f"Dropped by Ingatan before the queue: {total.dropped}. "
        f"Episodes the model could not be read for: {total.errors}.",
        "",
        "## Worst examples",
        "",
        *_worst(results),
        "",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


class _Recorder:
    """Stands in for `llm.chat`: asks `ask` (or looks a saved answer up) and keeps the calls.

    One call at a time per thread; `here` says which case and run the thread is on.
    """

    def __init__(self, ask: Callable[[str, str], tuple[str, float]] | None, saved: list[Any]):
        self.ask = ask
        self.calls: list[dict[str, Any]] = []
        self.saved = {(c["case"], c["run"], c["user"]): c["answer"] for c in saved}
        self.here = threading.local()
        self.cost = 0.0

    def __call__(self, cfg: LlmConfig, system: str, user: str) -> str:
        case, run = self.here.case, self.here.run
        if self.ask is None:
            if (case, run, user) not in self.saved:
                raise llm.Unreachable(f"no saved answer for {case}, run {run}")
            return self.saved[(case, run, user)]
        try:
            answer, cost = self.ask(system, user)
        except RuntimeError as exc:
            raise llm.Unreachable(str(exc)) from exc
        self.cost += cost
        self.calls.append(
            {"case": case, "run": run, "user": user, "answer": answer, "cost_usd": cost}
        )
        return answer


def run_cases(
    cases: list[metrics.Case],
    cfg: LlmConfig,
    runs: int,
    recorder: _Recorder | None = None,
    workers: int = 1,
) -> list[metrics.CaseResult]:
    def one(item: tuple[metrics.Case, int]) -> metrics.CaseResult:
        case, run = item
        if recorder is not None:
            recorder.here.case, recorder.here.run = case.id, run
        with tempfile.TemporaryDirectory(
            prefix="ingatan-extract-", ignore_cleanup_errors=True
        ) as home:
            result = run_case(case, cfg, Path(home))
        print(
            f"{case.id:40s} run {run}: extracted {len(result.extracted)}, "
            f"correct {result.correct}, wrong detail {result.wrong_detail}, "
            f"invented {result.invented}, found {result.found} of {result.expected}"
        )
        return result

    items = [(case, run) for run in range(1, runs + 1) for case in cases]
    with ThreadPoolExecutor(workers) as pool:
        return list(pool.map(one, items))


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m evals.extraction", description=__doc__)
    parser.add_argument("--case", action="append", metavar="ID", help="run only this case")
    parser.add_argument("--cases-dir", type=Path, default=DEFAULT_CASES)
    parser.add_argument("--report", type=Path, default=None)
    parser.add_argument(
        "--no-network-guard",
        action="store_true",
        help="do not restrict connections to the configured endpoint (for a stand-in model)",
    )
    parser.add_argument("--claude-cli", metavar="MODEL", help="ask `claude -p` with this model")
    parser.add_argument("--runs", type=int, default=1, help="times each case is run")
    parser.add_argument("--workers", type=int, default=3, help="`claude` processes at a time")
    parser.add_argument("--save", type=Path, help="keep every raw answer in this file")
    parser.add_argument("--replay", type=Path, help="judge the answers saved in this file")
    parser.add_argument("--note", default="", help="a line for the report")
    args = parser.parse_args(argv)

    saved: dict[str, Any] = {}
    try:
        if args.replay:
            saved = json.loads(args.replay.read_text(encoding="utf-8"))
        stand_in = args.claude_cli or args.replay
        cfg = (
            LlmConfig(provider="ollama", model=args.claude_cli or saved["model"])
            if stand_in
            else configured_llm()
        )
        llm.ensure_configured(cfg)
        cases = metrics.load_cases(args.cases_dir)
    except IngatanError as exc:
        print(f"evals.extraction: {exc.message}", file=sys.stderr)
        return 2
    except ValueError as exc:
        print(f"case error: {exc}", file=sys.stderr)
        return 2
    if args.case:
        unknown = sorted(set(args.case) - {c.id for c in cases})
        if unknown:
            print(f"unknown case(s): {', '.join(unknown)}", file=sys.stderr)
            return 2
        cases = [c for c in cases if c.id in set(args.case)]
    label = llm.model_label(cfg)
    host, port = endpoint(cfg)
    open_network = args.no_network_guard or args.claude_cli or args.replay
    guard = contextlib.nullcontext([]) if open_network else only_endpoint(host, port)
    recorder: _Recorder | None = None
    runs = args.runs
    original = llm.chat
    if args.claude_cli:
        label = f"claude -p --model {args.claude_cli}"
        recorder = _Recorder(lambda s, u: claude_cli.chat(args.claude_cli, s, u), [])
    elif args.replay:
        label = saved["label"]
        recorder = _Recorder(None, saved["calls"])
        runs = saved["runs"]
        cases = [c for c in cases if c.id in saved["cases"]]
    elif args.save:
        recorder = _Recorder(lambda s, u: (original(cfg, s, u), 0.0), [])
    workers = args.workers if args.claude_cli else 1
    if recorder is not None:
        llm.chat = recorder  # type: ignore[assignment]
    try:
        with guard as refused:
            results = run_cases(cases, cfg, runs, recorder, workers)
    finally:
        llm.chat = original
    total = metrics.totals(results)
    print()
    print(f"model         {label}")
    print(f"correct       {_share(total.correct, total.extracted)}")
    print(f"wrong detail  {_share(total.wrong_detail, total.extracted)}")
    print(f"invented      {_share(total.invented, total.extracted)}")
    print(f"missed        {_share(total.missed, total.expected)}")
    if args.save and recorder is not None:
        payload = {
            "label": label,
            "model": cfg.model,
            "date": date.today().isoformat(),
            "prompt": hashlib.sha256(prompt.SYSTEM.encode("utf-8")).hexdigest()[:12],
            "runs": runs,
            "cases": [c.id for c in cases],
            "cost_usd": round(recorder.cost, 4),
            "calls": sorted(recorder.calls, key=lambda c: (c["run"], c["case"], c["user"])),
        }
        args.save.parent.mkdir(parents=True, exist_ok=True)
        args.save.write_text(
            json.dumps(payload, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
        )
        print(f"{len(recorder.calls)} calls, ${recorder.cost:.4f}, saved to {args.save}")
    report = args.report
    if report is None and not args.case and not args.replay:
        report = DEFAULT_REPORT
    if report is not None:
        note = args.note
        if saved:
            note = note or f"Saved answers of {saved['date']}, prompt {saved['prompt']}."
        write_report(report, label, results, note)
        print(f"\nreport written to {report}")
    if refused:
        print(f"\nFAILED: tried to reach {', '.join(refused)}", file=sys.stderr)
        return 1
    if total.errors and total.errors >= sum(len(c.episodes) for c in cases) * runs:
        print("\nFAILED: the model answered for no episode", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
