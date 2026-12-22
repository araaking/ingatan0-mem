"""How often does a change to a file put a fact about it in doubt, and how often rightly?

Facts are made from the files of local git clones (a constant and its value, or a function
or class name), saved with `filerefs.make_stamp`, and checked against the same files 1, 7
and 30 days of commits later with `filerefs.stale_reason`. The clones are only read.

    python scripts/measure_stale_files.py <repository> [<repository> ...]

A fact counts as really stale when, mechanically: its file is gone; its constant no longer
has that value in the file; its function or class is no longer defined there; or, for a
"behaviour" fact about a function, the body of the definition changed.
"""

from __future__ import annotations

import argparse
import collections
import random
import re
import subprocess
import tempfile
from pathlib import Path

from ingatan import filerefs

DAY = 86400
HORIZONS = (1, 7, 30)
POLICIES = ("hash", "removed", "term lines", "shipped")
SUFFIXES = (".py", ".ts", ".tsx", ".js", ".go", ".rs", ".toml", ".yaml", ".yml", ".sh")
SKIPPED = re.compile(
    r"(^|/)(node_modules|vendor|vendored|dist|build|tests?|__tests__)/|\.min\.|lock"
)
VALUE = re.compile(
    r"^[ \t]*(?:export\s+)?(?:const\s+|let\s+|var\s+)?"
    r"([A-Z][A-Z0-9_]{4,}|[a-z]+_[a-z0-9_]{3,})\s*(?::\s*[\w\[\]]+\s*)?[:=]\s*"
    r"""("[^"\n]{2,40}"|'[^'\n]{2,40}'|\d[\d_.]*)\s*[,;]?\s*(?:#.*|//.*)?$""",
    re.MULTILINE,
)
DEFINITION = re.compile(
    r"^([ \t]*)(?:export\s+)?(?:default\s+)?(?:pub\s+)?(?:async\s+)?"
    r"(?:def|function|class|func|fn)\s+(?:\([^)]*\)\s*)?([A-Za-z_]\w{5,})",
    re.MULTILINE,
)


def git(repo: str, *args: str) -> str:
    command = ["git", "-C", repo, *args]
    return subprocess.run(command, capture_output=True, text=True, errors="replace").stdout


def show(repo: str, rev: str, path: str) -> str | None:
    command = ["git", "-C", repo, "cat-file", "blob", f"{rev}:{path}"]
    done = subprocess.run(command, capture_output=True)
    return done.stdout.decode("utf-8", "replace") if done.returncode == 0 else None


def values(text: str) -> list[tuple[str, str]]:
    return [(m.group(1), m.group(2).strip("\"'")) for m in VALUE.finditer(text)]


def definitions(text: str) -> list[str]:
    names = (m.group(2) for m in DEFINITION.finditer(text))
    return [n for n in names if not n.startswith(("__", "test_"))]


def body(text: str, name: str) -> str | None:
    lines = text.splitlines()
    for i, line in enumerate(lines):
        match = DEFINITION.match(line)
        if match is None or match.group(2) != name:
            continue
        indent, out = len(match.group(1)), [line]
        for after in lines[i + 1 :]:
            bare = after.strip()
            if bare and len(after) - len(after.lstrip()) <= indent and bare[0] not in ")]}":
                break
            out.append(after)
        return "\n".join(x.rstrip() for x in out if x.strip())
    return None


def really_stale(kind: str, name: str, value: str, old: str, new: str | None) -> bool:
    if new is None:
        return True
    if kind == "value":
        return (name, value) not in values(new)
    if kind == "definition":
        return body(new, name) is None
    return body(new, name) != body(old, name)


def term_lines(text: str, terms: list[str]) -> list[str]:
    patterns = [re.compile(rf"(?<!\w){re.escape(t)}(?!\w)") for t in terms]
    return [x.strip() for x in text.splitlines() if any(p.search(x) for p in patterns)]


def flags(
    root: Path, path: str, stamp: str, terms: list[str], old: str, new: str | None
) -> dict[str, bool]:
    target = root / path
    if new is None:
        target.unlink(missing_ok=True)
    else:
        target.write_text(new, encoding="utf-8")
    changed = new != old
    lines = new is None or (changed and term_lines(old, terms) != term_lines(new, terms))
    return {
        "hash": changed,
        "removed": new is None,
        "term lines": lines,
        "shipped": bool(filerefs.stale_reason(str(root), stamp)),
    }


Row = tuple[str, int, bool, dict[str, bool]]


def replay(repo: str, *, recent: bool, facts: int, seed: int) -> list[Row]:
    rng = random.Random(seed)
    end = int(git(repo, "log", "-1", "--format=%ct"))
    rows: list[Row] = []

    def at(stamp: int) -> str:
        return git(repo, "rev-list", "-1", f"--before={stamp}", "HEAD").strip()

    for back in (90, 60, 30):
        start = end - back * DAY
        first = at(start)
        if not first:
            continue
        tracked = git(repo, "ls-tree", "-r", "--name-only", first).splitlines()
        pool = [f for f in tracked if f.endswith(SUFFIXES) and not SKIPPED.search(f)]
        if recent:
            since = f"--since={start - 14 * DAY}"
            log = git(repo, "log", since, f"--until={start}", "--name-only", "--format=", first)
            keep = set(pool)
            # One entry per commit, so a file worked on often is picked often.
            pool = [f for f in log.splitlines() if f in keep]
        if not pool:
            continue
        later = {h: at(start + h * DAY) for h in HORIZONS}
        made: collections.Counter[str] = collections.Counter()
        for _ in range(facts * 6):
            if min(made["value"], made["definition"]) >= facts // 3:
                break
            path = rng.choice(pool)
            old = show(repo, first, path)
            if old is None or len(old.encode("utf-8")) > filerefs.MAX_FILE_BYTES:
                continue
            for kind, found in (("value", values(old)), ("definition", definitions(old))):
                if not found or made[kind] >= facts // 3:
                    continue
                picked = rng.choice(found)
                name, value = picked if isinstance(picked, tuple) else (picked, "")
                if kind == "value":
                    literal = value if value[0].isdigit() else f"`{value}`"
                    text = f"In {path}, `{name}` is {literal}."
                else:
                    text = f"{path} defines `{name}`."
                with tempfile.TemporaryDirectory() as folder:
                    root = Path(folder).resolve()
                    (root / path).parent.mkdir(parents=True, exist_ok=True)
                    (root / path).write_text(old, encoding="utf-8")
                    stamp = filerefs.make_stamp(str(root), text)
                    if stamp is None:
                        continue
                    made[kind] += 1
                    kinds = [kind]
                    if kind == "definition" and body(old, name):
                        kinds.append("behaviour")
                    for horizon, rev in later.items():
                        new = show(repo, rev, path)
                        got = flags(root, path, stamp, [t for t in (name, value) if t], old, new)
                        rows += [
                            (k, horizon, really_stale(k, name, value, old, new), got) for k in kinds
                        ]
    return rows


def report(title: str, rows: list[Row]) -> None:
    print(f"\n{title}\nper policy: flagged % / flags that are right % / stale facts caught %")
    for kind in ("value", "definition", "behaviour", "all"):
        for horizon in HORIZONS:
            chosen = [r for r in rows if kind in (r[0], "all") and r[1] == horizon]
            if not chosen:
                continue
            total, stale = len(chosen), sum(r[2] for r in chosen)
            parts: list[str] = []
            for policy in POLICIES:
                flagged = [r for r in chosen if r[3][policy]]
                right = sum(r[2] for r in flagged)
                parts.append(
                    f"{policy} {100 * len(flagged) / total:.1f}/"
                    f"{100 * right / max(len(flagged), 1):.0f}/{100 * right / max(stale, 1):.0f}"
                )
            print(
                f"{kind:10} {horizon:2}d n={total:5} stale {100 * stale / total:4.1f}% | "
                + " | ".join(parts)
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("repositories", nargs="+")
    parser.add_argument("--facts", type=int, default=120, help="per repository and start date")
    args = parser.parse_args()
    for recent in (True, False):
        rows: list[Row] = []
        for i, repo in enumerate(args.repositories):
            rows += replay(repo, recent=recent, facts=args.facts, seed=7 + i)
        picked = "files recently worked on" if recent else "files picked uniformly"
        report(f"{picked}, {len(args.repositories)} repositories", rows)


if __name__ == "__main__":
    main()
