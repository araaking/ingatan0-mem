"""Which project file a fact names, and whether the file still says what the fact says.

Standard library only, no database: it sits at the bottom of the layering order, so
`scope`, `search`, `facts`, `brief` and hooks can all use it.

A stamp is taken when a fact is saved. It holds a hash of the project folder, and for each
named file its relative path, size, mtime, and the fact's own identifiers and values that
the file contained. File content is never stored, and nothing here writes.

A fact is doubted when a named file is gone, when one of those identifiers or values is no
longer in it, or when a name and a value that shared a line no longer do. A file that
merely changed is not enough: `docs/ARCHITECTURE.md` has the measurement.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from collections.abc import Iterable, Iterator, Sequence
from pathlib import Path
from typing import Any

__all__ = [
    "Cache",
    "file_mentions",
    "is_generic",
    "make_stamp",
    "named_files",
    "names_file",
    "project_root",
    "relative_file",
    "same_project",
    "stale_reason",
]

MAX_FILE_BYTES = 256 * 1024
MAX_FILES = 4
_MAX_CANDIDATES = 20
_MAX_TERMS = 8

# A file read once per call: brief looks at many facts that name the same few files.
Cache = dict[str, "tuple[int, int, str | None] | None"]

_PATH_TOKEN = re.compile(r"(?:(?<![\w])[A-Za-z]:(?=[\\/]))?[\w~.\-\\/]+")
_EXTENSION = re.compile(r"\.[A-Za-z][A-Za-z0-9]{0,7}$")
_PLAIN_NAMES = frozenset({"Dockerfile", "Gemfile", "Makefile", "Procfile", "Rakefile"})
_SECRET = re.compile(
    r"(^|/)(\.env[^/]*|\.netrc|\.npmrc|\.pypirc|\.git|\.ssh|\.aws|id_(rsa|dsa|ecdsa|ed25519)[^/]*"
    r"|[^/]*(secret|credential|password)[^/]*)(/|$)"
    r"|\.(env|pem|key|p12|pfx|jks|keystore|kdbx|gpg|db|sqlite3?)$",
    re.IGNORECASE,
)

# Dates, issue numbers and version strings say when or which, not what the file holds.
_NOISE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b|#\d+|\bv\d+(?:\.\d+)+\b")
_QUOTED = re.compile(r"`([^`\n]{2,60})`|\"([^\"\n]{2,60})\"|(?<!\w)'([^'\n]{2,60})'(?!\w)")
_IDENTIFIER = re.compile(
    r"\b(?:[A-Za-z][A-Za-z0-9]*(?:_[A-Za-z0-9]+)+"  # snake_case, UPPER_CASE
    r"|[a-z]+(?:[A-Z][a-z0-9]*)+"  # camelCase
    r"|(?:[A-Z][a-z0-9]+){2,})\b"  # PascalCase
    r"|\b[A-Za-z_]\w{2,}(?=\()"  # call()
)
_NUMBER = re.compile(r"(?<![\w.])\d+(?:[._]\d+)*(?!\w|\.\d)")


def project_root(start: Path) -> str:
    """The nearest folder at or above `start` holding `.ingatan.toml` or `.git`, else "".

    Never the home folder or a filesystem root: everything would be "in the project".
    """
    try:
        folder = start.resolve()
        home = Path.home().resolve()
        for candidate in (folder, *folder.parents):
            if candidate == home or candidate == candidate.parent:
                break
            if (candidate / ".git").exists() or (candidate / ".ingatan.toml").is_file():
                return str(candidate)
    except (OSError, RuntimeError):
        pass
    return ""


def named_files(text: str, entities: Iterable[str] = ()) -> list[str]:
    """The strings in the text or entities that look like a file path, in order."""
    found: dict[str, None] = {}
    for source in (text, *entities):
        for match in _PATH_TOKEN.finditer(source):
            token = match.group().replace("\\", "/").rstrip("./-")
            name = token.rsplit("/", 1)[-1]
            if name in _PLAIN_NAMES or (
                len(name) > 2
                and token not in ("e.g", "i.e")
                and ("/" in token or name.startswith(".") or _EXTENSION.search(name))
            ):
                found[token] = None
                if len(found) >= _MAX_CANDIDATES:
                    return list(found)
    return list(found)


def relative_file(root: str, name: str) -> str | None:
    """`name` as a path relative to `root`, if it is a file there that may be looked at.

    None for a missing file, one outside the project (also through a symlink), one that
    looks secret, and a very large one.
    """
    try:
        base = Path(root).resolve()
        path = Path(os.path.expanduser(name))
        real = (path if path.is_absolute() else base / path).resolve()
        rel = real.relative_to(base).as_posix()
        if _SECRET.search(rel) or _SECRET.search(path.name) or not real.is_file():
            return None
        return rel if real.stat().st_size <= MAX_FILE_BYTES else None
    except (OSError, ValueError, RuntimeError):
        return None


def _project_id(root: str) -> str:
    return hashlib.sha256(os.path.normcase(root).encode("utf-8", "surrogateescape")).hexdigest()[
        :16
    ]


def _read(path: Path) -> str | None:
    """The text of a file, or None when it is too large, binary or unreadable."""
    try:
        with path.open("rb") as handle:
            data = handle.read(MAX_FILE_BYTES + 1)
    except OSError:
        return None
    if len(data) > MAX_FILE_BYTES or b"\0" in data:
        return None
    return data.decode("utf-8", "replace")


def _word(char: str) -> bool:
    return char.isalnum() or char == "_"


def _positions(content: str, term: str) -> Iterator[int]:
    """Where `term` stands on its own: not inside a longer name or number.

    `str.find`, not a regular expression: a stamp check runs on every recall and brief,
    with terms that differ from fact to fact.
    """
    number, head, tail = term[0].isdigit(), _word(term[0]), _word(term[-1])
    at = content.find(term)
    while at >= 0:
        end = at + len(term)
        before = content[at - 1] if at else " "
        after = content[end : end + 2]
        inside = (head and _word(before)) or (tail and after[:1] != "" and _word(after[0]))
        if number:
            inside = inside or before == "." or (after[:1] == "." and after[1:].isdigit())
        if not inside:
            yield at
        at = content.find(term, at + 1)


def _has(content: str, term: str) -> bool:
    return next(_positions(content, term), None) is not None


def _together(content: str, first: str, second: str) -> bool:
    """Whether some line holds both."""
    for at in _positions(content, first):
        start = content.rfind("\n", 0, at) + 1
        end = content.find("\n", at)
        if _has(content[start : end if end >= 0 else len(content)], second):
            return True
    return False


def _terms(text: str, paths: Sequence[str]) -> tuple[list[str], list[str]]:
    """The identifiers, and the literal values, that a fact states."""
    rest = _NOISE.sub(" ", text)
    for path in sorted(paths, key=len, reverse=True):
        rest = rest.replace(path, " ").replace(path.replace("/", "\\"), " ")
    quoted = [next(g for g in m.groups() if g) for m in _QUOTED.finditer(rest)]
    names = [m.group() for m in _IDENTIFIER.finditer(rest)]
    values = [m.group() for m in _NUMBER.finditer(rest)]
    return list(dict.fromkeys(names))[:_MAX_TERMS], list(dict.fromkeys(quoted + values))[
        :_MAX_TERMS
    ]


def make_stamp(root: str, text: str, entities: Iterable[str] = ()) -> str | None:
    """The stamp to store with a fact saved in the project `root`, or None."""
    if not root:
        return None
    candidates = named_files(text, entities)
    files: list[list[Any]] = []
    seen: set[str] = set()
    names: list[str] = []
    values: list[str] = []
    for candidate in candidates:
        rel = relative_file(root, candidate)
        if rel is None or rel in seen:
            continue
        seen.add(rel)
        path = Path(root) / rel
        content = _read(path)
        if content is None:
            continue
        if not files:
            names, values = _terms(text, candidates)
        try:
            info = path.stat()
        except OSError:
            continue
        held = [t for t in names if _has(content, t)]
        literals = [t for t in values if _has(content, t)]
        pairs = [[n, v] for n in held for v in literals if _together(content, n, v)]
        # A lone digit is everywhere: it only counts next to the name it belongs to.
        solo = held + [v for v in literals if len(v) > 1]
        files.append([rel, info.st_size, info.st_mtime_ns, solo, pairs])
        if len(files) >= MAX_FILES:
            break
    if not files:
        return None
    return json.dumps({"p": _project_id(root), "f": files}, ensure_ascii=False)


def same_project(root: str, stamp: str) -> bool:
    """Whether `stamp` was taken in the project `root`."""
    try:
        return bool(root) and json.loads(stamp)["p"] == _project_id(root)
    except (ValueError, KeyError, TypeError):
        return False


def stale_reason(root: str, stamp: str | None, cache: Cache | None = None) -> str:
    """Why the stamped files put the fact in doubt, or "". Reads only; never raises.

    A stamp from another project, or a file that can no longer be looked at, says nothing.
    The file is read only when its size or mtime moved since the fact was saved.
    """
    if not root or not stamp:
        return ""
    cache = {} if cache is None else cache
    try:
        record = json.loads(stamp)
        if record["p"] != _project_id(root):
            return ""
        for rel, size, mtime, solo, pairs in record["f"]:
            if rel not in cache:
                cache[rel] = _look(root, rel)
            now = cache[rel]
            if now is None:
                return f"{rel} was removed or moved"
            if (now[0], now[1]) == (size, mtime):
                continue
            content = now[2]
            if content is None:
                path = Path(root) / rel
                if relative_file(root, rel) is None:
                    continue
                content = _read(path)
                if content is None:
                    continue
                cache[rel] = (now[0], now[1], content)
            for term in solo:
                if not _has(content, term):
                    return f"{rel} no longer contains {term}"
            for first, second in pairs:
                if not _together(content, first, second):
                    return f"{rel} no longer has {first} with {second}"
    except (OSError, ValueError, KeyError, TypeError, IndexError):
        return ""
    return ""


def _look(root: str, rel: str) -> tuple[int, int, str | None] | None:
    """Size and mtime of a stamped file now, or None when there is no such file."""
    try:
        info = os.stat(os.path.join(root, rel))
    except (FileNotFoundError, NotADirectoryError):
        return None
    return info.st_size, info.st_mtime_ns, None


# ---- does a mention in stored text mean the file at this path? ----------------------------
#
# The other direction of `named_files`: the path is known (a file about to be edited) and the
# text may name it by the end of its path only. Pure string work, also for paths such as
# `app/[id]/page.tsx` that `named_files`, which looks a name up on disk, cuts short.

# A token that ends in a file extension, with any directories written before it. It is tried
# once per run of path characters, where the run starts, so a long run that holds no file costs
# one pass. Two starts inside a run are needed besides: a base name after a parenthesis, which
# cannot be part of one (`(app.py)`), and a drive letter (`[C:/toko/app.py]`).
_DIRECTORIES = r"(?:[\w.@~+\-\[\]()]*[/\\])*"
_BASE_NAME = r"[\w.@+\-\[\]]*[\w\]]\.[A-Za-z][A-Za-z0-9]{0,9}(?![\w/\\-]|\.\w)"
_MENTION_RE = re.compile(
    rf"(?<![\w.@~+\-\[\]()/\\])(?:[A-Za-z]:)?{_DIRECTORIES}{_BASE_NAME}"
    rf"|(?<=[()]){_BASE_NAME}"
    rf"|(?<=[+\[\]()])[A-Za-z]:{_DIRECTORIES}{_BASE_NAME}"
)
# Base names that many folders or projects have: one alone says nothing about which file.
_STEM_WORDS = (
    "__init__ __main__ index main app mod lib config settings utils util helpers types "
    "constants models model schema views urls routes route page layout styles style "
    "readme changelog license contributing package tsconfig pyproject setup cargo go "
    "common base core test tests conftest install status cli server client api db data "
    "docker-compose dockerfile makefile skill agents claude gemini hooks plugin"
)
_GENERIC_STEMS = frozenset(_STEM_WORDS.split())


def file_mentions(text: str) -> list[str]:
    """The file names and paths written in `text`, with `/` separators, in order."""
    found = (m.group().replace("\\", "/") for m in _MENTION_RE.finditer(text))
    return list(dict.fromkeys(found))


def is_generic(base_name: str) -> bool:
    name = base_name.casefold().lstrip(".")
    return name.split(".", 1)[0] in _GENERIC_STEMS


def names_file(mention: str, path: str) -> bool:
    """Whether `mention` means the file at `path`.

    The mention must be the end of the path, on a folder boundary: `api/client.py` does not
    mean `web/client.py`. A generic base name counts only with a folder before it.
    """
    wanted = mention.replace("\\", "/").casefold()
    while wanted.startswith(("./", "~/")):
        wanted = wanted[2:]
    target = path.replace("\\", "/").casefold()
    if not wanted or ("/" not in wanted and is_generic(wanted)):
        return False
    if target == wanted:
        return True
    return target.endswith(wanted if wanted.startswith("/") else "/" + wanted)
