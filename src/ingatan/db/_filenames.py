"""File names that stored text mentions, and whether a mention means a given file.

Pure string work: no file system access, no database.
"""

from __future__ import annotations

import re

__all__ = ["file_mentions", "is_generic", "names_file"]

# A token that ends in a file extension, with any directories written before it.
_MENTION_RE = re.compile(
    r"(?<![\w.@~/\\-])((?:[A-Za-z]:)?(?:[\w.@~+\-\[\]()]*[/\\])*[\w.@+\-\[\]]*[\w\]]"
    r"\.[A-Za-z][A-Za-z0-9]{0,9})(?![\w/\\-]|\.\w)"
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
    found = (m.group(1).replace("\\", "/") for m in _MENTION_RE.finditer(text))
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
