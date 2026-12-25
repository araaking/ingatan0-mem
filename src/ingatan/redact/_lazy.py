"""A regular expression that is compiled when it is first used.

The patterns of this package take about 40 ms to compile. A hook is a new process for every
prompt, and most prompts hold nothing that most of the patterns could match.
"""

from __future__ import annotations

import re
from collections.abc import Callable

__all__ = ["LazyPattern"]


class LazyPattern:
    __slots__ = ("_compiled", "_flags", "_source")

    def __init__(self, source: str, flags: int = 0) -> None:
        self._source = source
        self._flags = flags
        self._compiled: re.Pattern[str] | None = None

    def compiled(self) -> re.Pattern[str]:
        if self._compiled is None:
            self._compiled = re.compile(self._source, self._flags)
        return self._compiled

    def sub(self, replace: str | Callable[[re.Match[str]], str], text: str) -> str:
        return self.compiled().sub(replace, text)
