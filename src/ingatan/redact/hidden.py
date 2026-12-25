"""Remove characters a reader cannot see: they split a secret, or carry text of their own.

A zero-width space inside `ghp_...` hides the key from every pattern. The tag characters
U+E0000 to U+E007F mirror ASCII without being drawn at all, so a sentence written in them is
read by a model and not by the person who reviews the fact. Text stays as it is where such
characters do something: joiners in emoji and in Persian or Indic words, marks in mixed
Arabic or Hebrew text, one variation selector after a character, and the three flags that
are built from tag characters.
"""

from __future__ import annotations

import re
from collections.abc import Callable

__all__ = ["show_hidden", "strip_hidden"]

_FLAGS = "|".join(
    "\U0001f3f4" + "".join(chr(0xE0000 + ord(c)) for c in name) + "\U000e007f"
    for name in ("gbeng", "gbsct", "gbwls")
)
# Never drawn, and with no use in stored text: soft hyphen, combining grapheme joiner,
# Mongolian vowel separator, zero-width space, word joiner, invisible operators, the
# deprecated format characters and the byte order mark.
_ALWAYS = "\u00ad\u034f\u180e\u200b\u2060-\u2064\u206a-\u206f\ufeff"
_HIDDEN = re.compile(
    rf"(?P<flag>{_FLAGS})"
    rf"|[{_ALWAYS}\U000e0000-\U000e007f]+"
    # Joiners and direction marks between two ASCII characters do nothing but hide there.
    r"|(?<=[\x21-\x7e])[\u200c-\u200f\u061c]+(?=[\x21-\x7e])"
    # A selector changes the one character before it: none after a letter, never a run.
    r"|(?<=[A-Za-z])[\ufe00-\ufe0f\U000e0100-\U000e01ef]+"
    r"|(?<=[\ufe00-\ufe0f\U000e0100-\U000e01ef])[\ufe00-\ufe0f\U000e0100-\U000e01ef]+"
)


def strip_hidden(text: str) -> str:
    """`text` without the characters described above. Visible text never changes."""
    if text.isascii():
        return text
    return _HIDDEN.sub(lambda m: m.group("flag") or "", text)


def show_hidden(text: str, escape: Callable[[str], str]) -> str:
    """`text` with the characters that `strip_hidden` removes written with `escape` instead."""
    if text.isascii():
        return text
    return _HIDDEN.sub(lambda m: m.group("flag") or "".join(map(escape, m.group())), text)
