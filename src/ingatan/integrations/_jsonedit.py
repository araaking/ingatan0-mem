"""Change a JSON text without touching the bytes around the change.

The files edited here belong to other programs. Writing them again from the parsed data
would respell every escape and number, reflow short lists, drop repeated keys, and fail on
a lone surrogate (`"\\ud83d"`, which JavaScript writes and UTF-8 cannot encode). So the text
is kept, and only the members that differ are written.
"""

from __future__ import annotations

import json
import re
from typing import Any

__all__ = ["edit_json"]

_SPACE = re.compile(r"[ \t\r\n]*")
_INDENT = re.compile(r"^([ \t]+)\S", re.MULTILINE)
_DECODER = json.JSONDecoder()


def edit_json(text: str, data: dict[str, Any]) -> str:
    """`text`, a JSON object, changed so that it parses to `data`."""
    old = json.loads(text)
    indent = _INDENT.search(text)
    editor = _Editor(
        text,
        unit=indent.group(1) if indent else "  ",
        newline="\r\n" if "\r\n" in text else "\n",
        # One line stays one line, except `{}`, which says nothing about a style.
        inline="\n" not in text.strip() and bool(old),
    )
    start = _skip(text, 0)
    edited = text[:start] + editor.value(start, old, data) + text[_end(text, start) :]
    if json.loads(edited) == data:
        return edited
    # Not expected. The content matters more than the layout.
    rendered = json.dumps(data, indent=editor.unit, ensure_ascii=False)
    return rendered.replace("\n", editor.newline) + editor.newline


def _skip(text: str, pos: int) -> int:
    match = _SPACE.match(text, pos)
    return match.end() if match else pos


def _end(text: str, start: int) -> int:
    return _DECODER.raw_decode(text, start)[1]


def _same(old: Any, new: Any) -> bool:
    """Equal as JSON: Python also calls `1`, `1.0` and `True` equal."""
    return json.dumps(old, sort_keys=True) == json.dumps(new, sort_keys=True)


class _Editor:
    def __init__(self, text: str, *, unit: str, newline: str, inline: bool) -> None:
        self.text = text
        self.unit = unit
        self.newline = newline
        self.inline = inline

    def value(self, start: int, old: Any, new: Any) -> str:
        """The text of the value at `start`, which holds `old`, once it holds `new`."""
        end = _end(self.text, start)
        if _same(old, new):
            return self.text[start:end]
        if isinstance(old, dict) and isinstance(new, dict):
            return self._container(start, end, new)  # pyright: ignore[reportUnknownArgumentType]
        if isinstance(old, list) and isinstance(new, list) and len(old) <= len(new):  # pyright: ignore[reportUnknownArgumentType]
            return self._container(start, end, dict(enumerate(new)))  # pyright: ignore[reportUnknownArgumentType,reportUnknownVariableType]
        return self._render(new, self._line_indent(start))

    def _container(self, start: int, end: int, new: dict[Any, Any]) -> str:
        """An object, or a list seen as `{index: item}`: kept, changed, dropped, added items."""
        text = self.text
        is_list = text[start] == "["
        # (key, where the item starts, where its value starts, where that ends)
        spans: list[tuple[Any, int, int, int]] = []
        pos = _skip(text, start + 1)
        while text[pos] not in "]}":
            item: int = pos
            key: Any = len(spans)
            if not is_list:
                key, after = _DECODER.raw_decode(text, pos)
                pos = _skip(text, _skip(text, after) + 1)
            stop = _end(text, pos)
            spans.append((key, item, pos, stop))
            pos = _skip(text, stop)
            if text[pos] == ",":
                pos = _skip(text, pos + 1)

        # Of a key that is there twice the last one counts, so that is the one to change.
        last = {key: index for index, (key, *_) in enumerate(spans)}
        kept = [span for span in spans if span[0] in new]
        pieces: list[str] = []
        for index, (key, item, at, stop) in enumerate(spans):
            if key not in new:
                continue
            lead = ""
            if pieces:
                lead = text[spans[index - 1][3] : item]
            body = text[at:stop]
            if index == last[key]:
                body = self.value(at, _DECODER.raw_decode(text, at)[0], new[key])
            pieces.append(lead + text[item:at] + body)

        # New items line up with the last one there is, or go one level into the container.
        base = self._line_indent(start)
        on_lines = not self.inline
        inner = base + self.unit
        if kept:
            starts = [start + 1, *(span[3] for span in spans)]
            gaps = [text[a : span[1]] for a, span in zip(starts, spans, strict=False)]
            lines = [gap for gap in gaps if "\n" in gap]
            on_lines = bool(lines)
            if lines:
                inner = lines[-1].rsplit("\n", 1)[1]
        separator = self.newline + inner if on_lines else ("" if not kept else " ")
        added: list[str] = []
        for key, item in new.items():
            if key in last:
                continue
            name = "" if is_list else json.dumps(key, ensure_ascii=False) + ": "
            added.append(name + self._render(item, inner, on_lines=on_lines))
        glue = "," + (self.newline + inner if on_lines else " ")
        head = text[start + 1 : spans[0][1]] if kept else ""
        tail = text[spans[-1][3] : end - 1] if spans else ""
        body = head + "".join(pieces)
        if added:
            body += ("," if kept else "") + separator + glue.join(added)
            if not kept:
                tail = self.newline + base if on_lines else ""
        elif not kept:
            tail = ""
        return text[start] + body + tail + text[end - 1]

    def _render(self, value: Any, indent: str, *, on_lines: bool | None = None) -> str:
        if on_lines is None:
            on_lines = not self.inline
        if not on_lines:
            return json.dumps(value, ensure_ascii=False)
        rendered = json.dumps(value, indent=self.unit, ensure_ascii=False)
        return rendered.replace("\n", self.newline + indent)

    def _line_indent(self, pos: int) -> str:
        """The spaces at the start of the line `pos` is on."""
        line = self.text.rfind("\n", 0, pos) + 1
        return self.text[line : _skip_blanks(self.text, line, pos)]


def _skip_blanks(text: str, start: int, stop: int) -> int:
    while start < stop and text[start] in " \t":
        start += 1
    return start
