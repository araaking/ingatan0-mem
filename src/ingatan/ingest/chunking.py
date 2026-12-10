"""Dialogue-aware Markdown section chunking and date-token indexing for `ingest`."""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from datetime import date, timedelta
from itertools import pairwise

from ingatan import timeutil
from ingatan.search.dates import extract_fact_dates

__all__ = [
    "CHUNK_OVERLAP_CHARS",
    "MAX_CHUNK_CHARS",
    "TARGET_CHUNK_CHARS",
    "USER_DIGEST_RATIO_THRESHOLD",
    "NoteChunk",
    "chunk_section",
    "extract_note_date_tokens",
]

MAX_CHUNK_CHARS = 1350
TARGET_CHUNK_CHARS = 1100
CHUNK_OVERLAP_CHARS = 150
USER_DIGEST_RATIO_THRESHOLD = 0.65
_CONTEXT_USER_SNIPPET_CHARS = 240

_USER_ROLES = frozenset({"user", "human", "pengguna"})
_ASSISTANT_ROLES = frozenset({"assistant", "ai", "asisten", "model"})

_TURN_PREFIX_RE = re.compile(
    r"^(?:#{1,6}[ \t]+)?(?:\*{0,2})"
    r"(user|human|pengguna|assistant|ai|asisten|model)"
    r"(?:\*{0,2})\s*:\s*(.*)$",
    re.IGNORECASE,
)
_TURN_HEADER_RE = re.compile(
    r"^(?:#{1,6}[ \t]+)(?:\*{0,2})"
    r"(user|human|pengguna|assistant|ai|asisten|model)"
    r"(?:\*{0,2})\s*$",
    re.IGNORECASE,
)
# A line holding only a bracketed date or date-time, e.g. `[2026-05-02 09:15]`. It is the header
# of the turn that follows it, so it travels with that turn instead of the previous one.
_TIMESTAMP_LINE_RE = re.compile(
    r"^\[\s*(\d{4}-\d{2}-\d{2})"
    r"(?:[T ]\d{2}:\d{2}(?::\d{2}(?:[.,]\d+)?)?"
    r"\s*(?:Z|UTC|WIB|WITA|WIT|[+-]\d{2}(?::?\d{2})?)?)?\s*\]$"
)

_MONTH_NAMES: dict[int, tuple[str, ...]] = {
    1: ("January", "Jan", "Januari"),
    2: ("February", "Feb", "Februari"),
    3: ("March", "Mar", "Maret"),
    4: ("April", "Apr"),
    5: ("May", "Mei"),
    6: ("June", "Jun", "Juni"),
    7: ("July", "Jul", "Juli"),
    8: ("August", "Aug", "Agustus", "Agu"),
    9: ("September", "Sep", "Sept"),
    10: ("October", "Oct", "Oktober", "Okt"),
    11: ("November", "Nov"),
    12: ("December", "Dec", "Desember", "Des"),
}

_WEEKDAY_NAMES: dict[int, tuple[str, str]] = {
    0: ("Monday", "Senin"),
    1: ("Tuesday", "Selasa"),
    2: ("Wednesday", "Rabu"),
    3: ("Thursday", "Kamis"),
    4: ("Friday", "Jumat"),
    5: ("Saturday", "Sabtu"),
    6: ("Sunday", "Minggu"),
}


@dataclass(frozen=True)
class NoteChunk:
    """One indexed Markdown chunk (either a regular section/part or a user-turn digest)."""

    heading: str
    text: str
    is_user_chunk: bool = False
    fts_date_tokens: str = ""


@dataclass(frozen=True)
class _Turn:
    role: str  # "user" | "assistant" | "preamble"
    label: str  # the speaker label exactly as written, e.g. "User:" or "## Model"
    body: str
    header: bool = False  # label sat on its own line (`## User`) with the body below it
    prefix: str = ""  # a `[YYYY-MM-DD HH:MM]` line that sat right above the label, verbatim

    def render(self) -> str:
        if self.role == "preamble":
            return self.body
        if not self.body:
            text = self.label
        elif self.header:
            text = f"{self.label}\n{self.body}"
        else:
            text = f"{self.label} {self.body}"
        return f"{self.prefix}\n{text}" if self.prefix else text


def _is_timestamp_line(stripped: str) -> bool:
    """True for a line that is only `[date]` or `[date time[ zone]]` with a real calendar date."""
    m = _TIMESTAMP_LINE_RE.match(stripped)
    if not m:
        return False
    try:
        date.fromisoformat(m.group(1))
    except ValueError:
        return False
    return True


def extract_note_date_tokens(heading: str, text: str) -> str:
    """Extract normalized EN + ID date, month, and weekday tokens for `notes_fts` indexing."""
    sample = f"{heading}\n{text}".strip()
    if not sample:
        return ""
    ranges = extract_fact_dates(
        sample,
        reference=timeutil.now(),
        tz=timeutil.resolve_timezone(""),
    )
    if not ranges:
        return ""

    tokens: list[str] = []
    seen: set[str] = set()

    def _add(tok: str) -> None:
        key = tok.casefold()
        if tok and key not in seen:
            seen.add(key)
            tokens.append(tok)

    for d_start, d_end in ranges:
        try:
            start_dt = date.fromisoformat(d_start)
            end_dt = date.fromisoformat(d_end)
        except ValueError:
            continue
        _add(d_start)
        _add(str(start_dt.year))
        if d_end != d_start:
            _add(d_end)
            _add(str(end_dt.year))
        if d_start == d_end:
            for name in _MONTH_NAMES.get(start_dt.month, ()):
                _add(name)
            _add(str(start_dt.day))
            for wd in _WEEKDAY_NAMES.get(start_dt.weekday(), ()):
                _add(wd)
        else:
            # Bounded month walk for spans so broad ranges do not pollute weekday matches.
            cursor = date(start_dt.year, start_dt.month, 1)
            limit_end = date(end_dt.year, end_dt.month, 1)
            months_seen = 0
            while cursor <= limit_end and months_seen < 12:
                for name in _MONTH_NAMES.get(cursor.month, ()):
                    _add(name)
                if cursor.month == 12:
                    cursor = date(cursor.year + 1, 1, 1)
                else:
                    cursor = date(cursor.year, cursor.month + 1, 1)
                months_seen += 1
            if (end_dt - start_dt).days <= 6:
                day_cur = start_dt
                while day_cur <= end_dt:
                    for wd in _WEEKDAY_NAMES.get(day_cur.weekday(), ()):
                        _add(wd)
                    day_cur += timedelta(days=1)

    return " ".join(tokens)


def _split_dialogue_turns(text: str) -> list[_Turn] | None:
    """Parse speaker turns when `text` represents a multi-turn conversation transcript."""
    lines = text.splitlines()
    raw_turns: list[tuple[str, str, bool, list[str], str]] = []
    preamble: list[str] = []
    # A timestamp line (and any blank lines after it) waits here until the next line shows
    # whether it heads a turn (it moves onto that turn) or is ordinary text (it stays put).
    pending: list[str] = []

    def _flush_pending() -> None:
        if pending:
            (raw_turns[-1][3] if raw_turns else preamble).extend(pending)
            pending.clear()

    for line in lines:
        stripped = line.strip()
        if _is_timestamp_line(stripped):
            _flush_pending()
            pending.append(line)
            continue
        if pending and not stripped:
            pending.append(line)
            continue
        m_prefix = _TURN_PREFIX_RE.match(stripped)
        m_header = None if m_prefix else _TURN_HEADER_RE.match(stripped)
        match = m_prefix or m_header
        if match:
            low = match.group(1).casefold()
            role = "user" if low in _USER_ROLES else "assistant"
            stamp = pending[0].strip() if pending else ""
            pending.clear()
            # Keep the label as written so that re-rendering never rewrites stored text.
            if m_prefix:
                label = stripped[: m_prefix.start(2)].rstrip()
                first_line = m_prefix.group(2).strip()
                raw_turns.append((role, label, False, [first_line] if first_line else [], stamp))
            else:
                raw_turns.append((role, stripped, True, [], stamp))
        else:
            _flush_pending()
            (raw_turns[-1][3] if raw_turns else preamble).append(line)
    _flush_pending()

    # Guard against non-dialogue technical lists (e.g. `Model: v2` + `User: admin`): a
    # transcript starts with a user turn and has a user turn answered by an assistant turn.
    roles = [t[0] for t in raw_turns]
    answered = any(a == "user" and b == "assistant" for a, b in pairwise(roles))
    if len(raw_turns) < 2 or roles[0] != "user" or not answered:
        return None

    turns: list[_Turn] = []
    pre_text = "\n".join(preamble).strip()
    if pre_text:
        turns.append(_Turn("preamble", "", pre_text))
    carry = ""  # a timestamp whose turn had no body moves on to the next kept turn
    for role, label, header, body_lines, stamp in raw_turns:
        body = "\n".join(body_lines).strip()
        stamp = f"{carry}\n{stamp}".strip() if carry else stamp
        if body:
            turns.append(_Turn(role, label, body, header, stamp))
            carry = ""
        else:
            carry = stamp
    if carry and turns:
        last = turns[-1]
        turns[-1] = replace(last, body=f"{last.body}\n{carry}")
    if sum(1 for t in turns if t.role != "preamble") < 2:
        return None
    return turns


def _split_long_block(block: str, max_chars: int = TARGET_CHUNK_CHARS) -> list[str]:
    """Split one oversized block along line or word boundaries cleanly."""
    if len(block) <= max_chars:
        return [block]
    parts: list[str] = []
    current: list[str] = []
    cur_len = 0

    for line in block.splitlines():
        line_len = len(line)
        if line_len > max_chars:
            # Flush what came before, then break the very long line at whitespace boundaries.
            if current:
                parts.append("\n".join(current).strip())
                current = []
                cur_len = 0
            words = line.split()
            chunk_words: list[str] = []
            w_len = 0
            for word in words:
                add = len(word) + (1 if chunk_words else 0)
                if chunk_words and w_len + add > max_chars:
                    parts.append(" ".join(chunk_words))
                    chunk_words = [word]
                    w_len = len(word)
                else:
                    chunk_words.append(word)
                    w_len += add
            if chunk_words:
                parts.append(" ".join(chunk_words))
            continue

        add = line_len + (1 if current else 0)
        if current and cur_len + add > max_chars:
            parts.append("\n".join(current).strip())
            current = [line]
            cur_len = line_len
        else:
            current.append(line)
            cur_len += add

    if current:
        tail = "\n".join(current).strip()
        if tail:
            parts.append(tail)
    return [p for p in parts if p]


def _split_prose_text(text: str) -> list[str]:
    """Split prose > MAX_CHUNK_CHARS along paragraph boundaries with small overlap."""
    stripped = text.strip()
    if len(stripped) <= MAX_CHUNK_CHARS:
        return [stripped] if stripped else []

    raw_paras = [p.strip() for p in re.split(r"\n\s*\n", stripped) if p.strip()]
    units: list[str] = []
    for para in raw_paras:
        units.extend(_split_long_block(para, TARGET_CHUNK_CHARS))

    chunks: list[str] = []
    buf: list[str] = []
    buf_len = 0
    for unit in units:
        add = len(unit) + (2 if buf else 0)
        if buf and buf_len + add > MAX_CHUNK_CHARS:
            chunk_text = "\n\n".join(buf)
            chunks.append(chunk_text)
            tail = buf[-1]
            overlap = (
                tail if len(tail) <= CHUNK_OVERLAP_CHARS else tail[-CHUNK_OVERLAP_CHARS:].lstrip()
            )
            if overlap and len(overlap) + 2 + len(unit) <= MAX_CHUNK_CHARS:
                buf = [overlap, unit]
                buf_len = len(overlap) + 2 + len(unit)
            else:
                buf = [unit]
                buf_len = len(unit)
        else:
            buf.append(unit)
            buf_len += add
    if buf:
        chunks.append("\n\n".join(buf))
    return chunks


def _truncate_context(text: str, limit: int = _CONTEXT_USER_SNIPPET_CHARS) -> str:
    compact = " ".join(text.split())
    if len(compact) <= limit:
        return compact
    return compact[: limit - 3].rstrip() + "..."


def _chunk_dialogue(heading: str, text: str, turns: list[_Turn]) -> list[NoteChunk]:
    """Chunk dialogue turns with `User (context):` carryover plus optional user digest chunk."""
    main_texts: list[str] = []
    if len(text.strip()) <= MAX_CHUNK_CHARS:
        main_texts = [text.strip()]
    else:
        groups: list[list[_Turn]] = []
        current: list[_Turn] = []
        cur_len = 0
        for turn in turns:
            rendered = turn.render()
            add = len(rendered) + (2 if current else 0)
            if current and cur_len + add > TARGET_CHUNK_CHARS:
                groups.append(current)
                current = [turn]
                cur_len = len(rendered)
            else:
                current.append(turn)
                cur_len += add
        if current:
            groups.append(current)

        last_user: str | None = None
        for idx, grp in enumerate(groups):
            lines: list[str] = []
            if idx > 0 and grp[0].role == "assistant" and last_user:
                lines.append(f"User (context): {_truncate_context(last_user)}")
            for turn in grp:
                rendered = turn.render()
                if len(rendered) > MAX_CHUNK_CHARS:
                    lines.extend(_split_long_block(rendered, TARGET_CHUNK_CHARS))
                else:
                    lines.append(rendered)
                if turn.role == "user":
                    last_user = turn.body
            combined = "\n".join(lines).strip()
            if len(combined) > MAX_CHUNK_CHARS:
                main_texts.extend(_split_prose_text(combined))
            elif combined:
                main_texts.append(combined)

    total_main = len(main_texts)
    out: list[NoteChunk] = []
    for idx, chunk_text in enumerate(main_texts, start=1):
        chunk_heading = heading if total_main == 1 else f"{heading} (part {idx}/{total_main})"
        out.append(
            NoteChunk(
                heading=chunk_heading,
                text=chunk_text,
                is_user_chunk=False,
                fts_date_tokens=extract_note_date_tokens(chunk_heading, chunk_text),
            )
        )

    user_turns = [t for t in turns if t.role == "user"]
    user_chars = sum(len(t.body) for t in user_turns)
    total_chars = sum(len(t.body) for t in turns)
    if (
        len(user_turns) >= 1
        and user_chars > 0
        and total_chars > 0
        and (user_chars / total_chars) < USER_DIGEST_RATIO_THRESHOLD
    ):
        digest_body = "\n\n".join(t.render() for t in user_turns)
        digest_parts = _split_prose_text(digest_body)
        total_u = len(digest_parts)
        for idx, part in enumerate(digest_parts, start=1):
            u_heading = (
                f"{heading} (User focus)"
                if total_u == 1
                else f"{heading} (User focus {idx}/{total_u})"
            )
            out.append(
                NoteChunk(
                    heading=u_heading,
                    text=part,
                    is_user_chunk=True,
                    fts_date_tokens=extract_note_date_tokens(u_heading, part),
                )
            )
    return out


def chunk_section(heading: str, text: str) -> list[NoteChunk]:
    """Split a redacted Markdown section into indexed chunks.

    Short prose sections keep their exact `(heading, text)` unchanged; multi-turn
    dialogues and oversized sections split along speaker or paragraph boundaries and
    enrich date tokens for FTS matching.
    """
    cleaned = text.strip()
    if not cleaned:
        return []
    turns = _split_dialogue_turns(cleaned)
    if turns is not None:
        return _chunk_dialogue(heading, cleaned, turns)

    parts = _split_prose_text(cleaned)
    total = len(parts)
    out: list[NoteChunk] = []
    for idx, part in enumerate(parts, start=1):
        chunk_heading = heading if total == 1 else f"{heading} (part {idx}/{total})"
        out.append(
            NoteChunk(
                heading=chunk_heading,
                text=part,
                is_user_chunk=False,
                fts_date_tokens=extract_note_date_tokens(chunk_heading, part),
            )
        )
    return out
