"""Deterministic context-focus compression for long dialogue transcripts.

Ported from `eling/src/retrieval/focus.rs`: long dialogue records (at or above
`min_dialogue_chars`) are split into an optional leading ISO date header and
speaker turns (English and Indonesian labels plus named dialogue lines). Every
non-assistant turn is kept verbatim, while assistant turns are scored by

    0.65 * direct_idf_cov
  + 0.20 * prev_user_idf_cov
  + 0.10 * proper_noun_cov
  + 0.15 * session_rank_prior

Only the highest-scoring assistant turns (up to `max_assistant_turns`, and
within `max_chars` when positive) are retained, rebuilt in original
chronological order. Short or non-dialogue texts are returned verbatim.

Zero LLM, zero network, zero optional dependencies.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from datetime import date, datetime
from typing import Literal

from ingatan.search import stem_en, stem_id
from ingatan.search.lexical import PROPER_NOUN_WEIGHT, _is_proper_noun_token
from ingatan.search.stopwords import STOPWORDS

__all__ = [
    "DEFAULT_MAX_ASSISTANT_TURNS",
    "DEFAULT_MIN_DIALOGUE_CHARS",
    "WEIGHT_DIRECT_IDF",
    "WEIGHT_PREV_USER_IDF",
    "WEIGHT_PROPER_NOUN",
    "WEIGHT_SESSION_RANK",
    "ContextFocusConfig",
    "ParsedTurn",
    "TurnRole",
    "compute_pool_idf",
    "focus_dialogue",
    "focus_dialogues",
    "format_turn",
    "idf_weighted_coverage",
    "parse_dialogue_turns",
    "split_leading_iso_header",
]

DEFAULT_MAX_ASSISTANT_TURNS = 8
DEFAULT_MIN_DIALOGUE_CHARS = 1_200

WEIGHT_DIRECT_IDF = 0.65
WEIGHT_PREV_USER_IDF = 0.20
WEIGHT_PROPER_NOUN = 0.10
WEIGHT_SESSION_RANK = 0.15

TurnRole = Literal["user", "assistant", "other"]

_TOKEN_RE = re.compile(r"[^\W]+", re.UNICODE)
_SPEAKER_LINE_RE = re.compile(r"^([A-Za-z][A-Za-z0-9 _-]{0,30}):(.*)$")

_USER_LABELS = frozenset({"user", "pengguna", "human"})
_ASSISTANT_LABELS = frozenset({"assistant", "asisten", "model", "ai"})
# Common prose / log prefixes that must not be mistaken for named speakers.
_NON_SPEAKER_LABELS = frozenset(
    {
        "answer",
        "aturan",
        "catatan",
        "cmd",
        "code",
        "command",
        "context",
        "contoh",
        "date",
        "debug",
        "error",
        "example",
        "file",
        "fixme",
        "footer",
        "hasil",
        "header",
        "http",
        "https",
        "important",
        "info",
        "input",
        "jawaban",
        "judul",
        "key",
        "kode",
        "konteks",
        "langkah",
        "note",
        "output",
        "path",
        "penting",
        "pertanyaan",
        "query",
        "question",
        "response",
        "result",
        "ringkasan",
        "rule",
        "status",
        "step",
        "subject",
        "subjek",
        "sumber",
        "summary",
        "table",
        "tanggal",
        "time",
        "tip",
        "title",
        "todo",
        "topic",
        "topik",
        "url",
        "value",
        "waktu",
        "warning",
    }
)


@dataclass(frozen=True)
class ParsedTurn:
    """One parsed turn inside a dialogue transcript."""

    role: TurnRole
    label: str
    body: str


@dataclass(frozen=True)
class ContextFocusConfig:
    """Configuration for deterministic dialogue compression."""

    enabled: bool = True
    max_assistant_turns: int = DEFAULT_MAX_ASSISTANT_TURNS
    max_chars: int = 0
    min_dialogue_chars: int = DEFAULT_MIN_DIALOGUE_CHARS


@dataclass
class _AssistantCandidate:
    record_idx: int
    turn_idx: int
    session_rank: int
    prev_user_turn_idx: int | None
    turn_tokens: set[str]
    rendered_chars: int
    score: float = 0.0


@dataclass(frozen=True)
class _ParsedRecord:
    header: str | None
    turns: tuple[ParsedTurn, ...] | None  # None means verbatim fallback


def _is_iso_date_or_timestamp(candidate: str) -> bool:
    if not candidate:
        return False
    norm = candidate[:-1] + "+00:00" if candidate.endswith(("Z", "z")) else candidate
    try:
        date.fromisoformat(candidate)
        return True
    except ValueError:
        pass
    try:
        datetime.fromisoformat(norm)
        return True
    except ValueError:
        return False


def split_leading_iso_header(text: str) -> tuple[str | None, str]:
    """Split a leading `[YYYY-MM-DD]` (or ISO-8601) header line from `text`."""
    if "\n" not in text:
        return None, text
    first_line, rest = text.split("\n", 1)
    trimmed = first_line.strip()
    if trimmed.startswith("[") and trimmed.endswith("]"):
        inner = trimmed[1:-1].strip()
        if _is_iso_date_or_timestamp(inner):
            return trimmed, rest.strip()
    return None, text


def _detect_turn_prefix(line: str) -> tuple[TurnRole, str, str] | None:
    stripped = line.lstrip()
    match = _SPEAKER_LINE_RE.match(stripped)
    if match is None:
        return None
    raw_label = match.group(1).strip()
    rest = match.group(2)
    # Reject URLs (`https://...`), paths, and multi-clause labels (>3 words).
    if rest.startswith("//") or not raw_label or len(raw_label.split()) > 3:
        return None
    key = raw_label.casefold()
    if key in _USER_LABELS:
        return "user", raw_label, rest
    if key in _ASSISTANT_LABELS:
        return "assistant", raw_label, rest
    if key in _NON_SPEAKER_LABELS:
        return None
    # Named dialogue speakers start with an uppercase letter and are not pure prose labels.
    if not raw_label[0].isupper():
        return None
    if rest and not rest[0].isspace():
        return None
    return "other", raw_label, rest


def parse_dialogue_turns(text: str) -> list[ParsedTurn]:
    """Parse `text` into dialogue turns; return `[]` if `text` is not a dialogue."""
    turns: list[ParsedTurn] = []
    for line in text.splitlines():
        trimmed = line.rstrip()
        detected = _detect_turn_prefix(trimmed)
        if detected is not None:
            role, label, rest = detected
            turns.append(ParsedTurn(role=role, label=label, body=rest.strip()))
        elif turns:
            prev = turns[-1]
            body = f"{prev.body}\n{trimmed}" if prev.body else trimmed
            turns[-1] = ParsedTurn(role=prev.role, label=prev.label, body=body)
        elif trimmed.strip():
            turns.append(ParsedTurn(role="other", label="", body=trimmed))

    turns = [t for t in turns if t.body.strip()]
    dialogue_count = sum(1 for t in turns if t.role in ("user", "assistant"))
    if dialogue_count >= 2:
        return turns
    named_labels = {t.label.casefold() for t in turns if t.label}
    if len(named_labels) >= 2 and len(turns) >= 2:
        return turns
    return []


def format_turn(turn: ParsedTurn) -> str:
    """Render one parsed turn back to its transcript line(s)."""
    body = turn.body.strip()
    if not turn.label:
        return body
    return f"{turn.label}: {body}"


def _clean_token(raw: str) -> str:
    return raw.strip("_").casefold()


def _content_tokens(text: str) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for raw in _TOKEN_RE.findall(text):
        low = _clean_token(raw)
        if len(low) >= 2 and low not in STOPWORDS and low not in seen:
            seen.add(low)
            out.append(low)
    return out


def _doc_token_set(text: str) -> set[str]:
    return {tok for raw in _TOKEN_RE.findall(text) if len(tok := _clean_token(raw)) >= 2}


def _proper_noun_tokens(text: str) -> set[str]:
    out: set[str] = set()
    for idx, raw in enumerate(text.split()):
        match = _TOKEN_RE.search(raw)
        if match is None:
            continue
        cleaned = match.group(0).strip("_")
        if len(cleaned) < 2:
            continue
        low = cleaned.casefold()
        if low in STOPWORDS:
            continue
        if _is_proper_noun_token(cleaned, idx):
            out.add(low)
    return out


def compute_pool_idf(
    query_tokens: Sequence[str],
    doc_token_sets: Sequence[AbstractSet[str]],
) -> dict[str, float]:
    """Smooth IDF over a candidate turn pool: `ln((N + 1) / (df + 1)) + 1`."""
    idf: dict[str, float] = {}
    if not query_tokens or not doc_token_sets:
        return idf
    n = float(len(doc_token_sets))
    for tok in query_tokens:
        df = float(sum(1 for s in doc_token_sets if tok in s))
        idf[tok] = math.log((n + 1.0) / (df + 1.0)) + 1.0
    return idf


def _has_stem_match(query_tok: str, doc_tokens: AbstractSet[str]) -> bool:
    if len(query_tok) < 4:
        return False
    for root in (*stem_id.candidates(query_tok), *stem_en.candidates(query_tok)):
        if root in doc_tokens:
            return True
        if len(root) >= 4 and any(
            dt.startswith(root) and len(dt) <= len(root) + 4 for dt in doc_tokens
        ):
            return True
    return False


def idf_weighted_coverage(
    query_tokens: Sequence[str],
    doc_tokens: AbstractSet[str],
    idf_map: Mapping[str, float],
    proper_nouns: AbstractSet[str],
) -> float:
    """Fraction of IDF-weighted query terms (proper nouns boosted) covered by `doc_tokens`."""
    if not query_tokens or not doc_tokens:
        return 0.0
    matched = 0.0
    total = 0.0
    for tok in query_tokens:
        base_w = idf_map.get(tok, 1.0)
        w = base_w * PROPER_NOUN_WEIGHT if tok in proper_nouns else base_w
        total += w
        if tok in doc_tokens or _has_stem_match(tok, doc_tokens):
            matched += w
    return 0.0 if total <= 1e-12 else matched / total


def _parse_records(texts: Sequence[str], min_dialogue_chars: int) -> list[_ParsedRecord]:
    records: list[_ParsedRecord] = []
    for raw in texts:
        trimmed = raw.strip()
        header, body = split_leading_iso_header(trimmed)
        turns = parse_dialogue_turns(body)
        has_assistant = any(t.role == "assistant" for t in turns)
        if not turns or not has_assistant or len(body) < min_dialogue_chars:
            records.append(_ParsedRecord(header=None, turns=None))
        else:
            records.append(_ParsedRecord(header=header, turns=tuple(turns)))
    return records


def _compute_session_ranks(count: int, scores: Sequence[float] | None) -> list[int]:
    if scores is None:
        return list(range(count))
    if len(scores) != count:
        raise ValueError(f"Expected {count} scores, got {len(scores)}.")
    order = sorted(range(count), key=lambda idx: (-scores[idx], idx))
    ranks = [0] * count
    for rank, idx in enumerate(order):
        ranks[idx] = rank
    return ranks


def _collect_candidates(
    records: Sequence[_ParsedRecord],
    session_ranks: Sequence[int],
) -> list[_AssistantCandidate]:
    candidates: list[_AssistantCandidate] = []
    for record_idx, record in enumerate(records):
        if record.turns is None:
            continue
        session_rank = session_ranks[record_idx]
        last_user_idx: int | None = None
        for turn_idx, turn in enumerate(record.turns):
            if turn.role == "user":
                last_user_idx = turn_idx
            elif turn.role == "other":
                last_user_idx = None
            else:
                rendered_chars = len(format_turn(turn)) + 1
                candidates.append(
                    _AssistantCandidate(
                        record_idx=record_idx,
                        turn_idx=turn_idx,
                        session_rank=session_rank,
                        prev_user_turn_idx=last_user_idx,
                        turn_tokens=_doc_token_set(turn.body),
                        rendered_chars=rendered_chars,
                    )
                )
    return candidates


def _score_candidates(
    query: str,
    records: Sequence[_ParsedRecord],
    candidates: list[_AssistantCandidate],
) -> None:
    q_tokens = _content_tokens(query)
    proper_nouns = _proper_noun_tokens(query)
    pool_sets = [c.turn_tokens for c in candidates]
    idf_map = compute_pool_idf(q_tokens, pool_sets)
    user_token_cache: dict[tuple[int, int], set[str]] = {}

    for cand in candidates:
        direct_cov = idf_weighted_coverage(q_tokens, cand.turn_tokens, idf_map, proper_nouns)
        if cand.prev_user_turn_idx is not None:
            key = (cand.record_idx, cand.prev_user_turn_idx)
            u_tokens = user_token_cache.get(key)
            if u_tokens is None:
                turns = records[cand.record_idx].turns
                u_tokens = (
                    _doc_token_set(turns[cand.prev_user_turn_idx].body)
                    if turns is not None
                    else set()
                )
                user_token_cache[key] = u_tokens
            prev_user_cov = idf_weighted_coverage(q_tokens, u_tokens, idf_map, proper_nouns)
        else:
            prev_user_cov = 0.0

        if proper_nouns:
            pn_hits = sum(1 for pn in proper_nouns if pn in cand.turn_tokens)
            pn_cov = pn_hits / float(len(proper_nouns))
        else:
            pn_cov = 0.0

        rank_prior = 1.0 / (float(cand.session_rank) + 1.0)
        cand.score = (
            WEIGHT_DIRECT_IDF * direct_cov
            + WEIGHT_PREV_USER_IDF * prev_user_cov
            + WEIGHT_PROPER_NOUN * pn_cov
            + WEIGHT_SESSION_RANK * rank_prior
        )


def _select_turns(
    sorted_candidates: Sequence[_AssistantCandidate],
    config: ContextFocusConfig,
    base_chars: int,
) -> set[tuple[int, int]]:
    selected: set[tuple[int, int]] = set()
    if config.max_assistant_turns == 0 and config.max_chars > 0:
        max_turns: int | None = None
    else:
        max_turns = max(0, config.max_assistant_turns)
    used_chars = base_chars

    for cand in sorted_candidates:
        if max_turns is not None and len(selected) >= max_turns:
            break
        if config.max_chars > 0 and used_chars + cand.rendered_chars > config.max_chars:
            continue
        selected.add((cand.record_idx, cand.turn_idx))
        used_chars += cand.rendered_chars
    return selected


def _rebuild_texts(
    originals: Sequence[str],
    records: Sequence[_ParsedRecord],
    selected: AbstractSet[tuple[int, int]],
    best_per_record: Mapping[int, int],
) -> list[str]:
    out: list[str] = []
    for record_idx, (orig, record) in enumerate(zip(originals, records, strict=True)):
        if record.turns is None:
            out.append(orig)
            continue
        lines: list[str] = []
        if record.header is not None:
            lines.append(record.header)
        kept_turns = 0
        for turn_idx, turn in enumerate(record.turns):
            if turn.role != "assistant" or (record_idx, turn_idx) in selected:
                lines.append(format_turn(turn))
                kept_turns += 1
        if kept_turns == 0:
            fallback_idx = best_per_record.get(record_idx, 0)
            if 0 <= fallback_idx < len(record.turns):
                lines.append(format_turn(record.turns[fallback_idx]))
        out.append("\n".join(lines))
    return out


def focus_dialogues(
    query: str,
    texts: Sequence[str],
    *,
    scores: Sequence[float] | None = None,
    config: ContextFocusConfig | None = None,
) -> list[str]:
    """Compress long dialogue transcripts across a ranked pool for `query`."""
    cfg = config if config is not None else ContextFocusConfig()
    if not cfg.enabled or not texts:
        return list(texts)

    session_ranks = _compute_session_ranks(len(texts), scores)
    records = _parse_records(texts, cfg.min_dialogue_chars)
    if not any(r.turns is not None for r in records):
        return list(texts)

    candidates = _collect_candidates(records, session_ranks)
    if not candidates:
        return list(texts)

    _score_candidates(query, records, candidates)
    candidates.sort(key=lambda c: (-c.score, c.session_rank, c.record_idx, c.turn_idx))

    best_per_record: dict[int, int] = {}
    for cand in candidates:
        best_per_record.setdefault(cand.record_idx, cand.turn_idx)

    if cfg.max_chars > 0:
        base_texts = _rebuild_texts(texts, records, frozenset(), best_per_record)
        base_chars = sum(len(t) for t in base_texts)
    else:
        base_chars = 0

    selected = _select_turns(candidates, cfg, base_chars)
    return _rebuild_texts(texts, records, selected, best_per_record)


def focus_dialogue(
    query: str,
    text: str,
    *,
    config: ContextFocusConfig | None = None,
    session_rank: int = 0,
) -> str:
    """Compress a single long dialogue transcript for `query`, or return verbatim."""
    cfg = config if config is not None else ContextFocusConfig()
    if not cfg.enabled or not text:
        return text
    records = _parse_records([text], cfg.min_dialogue_chars)
    if records[0].turns is None:
        return text
    candidates = _collect_candidates(records, [max(0, session_rank)])
    if not candidates:
        return text
    _score_candidates(query, records, candidates)
    candidates.sort(key=lambda c: (-c.score, c.session_rank, c.record_idx, c.turn_idx))
    best_per_record = {0: candidates[0].turn_idx}
    if cfg.max_chars > 0:
        base_chars = len(_rebuild_texts([text], records, frozenset(), best_per_record)[0])
    else:
        base_chars = 0
    selected = _select_turns(candidates, cfg, base_chars)
    return _rebuild_texts([text], records, selected, best_per_record)[0]
