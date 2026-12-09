"""Rule-based multi-facet query decomposition (English & Indonesian, zero LLM)."""

from __future__ import annotations

import re

from ingatan.search.stopwords import STOPWORDS, extract_identifier_phrases

__all__ = ["MAX_FACETS", "extract_query_facets"]

MAX_FACETS = 4

_WORD_RE = re.compile(r"[^\W_]+", re.UNICODE)
_QUOTED_RE = re.compile(r'"([^"]{2,120})"|\'([^\']{2,120})\'')
_SPACE_RE = re.compile(r"\s+")

_LEADING_BOILERPLATE_RE = re.compile(
    r"^(?:"
    r"what\s+(?:is|was|are|were|happened\s+(?:with|to))|"
    r"which\s+(?:is|was|came\s+first|happened\s+first)|"
    r"compare(?:\s+the)?|difference\s+between|tell\s+me\s+about|between|"
    r"apa(?:\s+kah)?|apakah|bagaimana|mana\s+yang(?:\s+lebih\s+dulu|\s+lebih\s+duluan)?|"
    r"lebih\s+(?:dulu|duluan)\s+mana|bandingkan|perbedaan\s+antara|antara|tentang"
    r")\b[:\s-]*",
    re.IGNORECASE,
)
_TRAILING_SEPARATORS = " \t\r\n?.,;:!"
# Applied to text whose whitespace is already collapsed and whose trailing separators are
# already stripped, so each start position is O(1) and the scan is linear.
_TRAILING_PHRASE_RE = re.compile(
    r"(?<=[ ?.,;:!])(?:came first|happened first|yang lebih (?:dulu|duluan)|first)$",
    re.IGNORECASE,
)

# High-precision comparison frames (`between X and Y`, `antara X dan Y`, `bandingkan X dan Y`).
_BETWEEN_AND_RE = re.compile(
    r"\b(?:between|antara|compare(?:\s+the)?|bandingkan|perbedaan(?:\s+antara)?|difference\s+between)"
    r"\s+(.+?)\s+(?:and|dan|dengan|atau|or|vs\.?|versus|dibanding(?:kan)?(?:\s+dengan)?)\s+(.+?)(?:[?.,;!]|$)",
    re.IGNORECASE,
)
_VERSUS_SPLIT_RE = re.compile(
    r"\s+(?:vs\.?|versus|compared\s+to|compared\s+with|dibanding(?:kan)?(?:\s+dengan)?)\s+",
    re.IGNORECASE,
)
_ORDERING_SPLIT_RE = re.compile(
    r"\b(?:came\s+first|happened\s+first|lebih\s+(?:dulu|duluan)\s+mana|mana\s+yang\s+(?:lebih\s+)?(?:dulu|duluan)|before\s+or\s+after|sebelum\s+atau\s+sesudah)\b",
    re.IGNORECASE,
)
_CLAUSE_SEP_RE = re.compile(
    r"\s*(?:;|,(?:\s*(?:and|dan|or|atau)\s+)?|\s+(?:and|dan|or|atau)\s+)\s*", re.IGNORECASE
)


def _strip_trailing_boilerplate(text: str) -> str:
    text = text.rstrip(_TRAILING_SEPARATORS)
    match = _TRAILING_PHRASE_RE.search(text)
    if match:
        text = text[: match.start()].rstrip(_TRAILING_SEPARATORS)
    return text


def _clean_fragment(raw: str) -> str:
    text = _SPACE_RE.sub(" ", raw).strip(" \"'()[]{}")
    for _ in range(3):
        prev = text
        text = _LEADING_BOILERPLATE_RE.sub("", text).strip()
        text = _strip_trailing_boilerplate(text).strip()
        if text == prev:
            break
    return _SPACE_RE.sub(" ", text).strip()


def _topic_tokens(fragment: str) -> list[str]:
    return [tok for tok in _WORD_RE.findall(fragment) if tok.casefold() not in STOPWORDS]


def _is_meaningful_facet(fragment: str, *, allow_single_entity: bool = False) -> bool:
    if not fragment:
        return False
    tokens = _topic_tokens(fragment)
    if len(tokens) >= 2:
        return True
    if not tokens:
        return False
    if extract_identifier_phrases(fragment):
        return True
    tok = tokens[0]
    if allow_single_entity and len(tok) >= 2:
        return tok[0].isupper() or tok.isupper() or any(ch.isdigit() for ch in tok)
    return False


def _dedupe_facets(candidates: list[str], whole_query: str) -> list[str]:
    whole_cf = _SPACE_RE.sub(" ", whole_query).strip().casefold()
    out: list[str] = []
    seen: set[str] = set()
    for cand in candidates:
        cf = cand.casefold()
        if not cand or cf == whole_cf or cf in seen:
            continue
        seen.add(cf)
        out.append(cand)
        if len(out) >= MAX_FACETS:
            break
    return out if len(out) >= 2 else []


def extract_query_facets(query: str) -> list[str]:
    """Split comparative, conjunctive, or multi-entity queries into distinct topic facets.

    Returns an empty list for ordinary single-intent queries so single-topic noise
    gates and precision never degrade.
    """
    text = _SPACE_RE.sub(" ", query or "").strip()
    if len(text) < 5:
        return []

    # 1. Explicit comparison or `between X and Y` / `antara X dan Y` patterns.
    m_between = _BETWEEN_AND_RE.search(text)
    if m_between:
        left_raw, right_raw = m_between.group(1), m_between.group(2)
        left_parts = [_clean_fragment(p) for p in re.split(r"\s*,\s*", left_raw)]
        right = _clean_fragment(right_raw)
        candidates = [*left_parts, right]
        if all(_is_meaningful_facet(c, allow_single_entity=True) for c in candidates if c):
            facets = _dedupe_facets([c for c in candidates if c], text)
            if facets:
                return facets

    # 2. Explicit `vs` / `versus` / `compared to` / `dibanding` comparisons.
    raw_parts = _VERSUS_SPLIT_RE.split(text)
    vs_parts = [_clean_fragment(p) for p in raw_parts] if len(raw_parts) >= 2 else []
    if len(vs_parts) >= 2 and all(
        _is_meaningful_facet(p, allow_single_entity=True) for p in vs_parts
    ):
        facets = _dedupe_facets(vs_parts, text)
        if facets:
            return facets

    # 3. Multiple distinct quoted phrases inside a comparison/multi-part query.
    quoted = [m.group(1) or m.group(2) for m in _QUOTED_RE.finditer(text)]
    if len(quoted) >= 2:
        cleaned_q = [_clean_fragment(q) for q in quoted]
        if all(_is_meaningful_facet(q, allow_single_entity=True) for q in cleaned_q):
            facets = _dedupe_facets(cleaned_q, text)
            if facets:
                return facets

    # 4. Ordering questions (`which came first ...`, `mana yang lebih dulu ...`).
    is_ordering = bool(_ORDERING_SPLIT_RE.search(text))
    # 5. Comma/semicolon multi-clause enumerations (or `or`/`atau` inside ordering prompts).
    has_list_sep = ("," in text or ";" in text) or is_ordering
    if has_list_sep:
        clauses = [_clean_fragment(part) for part in _CLAUSE_SEP_RE.split(text)]
        valid = [c for c in clauses if _is_meaningful_facet(c, allow_single_entity=is_ordering)]
        if len(valid) >= 2:
            facets = _dedupe_facets(valid, text)
            if facets:
                return facets

    return []
