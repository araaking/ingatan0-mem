"""Entity name drift detection (F10).

Suggests an existing entity spelling when a new entity looks like one already in use
(exact normalized match after stripping honorifics/punctuation first; trigram Jaccard
fallback only for long, high-variety names). Never rewrites automatically.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence

from ingatan.scope import Context
from ingatan.search.aliases import list_aliases

__all__ = [
    "ENTITY_DRIFT_JACCARD",
    "ENTITY_FUZZY_MIN_LEN",
    "ENTITY_FUZZY_MIN_UNIQUE",
    "MAX_CANDIDATE_ENTITIES",
    "find_entity_drift_hints",
    "normalize_entity",
]

# Lexical trigram Jaccard cut-off for entity name drift hints (F10). This is a pure string
# measure, not a vector cosine similarity: two long names with >= 0.85 character trigram
# overlap differ by at most a minor typo or suffix.
ENTITY_DRIFT_JACCARD = 0.85
ENTITY_FUZZY_MIN_LEN = 6
ENTITY_FUZZY_MIN_UNIQUE = 4
MAX_CANDIDATE_ENTITIES = 500

_HONORIFICS = frozenset({"pak", "bu", "bapak", "ibu", "mr", "mrs", "ms", "dr", "prof"})
_NON_ALNUM = re.compile(r"[^\w]+", re.UNICODE)


def normalize_entity(name: str) -> str:
    """Lowercase, fold punctuation/spacing, and strip Indonesian/English honorifics."""
    tokens = [t for t in _NON_ALNUM.split(name.casefold().replace("_", " ")) if t]
    stripped = [t for t in tokens if t not in _HONORIFICS]
    return " ".join(stripped) if stripped else " ".join(tokens)


def _trigrams(text: str) -> set[str]:
    padded = f" {text} "
    return {padded[i : i + 3] for i in range(max(0, len(padded) - 2))}


def _can_fuzzy_match(norm: str) -> bool:
    compact = norm.replace(" ", "")
    return len(compact) >= ENTITY_FUZZY_MIN_LEN and len(set(compact)) >= ENTITY_FUZZY_MIN_UNIQUE


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    union = len(a | b)
    return len(a & b) / union if union else 0.0


def _alias_pairs(ctx: Context) -> set[tuple[str, str]]:
    """Every `(term, canonical)` pair registered in the business glossary (both directions)."""
    pairs: set[tuple[str, str]] = set()
    for term, canonical in list_aliases(ctx):
        t = term.casefold().strip()
        c = canonical.casefold().strip()
        if t and c:
            pairs.add((t, c))
            pairs.add((c, t))
    return pairs


def find_entity_drift_hints(
    ctx: Context,
    new_entities: Sequence[str],
    counts: Mapping[str, tuple[str, int]],
) -> list[str]:
    """Return one-line drift hints for any entity in `new_entities` resembling an existing one.

    `counts` maps `casefold_name -> (display_spelling, fact_count)` from `search.entity_counts`.
    At most the top `MAX_CANDIDATE_ENTITIES` existing entities by count are examined, so the
    cost stays flat as a store grows.
    """
    if not new_entities or not counts:
        return []

    top_items = sorted(counts.items(), key=lambda kv: (-kv[1][1], kv[0]))[:MAX_CANDIDATE_ENTITIES]
    # Precompute normalized lookup and fuzzy pool once per call.
    by_norm: dict[str, tuple[str, int]] = {}
    fuzzy_pool: list[tuple[str, str, int, set[str]]] = []
    for _cf, (display, freq) in top_items:
        norm = normalize_entity(display)
        if not norm:
            continue
        prev = by_norm.get(norm)
        if prev is None or freq > prev[1]:
            by_norm[norm] = (display, freq)
        if _can_fuzzy_match(norm):
            fuzzy_pool.append((norm, display, freq, _trigrams(norm)))

    aliases = _alias_pairs(ctx)
    hints: list[str] = []
    seen_targets: set[tuple[str, str]] = set()

    for raw in new_entities:
        ent = raw.strip()
        if not ent:
            continue
        cf = ent.casefold()
        if cf in counts:
            continue  # exact case-insensitive spelling already in use
        norm = normalize_entity(ent)
        if not norm:
            continue

        match: tuple[str, int] | None = None
        # 1. Exact normalized match (catches honorific/punctuation/spacing drift).
        exact = by_norm.get(norm)
        if exact is not None:
            match = exact
        # 2. Fuzzy trigram Jaccard match for long, varied names only.
        elif _can_fuzzy_match(norm) and fuzzy_pool:
            ent_tri = _trigrams(norm)
            best_score = 0.0
            best_cand: tuple[str, int] | None = None
            for cand_norm, display, freq, cand_tri in fuzzy_pool:
                if cand_norm == norm:
                    continue
                score = _jaccard(ent_tri, cand_tri)
                if score >= ENTITY_DRIFT_JACCARD and (
                    score > best_score
                    or (score == best_score and best_cand and freq > best_cand[1])
                ):
                    best_score = score
                    best_cand = (display, freq)
            match = best_cand

        if match is None:
            continue
        display, freq = match
        # Suppress hint when an alias already links these two spellings.
        if (cf, display.casefold()) in aliases or (norm, normalize_entity(display)) in aliases:
            continue
        key = (cf, display.casefold())
        if key in seen_targets:
            continue
        seen_targets.add(key)
        noun = "fact uses" if freq == 1 else "facts use"
        hints.append(
            f"entity '{ent}' looks like '{display}', which {freq} {noun}. "
            "Use that spelling if it is the same."
        )
    return hints
