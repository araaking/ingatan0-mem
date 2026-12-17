"""A small, dependency-free English inflectional candidate generator for recall expansion.

Counterpart to `stem_id.py` for English words: generates plausible base stems and common
inflected forms (`painting` <-> `paint` <-> `painted`, `activities` <-> `activity`,
`hikes` <-> `hike` <-> `hiking`, `paid` <-> `pay`, `kids` <-> `kid`) so FTS5 `unicode61`
matches morphological variants without requiring an external stemmer or embedding model.
Nothing returned here is stored; callers score expanded matches below literal matches.
"""

from __future__ import annotations

from functools import lru_cache

__all__ = ["MAX_CANDIDATES", "MIN_ROOT", "candidates", "tri_candidates"]

MAX_CANDIDATES = 8
MIN_ROOT = 3
# Trigram substring expansion requires a longer stem so short roots like `camp` do not match
# unrelated substrings (`campus`, `campaign`) in `facts_tri`; exact whole-word expansion in
# `facts_fts` still covers 3-4 letter stems cleanly.
_MIN_TRI_ROOT = 5
_VOWELS = frozenset("aeiou")
_DOUBLED_ENDINGS = frozenset("bdfglmnprstz")

# Content-bearing English irregular verb / noun inflection groups.
# Ultra-common light verbs (`get`, `say`, `come`, `take`, `give`, `make`, `see`, `know`,
# `think`, `feel`, `tell`, `find`, `keep`) are intentionally omitted so they never flood
# `exp_word` with near-stopword forms (`got`, `said`, `came`, `took`).
_IRREGULAR_GROUPS: tuple[tuple[str, ...], ...] = (
    ("begin", "began", "begun", "beginning", "begins"),
    ("break", "broke", "broken", "breaking", "breaks"),
    ("bring", "brought", "bringing", "brings"),
    ("build", "built", "building", "builds"),
    ("buy", "bought", "buying", "buys"),
    ("catch", "caught", "catching", "catches"),
    ("child", "children"),
    ("choose", "chose", "chosen", "choosing", "chooses"),
    ("draw", "drew", "drawn", "drawing", "drawings", "draws"),
    ("drink", "drank", "drunk", "drinking", "drinks"),
    ("drive", "drove", "driven", "driving", "drives"),
    ("eat", "ate", "eaten", "eating", "eats"),
    ("fall", "fell", "fallen", "falling", "falls"),
    ("fly", "flew", "flown", "flying", "flies"),
    ("forget", "forgot", "forgotten", "forgetting", "forgets"),
    ("grow", "grew", "grown", "growing", "grows"),
    ("hear", "heard", "hearing", "hears"),
    ("hold", "held", "holding", "holds"),
    ("leave", "left", "leaving", "leaves"),
    ("lose", "lost", "losing", "loses"),
    ("man", "men"),
    ("meet", "met", "meeting", "meetings", "meets"),
    ("pay", "paid", "paying", "pays"),
    ("person", "people"),
    ("read", "reading", "reads"),
    ("ride", "rode", "ridden", "riding", "rides"),
    ("run", "ran", "running", "runs", "runner"),
    ("sell", "sold", "selling", "sells"),
    ("send", "sent", "sending", "sends"),
    ("sing", "sang", "sung", "singing", "sings", "song", "songs"),
    ("sit", "sat", "sitting", "sits"),
    ("sleep", "slept", "sleeping", "sleeps"),
    ("speak", "spoke", "spoken", "speaking", "speaks"),
    ("spend", "spent", "spending", "spends"),
    ("stand", "stood", "standing", "stands"),
    ("swim", "swam", "swum", "swimming", "swims"),
    ("teach", "taught", "teaching", "teaches", "teacher"),
    ("understand", "understood", "understanding", "understands"),
    ("wear", "wore", "worn", "wearing", "wears"),
    ("win", "won", "winning", "wins", "winner"),
    ("woman", "women"),
    ("write", "wrote", "written", "writing", "writes"),
)

_IRREGULAR_MAP: dict[str, tuple[str, ...]] = {}
for _group in _IRREGULAR_GROUPS:
    for _form in _group:
        _IRREGULAR_MAP[_form] = tuple(x for x in _group if x != _form)

# High-frequency function words and light verbs that should not be expanded via heuristics.
_SKIP = frozenset(
    {
        "actually",
        "after",
        "again",
        "always",
        "another",
        "around",
        "ask",
        "asked",
        "asking",
        "away",
        "back",
        "before",
        "being",
        "best",
        "between",
        "business",
        "came",
        "come",
        "coming",
        "during",
        "either",
        "else",
        "ever",
        "every",
        "feel",
        "feeling",
        "felt",
        "find",
        "finding",
        "found",
        "gave",
        "get",
        "gets",
        "getting",
        "give",
        "giving",
        "going",
        "good",
        "got",
        "gotten",
        "having",
        "however",
        "keep",
        "keeping",
        "kept",
        "knew",
        "know",
        "knowing",
        "last",
        "let",
        "long",
        "look",
        "looked",
        "looking",
        "many",
        "might",
        "morning",
        "much",
        "need",
        "needed",
        "neither",
        "never",
        "next",
        "nothing",
        "often",
        "other",
        "perhaps",
        "put",
        "really",
        "said",
        "say",
        "saying",
        "seem",
        "seemed",
        "several",
        "something",
        "status",
        "still",
        "take",
        "taken",
        "taking",
        "tell",
        "telling",
        "their",
        "there",
        "these",
        "thing",
        "things",
        "think",
        "thinking",
        "those",
        "thought",
        "through",
        "together",
        "told",
        "took",
        "try",
        "trying",
        "under",
        "until",
        "using",
        "want",
        "wanted",
        "well",
        "went",
        "where",
        "which",
        "while",
        "without",
    }
)


def _has_vowel(word: str) -> bool:
    return any(ch in _VOWELS or ch == "y" for ch in word)


def _strip_base(word: str) -> list[str]:
    """Plausible English base stems stripped from `word` (never including `word` itself)."""
    stems: list[str] = []
    n = len(word)

    def push(cand: str) -> None:
        if len(cand) >= MIN_ROOT and _has_vowel(cand) and cand != word and cand not in stems:
            stems.append(cand)

    if (n >= 5 and word.endswith("ies")) or (n >= 5 and word.endswith("ied")):
        push(word[:-3] + "y")
    elif n >= 5 and word.endswith("ves") and word[-4] in "aeioulnr":
        push(word[:-3] + "f")
        push(word[:-3] + "fe")
    elif n >= 5 and word.endswith(("ches", "shes", "sses", "xes", "zes")):
        push(word[:-2])
    elif n >= 4 and word.endswith("es") and not word.endswith(("oes", "ees")):
        push(word[:-1])  # hikes -> hike, stores -> store
        push(word[:-2])  # boxes -> box
    elif n >= 4 and word.endswith("s") and not word.endswith(("ss", "us", "is", "as")):
        push(word[:-1])

    # Also inspect singularized forms so plural nouns like `dancers`, `paintings`, `drawings`,
    # `hikers` strip further to `dance`, `paint`, `draw`, `hike`.
    forms_to_strip = [word, *stems[:1]] if stems else [word]
    for form in forms_to_strip:
        fn = len(form)
        if fn >= 6 and form.endswith("ing"):
            base = form[:-3]
            push(base)  # painting -> paint
            if len(base) >= 3 and base[-1] == base[-2] and base[-1] in _DOUBLED_ENDINGS:
                push(base[:-1])  # running -> run, planning -> plan
            if not base.endswith("e"):
                push(base + "e")  # hiking -> hike, making -> make
        elif fn >= 5 and form.endswith("ed"):
            base = form[:-2]
            push(base)  # painted -> paint, worked -> work
            if len(base) >= 3 and base[-1] == base[-2] and base[-1] in _DOUBLED_ENDINGS:
                push(base[:-1])  # stopped -> stop, planned -> plan
            if not base.endswith("e"):
                push(base + "e")  # lived -> live, hiked -> hike
        elif fn >= 6 and form.endswith("er") and not form.endswith(("eer", "ier")):
            base = form[:-2]
            if len(base) >= 4:
                push(base)  # painter -> paint, dancer -> danc
                if base[-1] == base[-2] and base[-1] in _DOUBLED_ENDINGS:
                    push(base[:-1])
                if not base.endswith("e"):
                    push(base + "e")  # dancer -> dance, hiker -> hike
        elif fn >= 6 and form.endswith("ly"):
            base = form[:-2]
            if len(base) >= 4:
                push(base)
                if base.endswith("i"):
                    push(base[:-1] + "y")

    return stems


def _inflect(base: str) -> list[str]:
    """Common regular English inflections of `base` for exact FTS5 word lookup."""
    if len(base) < 3 or not _has_vowel(base):
        return []
    # For 3-letter words (`car`, `kid`, `dog`, `pet`), emit plural only: verb suffixes
    # (`car` -> `caring`/`cared`) create false collisions with unrelated words.
    if len(base) == 3:
        if base.endswith(("s", "x", "z")):
            return [base + "es"]
        return [base + "s"]
    forms: list[str] = []
    if base.endswith("y") and base[-2] not in _VOWELS:
        stem = base[:-1]
        forms.extend([stem + "ies", stem + "ied", base + "ing"])
    elif base.endswith("e") and not base.endswith(("ee", "ye", "oe")):
        stem = base[:-1]
        forms.extend([base + "s", base + "d", stem + "ing"])
    else:
        if base.endswith(("s", "x", "z", "ch", "sh")):
            forms.append(base + "es")
        else:
            forms.append(base + "s")
        forms.extend([base + "ed", base + "ing"])
        if base[-1] in _DOUBLED_ENDINGS and base[-2] in _VOWELS and base[-3] not in _VOWELS:
            forms.extend([base + base[-1] + "ed", base + base[-1] + "ing"])
    return forms


@lru_cache(maxsize=4096)
def candidates(word: str) -> tuple[str, ...]:
    """Plausible English morphological siblings for `word` (never `word` itself)."""
    w = word.casefold()
    if len(w) < MIN_ROOT or not (w.isascii() and w.isalpha()) or w in _SKIP:
        return ()

    out: list[str] = []
    seen: set[str] = {w}

    def add(term: str) -> None:
        if term not in seen and len(term) >= MIN_ROOT and term not in _SKIP:
            seen.add(term)
            out.append(term)

    if w in _IRREGULAR_MAP:
        for alt in _IRREGULAR_MAP[w]:
            add(alt)
        return tuple(out[:MAX_CANDIDATES])

    bases = _strip_base(w)
    for b in bases:
        add(b)
        if b in _IRREGULAR_MAP:
            for alt in _IRREGULAR_MAP[b]:
                add(alt)

    anchors = bases[:1] if bases else [w]
    for anchor in anchors:
        for form in _inflect(anchor):
            add(form)

    return tuple(out[:MAX_CANDIDATES])


@lru_cache(maxsize=4096)
def tri_candidates(word: str) -> tuple[str, ...]:
    """Longer (`>= 5` chars) base roots suitable for trigram expansion without substring noise."""
    w = word.casefold()
    if len(w) < _MIN_TRI_ROOT or not (w.isascii() and w.isalpha()) or w in _SKIP:
        return ()
    if w in _IRREGULAR_MAP:
        return tuple(alt for alt in _IRREGULAR_MAP[w] if len(alt) >= _MIN_TRI_ROOT)[:4]
    return tuple(b for b in _strip_base(w) if len(b) >= _MIN_TRI_ROOT)[:4]
