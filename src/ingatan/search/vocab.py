"""Corpus-true `fts5vocab` document frequencies and rare-token conflict IDF veto."""

from __future__ import annotations

import re
import sqlite3
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from ingatan.scope import Context
from ingatan.search.lexical import _WORD, _fold
from ingatan.search.stopwords import CONFLICT_NOISE_WORDS, STOPWORDS, extract_figures

__all__ = [
    "IDF_VETO_MAX_DF",
    "RARE_TERM_COVERAGE_BOOST",
    "RARE_TERM_MAX_DF",
    "PreparedRareCandidates",
    "fact_term_dfs",
    "note_term_dfs",
    "prepare_rare_candidates",
    "rare_symmetric_diff_veto",
    "rare_symmetric_diff_veto_prepared",
]

_ASCII_WORD_RE = re.compile(r"[A-Za-z0-9]+")
_ASCII_ALPHA_RE = re.compile(r"[A-Za-z]")
_ASCII_UPPER_OR_DIGIT_RE = re.compile(r"[A-Z0-9]")

RARE_TERM_MAX_DF = 3
RARE_TERM_COVERAGE_BOOST = 0.35
IDF_VETO_MAX_DF = 2

_VOCAB_CHUNK = 250

_TEMPORAL_STATUS_VALUE_WORDS: frozenset[str] = frozenset(
    {
        # Days
        "senin",
        "selasa",
        "rabu",
        "kamis",
        "jumat",
        "sabtu",
        "minggu",
        "monday",
        "tuesday",
        "wednesday",
        "thursday",
        "friday",
        "saturday",
        "sunday",
        # Months
        "januari",
        "februari",
        "maret",
        "april",
        "mei",
        "juni",
        "juli",
        "agustus",
        "september",
        "oktober",
        "november",
        "desember",
        "january",
        "february",
        "march",
        "june",
        "july",
        "august",
        "october",
        "december",
        "sept",
        "agust",
        # Status, time, units, and common value modifiers
        "buka",
        "tutup",
        "aktif",
        "nonaktif",
        "naik",
        "turun",
        "mahal",
        "murah",
        "baru",
        "lama",
        "open",
        "closed",
        "active",
        "inactive",
        "high",
        "low",
        "pagi",
        "siang",
        "sore",
        "malam",
        "morning",
        "afternoon",
        "evening",
        "night",
        "hari",
        "bulan",
        "tahun",
        "pukul",
        "menit",
        "detik",
        "rupiah",
        "ribu",
        "juta",
        "miliar",
        "persen",
        "percent",
        "wib",
        "wita",
        "wit",
        "utc",
        "gram",
        "kilogram",
        "liter",
        "unit",
        "pcs",
        "buah",
        "pack",
        "paket",
        "dus",
        "karton",
        "karung",
        "standar",
        "reguler",
        "express",
        "kilat",
        "instan",
    }
)

_NON_VETO_WORDS: frozenset[str] = STOPWORDS | CONFLICT_NOISE_WORDS | _TEMPORAL_STATUS_VALUE_WORDS

_ASSIGNMENT_CUES: frozenset[str] = frozenset(
    {
        "adalah",
        "merupakan",
        "yaitu",
        "ialah",
        "menjadi",
        "jadi",
        "pakai",
        "memakai",
        "menggunakan",
        "gunakan",
        "diganti",
        "ganti",
        "diubah",
        "berubah",
        "beralih",
        "oleh",
        "via",
        "lewat",
        "is",
        "are",
        "was",
        "were",
        "became",
        "uses",
        "using",
    }
)

_CATEGORY_NOUNS: frozenset[str] = frozenset(
    {
        "gudang",
        "cabang",
        "outlet",
        "kantor",
        "toko",
        "tim",
        "divisi",
        "server",
        "layanan",
        "paket",
        "produk",
        "mesin",
        "ruang",
        "zona",
        "area",
        "jalur",
        "rute",
        "kota",
        "daerah",
        "wilayah",
        "pelanggan",
        "warehouse",
        "branch",
        "office",
        "store",
        "team",
        "service",
        "division",
        "room",
        "zone",
        "route",
        "region",
        "city",
        "customer",
    }
)

_VALUE_HEAD_NOUNS: frozenset[str] = _CATEGORY_NOUNS | frozenset(
    {"gateway", "kurir", "provider", "vendor", "supplier", "ekspedisi"}
)


def _normalize_terms(terms: Sequence[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for term in terms:
        folded = _fold(term).strip()
        if not folded or folded in seen:
            continue
        seen.add(folded)
        out.append(folded)
    return out


def _query_vocab(
    conn: sqlite3.Connection, table: str, terms: Sequence[str]
) -> dict[str, int] | None:
    """Return `{term: doc}` from `table`, or `None` when the virtual table is absent."""
    out: dict[str, int] = {}
    for start in range(0, len(terms), _VOCAB_CHUNK):
        chunk = terms[start : start + _VOCAB_CHUNK]
        marks = ",".join("?" for _ in chunk)
        try:
            rows = conn.execute(
                f"SELECT term, doc FROM {table} WHERE term IN ({marks})",
                list(chunk),
            ).fetchall()
        except sqlite3.OperationalError:
            return None
        for row in rows:
            t = str(row["term"])
            out[t] = out.get(t, 0) + int(row["doc"])
    return out


def _fact_term_dfs_checked(ctx: Context, terms: Sequence[str]) -> tuple[dict[str, int], bool]:
    norm_terms = _normalize_terms(terms)
    if not norm_terms:
        return {}, True
    total: dict[str, int] = {}
    has_vocab = False
    for conn in ctx.connections():
        res = _query_vocab(conn, "facts_fts_vocab", norm_terms)
        if res is None:
            continue
        has_vocab = True
        for term, doc in res.items():
            total[term] = total.get(term, 0) + doc
    return total, has_vocab


def fact_term_dfs(ctx: Context, terms: Sequence[str]) -> dict[str, int]:
    """Corpus document frequencies `{folded_term: df}` across `facts_fts_vocab`.

    Sums `doc` across business and global DBs. Fails open (returns `{}`) on pre-0024 DBs.
    """
    dfs, _ = _fact_term_dfs_checked(ctx, terms)
    return dfs


def note_term_dfs(ctx: Context, terms: Sequence[str]) -> dict[str, int]:
    """Corpus document frequencies `{folded_term: df}` across `notes_fts_vocab`.

    Fails open (returns `{}`) on pre-0024 DBs.
    """
    norm_terms = _normalize_terms(terms)
    if not norm_terms:
        return {}
    res = _query_vocab(ctx.business, "notes_fts_vocab", norm_terms)
    return res if res is not None else {}


@dataclass(frozen=True, slots=True)
class PreparedRareCandidates:
    """Pre-scanned rare-subject metadata for one fact text."""

    text: str
    candidates: tuple[tuple[str, str | None], ...]
    candidate_tokens: frozenset[str]
    assignment_tokens: frozenset[str]


def _is_distinctive_token(raw: str, idx: int, folded: str) -> bool:
    if len(folded) < 4 or folded in _NON_VETO_WORDS or folded.isdigit():
        return False
    if raw.isascii():
        first = raw[0]
        if idx > 0 and "A" <= first <= "Z":
            return True
        if _ASCII_ALPHA_RE.search(raw) is None:
            return False
        return "0" <= first <= "9" or _ASCII_UPPER_OR_DIGIT_RE.search(raw, 1) is not None
    if not any(ch.isalpha() for ch in raw):
        return False
    has_digit = any(ch.isdigit() for ch in raw)
    if idx > 0 and raw[0].isupper():
        return True
    if any(ch.isupper() for ch in raw[1:]):
        return True
    return has_digit


def prepare_rare_candidates(text: str) -> PreparedRareCandidates:
    """Scan `text` once for assignment-position tokens and distinctive rare candidates."""
    raw_text = text or ""
    if raw_text.isascii():
        words = _ASCII_WORD_RE.findall(raw_text)
        folded_words = [w.lower() for w in words]
    else:
        words = _WORD.findall(raw_text)
        folded_words = [_fold(w) for w in words]
    candidates: list[tuple[str, str | None]] = []
    candidate_tokens: set[str] = set()
    assignment_tokens: set[str] = set()
    n = len(words)
    for idx in range(n):
        folded = folded_words[idx]
        prev1 = folded_words[idx - 1] if idx >= 1 else ""
        prev2 = folded_words[idx - 2] if idx >= 2 else ""
        if prev1 in _ASSIGNMENT_CUES or (prev1 in _VALUE_HEAD_NOUNS and prev2 in _ASSIGNMENT_CUES):
            assignment_tokens.add(folded)
            continue
        if not _is_distinctive_token(words[idx], idx, folded):
            continue
        cat_noun = prev1 if prev1 in _CATEGORY_NOUNS else None
        candidates.append((folded, cat_noun))
        candidate_tokens.add(folded)
    return PreparedRareCandidates(
        text=raw_text,
        candidates=tuple(candidates),
        candidate_tokens=frozenset(candidate_tokens),
        assignment_tokens=frozenset(assignment_tokens),
    )


def _extract_subject_rare_candidates(
    text: str, allowed: set[str]
) -> tuple[list[tuple[str, str | None]], bool]:
    """Extract `(folded_token, preceding_category_noun)` from `text` restricted to `allowed`.

    Returns `(candidates, saw_assignment_diff)` where `saw_assignment_diff` is True if any
    allowed differing token appears in an assignment/value position (e.g. after `adalah`).
    """
    prep = prepare_rare_candidates(text)
    saw_assignment = not allowed.isdisjoint(prep.assignment_tokens)
    if allowed.isdisjoint(prep.candidate_tokens):
        return [], saw_assignment
    candidates = [item for item in prep.candidates if item[0] in allowed]
    return candidates, saw_assignment


def rare_symmetric_diff_veto_prepared(
    ctx: Context,
    prep_a: PreparedRareCandidates,
    prep_b: PreparedRareCandidates,
    only_a: set[str],
    only_b: set[str],
    *,
    total_valid: int,
    dfs: Mapping[str, int] | None = None,
    has_vocab: bool | None = None,
    figures_a: set[str] | None = None,
    figures_b: set[str] | None = None,
) -> bool:
    """Prepared fast path for `rare_symmetric_diff_veto` with optional batched vocab `dfs`."""
    if total_valid < 3 or not only_a or not only_b:
        return False
    if (
        not only_a.isdisjoint(prep_a.assignment_tokens)
        or not only_b.isdisjoint(prep_b.assignment_tokens)
        or only_a.isdisjoint(prep_a.candidate_tokens)
        or only_b.isdisjoint(prep_b.candidate_tokens)
    ):
        return False

    cand_a = [item for item in prep_a.candidates if item[0] in only_a]
    cand_b = [item for item in prep_b.candidates if item[0] in only_b]
    if not cand_a or not cand_b:
        return False

    if dfs is None or has_vocab is None:
        lookup_terms = [tok for tok, _ in cand_a] + [tok for tok, _ in cand_b]
        dfs, has_vocab = _fact_term_dfs_checked(ctx, lookup_terms)
    if not has_vocab:
        return False

    rare_a = [(tok, cat) for tok, cat in cand_a if dfs.get(tok, 0) <= IDF_VETO_MAX_DF]
    rare_b = [(tok, cat) for tok, cat in cand_b if dfs.get(tok, 0) <= IDF_VETO_MAX_DF]
    if not rare_a or not rare_b:
        return False

    cats_a = {cat for _, cat in rare_a if cat is not None}
    cats_b = {cat for _, cat in rare_b if cat is not None}
    if cats_a & cats_b:
        return True

    figs_a = figures_a if figures_a is not None else extract_figures(prep_a.text)
    figs_b = figures_b if figures_b is not None else extract_figures(prep_b.text)
    if figs_a != figs_b:
        return False

    rare_tokens_a = {tok for tok, _ in rare_a}
    rare_tokens_b = {tok for tok, _ in rare_b}
    return only_a <= rare_tokens_a and only_b <= rare_tokens_b


def rare_symmetric_diff_veto(
    ctx: Context,
    text_a: str,
    text_b: str,
    tokens_a: set[str],
    tokens_b: set[str],
    *,
    shared_ent_words: frozenset[str],
    total_valid: int,
) -> bool:
    """Return True when two template-similar facts differ by distinct rare subjects (not conflicts).

    Guards against false conflicts on parallel statements about different rare proper nouns,
    locations, or codes (e.g. "Gudang Cikarang ..." vs "Gudang Sidoarjo ...") while keeping
    real value conflicts (e.g. "Supplier gula pasir adalah toko-a" vs "toko-b") intact.
    """
    if total_valid < 3:
        return False
    only_a = tokens_a - tokens_b - shared_ent_words
    only_b = tokens_b - tokens_a - shared_ent_words
    if not only_a or not only_b:
        return False

    prep_a = prepare_rare_candidates(text_a)
    if not only_a.isdisjoint(prep_a.assignment_tokens) or only_a.isdisjoint(
        prep_a.candidate_tokens
    ):
        return False
    prep_b = prepare_rare_candidates(text_b)
    return rare_symmetric_diff_veto_prepared(
        ctx, prep_a, prep_b, only_a, only_b, total_valid=total_valid
    )
