"""G1 literal fallback + camelCase identifier split + quoted phrases."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from ingatan import facts, search
from ingatan.scope import Context
from ingatan.search.stopwords import (
    extract_identifier_parts,
    extract_quoted_phrases,
    split_camel_case,
)

MakeContext = Callable[..., Context]


def rem(ctx: Context, text: str, **kw: Any) -> str:
    result = facts.remember(ctx, text, keywords=kw.pop("keywords", ["x"]), **kw)
    assert result.fact_id is not None
    return result.fact_id


def ids(result: search.RecallResult) -> list[str]:
    return [h.id for h in result.facts]


# ---- camel split helpers ----


def test_split_camel_case() -> None:
    assert split_camel_case("syncReport") == ["sync", "Report"]
    assert split_camel_case("getUserById") == ["get", "User", "By", "Id"]
    assert split_camel_case("JSONData") == ["JSON", "Data"]
    assert split_camel_case("harga") == ["harga"]
    assert split_camel_case("API") == ["API"]
    assert split_camel_case("id") == ["id"]


def test_extract_identifier_parts_excludes_whole_token() -> None:
    parts = {p.casefold() for p in extract_identifier_parts("syncReport")}
    assert "sync" in parts and "report" in parts
    assert "syncreport" not in parts


def test_extract_quoted_phrases() -> None:
    assert extract_quoted_phrases('cari "kopi susu" sekarang') == ["kopi susu"]
    assert extract_quoted_phrases("tanpa kutip") == []


# ---- recall behaviour ----


def test_camel_case_query_finds_spaced_text(ctx: Context) -> None:
    fid = rem(ctx, "sync report berjalan tiap malam", keywords=["sync", "report"])
    rem(ctx, "Catatan gudang tidak terkait sama sekali", keywords=["gudang"])
    got = ids(search.recall(ctx, "syncReport", touch=False))
    assert fid in got


def test_snake_case_still_works(ctx: Context) -> None:
    fid = rem(ctx, "sync report selesai tanpa error", keywords=["sync"])
    assert fid in ids(search.recall(ctx, "sync_report", touch=False))


def test_literal_error_code_found(ctx: Context) -> None:
    fid = rem(ctx, "Error E3012: trace file missing di modul ingest", keywords=["error"])
    rem(ctx, "Catatan rapat umum tidak ada kode", keywords=["rapat"])
    # BM25 alone tokenizes `E3012:` away; the literal fallback catches it.
    got = ids(search.recall(ctx, "E3012:", touch=False))
    assert fid in got


def test_literal_file_path_found(ctx: Context) -> None:
    fid = rem(ctx, "Config ada di src/ingatan/search/core.py baris 42", keywords=["config"])
    rem(ctx, "Catatan lain soal menu yang tidak terkait", keywords=["menu"])
    got = ids(search.recall(ctx, "/core.py", touch=False))
    assert fid in got


def test_literal_escapes_percent(ctx: Context) -> None:
    fid = rem(ctx, "Diskon 50% untuk member setia di semua cabang", keywords=["diskon"])
    got = ids(search.recall(ctx, "50%", touch=False))
    assert fid in got


def test_literal_short_query_does_nothing(ctx: Context) -> None:
    rem(ctx, "Data abc tersimpan", keywords=["data"])
    # Query < 3 chars must not trigger a LIKE scan that matches everything.
    assert search.recall(ctx, "ab", touch=False).facts == []


def test_quoted_phrase_orders_exact_match_first(ctx: Context) -> None:
    exact = rem(ctx, "Harga kopi susu naik jadi Rp 18.000", keywords=["kopi", "susu"])
    rem(ctx, "Kopi hitam diskon dan susu UHT promo", keywords=["kopi", "susu"])
    got = ids(search.recall(ctx, 'harga "kopi susu" naik', touch=False))
    assert got[0] == exact


def test_literal_does_not_cross_business(make_ctx: MakeContext) -> None:
    x = make_ctx(business="usaha-x")
    y = make_ctx(business="usaha-y")
    rem(y, "Error ZZZ999 hanya di bisnis y", keywords=["error"])
    assert search.recall(x, "ZZZ999", touch=False).facts == []
    assert search.recall(y, "ZZZ999", touch=False).facts != []


def test_explain_shows_identifier_signal(ctx: Context) -> None:
    fid = rem(ctx, "sync report berjalan tiap malam", keywords=["sync", "report"])
    result = search.recall(ctx, "syncReport", explain=True, touch=False)
    assert fid in ids(result)
    assert "identifier" in result.explanations[fid].signals
