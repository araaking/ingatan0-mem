"""Regressions from a review of `ingatan.search`: wrong results, crashes and costs found there.

Each test names what went wrong. Nothing here loads a model or leaves the machine: vectors
are hand-made and the HTTP endpoints are loopback servers of the test.
"""

from __future__ import annotations

import http.server
import json
import re
import sqlite3
import threading
import time
import tracemalloc
import urllib.request
from collections.abc import Callable, Iterator, Sequence
from typing import Any

import pytest

from ingatan import facts, search
from ingatan.db import transaction
from ingatan.scope import Context, EmbeddingConfig, db_path
from ingatan.search import aliases, core, embed, stopwords

MakeContext = Callable[..., Context]
InsertFact = Callable[..., str]


def ids(result: search.RecallResult) -> list[str]:
    return [h.id for h in result.facts]


def insert_note(conn: sqlite3.Connection, heading: str, text: str) -> int:
    cursor = conn.execute(
        "INSERT INTO notes (path, heading, text, file_hash, created_at) "
        "VALUES ('/n/a.md', ?, ?, 'h', 't')",
        (heading, text),
    )
    assert cursor.lastrowid is not None
    return cursor.lastrowid


class Statements:
    """Every SQL statement a connection runs while this is active."""

    def __init__(self, *conns: sqlite3.Connection) -> None:
        self.conns = conns
        self.seen: list[str] = []

    def __enter__(self) -> Statements:
        for conn in self.conns:
            conn.set_trace_callback(self.seen.append)
        return self

    def __exit__(self, *_exc: object) -> None:
        for conn in self.conns:
            conn.set_trace_callback(None)

    def count(self, fragment: str) -> int:
        return sum(fragment in statement for statement in self.seen)


# ---- a vector must not outlive its row -------------------------------------------------------


def facts_left(ctx: Context) -> int:
    return int(ctx.business.execute("SELECT count(*) FROM facts").fetchone()[0])


def test_reindex_stores_no_vector_for_a_fact_or_note_removed_while_the_model_ran(
    make_ctx: MakeContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The model runs outside the write lock; `forget` (or a re-ingest) can land in between."""
    writer = make_ctx()  # another process, e.g. the CLI running `ingatan forget`
    ctx = make_ctx(embeddings=EmbeddingConfig(provider="ollama", model="stand-in"))
    fact_id = facts.remember(writer, "Kata sandi wifi gudang ada di buku merah", keywords=["wifi"])
    assert fact_id.fact_id is not None
    note_id = insert_note(ctx.business, "Wifi", "Kata sandi wifi gudang")

    def forget_meanwhile(
        cfg: EmbeddingConfig, texts: Sequence[str], *, is_query: bool = False
    ) -> list[list[float] | None]:
        if facts_left(writer):
            facts.forget(writer, str(fact_id.fact_id))
        ctx.business.execute("DELETE FROM notes WHERE id = ?", (note_id,))
        return [[1.0, 0.0] for _ in texts]

    monkeypatch.setattr(embed, "embed_batch", forget_meanwhile)
    report = embed.reindex(ctx)
    assert report.facts_indexed == 0 and report.notes_indexed == 0 and report.errors == 0
    assert ctx.business.execute("SELECT count(*) FROM fact_embeddings").fetchone()[0] == 0
    assert ctx.business.execute("SELECT count(*) FROM note_embeddings").fetchone()[0] == 0


def test_a_note_vector_is_not_stored_for_a_note_that_is_gone(make_ctx: MakeContext) -> None:
    cfg = EmbeddingConfig(provider="ollama", model="stand-in")
    ctx = make_ctx(embeddings=cfg)
    note_id = insert_note(ctx.business, "Ongkir", "Ongkir Bandung")
    ctx.business.execute("DELETE FROM notes WHERE id = ?", (note_id,))
    stored = embed.store_note_embedding(ctx.business, note_id, "h", "t", cfg, vector=[1.0, 0.0])
    assert stored is False
    assert ctx.business.execute("SELECT count(*) FROM note_embeddings").fetchone()[0] == 0


# ---- recall: category, accents, control characters ---------------------------------------------


def test_category_filter_finds_a_rule_ranked_below_the_candidate_cut(
    ctx: Context, insert_fact: InsertFact
) -> None:
    for n in range(core.CANDIDATES_PER_SIGNAL + 10):
        insert_fact(ctx.business, text=f"ongkir ongkir zona {n}", keywords=["ongkir"])
    rule = insert_fact(
        ctx.business,
        text=(
            "Aturan pengiriman: selalu cek alamat lengkap pembeli sebelum menghitung ongkir, "
            "konfirmasi ke admin gudang, catat di buku besar dan kirim resi ke pelanggan"
        ),
        keywords=["aturan"],
        category="rule",
    )
    assert ids(search.recall(ctx, "ongkir", category="rule", touch=False)) == [rule]


def test_a_query_typed_without_accents_finds_the_accented_fact_and_note(
    ctx: Context, insert_fact: InsertFact
) -> None:
    """The word index ignores accents; the checks made on its hits must too."""
    fact = insert_fact(
        ctx.business, text="Menu andalan Café Señor adalah piña colada", keywords=["menu"]
    )
    insert_note(ctx.business, "Café Señor", "Piña colada dibuat dengan nanas segar.")
    result = search.recall(ctx, "cafe senor pina", touch=False)
    assert ids(result) == [fact]
    assert [n.heading for n in result.notes] == ["Café Señor"]


def test_an_entity_typed_without_accents_counts_as_an_entity_match() -> None:
    assert core._entity_count(["José"], "harga kopi jose")  # pyright: ignore[reportPrivateUsage]


@pytest.mark.parametrize("char", [chr(c) for c in range(0x20)] + ["\x7f", "\x85"])
def test_control_characters_never_break_an_fts_query(
    ctx: Context, insert_fact: InsertFact, char: str
) -> None:
    insert_fact(ctx.business, text="Harga kopi susu 15 ribu", entities=["kopi"])
    # In an entity name: the conflict check builds a phrase query from it.
    core.similar_facts(ctx, "Harga kopi susu 18 ribu", [f"kopi{char}x", char], ["harga"])
    search.recall(ctx, f"kopi{char}susu", touch=False)
    assert "\x00" not in core._quoted(f"a{char}b")  # pyright: ignore[reportPrivateUsage]


def test_a_nul_in_an_entity_still_finds_the_fact_that_shares_it(
    ctx: Context, insert_fact: InsertFact
) -> None:
    other = insert_fact(ctx.business, text="Harga kopi susu 15 ribu", entities=["kopi susu"])
    hits = core.similar_facts(ctx, "Harga kopi susu 18 ribu", ["kopi\x00susu"], ["harga"])
    assert other not in [h.id for h in hits]  # a different name, but no crash either
    hits = core.similar_facts(ctx, "Harga kopi susu 18 ribu", ["kopi susu", "x\x00"], ["harga"])
    assert [h.id for h in hits] == [other]


# ---- ranking across the two files ---------------------------------------------------------------


def test_the_best_match_of_a_small_global_file_is_not_ranked_below_a_weaker_business_hit(
    make_ctx: MakeContext, insert_fact: InsertFact
) -> None:
    """In a global file of one fact the inverse document frequency is clamped to almost
    nothing; a raw BM25 value then put its best match below every business hit."""
    ctx = make_ctx()
    for n in range(20):
        insert_fact(ctx.business, text=f"Catatan operasional nomor {n} soal gudang dan kurir")
    strong = insert_fact(ctx.business, text="Warna logo resmi: biru tua", tier="business")
    weak = insert_fact(
        ctx.business,
        text=(
            "Logo lama dipakai di kemasan, banner promosi bulanan, stiker, kartu nama, dan "
            "warna kemasan ikut menyesuaikan tema musim"
        ),
        tier="business",
    )
    same_in_global = insert_fact(ctx.glob, text="Warna logo cabang: biru tua", tier="global")
    order = ids(search.recall(ctx, "warna logo", touch=False))
    assert order.index(strong) < order.index(weak)
    assert order.index(same_in_global) < order.index(weak)


# ---- conflict candidates: word overlap and cosine are not one scale ------------------------------


def test_a_hair_more_cosine_does_not_outrank_a_much_larger_word_overlap(
    make_ctx: MakeContext, insert_fact: InsertFact, monkeypatch: pytest.MonkeyPatch
) -> None:
    ctx = make_ctx(embeddings=EmbeddingConfig(provider="ollama", model="fake/e5-small"))
    text = "Harga kopi susu gula aren cabang pusat naik jadi 18 ribu mulai Senin"
    close_words = insert_fact(
        ctx.business,
        text="Harga kopi susu gula aren cabang pusat 15 ribu sebelum kenaikan bahan baku impor",
        entities=["kopi susu"],
    )
    close_meaning = insert_fact(
        ctx.business, text="Promo minuman dingin akhir pekan", entities=["kopi susu"]
    )
    some_words = insert_fact(
        ctx.business, text="Stok gula aren cabang timur menipis", entities=["kopi susu"]
    )
    # Word overlap: 0.8, 0.0 and 0.5. Comparing numbers across the two scales put the fact
    # that shares no topic word first, on a cosine 0.01 higher.
    cosines = {close_words: 0.90, close_meaning: 0.91, some_words: 0.50}
    monkeypatch.setattr(embed, "fact_similarities", lambda _ctx, pairs, _vec: cosines)
    hits = core.similar_facts(
        ctx, text, ["kopi susu"], ["harga"], query_vec=[1.0, 0.0], kind="stable"
    )
    assert [h.id for h in hits][:2] == [close_words, close_meaning]


# ---- costs ------------------------------------------------------------------------------------


def test_resource_ids_are_found_in_linear_time_and_as_before() -> None:
    old = re.compile(r"\b(?=[A-Za-z0-9_-]*[A-Za-z])(?=[A-Za-z0-9_-]*\d)[A-Za-z0-9_-]{25,}\b")
    samples = [
        "sheet 1AbCdEfGhIjKlMnOpQrStUvWxYz0123456789 ok",
        "--1AbCdEfGhIjKlMnOpQrStUvWxYz--",
        "é1AbCdEfGhIjKlMnOpQrStUvWxYz0é",
        "https://docs.google.com/spreadsheets/d/1AbCdEfGhIjKlMnOpQrStUvWxYz0123/edit",
        "a-" * 40 + "1",
        "1" + "-a" * 40,
        "_" * 30 + "1a",
        "x" * 24 + "1",
        "two ids 1AbCdEfGhIjKlMnOpQrStUvWx and 2ZyXwVuTsRqPoNmLkJiHgFeDcB",
    ]
    for text in samples:
        expected = {u.rstrip(".,;:").casefold() for u in stopwords._URL.findall(text)}  # pyright: ignore[reportPrivateUsage]
        expected |= set(old.findall(text))
        assert stopwords.extract_resource_ids(text) == expected, text
    # A long hyphenated run without a digit took a quarter of a second (quadratic).
    started = time.perf_counter()
    stopwords.extract_resource_ids("a-" * 4000)
    assert time.perf_counter() - started < 0.1


def test_the_semantic_scan_never_holds_the_whole_vector_table(
    make_ctx: MakeContext, insert_fact: InsertFact, monkeypatch: pytest.MonkeyPatch
) -> None:
    ctx = make_ctx(embeddings=EmbeddingConfig(provider="ollama", model="stand-in"))
    dims, count = 384, 6000  # 9 MB of vectors
    blob = embed.pack_vector([1.0] + [0.0] * (dims - 1))
    with transaction(ctx.business):
        for n in range(count):
            fact_id = insert_fact(ctx.business, id=f"f_scan{n:08d}", text=f"fakta {n}")
            ctx.business.execute(
                "INSERT INTO fact_embeddings "
                "(fact_id, chunk_idx, model, dims, scale, vec, content_hash, updated_at) "
                "VALUES (?, 0, 'stand-in', ?, NULL, ?, NULL, 't')",
                (fact_id, dims, blob),
            )
    query = [1.0] + [0.0] * (dims - 1)

    def scan() -> dict[str, float]:
        validity = core.is_valid_sql("f")
        now = core._now()  # pyright: ignore[reportPrivateUsage]
        return embed.semantic_fact_scores(
            ctx, "x", validity_sql=validity, time_param=now, query_vec=query
        )[0]

    scan()  # imports NumPy, when installed, outside the measurement
    tracemalloc.start()
    try:
        scores = scan()
        _current, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert len(scores) == embed.MAX_SEMANTIC_CANDIDATES
    assert peak < 8_000_000, f"peak {peak / 1e6:.1f} MB for {count * dims * 4 / 1e6:.1f} MB"


def test_generic_entities_are_counted_again_only_after_a_change(
    make_ctx: MakeContext, insert_fact: InsertFact
) -> None:
    ctx = make_ctx()
    for n in range(12):
        insert_fact(ctx.business, text=f"Stok kopi gudang {n} aman", entities=["kopi", f"g{n}"])
    counting = "json_each(f.entities)"
    with Statements(ctx.business, ctx.glob) as seen:
        search.recall(ctx, "stok kopi gudang", limit=3)
        first = seen.count(counting)
        search.recall(ctx, "stok kopi gudang", limit=3)  # also counts the usage it writes
    assert first == 2 and seen.count(counting) == first  # once per file, then not again
    other = make_ctx()  # another connection writes: counted again
    insert_fact(other.business, text="Stok kopi gudang baru", entities=["kopi"])
    with Statements(ctx.business, ctx.glob) as seen:
        search.recall(ctx, "stok kopi gudang", limit=3)
    assert seen.count(counting) == 2
    facts.remember(ctx, "Stok teh gudang aman", entities=["teh"], keywords=["teh"])
    with Statements(ctx.business, ctx.glob) as seen:  # this connection wrote: again
        search.recall(ctx, "stok kopi gudang", limit=3)
    assert seen.count(counting) == 2


def test_conflict_status_and_related_facts_are_looked_up_once_not_per_fact(
    ctx: Context, insert_fact: InsertFact
) -> None:
    hits = [insert_fact(ctx.business, text=f"Harga kopi cabang {n} 15 ribu") for n in range(8)]
    for n, fact_id in enumerate(hits):
        for m in range(3):
            closed = insert_fact(
                ctx.business, text=f"Catatan lama {n}-{m}", valid_to="2020-01-01T00:00:00Z"
            )
            ctx.business.execute(
                "INSERT INTO edges (src_id, dst_id, relation, created_at) "
                "VALUES (?, ?, 'related_to', 't')",
                (fact_id, closed),
            )
    ctx.business.execute(
        "INSERT INTO conflicts (fact_a, fact_b, created_at) VALUES (?, ?, 't')",
        (hits[0], hits[1]),
    )
    with Statements(ctx.business, ctx.glob) as seen:
        result = search.recall(ctx, "harga kopi cabang", limit=8, touch=False)
    assert len(result.facts) == 8
    assert {h.id for h in result.facts if "possible conflict" in h.status} == set(hits[:2])
    # One pass over the open pairs, and one for the order of the pairs shown: not one per fact.
    assert seen.count("FROM conflicts") <= 2
    assert seen.count("FROM edges") <= core.MAX_HOPS


def test_alias_expansion_does_not_run_a_pattern_per_alias(
    ctx: Context, monkeypatch: pytest.MonkeyPatch
) -> None:
    with transaction(ctx.business):
        for n in range(500):
            ctx.business.execute(
                "INSERT INTO aliases (term, canonical, created_at) VALUES (?, ?, 't')",
                (f"ab{n}", f"singkatan nomor {n}"),
            )
    real = re.search
    calls: list[str] = []

    def counting(pattern: Any, string: str, flags: int = 0) -> Any:
        calls.append(str(pattern))
        return real(pattern, string, flags)

    monkeypatch.setattr(aliases.re, "search", counting)
    found = aliases.expand_query_with_aliases(ctx, "berapa harga ab17 untuk singkatan nomor 499")
    assert found == ["singkatan nomor 17", "ab499"]
    assert len(calls) <= 10  # one per alias that occurs as a substring, not two per alias


# ---- remote embedding endpoints -----------------------------------------------------------------


class _Recorder(http.server.BaseHTTPRequestHandler):
    seen: list[tuple[str, str, str | None]]
    reply: Callable[[http.server.BaseHTTPRequestHandler], None]

    def _handle(self) -> None:
        length = int(self.headers.get("Content-Length") or 0)
        if length:
            self.rfile.read(length)
        self.seen.append((self.command, self.path, self.headers.get("Authorization")))
        self.reply(self)

    do_GET = do_POST = _handle

    def log_message(self, format: str, *args: Any) -> None:
        return None


def _vector_reply(handler: http.server.BaseHTTPRequestHandler) -> None:
    body = json.dumps({"data": [{"embedding": [1.0, 0.0]}]}).encode()
    handler.send_response(200)
    handler.send_header("Content-Length", str(len(body)))
    handler.end_headers()
    handler.wfile.write(body)


@pytest.fixture
def servers() -> Iterator[Callable[..., tuple[str, list[tuple[str, str, str | None]]]]]:
    """Start loopback HTTP servers; each answers with `reply` and records what it got."""
    running: list[http.server.HTTPServer] = []

    def start(
        reply: Callable[[http.server.BaseHTTPRequestHandler], None],
    ) -> tuple[str, list[tuple[str, str, str | None]]]:
        seen: list[tuple[str, str, str | None]] = []
        handler = type("Handler", (_Recorder,), {"seen": seen, "reply": staticmethod(reply)})
        server = http.server.HTTPServer(("127.0.0.1", 0), handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        running.append(server)
        return f"http://127.0.0.1:{server.server_port}", seen

    yield start
    for server in running:
        server.shutdown()
        server.server_close()


def test_a_redirect_is_refused_and_the_key_goes_nowhere_else(
    servers: Callable[..., tuple[str, list[tuple[str, str, str | None]]]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    elsewhere, elsewhere_seen = servers(_vector_reply)

    def redirect(handler: http.server.BaseHTTPRequestHandler) -> None:
        handler.send_response(302)
        handler.send_header("Location", f"{elsewhere}/stolen")
        handler.send_header("Content-Length", "0")
        handler.end_headers()

    endpoint, endpoint_seen = servers(redirect)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-fake")
    cfg = EmbeddingConfig(provider="openai", model="m", api_base=endpoint)
    assert embed.embed_text(cfg, "harga kopi") is None  # falls back like any other failure
    assert len(endpoint_seen) == 1
    assert elsewhere_seen == []
    assert "redirect" in embed.last_embed_error()


def test_a_local_endpoint_is_reached_directly_not_through_a_proxy(
    servers: Callable[..., tuple[str, list[tuple[str, str, str | None]]]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    endpoint, endpoint_seen = servers(_vector_reply)
    proxy, proxy_seen = servers(_vector_reply)
    for name in ("no_proxy", "NO_PROXY"):
        monkeypatch.delenv(name, raising=False)
    for name in ("http_proxy", "HTTP_PROXY"):
        monkeypatch.setenv(name, proxy)
    # urllib keeps the opener of its first call, with the proxy settings of that moment.
    monkeypatch.setattr(urllib.request, "_opener", None)
    cfg = EmbeddingConfig(provider="openai", model="m", api_base=endpoint)
    assert embed.embed_text(cfg, "harga kopi") is not None
    assert len(endpoint_seen) == 1
    assert proxy_seen == []


def test_noise_gate_does_not_recompute_coverage_when_specific_hit_exists(
    ctx: Context, insert_fact: InsertFact, monkeypatch: pytest.MonkeyPatch
) -> None:
    from ingatan.search import core

    insert_fact(ctx.business, text="Harga kopi susu Rp 9.000 per botol.")
    insert_fact(ctx.business, text="Harga kopi susu Rp 8.500 per botol.")
    insert_fact(ctx.business, text="Kopi susu diskon 10 persen.")
    calls: list[str] = []
    real = core._term_coverage

    def spy(blob: str, terms: Any, extra: Any, **kw: Any) -> Any:
        calls.append(blob)
        return real(blob, terms, extra, **kw)

    monkeypatch.setattr(core, "_term_coverage", spy)
    hits = search.recall(ctx, "harga kopi susu", notes_limit=0, touch=False).facts
    assert len(hits) == 3
    # One coverage pass per candidate (precompute), not a second one in the noise gate.
    assert len(calls) == 3


def test_noise_gate_with_a_noise_token_keeps_specific_hits(
    ctx: Context, insert_fact: InsertFact
) -> None:
    insert_fact(ctx.business, text="Harga kopi susu Rp 9.000 per botol.")
    insert_fact(ctx.business, text="Catatan rapat umum tiap Jumat.")
    hits = search.recall(ctx, "kopi susu data", notes_limit=0, touch=False).facts
    assert [h.id for h in hits] == [hits[0].id]
    assert hits[0].text.startswith("Harga kopi susu")


def test_near_is_a_word_like_any_other(make_ctx: MakeContext) -> None:
    ctx = make_ctx()
    near = facts.remember(ctx, "Near Mart adalah supplier utama", entities=["Near Mart"]).fact_id
    assert ids(search.recall(ctx, "near")) == [near]


def test_connective_words_are_left_out_of_a_query() -> None:
    assert core._tokens("harga and ongkir") == ["harga", "ongkir"]
    assert core._tokens("or and NOT") == []


def test_a_locked_file_does_not_turn_a_found_answer_into_an_error(make_ctx: MakeContext) -> None:
    ctx = make_ctx()
    fact_id = facts.remember(ctx, "Gudang tutup hari Minggu", tier="business").fact_id
    holder = sqlite3.connect(db_path(ctx.scope.home, ctx.scope.business), isolation_level=None)
    holder.execute("BEGIN IMMEDIATE")
    try:
        started = time.monotonic()
        result = search.recall(ctx, "gudang Minggu")
        elapsed = time.monotonic() - started
    finally:
        holder.execute("ROLLBACK")
        holder.close()
    assert ids(result) == [fact_id]
    assert elapsed < 5
    row = ctx.business.execute("SELECT use_count FROM facts WHERE id = ?", (fact_id,))
    assert row.fetchone()["use_count"] == 0
    busy = ctx.business.execute("PRAGMA busy_timeout").fetchone()[0]
    assert busy == 10000


def test_a_point_in_time_recall_counts_the_facts_valid_at_that_time(
    make_ctx: MakeContext, frozen_clock: Any
) -> None:
    ctx = make_ctx()
    for i in range(3):
        facts.remember(ctx, f"Fakta lama nomor {i} tentang gudang", tier="business")
    past = core._now()
    frozen_clock.advance(days=2)
    for i in range(5):
        facts.remember(ctx, f"Fakta baru nomor {i} tentang toko", tier="business")
    assert core._valid_fact_count(ctx) == 8
    assert core._valid_fact_count(ctx, core.is_valid_sql("f", as_of_mode=True), past) == 3


def test_the_delta_check_refuses_a_missing_watermark(make_ctx: MakeContext) -> None:
    ctx = make_ctx()
    with pytest.raises(ValueError, match="watermark"):
        search.similar_facts_after_seq(
            ctx, "Harga gula Rp 16.000", ["gula"], [], min_seq_by_conn={}
        )
