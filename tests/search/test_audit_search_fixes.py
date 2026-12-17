"""Regression tests for search, embeddings, shared daemon, trust, feedback, dates, and assembly."""

from __future__ import annotations

import hashlib
import http.server
import json
import math
import os
import socket
import sys
import threading
import time
import types
from collections.abc import Sequence
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from ingatan import facts, search, timeutil
from ingatan.errors import IngatanError
from ingatan.scope import Context, EmbeddingConfig, Scope, open_context
from ingatan.search import core as search_core
from ingatan.search import embed, local, shared
from ingatan.search.assemble import assemble_recall
from ingatan.search.dates import parse_query_date_window
from ingatan.search.feedback import feedback_factor, feedback_for_fact
from ingatan.search.trust import apply_outcome, load_trust

# ---- 1. trust.apply_outcome decays stale score before updating ----


def test_apply_outcome_decays_stale_trust_before_updating(ctx: Context) -> None:
    t0 = datetime(2026, 1, 1, 10, 0, 0, tzinfo=timezone.utc)
    timeutil.set_now(t0)
    # Seed a very low score (0.05) for agent A, and a very high score (0.98) for agent B.
    ctx.business.execute(
        "INSERT INTO agent_trust (agent, category, score, verified, failures, updated_at) "
        "VALUES ('agent-low', 'fact', 0.05, 0, 5, ?), ('agent-high', 'fact', 0.98, 10, 0, ?)",
        (timeutil.iso(t0), timeutil.iso(t0)),
    )
    # 180 days later (6 half-lives), both have decayed close to baseline 0.50.
    timeutil.set_now(t0 + timedelta(days=180))
    low_before = load_trust(ctx.business, "agent-low", "fact")
    high_before = load_trust(ctx.business, "agent-high", "fact")
    assert 0.48 < low_before < 0.50
    assert 0.50 < high_before < 0.52

    # A positive outcome on agent-low must RAISE trust above its decayed value, never drop it.
    apply_outcome(ctx.business, "agent-low", "fact", positive=True)
    low_after = load_trust(ctx.business, "agent-low", "fact")
    assert low_after > low_before

    # A negative outcome on agent-high must LOWER trust below its decayed value, never raise it.
    apply_outcome(ctx.business, "agent-high", "fact", positive=False)
    high_after = load_trust(ctx.business, "agent-high", "fact")
    assert high_after < high_before


# ---- 2. `between` filter pushed into semantic vector scans ----


def test_between_filter_applies_before_semantic_top_k(
    ingatan_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = EmbeddingConfig(provider="local", recall_floor=0.5)
    scope = Scope("tokoku", "claude-a", ingatan_home, timezone="UTC", embeddings=cfg)

    def fake_embed(_cfg: EmbeddingConfig, text: str, *, is_query: bool) -> list[float]:
        if is_query:
            return [1.0, 0.0]
        if "agustus" in text.casefold():
            return [0.85, math.sqrt(1.0 - 0.85 * 0.85)]
        return [0.99, math.sqrt(1.0 - 0.99 * 0.99)]

    monkeypatch.setattr(embed, "_embed_raw", fake_embed)

    with open_context(scope) as ctx:
        # 55 higher-similarity facts in November (> MAX_SEMANTIC_CANDIDATES = 50).
        timeutil.set_now(datetime(2026, 11, 15, 9, 0, 0, tzinfo=timezone.utc))
        for i in range(55):
            r = facts.remember(
                ctx,
                f"Catatan gudang november nomor {i} aman terkendali",
                keywords=["gudang", "november"],
                tier="business",
                check_conflicts=False,
                dedup=False,
            )
            assert r.fact_id is not None

        # 3 slightly lower-similarity facts in August.
        timeutil.set_now(datetime(2026, 8, 15, 9, 0, 0, tzinfo=timezone.utc))
        aug_ids: set[str] = set()
        for i in range(3):
            r = facts.remember(
                ctx,
                f"Catatan gudang agustus nomor {i} aman terkendali",
                keywords=["gudang", "agustus"],
                tier="business",
                check_conflicts=False,
                dedup=False,
            )
            assert r.fact_id is not None
            aug_ids.add(r.fact_id)

        timeutil.set_now(datetime(2026, 11, 20, 9, 0, 0, tzinfo=timezone.utc))
        # Synonym-only query (zero FTS5 lexical overlap with stored facts).
        res = search.recall(
            ctx,
            "pemeriksaan persediaan",
            between=("2026-08-01", "2026-08-31"),
            touch=False,
        )
        assert {h.id for h in res.facts} == aug_ids


# ---- 3. date-phrase tokens don't trigger off_topic_collision / tail_ratio false wipes ----


def test_date_phrase_query_survives_off_topic_collision_on_nontrivial_store(
    ingatan_home: Path,
) -> None:
    scope = Scope("tokoku", "claude-a", ingatan_home, timezone="UTC")
    with open_context(scope) as ctx:
        timeutil.set_now(datetime(2026, 11, 15, 9, 0, 0, tzinfo=timezone.utc))
        target = facts.remember(
            ctx,
            "Omzet toko cabang pusat mencapai Rp 50 juta",
            keywords=["omzet", "cabang"],
            tier="business",
            check_conflicts=False,
        )
        assert target.fact_id is not None
        # Add >= 8 filler facts so MIN_CORPUS_FOR_TAIL_GATE triggers.
        for i in range(9):
            facts.remember(
                ctx,
                f"Jadwal piket kebersihan rak nomor {i} setiap hari kerja",
                keywords=["piket", "rak"],
                tier="business",
                check_conflicts=False,
                dedup=False,
            )

        res = search.recall(ctx, "omzet November 2026", touch=False)
        assert target.fact_id in [h.id for h in res.facts]


# ---- 4 & 5. shared daemon: concurrency cap, rollback, TOCTOU unlink, spawn coalesce, dims ----


def test_shared_server_caps_active_connections_and_cancels_accepted_cleanly(
    ingatan_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(shared, "MAX_PENDING_HANDSHAKES", 4, raising=False)
    monkeypatch.setattr(shared, "MAX_ACTIVE_CONNECTIONS", 2, raising=False)

    gate = threading.Event()
    entered = threading.Event()

    def slow_embed(texts: Sequence[str], **_kwargs: Any) -> list[list[float]]:
        entered.set()
        gate.wait(5)
        return [[1.0, 0.0] for _ in texts]

    monkeypatch.setattr(local, "embed", slow_embed)
    srv_thread = threading.Thread(
        target=shared.serve, kwargs={"idle_unload_seconds": 0}, daemon=True
    )
    srv_thread.start()
    try:
        deadline = time.monotonic() + 5.0
        while shared.status() is None and time.monotonic() < deadline:
            time.sleep(0.02)
        state = shared._read_state()
        assert state is not None

        # Open 2 authenticated connections holding active_slots, plus 2 more waiting.
        socks = [shared._connect(state, 5.0) for _ in range(2)]
        try:
            payload = json.dumps({"op": "embed", "texts": ["a"]}).encode("utf-8")
            frame = len(payload).to_bytes(4, "big") + payload
            socks[0].sendall(frame)
            assert entered.wait(5)
            # Third connection cannot be accepted into a handler thread while 2 slots are held.
            extra = socket.create_connection(("127.0.0.1", state.port), timeout=5)
            try:
                time.sleep(0.3)
                handlers = sum("ingatan-shared-handle" in t.name for t in threading.enumerate())
                assert handlers <= 2
            finally:
                extra.close()
        finally:
            gate.set()
            for s in socks:
                s.close()
    finally:
        shared.stop()
        srv_thread.join(5)

    # cancel_accepted rolls back _active and both semaphores cleanly so drain() returns at once.
    server = shared._Server(b"x" * 32)
    assert server.active_slots.acquire(blocking=False)
    assert server.handshakes.acquire(blocking=False)
    server.accepted()
    server.cancel_accepted()
    started = time.monotonic()
    server.drain(5.0)
    assert time.monotonic() - started < 0.5


def test_shared_unlink_if_owned_preserves_replacement_state_file(ingatan_home: Path) -> None:
    path = shared.state_file(ingatan_home)
    old_token = b"a" * 32
    new_token = b"b" * 32
    shared._write_state(path, shared._State(pid=os.getpid(), port=12345, token=new_token))
    shared._unlink_if_owned(path, old_token)
    assert path.exists()
    assert shared._read_state(ingatan_home) == shared._State(
        pid=os.getpid(), port=12345, token=new_token
    )
    shared._unlink_if_owned(path, new_token)
    assert not path.exists()


def test_shared_embed_coalesces_concurrent_spawns(
    ingatan_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spawns: list[int] = []
    started: list[threading.Thread] = []

    def fake_embed(texts: Sequence[str], **_kwargs: Any) -> list[list[float]]:
        return [[float(len(t)), 1.0] for t in texts]

    def fake_spawn(idle: int) -> None:
        spawns.append(idle)
        time.sleep(0.15)
        t = threading.Thread(
            target=shared.serve, kwargs={"idle_unload_seconds": 0}, daemon=True
        )
        t.start()
        started.append(t)

    monkeypatch.setattr(local, "embed", fake_embed)
    monkeypatch.setattr(shared, "_spawn", fake_spawn)
    monkeypatch.setattr(shared, "_last_spawn", float("-inf"))
    monkeypatch.setattr(shared, "_spawn_event", None)

    results: list[list[list[float]]] = []
    errors: list[BaseException] = []
    barrier = threading.Barrier(4)

    def worker(idx: int) -> None:
        try:
            barrier.wait(5)
            res = shared.embed(
                [f"msg-{idx}"],
                model_name="",
                model_dir="",
                threads=2,
                idle_unload_seconds=300,
                timeout=5.0,
            )
            results.append(res)
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(10)
    try:
        assert errors == []
        assert len(results) == 4
        assert len(spawns) == 1
    finally:
        shared.stop()
        for t in started:
            t.join(5)


def test_shared_request_rejects_zero_or_bool_dims(
    ingatan_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = shared.state_file(ingatan_home)
    shared._write_state(path, shared._State(pid=os.getpid(), port=54321, token=b"c" * 32))
    for bad_header in (
        {"ok": True, "dims": 0, "count": 1},
        {"ok": True, "dims": True, "count": 1},
        {"ok": True, "dims": 2, "count": True},
    ):
        monkeypatch.setattr(
            shared, "_call", lambda *_a, _h=bad_header, **_k: (_h, b"")
        )
        with pytest.raises(shared.Unavailable, match="wrong shape"):
            shared.request(["hello"], model_name="", model_dir="", threads=2, timeout=2.0)


# ---- 6. local.py & embed.py: NaN rejection, redirect check, O_NOFOLLOW, mid-encode idle ----


def test_embed_rejects_nan_and_does_not_poison_query_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = EmbeddingConfig(provider="local")
    calls = 0

    def flaky(_cfg: EmbeddingConfig, _text: str, *, is_query: bool) -> list[float]:
        nonlocal calls
        calls += 1
        if calls == 1:
            return [float("nan"), 1.0]
        return [1.0, 0.0]

    monkeypatch.setattr(embed, "_embed_raw", flaky)
    assert embed.embed_text(cfg, "nan query test", is_query=True) is None
    assert "non-finite" in embed.last_embed_error()
    # Second call must NOT hit a poisoned empty cache entry.
    assert embed.embed_text(cfg, "nan query test", is_query=True) == [1.0, 0.0]
    assert calls == 2


def test_semantic_prf_scores_ignores_nan_query_vec(ingatan_home: Path) -> None:
    cfg = EmbeddingConfig(provider="local")
    scope = Scope("tokoku", "claude-a", ingatan_home, embeddings=cfg)
    with open_context(scope) as ctx:
        r = facts.remember(ctx, "Fakta contoh", keywords=["contoh"], tier="business")
        assert r.fact_id is not None
        embed.store_fact_embedding(ctx.business, r.fact_id, "Fakta contoh", cfg, vector=[1.0, 0.0])
        scores, rows = embed.semantic_prf_scores(
            ctx,
            [float("nan"), 1.0],
            [r.fact_id],
            validity_sql=search.is_valid_sql("f"),
            time_param=timeutil.iso(timeutil.now()),
        )
        assert scores == {} and rows == {}


def test_local_pull_blocks_unsafe_redirect_and_symlink_part(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    payload = b"hello-model"
    spec = local.ModelFile(
        name="model.onnx",
        repo="org/tiny",
        revision="0" * 40,
        path="onnx/model.onnx",
        sha256=hashlib.sha256(payload).hexdigest(),
        size=len(payload),
    )
    tok_spec = local.ModelFile(
        name="sentencepiece.bpe.model",
        repo="org/tiny",
        revision="0" * 40,
        path="sentencepiece.bpe.model",
        sha256=hashlib.sha256(payload).hexdigest(),
        size=len(payload),
    )
    model = local.LocalModel(
        name="org/tiny", dims=3, max_tokens=8, weights=spec, tokenizer=tok_spec, summary="tiny"
    )
    monkeypatch.setitem(local.LOCAL_MODELS, model.name, model)

    mode = {"redirect": True}

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if mode["redirect"]:
                self.send_response(302)
                self.send_header("Location", "http://example.invalid/evil.bin")
                self.end_headers()
            else:
                self.send_response(200)
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

        def log_message(self, format: str, *args: Any) -> None:
            pass

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    endpoint = f"http://127.0.0.1:{srv.server_address[1]}"
    try:
        # 1. Unsafe http://public redirect must be refused.
        with pytest.raises(IngatanError, match="use https"):
            local.pull(model.name, tmp_path / "models", endpoint=endpoint, timeout=5.0)

        # 2. Pre-planted `.part` symlink must not be written through on POSIX.
        if sys.platform != "win32":
            mode["redirect"] = False
            victim = tmp_path / "victim.txt"
            victim.write_text("untouched", encoding="utf-8")
            folder = local.model_folder(tmp_path / "models", model)
            folder.mkdir(parents=True, exist_ok=True)
            (folder / "model.onnx.part").symlink_to(victim)
            fetched = local.pull(model.name, tmp_path / "models", endpoint=endpoint, timeout=5.0)
            assert len(fetched) == 2
            assert victim.read_text(encoding="utf-8") == "untouched"
    finally:
        srv.shutdown()
        srv.server_close()
        t.join(5)


def test_local_idle_timer_does_not_unload_mid_encode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    started = threading.Event()
    resume = threading.Event()

    class SlowLoaded:
        def encode(self, texts: Sequence[str]) -> list[list[float]]:
            started.set()
            resume.wait(5)
            return [[1.0, 0.0] for _ in texts]

    monkeypatch.setattr(local, "_load", lambda *_a: SlowLoaded())
    out: list[list[list[float]]] = []

    def run_embed() -> None:
        out.append(local.embed(["hello"], model_dir=tmp_path, idle_unload_seconds=1))

    t = threading.Thread(target=run_embed)
    t.start()
    assert started.wait(5)
    try:
        # Simulate idle timer firing mid-encode with stale _last_used.
        monkeypatch.setattr(local, "_idle_limit", 1)
        monkeypatch.setattr(local, "_last_used", time.monotonic() - 100.0)
        local._on_idle()
        assert local._loaded is not None  # kept alive while encode() is in flight
    finally:
        resume.set()
        t.join(5)
        local.unload()
    assert out == [[[1.0, 0.0]]]


# ---- 7. core.py: _notes alias gate, superseded metadata/explain, cross-DB date rank, cache ----


def test_notes_tail_gate_keeps_alias_matched_note(ctx: Context) -> None:
    search.add_alias(ctx, "cod", "bayar di tempat")
    # Insert >= 4 notes so MIN_NOTES_FOR_TAIL_GATE applies.
    notes_data = [
        ("n1.md", "Pembayaran", "Pembayaran COD hanya untuk area Jakarta."),
        ("n2.md", "Kurir", "Metode bayar di tempat berlaku untuk seluruh Jabodetabek."),
        ("n3.md", "Gudang", "Stok kardus disimpan di rak belakang."),
        ("n4.md", "Jadwal", "Jam operasional toko mulai 09.00 WIB."),
        ("n5.md", "Promo", "Diskon akhir pekan berlaku untuk member."),
    ]
    for path, heading, body in notes_data:
        ctx.business.execute(
            "INSERT INTO notes (path, heading, text, file_hash, created_at) "
            "VALUES (?, ?, ?, 'h1', '2026-11-10T00:00:00Z')",
            (path, heading, body),
        )
    res = search.recall(ctx, "cod", notes_limit=5, touch=False)
    paths = {n.path for n in res.notes}
    assert "n1.md" in paths
    assert "n2.md" in paths


def test_local_encode_pretruncates_and_rejects_nan_norm(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen_texts: list[str] = []

    class FakeArr:
        def __init__(self, data: Any) -> None:
            self.data = data

        def __getitem__(self, idx: int) -> FakeArr:
            return FakeArr(self.data[idx])

        def mean(self, axis: int = 0) -> FakeArr:
            return FakeArr(self.data[0])

        def __truediv__(self, other: float) -> FakeArr:
            return FakeArr([x / other for x in self.data])

        def astype(self, _dtype: Any) -> FakeArr:
            return self

        def tolist(self) -> list[float]:
            return list(self.data)

    class FakeNp:
        int64 = int
        float32 = float

        class linalg:
            @staticmethod
            def norm(arr: FakeArr) -> float:
                return math.sqrt(sum(x * x for x in arr.data))

        @staticmethod
        def asarray(val: Any, dtype: Any = None) -> FakeArr:
            return FakeArr(val)

        @staticmethod
        def ones_like(arr: FakeArr) -> FakeArr:
            return arr

        @staticmethod
        def zeros_like(arr: FakeArr) -> FakeArr:
            return arr

    class FakeTok:
        def encode(self, text: str, out_type: type = int) -> list[int]:
            seen_texts.append(text)
            return [1, 2, 3]

    mode = {"nan": False}

    class FakeSess:
        def get_inputs(self) -> list[Any]:
            return [types.SimpleNamespace(name="input_ids")]

        def run(self, _out: Any, _feed: Any) -> list[Any]:
            vec = [float("nan"), 1.0] if mode["nan"] else [3.0, 4.0]
            return [FakeArr([[vec]])]

    monkeypatch.setattr(local, "load_numpy", lambda: FakeNp)
    loaded = local._Loaded(local.resolve(""), FakeSess(), FakeTok())
    huge = "x" * 25_000
    vecs = loaded.encode([huge])
    assert len(seen_texts[0]) == loaded.model.max_tokens * 16
    assert abs(vecs[0][0] - 0.6) < 1e-6 and abs(vecs[0][1] - 0.8) < 1e-6

    mode["nan"] = True
    with pytest.raises(RuntimeError, match="non-finite"):
        loaded.encode(["trigger nan"])


def test_superseded_successor_uses_successor_metadata_and_populates_explain(
    ctx: Context,
) -> None:
    t_now = datetime(2026, 11, 20, 10, 0, 0, tzinfo=timezone.utc)
    timeutil.set_now(t_now)
    old = facts.remember(
        ctx,
        "Ongkir ke Bandung memakai JNE Rp10.000",
        keywords=["ongkir", "jne", "bandung"],
        tier="business",
        kind="volatile",
        check_conflicts=False,
    ).fact_id
    new = facts.remember(
        ctx,
        "Tarif luar kota sekarang memakai SiCepat Rp12.000",
        keywords=["tarif", "sicepat"],
        tier="business",
        kind="stable",
        pinned=True,
        check_conflicts=False,
    ).fact_id
    assert old and new
    # Make `old` overdue and heavily misleading; `new` is fresh, pinned, and clean.
    ctx.business.execute(
        "UPDATE facts SET review_after = '2026-10-01T00:00:00Z' WHERE id = ?", (old,)
    )
    for idx in range(3):
        ctx.business.execute(
            "INSERT INTO fact_feedback (fact_id, outcome, agent, session, ts) "
            "VALUES (?, 'misleading', 'claude-a', ?, ?)",
            (old, f"s{idx}", timeutil.iso(t_now)),
        )
    facts.supersede(ctx, old, new)

    res = search.recall(ctx, "ongkir JNE Bandung", touch=False, explain=True)
    assert [h.id for h in res.facts] == [new]
    assert res.facts[0].replaces == old
    exp = res.explanations[new]
    assert exp.coverage_bonus > 0
    assert exp.role_boost > 0  # reflects `new`'s pinned=True
    assert exp.overdue_factor == 1.0  # NOT penalized by `old`'s overdue review_after
    assert exp.feedback_factor == 1.0  # NOT penalized by `old`'s misleading feedback
    expected = (
        (sum(s.rrf_delta for s in exp.signals.values()) + exp.coverage_bonus + exp.role_boost)
        * exp.freshness_factor
        * exp.overdue_factor
        * exp.usage_factor
        * exp.feedback_factor
    )
    assert abs(exp.final_score - expected) < 1e-12


def test_window_membership_ranks_globally_across_business_and_global_dbs(
    ingatan_home: Path,
) -> None:
    scope = Scope("tokoku", "claude-a", ingatan_home, timezone="UTC")
    with open_context(scope) as ctx:
        timeutil.set_now(datetime(2026, 11, 5, 10, 0, 0, tzinfo=timezone.utc))
        biz_old = facts.remember(
            ctx,
            "Laporan stok mingguan cabang utama",
            keywords=["laporan", "stok"],
            tier="business",
            check_conflicts=False,
        ).fact_id
        timeutil.set_now(datetime(2026, 11, 15, 10, 0, 0, tzinfo=timezone.utc))
        glob_new = facts.remember(
            ctx,
            "Laporan stok mingguan standar perusahaan",
            keywords=["laporan", "stok"],
            tier="global",
            check_conflicts=False,
        ).fact_id
        assert biz_old and glob_new

        window, _ = parse_query_date_window(
            "November 2026", reference=timeutil.now(), tz_name="UTC"
        )
        assert window is not None
        pool = {
            biz_old: search_core._Candidate(
                ctx.business.execute("SELECT * FROM facts WHERE id = ?", (biz_old,)).fetchone(),
                ctx.business,
            ),
            glob_new: search_core._Candidate(
                ctx.glob.execute("SELECT * FROM facts WHERE id = ?", (glob_new,)).fetchone(),
                ctx.glob,
            ),
        }
        scores = search_core._window_membership(pool, window)
        # Newer global fact (Nov 15) must strictly outscore older business fact (Nov 5).
        assert scores[glob_new] > scores[biz_old]


def test_entity_counts_cache_updates_across_same_minute_valid_to(ctx: Context) -> None:
    t0 = datetime(2026, 11, 15, 10, 0, 10, tzinfo=timezone.utc)
    timeutil.set_now(t0)
    fid = facts.remember(
        ctx,
        "Promo flash sale toko alpha",
        entities=["Toko Alpha"],
        keywords=["promo"],
        tier="business",
        check_conflicts=False,
    ).fact_id
    assert fid is not None
    # Expire 20 seconds later (within the exact same YYYY-MM-DDTHH:MM minute!).
    ctx.business.execute(
        "UPDATE facts SET valid_to = ? WHERE id = ?",
        (timeutil.iso(t0 + timedelta(seconds=20)), fid),
    )
    assert "toko alpha" in search.entity_counts(ctx, timeutil.iso(t0))
    assert "toko alpha" not in search.entity_counts(ctx, timeutil.iso(t0 + timedelta(seconds=25)))


# ---- 8. assemble_recall budget cap ----


def test_assemble_recall_never_dumps_all_ids_on_tiny_budget() -> None:
    hits = [
        search.FactHit(
            id=f"f_{i:012x}",
            text=f"Fakta operasional panjang nomor {i} dengan banyak kata.",
            tier="business",
            source={},
            date="2026-11-15",
            status="valid",
            entities=[],
            keywords=[],
            score=1.0 - i * 0.01,
        )
        for i in range(20)
    ]
    res = search.RecallResult(facts=hits)
    plan = assemble_recall(
        res,
        max_tokens=1,
        format_full=lambda h: f"[{h.id}] {h.text}",
        format_compact=lambda h: f"[{h.id}] {h.text[:30]}",
        format_related=lambda h: f"[{h.id}]",
        format_note=lambda n: n.text,
    )
    assert plan.full == ()
    assert plan.compact == ()
    assert len(plan.id_only) == 1
    assert plan.id_only == (hits[0].id,)


# ---- 9. feedback: decayed helpful rating & malformed timestamp ----


def test_feedback_ignores_decayed_helpful_session_and_malformed_ts(ctx: Context) -> None:
    t_now = datetime(2026, 11, 15, 10, 0, 0, tzinfo=timezone.utc)
    timeutil.set_now(t_now)
    fid = facts.remember(
        ctx, "Aturan pengiriman toko", keywords=["aturan"], tier="business"
    ).fact_id
    assert fid is not None
    old_ts = timeutil.iso(t_now - timedelta(days=365))
    ctx.business.execute(
        "INSERT INTO fact_feedback (fact_id, outcome, agent, session, ts) VALUES "
        "(?, 'helpful', 'claude-a', 'sess-ancient', ?), "
        "(?, 'helpful', 'claude-a', 'sess-fresh', ?), "
        "(?, 'helpful', 'claude-a', 'sess-bad', 'not-a-timestamp')",
        (fid, old_ts, fid, timeutil.iso(t_now), fid),
    )
    summary = feedback_for_fact(ctx, fid, reference=t_now)
    assert summary.total_ratings == 2  # malformed timestamp skipped cleanly
    assert summary.positive_sessions == 1  # ancient decayed session does not count
    assert feedback_factor(summary) == 1.0  # needs >= 2 active sessions


# ---- 10. dates.py: invalid first match & comma before year ----


def test_dates_skips_invalid_first_match_and_handles_comma_before_year() -> None:
    ref = datetime(2026, 11, 12, 10, 0, 0, tzinfo=timezone.utc)
    win, rest = parse_query_date_window(
        "rapat 2026-02-30 atau 2026-03-01", reference=ref, tz_name="UTC"
    )
    assert win is not None
    assert (win.start_date, win.end_date) == ("2026-03-01", "2026-03-01")
    assert "2026-03-01" not in rest

    win2, rest2 = parse_query_date_window("promo 15 Nov, 2025", reference=ref, tz_name="UTC")
    assert win2 is not None
    assert (win2.start_date, win2.end_date) == ("2025-11-15", "2025-11-15")
    assert rest2 == "promo"


# ---- 11. remote embed_batch batching, fallback & single redact ----


def test_remote_embed_batch_uses_single_http_call_and_redacts() -> None:
    requests_seen: list[dict[str, Any]] = []
    fail_batch = {"enabled": False}

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            requests_seen.append(body)
            inp = body.get("input")
            if isinstance(inp, list):
                if fail_batch["enabled"]:
                    self.send_response(400)
                    self.end_headers()
                    return
                embs = [[float(i + 1), 0.0] for i in range(len(inp))]
                out = json.dumps({"embeddings": embs}).encode("utf-8")
            else:
                out = json.dumps({"embeddings": [[1.0, 0.0]]}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)

        def log_message(self, format: str, *args: Any) -> None:
            pass

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    cfg = EmbeddingConfig(
        provider="ollama",
        model="nomic-embed-text",
        api_base=f"http://127.0.0.1:{srv.server_address[1]}",
        timeout=5.0,
    )
    try:
        secret = "sk-proj-1234567890abcdefghijklmnop"
        vecs = embed.embed_batch(cfg, [f"token {secret}", "", "second item", "third item"])
        assert len(requests_seen) == 1  # batched in 1 HTTP call (empty text skipped)
        sent = requests_seen[0]["input"]
        assert isinstance(sent, list) and len(sent) == 3
        assert secret not in sent[0]
        assert vecs[1] is None
        assert vecs[0] is not None and vecs[2] is not None and vecs[3] is not None

        # When batch endpoint returns 400, fallback cleanly embeds each item.
        requests_seen.clear()
        fail_batch["enabled"] = True
        vecs2 = embed.embed_batch(cfg, ["alpha", "beta"])
        assert len(requests_seen) == 3  # 1 failed batch + 2 individual fallbacks
        assert all(v is not None for v in vecs2)
    finally:
        srv.shutdown()
        srv.server_close()
        t.join(5)


def test_embed_text_redacts_remote_query_only_once(monkeypatch: pytest.MonkeyPatch) -> None:
    count = 0
    real_redact = embed.redact

    def counting_redact(value: str) -> str:
        nonlocal count
        count += 1
        return real_redact(value)

    monkeypatch.setattr(embed, "redact", counting_redact)
    monkeypatch.setattr(embed, "_embed_ollama", lambda *_a, **_k: [1.0, 0.0])
    cfg = EmbeddingConfig(provider="ollama", model="nomic-embed-text")
    vec = embed.embed_text(cfg, "query sekali redact", is_query=True)
    assert vec == [1.0, 0.0]
    assert count == 1
