"""Cross-branch integration tests for Wave 1-3 upgrades."""

from __future__ import annotations

import dataclasses
import json
import sqlite3
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from ingatan import brief, facts, search
from ingatan.cli.commands import app
from ingatan.errors import ConfigError
from ingatan.mcp.formatters import focus_dialogue_text
from ingatan.scope import Context, EmbeddingConfig, Scope, open_context, resolve_scope
from ingatan.search import _cache, embed
from ingatan.search.focus import ContextFocusConfig

MakeContext = Callable[..., Context]


def _snapshot_dir(folder: Path) -> dict[str, bytes]:
    return {
        str(path.relative_to(folder)): path.read_bytes()
        for path in sorted(folder.rglob("*"))
        if path.is_file()
    }


def test_lessons_cli_is_read_only_and_strictly_isolated(
    ingatan_home: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("INGATAN_HOME", str(ingatan_home))
    scope_a = Scope("toko-a", "agent-a", ingatan_home)
    scope_b = Scope("toko-b", "agent-b", ingatan_home)
    with open_context(scope_a) as ctx_a:
        shared_res = facts.remember(
            ctx_a,
            "Pembayaran utama tokoku memakai transfer bank.",
            tier="business",
        )
        priv_res = facts.remember(
            ctx_a,
            "Catatan privat agen-a rahasia internal.",
            tier="agent",
        )
        assert shared_res.fact_id and priv_res.fact_id
        facts.confirm(ctx_a, shared_res.fact_id, reason="diverifikasi pengguna")
        facts.confirm(ctx_a, priv_res.fact_id, reason="diverifikasi agen-a")
        facts.retract(ctx_a, priv_res.fact_id, reason="sudah tidak berlaku")
    with open_context(scope_b) as ctx_b:
        other_res = facts.remember(
            ctx_b,
            "Jadwal kirim toko-b setiap Selasa pagi.",
            tier="business",
        )
        assert other_res.fact_id
        facts.confirm(ctx_b, other_res.fact_id, reason="diverifikasi toko-b")

    before = _snapshot_dir(ingatan_home)
    runner = CliRunner()

    res_md = runner.invoke(
        app,
        [
            "lessons",
            "--business",
            "toko-a",
            "--agent",
            "agent-a",
            "--half-life-days",
            "14",
            "--min-corroboration",
            "2",
            "--max-dead-ends",
            "5",
        ],
    )
    assert res_md.exit_code == 0, res_md.output
    assert "# Lessons" in res_md.output
    assert "Pembayaran utama tokoku" in res_md.output
    assert "Catatan privat agen-a" in res_md.output
    assert "Jadwal kirim toko-b" not in res_md.output

    res_json = runner.invoke(
        app,
        ["lessons", "--business", "toko-a", "--agent", "agent-other", "--format", "json"],
    )
    assert res_json.exit_code == 0, res_json.output
    payload = json.loads(res_json.output)
    assert payload["counts"]["preferred"] == 1
    assert payload["counts"]["corrections"] == 0
    assert "Catatan privat agen-a" not in res_json.output
    assert "Jadwal kirim toko-b" not in res_json.output

    res_bad = runner.invoke(
        app,
        ["lessons", "--business", "toko-a", "--agent", "agent-a", "--format", "yaml"],
    )
    assert res_bad.exit_code == 1

    # Folder must remain byte-for-byte identical across all read-only CLI runs.
    assert _snapshot_dir(ingatan_home) == before


def test_static_provider_and_wave3_config_validation(
    ingatan_home: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / ".ingatan.toml").write_text(
        'business = "tokoku"\nagent = "budi"\n'
        "[embeddings]\n"
        f'static_table = "{(tmp_path / "untrusted.istv").as_posix()}"\n'
        'reranker = "local"\n'
        'reranker_model = "evil-model"\n'
        f'reranker_model_dir = "{(tmp_path / "evil-dir").as_posix()}"\n'
        "reranker_multilingual = true\n"
        "reranker_timeout_ms = 10000\n"
        "[recall]\n"
        'fusion = "magnitude"\n'
        "lexical_prf = true\n"
        "touch_throttle_seconds = 999.0\n"
        "[brief]\n"
        "actr_alpha = 1.5\n",
        encoding="utf-8",
    )
    ingatan_home.mkdir(parents=True, exist_ok=True)
    (ingatan_home / "config.toml").write_text(
        '[embeddings]\nprovider = "static"\nreranker = "none"\nreranker_timeout_ms = 200\n'
        "[recall]\ntouch_throttle_seconds = 30.0\n",
        encoding="utf-8",
    )
    env = {"INGATAN_HOME": str(ingatan_home)}
    scope = resolve_scope(repo, env=env)
    err = capsys.readouterr().err
    assert scope.embeddings.provider == "static"
    assert scope.embeddings.static_table == ""
    assert scope.embeddings.reranker == "none"
    assert scope.embeddings.reranker_model == ""
    assert scope.embeddings.reranker_model_dir == ""
    assert scope.embeddings.reranker_multilingual is False
    assert scope.embeddings.reranker_timeout_ms == 200
    assert scope.fusion == "magnitude"
    assert scope.lexical_prf is True
    assert scope.touch_throttle_seconds == 30.0
    assert scope.actr_alpha == 1.5
    for ignored in (
        "static_table",
        "reranker",
        "reranker_model",
        "reranker_model_dir",
        "reranker_multilingual",
        "reranker_timeout_ms",
        "touch_throttle_seconds",
    ):
        assert ignored in err, f"Expected warning for {ignored!r}, got: {err}"

    # Project `.ingatan.toml` provider="static" warning cites local table path, not remote upload.
    static_repo = tmp_path / "static-repo"
    static_repo.mkdir()
    (static_repo / ".ingatan.toml").write_text(
        'business = "tokoku"\nagent = "budi"\n[embeddings]\nprovider = "static"\n',
        encoding="utf-8",
    )
    (ingatan_home / "config.toml").write_text("", encoding="utf-8")
    static_scope = resolve_scope(static_repo, env=env)
    static_err = capsys.readouterr().err
    assert static_scope.embeddings.provider == "none"
    assert "local table path" in static_err
    assert "off this machine" not in static_err

    # Absent static table fails open cleanly (FTS5 recall still works).
    assert embed.embed_text(scope.embeddings, "uji coba") is None
    with open_context(scope) as ctx:
        fid = facts.remember(ctx, "Tarif kurir reguler dua belas ribu.", tier="business").fact_id
        assert fid
        res = search.recall(ctx, "tarif kurir reguler", touch=False)
        assert [hit.id for hit in res.facts] == [fid]

    # Invalid static_table / reranker_model_dir relative paths rejected.
    with pytest.raises(ConfigError):
        resolve_scope(repo, env={**env, "INGATAN_STATIC_TABLE": "relative/table.istv"})
    with pytest.raises(ConfigError):
        resolve_scope(repo, env={**env, "INGATAN_RERANKER_MODEL_DIR": "relative/reranker"})

    # Invalid/unbounded fusion, throttle, actr_alpha, and reranker rejected.
    bad_repo = tmp_path / "bad"
    bad_repo.mkdir()
    for bad_toml in (
        'business = "tokoku"\nagent = "budi"\n[recall]\nfusion = "magic"\n',
        'business = "tokoku"\nagent = "budi"\n[recall]\ntouch_throttle_seconds = -1\n',
        'business = "tokoku"\nagent = "budi"\n[recall]\ntouch_throttle_seconds = 3601\n',
        'business = "tokoku"\nagent = "budi"\n[brief]\nactr_alpha = -0.5\n',
        'business = "tokoku"\nagent = "budi"\n[brief]\nactr_alpha = 11.0\n',
    ):
        (bad_repo / ".ingatan.toml").write_text(bad_toml, encoding="utf-8")
        with pytest.raises(ConfigError):
            resolve_scope(bad_repo, env=env)
    with pytest.raises(ConfigError):
        resolve_scope(repo, env={**env, "INGATAN_RERANKER": "remote"})


def test_recall_reranker_wiring_fail_open_and_transaction_guard(
    make_ctx: MakeContext,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    ctx = make_ctx()
    fid_a = facts.remember(
        ctx,
        "Laporan penjualan tokoku bulan Mei sangat lengkap.",
        keywords=["laporan", "penjualan"],
        tier="business",
    ).fact_id
    fid_b = facts.remember(
        ctx,
        "Laporan penjualan tokoku arsip lama.",
        keywords=["laporan", "penjualan"],
        tier="business",
    ).fact_id
    assert fid_a and fid_b

    baseline = [h.id for h in search.recall(ctx, "laporan penjualan tokoku", touch=False).facts]
    assert set(baseline) == {fid_a, fid_b}
    first, second = baseline[0], baseline[1]

    class ReverseReranker:
        def __init__(self) -> None:
            self.calls = 0

        def score(self, query: str, documents: Sequence[str]) -> Sequence[float]:
            self.calls += 1
            return [0.1 if i == 0 else 0.9 for i in range(len(documents))]

    rev = ReverseReranker()
    reranked = search.recall(ctx, "laporan penjualan tokoku", touch=False, reranker=rev)
    assert rev.calls == 1
    assert [h.id for h in reranked.facts[:2]] == [second, first]

    # core.py must never pass embedding `model_dir` into RerankConfig.
    from ingatan.search import rerank as rerank_mod

    seen_dirs: list[str] = []
    orig_rr = rerank_mod.rerank_candidates

    def spy_rr(*args: Any, **kwargs: Any) -> Any:
        seen_dirs.append(kwargs["config"].model_dir)
        return orig_rr(*args, **kwargs)

    monkeypatch.setattr(rerank_mod, "rerank_candidates", spy_rr)
    embed_only_dir = str(tmp_path / "embed-models")
    rerank_only_dir = str(tmp_path / "rerank-models")
    iso_scope = dataclasses.replace(
        ctx.scope,
        embeddings=EmbeddingConfig(
            reranker="local",
            model_dir=embed_only_dir,
            reranker_model_dir="",
        ),
    )
    iso_ctx = Context(iso_scope, ctx.business, ctx.glob)
    res_no_rr_dir = search.recall(iso_ctx, "laporan penjualan tokoku", touch=False)
    assert seen_dirs[-1] == ""
    assert [h.id for h in res_no_rr_dir.facts[:2]] == [first, second]

    iso_scope_2 = dataclasses.replace(
        ctx.scope,
        embeddings=EmbeddingConfig(
            reranker="local",
            model_dir=embed_only_dir,
            reranker_model_dir=rerank_only_dir,
        ),
    )
    iso_ctx_2 = Context(iso_scope_2, ctx.business, ctx.glob)
    search.recall(iso_ctx_2, "laporan penjualan tokoku", touch=False)
    assert seen_dirs[-1] == rerank_only_dir
    monkeypatch.setattr(rerank_mod, "rerank_candidates", orig_rr)

    class BoomReranker:
        def score(self, query: str, documents: Sequence[str]) -> Sequence[float]:
            raise RuntimeError("boom")

    after_boom = search.recall(
        ctx, "laporan penjualan tokoku", touch=False, reranker=BoomReranker()
    )
    assert [h.id for h in after_boom.facts[:2]] == [first, second]

    class SlowReranker:
        def score(self, query: str, documents: Sequence[str]) -> Sequence[float]:
            time.sleep(0.25)
            return [0.9 for _ in documents]

    tight_scope = dataclasses.replace(
        ctx.scope,
        embeddings=EmbeddingConfig(reranker="none", reranker_timeout_ms=20),
    )
    tight_ctx = Context(tight_scope, ctx.business, ctx.glob)
    after_timeout = search.recall(
        tight_ctx, "laporan penjualan tokoku", touch=False, reranker=SlowReranker()
    )
    assert [h.id for h in after_timeout.facts[:2]] == [first, second]

    # Never invoke reranker inside an open SQLite transaction.
    rev_tx = ReverseReranker()
    ctx.business.execute("BEGIN")
    try:
        inside_tx = search.recall(ctx, "laporan penjualan tokoku", touch=False, reranker=rev_tx)
        assert rev_tx.calls == 0
        assert [h.id for h in inside_tx.facts[:2]] == [first, second]
    finally:
        ctx.business.execute("ROLLBACK")


def test_drop_and_clear_caches_flush_embed_matrix_and_targeted_df(
    make_ctx: MakeContext,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ctx = make_ctx()
    fid = facts.remember(
        ctx, "Kebijakan retur pelanggan tokoku tujuh hari.", entities=["TokoSatu"], tier="business"
    ).fact_id
    assert fid

    # Populate targeted entity DF cache and confirm second call returns cached value.
    df1 = _cache.entity_doc_freqs_for(ctx, ["tokosatu"])
    assert df1 == {"tokosatu": 1}
    target_key = next(k for k in _cache._entity_df_targeted_cache if k[-1] == "tokosatu")
    conns_ref, _val, bounds_ref = _cache._entity_df_targeted_cache[target_key]
    _cache._entity_df_targeted_cache[target_key] = (conns_ref, 42, bounds_ref)
    assert _cache.entity_doc_freqs_for(ctx, ["tokosatu"]) == {"tokosatu": 42}
    _cache._entity_df_targeted_cache[target_key] = (conns_ref, 1, bounds_ref)

    # Spy on embed cache hooks to verify cross-module cleanup.
    dropped: list[sqlite3.Connection] = []
    cleared: list[bool] = []
    monkeypatch.setattr(embed, "drop_matrix_cache", lambda conn: dropped.append(conn) or 0)
    monkeypatch.setattr(embed, "clear_matrix_cache", lambda: cleared.append(True) or 0)

    _cache.drop_connection_caches(ctx.business)
    assert ctx.business in dropped
    assert not any(ctx.business in entry[0] for entry in _cache._entity_df_targeted_cache.values())

    _cache.clear_caches()
    assert cleared == [True]
    assert not _cache._entity_df_targeted_cache


def test_has_superseded_uses_facts_live_superseded_and_pre_0026_fallback(
    make_ctx: MakeContext,
) -> None:
    ctx = make_ctx()
    old_id = facts.remember(ctx, "Harga paket awal seratus ribu.", tier="business").fact_id
    new_id = facts.remember(
        ctx, "Harga paket baru seratus dua puluh ribu.", tier="business"
    ).fact_id
    assert old_id and new_id
    facts.supersede(ctx, old_id, new_id)

    plan_rows = ctx.business.execute(
        "EXPLAIN QUERY PLAN "
        "SELECT 1 FROM facts f INDEXED BY facts_live_superseded "
        "WHERE f.superseded_by IS NOT NULL AND f.retracted_at IS NULL "
        f"AND {ctx.visible_sql(ctx.business, alias='f')} LIMIT 1",
        ctx.params,
    ).fetchall()
    plan_text = " ".join(str(row[3]) for row in plan_rows)
    assert "facts_live_superseded" in plan_text
    assert _cache._has_superseded(ctx) is True

    # Simulate pre-0026 DB lacking `facts_live_superseded`.
    ctx.business.execute("DROP INDEX facts_live_superseded")
    _cache.clear_caches()
    assert _cache._has_superseded(ctx) is True


def test_focus_helper_and_actr_brief_opt_in(
    make_ctx: MakeContext,
    frozen_clock: Any,
) -> None:
    # Opt-in focus helper compresses long dialogue while preserving the relevant turn.
    filler_turns = [
        f"Assistant: Pembahasan umum nomor {i} mengenai arsip gudang dan inventaris lama."
        for i in range(12)
    ]
    dialogue = (
        "2026-12-01\n"
        "User: Berapa biaya pengiriman ekspres ke Bandung?\n"
        + "\n".join(filler_turns)
        + "\nAssistant: Biaya pengiriman ekspres ke Bandung adalah Rp 25.000 per kg."
    )
    assert len(dialogue) >= 900
    compressed = focus_dialogue_text(
        "biaya pengiriman ekspres Bandung",
        dialogue,
        config=ContextFocusConfig(enabled=True, min_dialogue_chars=400, max_assistant_turns=1),
    )
    assert "Rp 25.000" in compressed
    assert len(compressed) < len(dialogue)

    # Default brief (actr_alpha=0.0) stays untouched; opt-in actr_alpha promotes reinforced fact.
    ctx = make_ctx()
    old_reinf = facts.remember(
        ctx,
        "Fakta lama yang sering diperkuat tentang standar pengiriman gudang barat.",
        tier="business",
    ).fact_id
    assert old_reinf
    frozen_clock.advance(days=10)
    mid_texts = [
        "Printer resi kasir berada di meja belakang dekat rak kardus.",
        "Nomor ekstensi satpam lobi utama adalah sambungan dua ratus.",
        "Suplai kopi ruang istirahat diisi ulang setiap Jumat sore.",
    ]
    mid_ids: list[str] = []
    for txt in mid_texts:
        mid = facts.remember(ctx, txt, tier="business").fact_id
        assert mid
        mid_ids.append(mid)
        frozen_clock.advance(days=1)
    newest_id = facts.remember(
        ctx,
        "Fakta paling baru hari ini tentang jadwal buka cabang selatan.",
        tier="business",
    ).fact_id
    assert newest_id

    # Simulate recent reinforcement on the older fact (same `now` day after advance).
    from ingatan import timeutil

    frozen_clock.advance(days=1)
    reinf_stamp = timeutil.iso(timeutil.now())
    ctx.business.execute(
        "UPDATE facts SET use_count = 1, last_used = ? WHERE id = ?",
        (reinf_stamp, old_reinf),
    )
    default_brief = brief.build(ctx, offer_episodes=False, budget=130)
    assert ctx.scope.actr_alpha == 0.0
    assert old_reinf in default_brief  # default orders by use_count first

    # ACT-R enabled scope keeps the newest recency head AND promotes the reinforced older fact.
    ctx.business.execute(
        "UPDATE facts SET use_count = 0, last_used = NULL WHERE id != ?", (old_reinf,)
    )
    actr_ctx = Context(dataclasses.replace(ctx.scope, actr_alpha=5.0), ctx.business, ctx.glob)
    actr_brief = brief.build(actr_ctx, offer_episodes=False, budget=130)
    assert newest_id in actr_brief  # newest recency head preserved
    assert old_reinf in actr_brief  # reinforced older fact promoted into tight budget

    # When everything fits (no overflow), rank order (use_count) is preserved even with actr_alpha.
    rule_id = facts.remember(
        ctx, "Selalu kirim nota PDF setelah pembayaran lunas.", category="rule", tier="business"
    ).fact_id
    assert rule_id
    full_default = brief.build(ctx, offer_episodes=False, budget=600)
    full_actr = brief.build(actr_ctx, offer_episodes=False, budget=600)
    assert rule_id in full_actr
    assert full_actr.index(rule_id) < full_actr.index(newest_id)
    assert full_actr.index(old_reinf) < full_actr.index(newest_id)
    assert full_default.index(old_reinf) < full_default.index(newest_id)
