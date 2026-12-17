"""Concurrency tests for `DeleteFence` preventing vector resurrection after `forget`."""

from __future__ import annotations

import threading
from pathlib import Path

import pytest

from ingatan import facts
from ingatan.facts import backfill
from ingatan.scope import EmbeddingConfig, Scope, open_context
from ingatan.search import embed as embed_store
from ingatan.search._fence import DELETE_FENCE, DeleteFence


def test_delete_fence_prunes_tombstones_when_runs_finish() -> None:
    fence = DeleteFence()
    t1 = fence.register_run()
    t2 = fence.register_run()
    fence.mark_deleted("db-a", "f_1")
    assert fence.is_blocked(t1, "db-a", "f_1") is True
    assert fence.is_blocked(t2, "db-a", "f_1") is True
    fence.end_run(t1)
    assert fence.is_blocked(t2, "db-a", "f_1") is True
    fence.end_run(t2)
    assert len(fence._deleted) == 0  # pyright: ignore[reportPrivateUsage]


def test_delete_fence_blocks_stale_backfill_write_after_forget(
    ingatan_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    marker = "RahasiaFenceMarker774411"
    cfg = EmbeddingConfig(provider="local", model="fence-test", defer=True)
    scope = Scope("tokoku", "claude-code", ingatan_home, embeddings=cfg)

    main_ctx = open_context(scope)
    worker_ctx = open_context(scope)
    try:
        saved = facts.remember(
            main_ctx,
            f"Kode rahasia {marker} untuk pengujian.",
            keywords=["rahasia"],
            tier="business",
        )
        assert saved.fact_id is not None
        fid = saved.fact_id

        embedded_done = threading.Barrier(2, timeout=5.0)
        forget_done = threading.Barrier(2, timeout=5.0)
        orig_embed_batch = embed_store.embed_batch

        def fake_embed_batch(
            _cfg: EmbeddingConfig, texts: list[str], *, is_query: bool = False
        ) -> list[list[float] | None]:
            vecs: list[list[float] | None] = [[0.6, 0.8, 0.0] for _ in texts]
            embedded_done.wait()
            forget_done.wait()
            return vecs

        monkeypatch.setattr(embed_store, "embed_batch", fake_embed_batch)
        assert orig_embed_batch is not None

        reports: list[backfill.FillReport] = []
        errors: list[BaseException] = []

        def run_worker() -> None:
            try:
                reports.append(backfill.fill_pending(worker_ctx))
            except BaseException as exc:  # pragma: no cover - surfaced in assertion below
                errors.append(exc)

        thread = threading.Thread(target=run_worker, daemon=True)
        thread.start()

        embedded_done.wait()
        facts.forget(main_ctx, fid, by_user=True)
        forget_done.wait()

        thread.join(timeout=5.0)
        assert not thread.is_alive()
        assert errors == []
        assert len(reports) == 1
        assert reports[0].embedded == 0

        assert (
            main_ctx.business.execute(
                "SELECT count(*) FROM fact_embeddings WHERE fact_id = ?", (fid,)
            ).fetchone()[0]
            == 0
        )
        assert main_ctx.business.execute("SELECT count(*) FROM embed_queue").fetchone()[0] == 0
        assert not DELETE_FENCE._active_runs  # pyright: ignore[reportPrivateUsage]
    finally:
        worker_ctx.close()
        main_ctx.close()

    # Zero residual marker bytes in DB, WAL, or SHM files.
    leaked = b""
    for suffix in ("", "-wal", "-shm"):
        path = ingatan_home / f"tokoku.db{suffix}"
        if path.exists():
            leaked += path.read_bytes()
    assert marker.encode("utf-8") not in leaked
