"""Tests for the opt-in cross-encoder reranker interface (`ingatan.search.rerank`)."""

from __future__ import annotations

import subprocess
import sys
import time
from collections.abc import Sequence
from pathlib import Path

import pytest

from ingatan.search import rerank


class _FakeReranker:
    def __init__(self, scores: Sequence[float]) -> None:
        self._scores = list(scores)
        self.calls: list[tuple[str, list[str]]] = []

    def score(self, query: str, documents: Sequence[str]) -> Sequence[float]:
        self.calls.append((query, list(documents)))
        return list(self._scores)


def test_rerank_import_does_not_load_optional_packages() -> None:
    src_dir = str(Path(__file__).resolve().parents[2] / "src")
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                f"import sys; sys.path.insert(0, {src_dir!r}); "
                "import ingatan.search.rerank; "
                "bad = [m for m in ('numpy', 'onnxruntime', 'sentencepiece') if m in sys.modules]; "
                "assert not bad, bad"
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_default_config_is_disabled_and_passthrough() -> None:
    cfg = rerank.RerankConfig()
    assert cfg.provider == "none"
    assert cfg.timeout_ms == rerank.DEFAULT_TIMEOUT_MS == 150
    items = ["a", "b", "c"]
    res = rerank.rerank_candidates("deploy schedule", items, config=cfg)
    assert not res.reranked
    assert res.reason == "disabled"
    assert res.items == items
    assert res.scores == []


def test_callable_reranker_respects_max_pool_and_preserves_tail() -> None:
    items = [f"doc-{i}" for i in range(30)]
    scores = [float(i) / 30.0 for i in range(rerank.MAX_RERANK_POOL)]
    rr = _FakeReranker(scores)
    cfg = rerank.RerankConfig(provider="callable", top_n=100)  # clamped to MAX_RERANK_POOL
    res = rerank.rerank_candidates("deployment window", items, config=cfg, reranker=rr)
    assert res.reranked
    assert res.reason == "ok"
    assert len(rr.calls) == 1
    assert len(rr.calls[0][1]) == rerank.MAX_RERANK_POOL
    # Head pool reversed by ascending scores; tail untouched in original RRF order.
    expected_head = [f"doc-{i}" for i in reversed(range(rerank.MAX_RERANK_POOL))]
    expected_tail = [f"doc-{i}" for i in range(rerank.MAX_RERANK_POOL, 30)]
    assert res.items == expected_head + expected_tail


def test_logit_sigmoid_normalization_and_calibrated_passthrough() -> None:
    cfg = rerank.RerankConfig(provider="callable")
    # Calibrated [0, 1] preserved directly.
    cal = rerank.rerank_candidates(
        "coffee price", ["d0", "d1"], config=cfg, reranker=lambda q, d: [0.2, 0.8]
    )
    assert cal.reranked
    assert cal.items == ["d1", "d0"]
    assert cal.scores == [0.8, 0.2]

    # Logits including extreme values stay finite via clamped sigmoid.
    logits = rerank.rerank_candidates(
        "coffee price", ["d0", "d1", "d2"], config=cfg, reranker=lambda q, d: [-500.0, 0.0, 500.0]
    )
    assert logits.reranked
    assert logits.items == ["d2", "d1", "d0"]
    assert logits.scores == pytest.approx([1.0, 0.5, 0.0], abs=1e-6)


def test_timeout_and_failures_fail_open_to_original_order() -> None:
    items = ["first", "second", "third"]

    def slow(_q: str, _d: Sequence[str]) -> Sequence[float]:
        time.sleep(0.4)
        return [0.1, 0.9, 0.5]

    cfg = rerank.RerankConfig(provider="callable", timeout_ms=50)
    t0 = time.monotonic()
    res_timeout = rerank.rerank_candidates("deploy schedule", items, config=cfg, reranker=slow)
    elapsed_ms = (time.monotonic() - t0) * 1000.0
    assert not res_timeout.reranked
    assert res_timeout.reason == "timeout"
    assert res_timeout.items == items
    assert elapsed_ms < 250.0

    def boom(_q: str, _d: Sequence[str]) -> Sequence[float]:
        raise RuntimeError("backend down")

    fast_cfg = rerank.RerankConfig(provider="callable", timeout_ms=200)
    res_err = rerank.rerank_candidates("deploy schedule", items, config=fast_cfg, reranker=boom)
    assert not res_err.reranked
    assert res_err.reason == "error:RuntimeError"
    assert res_err.items == items

    res_len = rerank.rerank_candidates(
        "deploy schedule", items, config=fast_cfg, reranker=lambda q, d: [0.5]
    )
    assert not res_len.reranked
    assert res_len.reason == "length_mismatch"
    assert res_len.items == items

    for bad in ([float("nan"), 0.5, 0.1], [float("inf"), 0.5, 0.1], [True, 0.5, 0.1]):
        res_bad = rerank.rerank_candidates(
            "deploy schedule", items, config=fast_cfg, reranker=lambda q, d, b=bad: b
        )
        assert not res_bad.reranked
        assert res_bad.reason == "invalid_score"
        assert res_bad.items == items


def test_bilingual_script_and_indonesian_guard() -> None:
    assert not rerank.rerank_cannot_read_query("what is the deploy schedule?")
    assert rerank.rerank_cannot_read_query("harga kopi sekarang berapa")
    assert rerank.rerank_cannot_read_query("部署计划是什么")
    assert rerank.rerank_cannot_read_query("цена кофе")
    assert rerank.rerank_cannot_read_query("سعر القهوة")
    assert rerank.rerank_cannot_read_query("coffee price", candidates=["Заметка о кофе"])
    assert not rerank.rerank_cannot_read_query("harga kopi sekarang berapa", multilingual=True)
    assert not rerank.rerank_cannot_read_query("部署计划是什么", multilingual=True)

    called = False

    def spy(_q: str, _d: Sequence[str]) -> Sequence[float]:
        nonlocal called
        called = True
        return [0.1, 0.9]

    cfg_en = rerank.RerankConfig(provider="callable", multilingual=False)
    res_id = rerank.rerank_candidates("harga kopi berapa", ["a", "b"], config=cfg_en, reranker=spy)
    assert not res_id.reranked
    assert res_id.reason == "language_guard"
    assert not called

    cfg_multi = rerank.RerankConfig(provider="callable", multilingual=True)
    res_multi = rerank.rerank_candidates(
        "harga kopi berapa", ["a", "b"], config=cfg_multi, reranker=spy
    )
    assert res_multi.reranked
    assert called
    assert res_multi.items == ["b", "a"]


def test_local_onnx_reranker_fails_open_when_model_absent(tmp_path: Path) -> None:
    local_rr = rerank.LocalOnnxReranker(tmp_path)
    with pytest.raises((FileNotFoundError, ImportError)):
        local_rr.score("coffee price", ["one doc"])

    cfg = rerank.RerankConfig(provider="local", model_dir=str(tmp_path))
    res = rerank.rerank_candidates("coffee price", ["a", "b"], config=cfg)
    assert not res.reranked
    assert res.reason in ("error:FileNotFoundError", "error:ImportError")
    assert res.items == ["a", "b"]
    assert rerank.unload() == 0
