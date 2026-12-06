"""F5: tests for new eval steps (ingest, alias, pin, capture, digest) and JSON comparison."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from evals.__main__ import main as eval_main
from evals.metrics import CheckRecord, by_category, compare_metrics, compute, hit_at_1, mrr_at_10
from evals.runner import XFAIL, run_scenario
from evals.scenarios import parse_scenario


def test_hit_at_1_mrr_at_10_and_by_category() -> None:
    records = [
        CheckRecord("s1", "recall", "q1", True, False, 5, 0, None, None, (1,), 40, 2.5, "stale"),
        CheckRecord("s2", "recall", "q2", True, False, 5, 0, None, None, (2,), 60, 4.5, "stale"),
        CheckRecord(
            "s3", "recall", "q3", False, False, 5, 0, None, None, (None,), 50, 8.0, "noise"
        ),
    ]
    assert hit_at_1(records) == pytest.approx(1 / 3)
    assert mrr_at_10(records) == pytest.approx((1.0 + 0.5 + 0.0) / 3)
    m = compute(records)
    assert m.recall_tokens_mean == pytest.approx(50.0)
    assert m.recall_ms_p50 == pytest.approx(4.5)
    assert m.recall_ms_p95 == pytest.approx(8.0)

    cats = by_category(records)
    assert set(cats) == {"stale", "noise"}
    assert cats["stale"].checks == 2
    assert cats["stale"].recall_at_5 == pytest.approx(1.0)
    assert cats["stale"].mrr_at_10 == pytest.approx(0.75)


def test_compare_metrics_flags_regression_and_ignores_latency(tmp_path: Path) -> None:
    old = {
        "metrics": {
            "recall_at_5": 0.95,
            "hit_at_1": 0.90,
            "mrr_at_10": 0.92,
            "stale_rate": 0.0,
            "leak_rate": 0.0,
            "recall_ms_p50": 1.0,
            "recall_ms_p95": 2.0,
        }
    }
    slower_same = {
        "metrics": {
            **old["metrics"],
            "recall_ms_p50": 50.0,
            "recall_ms_p95": 100.0,
        }
    }
    _, regressions = compare_metrics(old, slower_same)
    assert regressions == []

    worse = {"metrics": {**old["metrics"], "recall_at_5": 0.80}}
    lines, regressions = compare_metrics(old, worse, margin=0.02)
    assert any("recall@5" in line for line in lines)
    assert regressions

    old_f = tmp_path / "old.json"
    new_f = tmp_path / "new.json"
    old_f.write_text(json.dumps(old), encoding="utf-8")
    new_f.write_text(json.dumps(worse), encoding="utf-8")
    assert eval_main(["--compare", str(old_f), str(new_f)]) == 1
    new_f.write_text(json.dumps(slower_same), encoding="utf-8")
    assert eval_main(["--compare", str(old_f), str(new_f)]) == 0


def test_new_eval_steps_ingest_alias_pin_capture_digest_and_paraphrase(tmp_path: Path) -> None:
    scenario = parse_scenario(
        {
            "id": "steps-new-test",
            "title": "exercise ingest, alias, pin, capture, digest",
            "category": "brief",
            "source": "pattern",
            "actors": {"a": {"business": "tokoku", "agent": "asisten"}},
            "steps": [
                {
                    "op": "ingest",
                    "path": "panduan.md",
                    "content": "# Jadwal\nGudang barat buka pukul 07.00 pagi.\n",
                },
                {"op": "alias", "term": "cod", "expands_to": ["bayar di tempat"]},
                {
                    "op": "remember",
                    "key": "f1",
                    "text": "Pelanggan bisa bayar di tempat untuk pesanan lokal.",
                    "keywords": ["bayar", "lokal"],
                    "tier": "business",
                },
                {"op": "pin", "key": "f1", "pinned": True},
                {
                    "op": "recall",
                    "query": "cod pesanan",
                    "expect_top5": ["f1"],
                },
                {
                    "op": "recall",
                    "query": "gudang barat",
                    "expect_note": "07.00 pagi",
                },
                {
                    "op": "capture",
                    "key": "e1",
                    "user": "Ongkir baru jadi Rp 15.000",
                    "assistant": "Baik, dicatat.",
                },
                {
                    "op": "digest",
                    "key": "e1",
                    "text": "Ongkir baru Rp 15.000.",
                    "keywords": ["ongkir", "15000"],
                    "tier": "business",
                    "as": "f2",
                },
                {"op": "recall", "query": "ongkir baru", "expect_top5": ["f2"]},
            ],
        }
    )
    res = run_scenario(scenario, tmp_path / "run1")
    assert res.status == "PASS", res.failures

    # Paraphrase suite without embeddings is marked XFAIL automatically.
    para = parse_scenario(
        {
            "id": "para-test",
            "title": "paraphrase test",
            "category": "paraphrase",
            "source": "pattern",
            "suite": "paraphrase",
            "actors": {"a": {"business": "tokoku", "agent": "asisten"}},
            "steps": [
                {
                    "op": "remember",
                    "key": "f1",
                    "text": "Gerai berhenti melayani pukul 21.00.",
                    "keywords": ["gerai", "21.00"],
                },
                {"op": "recall", "query": "batas operasional malam", "expect_top5": ["f1"]},
            ],
        }
    )
    para_res = run_scenario(para, tmp_path / "run2")
    assert para_res.status == XFAIL
