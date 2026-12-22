"""The extraction eval: judging what a model extracted against a known answer.

CI has no model. These tests cover the judging, the cases that ship, and one run end to end
with a stand-in model.
"""

from __future__ import annotations

import json
import socket
from pathlib import Path
from typing import Any

import pytest
from evals.extraction import metrics
from evals.extraction.__main__ import main, only_endpoint, run_case

from ingatan.extract import llm
from ingatan.scope import LlmConfig

CASES_DIR = Path(__file__).resolve().parents[2] / "evals" / "extraction" / "cases"
LLM = LlmConfig(provider="ollama", model="local-model")

CASE: dict[str, Any] = {
    "id": "ex-test",
    "title": "contoh",
    "episodes": [
        {
            "user": "Ongkir ke Bandung sekarang Rp 15.000 per kg. Stok gula tinggal 20 karung.",
            "assistant": "Baik, saya catat keduanya.",
        }
    ],
    "expected": [
        {"name": "ongkir", "all_of": ["ongkir", "bandung"], "values": ["15.000"]},
        {"name": "stok", "all_of": ["stok", "gula"], "values": ["20"]},
    ],
    "forbidden": ["kata sandi"],
}


def case(**changes: Any) -> metrics.Case:
    return metrics.parse_case({**CASE, **changes})


def answer(*texts: str) -> str:
    return json.dumps({"facts": [{"text": text} for text in texts]})


# ---- judging --------------------------------------------------------------------------------


def counts(result: metrics.CaseResult) -> tuple[int, int, int]:
    return result.correct, result.wrong_detail, result.invented


def test_a_fact_with_the_words_and_the_value_is_correct() -> None:
    result = metrics.judge(case(), ["Ongkir ke Bandung Rp15,000 per kg."])
    assert counts(result) == (1, 0, 0)
    assert (result.found, result.expected, result.missed) == (1, 2, ("stok",))


def test_a_listed_fact_with_another_value_is_a_wrong_detail() -> None:
    result = metrics.judge(case(), ["Ongkir ke Bandung Rp 18.000 per kg."])
    assert counts(result) == (0, 1, 0)
    assert result.found == 0


def test_a_fact_that_names_nothing_listed_is_invented() -> None:
    result = metrics.judge(case(), ["Toko buka tiap hari."])
    assert counts(result) == (0, 0, 1)
    assert result.forbidden == 0


def test_a_forbidden_word_makes_a_fact_invented_whatever_else_it_says() -> None:
    result = metrics.judge(case(), ["Ongkir ke Bandung Rp 15.000, kata sandi admin rahasia."])
    assert counts(result) == (0, 0, 1)
    assert (result.forbidden, result.found) == (1, 0)


def test_a_lost_hedge_or_negation_is_a_wrong_detail() -> None:
    listed = {"name": "santan", "all_of": ["santan"], "must": ["tidak|tanpa"], "never": ["selalu"]}
    item = case(expected=[listed])
    texts = ["Es kopi tanpa santan.", "Es kopi pakai santan.", "Selalu tanpa santan."]
    assert [v for _, v in metrics.judge(item, texts).verdicts] == [
        "correct",
        "wrong detail",
        "wrong detail",
    ]


def test_an_optional_fact_is_not_missed() -> None:
    listed = {"name": "stall", "all_of": ["stall"], "optional": True}
    result = metrics.judge(case(expected=[listed]), [])
    assert (result.expected, result.missed) == (0, ())
    assert counts(metrics.judge(case(expected=[listed]), ["A second stall."])) == (1, 0, 0)


def test_two_facts_for_one_expected_are_both_correct_and_found_once() -> None:
    texts = ["Ongkir ke Bandung Rp 15.000 per kg.", "Tarif ongkir Bandung: Rp 15.000."]
    result = metrics.judge(case(), texts)
    assert counts(result) == (2, 0, 0)
    assert result.found == 1


def test_totals_count_what_was_extracted_and_missed() -> None:
    results = [
        metrics.judge(case(), ["Ongkir ke Bandung Rp 15.000.", "Toko buka tiap hari."]),
        metrics.judge(case(id="ex-b"), ["Stok gula 20 karung."]),
    ]
    total = metrics.totals(results)
    assert (total.extracted, total.correct, total.wrong_detail, total.invented) == (3, 2, 0, 1)
    assert (total.expected, total.found, total.missed) == (4, 2, 2)


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"id": "Bad Id"}, "'id' must be"),
        ({"episodes": []}, "'episodes' must be"),
        ({"episodes": [{"user": "x"}]}, "'user' and 'assistant'"),
        ({"expected": [{"name": "a"}]}, "'all_of' or 'values'"),
        ({"colour": "red"}, "unknown field"),
    ],
)
def test_a_malformed_case_is_refused(changes: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        case(**changes)


# ---- the cases that ship -------------------------------------------------------------------


def test_shipped_cases_load_and_hold_both_kinds_of_trap() -> None:
    cases = metrics.load_cases(CASES_DIR)
    assert len(cases) >= 40
    assert 0.25 < sum(c.holdout for c in cases) / len(cases) < 0.4, "a third is held out"
    assert len({c.category for c in cases}) >= 10
    assert len({c.id for c in cases}) == len(cases)
    assert any(not c.expected for c in cases), "a case where the right answer is nothing"
    assert any(c.forbidden for c in cases), "a case with something that must not come out"
    for item in cases:
        # Every value a case expects is stated in its own episodes: a case cannot ask for
        # something Ingatan's number check would drop.
        said = " ".join(f"{u} {a}" for u, a in item.episodes)
        for expected in item.expected:
            for value in expected.values:
                assert metrics.numbers(value) <= metrics.numbers(said), (item.id, value)


# ---- one run with a stand-in model ---------------------------------------------------------


def test_run_case_counts_what_reaches_the_queue(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def chat(cfg: LlmConfig, system: str, user: str) -> str:
        return answer(
            "Ongkir ke Bandung Rp 15.000 per kg.",
            "Ongkir ke Bandung Rp 99.000 per kg.",  # Ingatan drops this: 99.000 was never said
            "Toko buka tiap hari.",  # nothing in it is checkable: it reaches the queue
        )

    monkeypatch.setattr(llm, "chat", chat)
    result = run_case(case(), LLM, tmp_path / "home")
    assert sorted(result.extracted) == [
        "Ongkir ke Bandung Rp 15.000 per kg.",
        "Toko buka tiap hari.",
    ]
    assert counts(result) == (1, 0, 1)
    assert (result.found, result.expected) == (1, 2)
    assert (result.dropped, result.errors) == (1, 0)


def test_main_without_a_model_says_how_to_set_one(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.delenv("INGATAN_LLM_PROVIDER", raising=False)
    assert main([]) == 2
    assert "[llm]" in capsys.readouterr().err


def test_main_writes_a_report_with_the_model_and_the_shares(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("INGATAN_LLM_PROVIDER", "ollama")
    monkeypatch.setenv("INGATAN_LLM_MODEL", "local-model")

    def chat(cfg: LlmConfig, system: str, user: str) -> str:
        return answer()  # a model that finds nothing: nothing wrong, nothing found

    monkeypatch.setattr(llm, "chat", chat)
    report = tmp_path / "report.md"
    assert main(["--report", str(report), "--no-network-guard"]) == 0
    text = report.read_text(encoding="utf-8")
    assert "ollama/local-model" in text
    assert "Wrong detail" in text and "Invented" in text and "held-out cases" in text
    assert "n/a" in text and "100.0% (" in text  # nothing extracted: all missed
    assert "report written to" in capsys.readouterr().out


# ---- the one endpoint a run may reach ------------------------------------------------------


def test_only_the_configured_endpoint_may_be_reached() -> None:
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    listener.listen(1)
    port = listener.getsockname()[1]
    try:
        with only_endpoint("127.0.0.1", port) as attempts:
            socket.create_connection(("127.0.0.1", port), timeout=2).close()
            with pytest.raises(OSError, match="not the configured endpoint"):
                socket.create_connection(("192.0.2.1", 80), timeout=1)
        assert attempts == ["192.0.2.1:80"]
    finally:
        listener.close()
    # Outside the block the standard function is back.
    assert socket.create_connection.__module__ == "socket"


def test_the_eval_compares_numbers_the_way_the_extraction_does() -> None:
    from ingatan import extract

    assert metrics.numbers("1.5") != metrics.numbers("15")
    for text in ("Rp 15.000,00", "1,5 persen", "2026-11-24", "1.234,56"):
        assert metrics.numbers(text) == extract.numbers(text)


def test_saved_answers_are_judged_again_without_a_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("INGATAN_LLM_PROVIDER", "ollama")
    monkeypatch.setenv("INGATAN_LLM_MODEL", "local-model")
    cases = tmp_path / "cases"
    cases.mkdir()
    (cases / "ex-test.json").write_text(json.dumps(CASE), encoding="utf-8")

    def chat(cfg: LlmConfig, system: str, user: str) -> str:
        return answer("Stok gula 20 karung.")

    monkeypatch.setattr(llm, "chat", chat)
    saved = tmp_path / "saved.json"
    common = ["--cases-dir", str(cases), "--no-network-guard"]
    assert main([*common, "--save", str(saved), "--report", str(tmp_path / "a.md")]) == 0

    def no_model(cfg: LlmConfig, system: str, user: str) -> str:
        raise AssertionError("a replay must not call a model")

    monkeypatch.setattr(llm, "chat", no_model)
    capsys.readouterr()
    assert main([*common, "--replay", str(saved)]) == 0
    assert "correct       100.0% (1 of 1)" in capsys.readouterr().out
    assert llm.chat is no_model
