from __future__ import annotations

import io
import json
import re
import sys
import threading
import types
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from benchmarks.datasets import Question, Session, Turn
from benchmarks.llm import ModelSpec, QAError

from benchmarks import __main__ as cli
from benchmarks import prompts, qa, qa_score

SECRET = "sk-ant-test-secret-do-not-leak"


class APIStatusError(Exception):
    def __init__(self, status_code: int = 500) -> None:
        super().__init__("status")
        self.status_code = status_code


class RateLimitError(APIStatusError):
    pass


class APIConnectionError(Exception):
    pass


def _response(text: str, stop: str = "end_turn", tin: int = 10, tout: int = 5) -> Any:
    return SimpleNamespace(
        content=[
            SimpleNamespace(type="thinking", thinking="hmm"),
            SimpleNamespace(type="text", text=text),
        ],
        stop_reason=stop,
        usage=SimpleNamespace(input_tokens=tin, output_tokens=tout),
    )


def default_script(kwargs: dict[str, Any]) -> Any:
    """A tiny pretend model: answers the gold text to the supplier question, declines the
    marathon one, else says nope; judges by looking for the gold text in the answer."""
    user = kwargs["messages"][0]["content"]
    if "format" in kwargs["output_config"]:
        gold = re.findall(r"Gold answer: (.*)\n", user)[-1].lower()
        got = re.findall(r"Generated answer: (.*)\n", user)[-1].lower()
        ok = "do not know" in got if "UNANSWERABLE" in user else gold in got
        return _response(json.dumps({"label": "CORRECT" if ok else "WRONG", "reason": "r"}))
    if "supplier" in user:
        return _response("synthetic")
    if "marathon" in user:
        return _response("I do not know")
    return _response("nope")


class FakeClient:
    def __init__(self, script: Callable[[dict[str, Any]], Any] = default_script) -> None:
        self.script = script
        self.calls: list[dict[str, Any]] = []
        self.lock = threading.Lock()
        self.messages = SimpleNamespace(create=self._create)

    def _create(self, **kwargs: Any) -> Any:
        with self.lock:
            self.calls.append(kwargs)
        return self.script(kwargs)


@pytest.fixture
def sdk(monkeypatch: pytest.MonkeyPatch) -> types.ModuleType:
    module = types.ModuleType("anthropic")
    module.APIStatusError = APIStatusError  # type: ignore[attr-defined]
    module.RateLimitError = RateLimitError  # type: ignore[attr-defined]
    module.APIConnectionError = APIConnectionError  # type: ignore[attr-defined]
    module.__version__ = "1.2.3"  # type: ignore[attr-defined]
    module.Anthropic = lambda **kw: FakeClient()  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "anthropic", module)
    return module


ANSWERER = ModelSpec("claude-haiku-5-5", effort="low")
JUDGE = ModelSpec("claude-sonnet-5-5", effort="high")


def _contexts(tmp_path: Path, ids: list[str], name: str = "ctx.jsonl") -> Path:
    path = tmp_path / name
    hit = {
        "session": "s",
        "date": "2023-05-20T10:00:00Z",
        "text": "Budi: the beans come from toko-a",
    }
    path.write_text("".join(json.dumps({"id": i, "hits": [hit]}) + "\n" for i in ids), "utf-8")
    return path


LME_IDS = ["lme-1", "lme-2_abs", "lme-3"]


def _options(tmp_path: Path, lme_file: Path, **kw: Any) -> qa.QAOptions:
    base: dict[str, Any] = {
        "dataset": "longmemeval",
        "data": lme_file,
        "out": tmp_path / "out" / "qa.jsonl",
        "context": "ingatan",
        "answerer": ANSWERER,
        "judge": JUDGE,
        "contexts": _contexts(tmp_path, LME_IDS),
        "workers": 2,
    }
    base.update(kw)
    return qa.QAOptions(**base)


def _rows(path: Path) -> dict[str, dict[str, Any]]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return {r["id"]: r for r in map(json.loads, filter(None, lines))}


def _run(opts: qa.QAOptions, client: FakeClient, **kw: Any) -> str:
    out, err = io.StringIO(), io.StringIO()
    assert qa.execute(opts, yes=True, client=client, stdout=out, stderr=err, **kw) == 0
    return out.getvalue()


# -- context and prompts -------------------------------------------------------------------


def test_pack_whole_facts_and_over_budget_first() -> None:
    hits = [{"date": "d1", "text": "a" * 10}, {"date": "d2", "text": "b" * 10}]
    one = qa.pack_context(hits, 100)
    assert one.facts == 2 and one.text.startswith("[d1] aaaaaaaaaa\n\n[d2] ")
    cut = qa.pack_context(hits, len("[d1] " + "a" * 10) + 5)
    assert cut.facts == 1 and not cut.oversize_first and "b" not in cut.text
    big = qa.pack_context([{"date": "", "text": "x" * 500}, *hits], 50)
    assert big.facts == 1 and big.oversize_first and big.text == "[undated] " + "x" * 500
    assert qa.pack_context([], 50) == qa.Packed("", 0)


def test_oracle_context_has_dates_and_full_text() -> None:
    session = Session("s1", "2023-05-20T10:00:00Z", (Turn("s1", "t", "Budi", "hello"),))
    packed = qa.oracle_context([session])
    assert packed.text == "[2023-05-20T10:00:00Z]\nBudi: hello" and packed.facts == 1


def test_prepare_three_modes(tmp_path: Path, lme_file: Path) -> None:
    ing = {p.question.id: p for p in qa.prepare(_options(tmp_path, lme_file))}
    assert "the beans come from toko-a" in ing["lme-1"].user
    assert "[2023-05-20T10:00:00Z]" in ing["lme-1"].user
    assert "<memory_excerpts>" in ing["lme-1"].user
    assert "The question is asked on 2023-06-01T12:00:00Z." in ing["lme-1"].user
    assert "asked on" not in ing["lme-3"].user  # unparseable date: no date line

    oracle = {p.question.id: p for p in qa.prepare(_options(tmp_path, lme_file, context="oracle"))}
    assert "arabica beans" in oracle["lme-1"].user and "weather" not in oracle["lme-1"].user
    assert oracle["lme-3"].packed.facts == 0

    none = qa.prepare(_options(tmp_path, lme_file, context="none"))
    assert all(prompts.NO_EXCERPTS in p.user for p in none)


def test_prepare_errors(tmp_path: Path, lme_file: Path) -> None:
    with pytest.raises(QAError, match="--contexts"):
        qa.prepare(_options(tmp_path, lme_file, contexts=None))
    short = _contexts(tmp_path, ["lme-1"], "short.jsonl")
    with pytest.raises(QAError, match="lme-2_abs"):
        qa.prepare(_options(tmp_path, lme_file, contexts=short))
    with pytest.raises(QAError, match="--ids"):
        qa.prepare(_options(tmp_path, lme_file, ids=("nope",)))
    assert len(qa.prepare(_options(tmp_path, lme_file, limit=2))) == 2
    chosen = qa.prepare(_options(tmp_path, lme_file, ids=("lme-3",)))
    assert [p.question.id for p in chosen] == ["lme-3"]


def _q(qtype: str, answerable: bool = True) -> Question:
    return Question("q", qtype, "What?", "gold", None, (), (), answerable)


def test_judge_prompt_choice() -> None:
    temporal = prompts.judge_user("longmemeval", _q("temporal-reasoning"), "ans")
    assert "off-by-one" in temporal and temporal.index("ADDITIONAL") < temporal.index("Question:")
    assert "previous/older value" in prompts.judge_user("longmemeval", _q("knowledge-update"), "a")
    assert "rubric" in prompts.judge_user("longmemeval", _q("single-session-preference"), "a")
    plain = prompts.judge_user("longmemeval", _q("multi-session"), "a")
    assert "ADDITIONAL GRADING RULE" not in plain and "tennis racket" in plain
    locomo = prompts.judge_user("locomo", _q("temporal"), "a")
    assert "Hawaii" in locomo and "ADDITIONAL GRADING RULE" not in locomo
    assert "Gold answer: gold" in locomo and "Generated answer: a" in locomo
    for dataset in ("locomo", "longmemeval"):
        abstain = prompts.judge_user(dataset, _q("adversarial", False), "a")
        assert abstain.startswith("ADDITIONAL GRADING RULE") and "UNANSWERABLE" in abstain
    empty_gold = Question("q", "adversarial", "What?", "", None, (), (), False)
    assert prompts.NO_GOLD in prompts.judge_user("locomo", empty_gold, "a")
    assert '"label"' in plain  # asks for JSON
    assert re.fullmatch(r"[0-9a-f]{64}", prompts.prompt_hash())


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ('{"label": "CORRECT", "reason": "same"}', ("CORRECT", "same")),
        ('Sure!\n```json\n{"label": "wrong"}\n```', ("WRONG", "")),
        ('Reasoning {not json} then {"label": "CORRECT"}', ("CORRECT", "")),
        ('{"label": "CORRECT", "reason": "cut off', ("CORRECT", "")),
        ("The answer is CORRECT.", ("CORRECT", "")),
        ("This is incorrect, so WRONG", ("WRONG", "")),
        ("CORRECT or WRONG, who knows", None),
        ("no verdict", None),
        ('{"label": "maybe"}', None),
    ],
)
def test_parse_verdict(text: str, expected: tuple[str, str] | None) -> None:
    assert qa.parse_verdict(text) == expected


# -- spending guard ------------------------------------------------------------------------


def test_no_call_without_yes(tmp_path: Path, lme_file: Path, sdk: types.ModuleType) -> None:
    client = FakeClient()
    opts = _options(tmp_path, lme_file)
    out = io.StringIO()
    assert qa.execute(opts, client=client, stdout=out, stderr=io.StringIO()) == 0
    text = out.getvalue()
    assert client.calls == [] and not opts.out.exists()
    assert "3 questions" in text and "estimated input tokens" in text and "--yes" in text
    assert "claude-haiku-5-5" in text and "claude-sonnet-5-5" in text

    err = io.StringIO()
    assert qa.execute(opts, yes=True, dry_run=True, client=client, stdout=out, stderr=err) == 0
    assert client.calls == [] and not opts.out.exists()
    assert err.getvalue().count("answerer user") == 3 and "<the model's answer>" in err.getvalue()


def test_cli_plan_only(tmp_path: Path, lme_file: Path, capsys: pytest.CaptureFixture[str]) -> None:
    args = [
        "qa", "--dataset", "longmemeval", "--data", str(lme_file), "--context", "none",
        "--out", str(tmp_path / "o.jsonl"), "--answerer", "claude-haiku-5-5",
        "--judge", "claude-sonnet-5-5",
    ]  # fmt: skip
    assert cli.main(args) == 0
    assert "No model is called" in capsys.readouterr().out
    assert not (tmp_path / "o.jsonl").exists()
    # --answerer and --judge are required
    with pytest.raises(SystemExit):
        cli.main(args[: args.index("--answerer")])
    # a key given where the env-var NAME belongs is refused without echoing it
    bad = [*args, "--answerer-provider", "openai", "--answerer-key-env", SECRET]
    assert cli.main(bad) == 2
    assert SECRET not in capsys.readouterr().err


# -- calls and outcomes --------------------------------------------------------------------


def test_run_scores_and_request_shape(
    tmp_path: Path, lme_file: Path, sdk: types.ModuleType
) -> None:
    client = FakeClient()
    opts = _options(tmp_path, lme_file, save_answers=tmp_path / "answers" / "a.jsonl")
    _run(opts, client)
    rows = _rows(opts.out)
    assert rows["lme-1"]["outcome"] == "CORRECT"  # answered the gold text
    assert rows["lme-2_abs"]["outcome"] == "CORRECT"  # declined, abstention rule
    assert rows["lme-3"]["outcome"] == "WRONG"
    row = rows["lme-1"]
    assert (row["answer_in"], row["answer_out"], row["judge_in"], row["judge_out"]) == (
        10,
        5,
        10,
        5,
    )
    assert row["context_facts"] == 1 and row["context_chars"] > 0 and row["failed_role"] is None
    # numbers and labels only
    assert "synthetic" not in opts.out.read_text(encoding="utf-8")
    assert len(client.calls) == 6
    for call in client.calls:
        assert not {"temperature", "top_p", "top_k", "thinking", "fallbacks"} & set(call)
        assert call["max_tokens"] == 16000
    answer_calls = [c for c in client.calls if "format" not in c["output_config"]]
    judge_calls = [c for c in client.calls if "format" in c["output_config"]]
    assert {c["model"] for c in answer_calls} == {"claude-haiku-5-5"}
    assert {c["output_config"]["effort"] for c in answer_calls} == {"low"}
    assert {c["model"] for c in judge_calls} == {"claude-sonnet-5-5"}
    assert {c["output_config"]["effort"] for c in judge_calls} == {"high"}
    schema = judge_calls[0]["output_config"]["format"]["schema"]
    assert schema["additionalProperties"] is False and schema["required"] == ["label", "reason"]
    local = _rows(tmp_path / "answers" / "a.jsonl")
    assert local["lme-1"]["answer"] == "synthetic" and local["lme-1"]["reason"] == "r"


def test_refusal_truncation_and_errors(
    tmp_path: Path, lme_file: Path, sdk: types.ModuleType
) -> None:
    def script(kwargs: dict[str, Any]) -> Any:
        user = kwargs["messages"][0]["content"]
        if "format" in kwargs["output_config"]:
            if "Generated answer: judge-trunc" in user:
                return _response("", "max_tokens")
            return default_script(kwargs)
        if "arabica" in user or "supplier" in user:
            return _response("", "refusal")
        if "marathon" in user:
            raise RateLimitError(429)
        raise APIConnectionError()

    opts = _options(tmp_path, lme_file)
    _run(opts, FakeClient(script))
    rows = _rows(opts.out)
    assert rows["lme-1"]["outcome"] == "REFUSED" and rows["lme-1"]["failed_role"] == "answerer"
    assert rows["lme-1"]["answer_in"] == 10 and rows["lme-1"]["judge_in"] == 0
    assert rows["lme-2_abs"]["outcome"] == "ERROR"
    assert rows["lme-3"]["outcome"] == "ERROR"

    def truncating(kwargs: dict[str, Any]) -> Any:
        if "format" not in kwargs["output_config"]:
            return _response("partial", "max_tokens")
        return default_script(kwargs)

    opts2 = _options(tmp_path, lme_file, out=tmp_path / "t.jsonl")
    _run(opts2, FakeClient(truncating))
    assert {r["outcome"] for r in _rows(opts2.out).values()} == {"TRUNCATED"}

    def judge_refuses(kwargs: dict[str, Any]) -> Any:
        if "format" in kwargs["output_config"]:
            return _response("", "refusal")
        return default_script(kwargs)

    opts3 = _options(tmp_path, lme_file, out=tmp_path / "j.jsonl")
    _run(opts3, FakeClient(judge_refuses))
    got = _rows(opts3.out)["lme-1"]
    assert got["outcome"] == "REFUSED" and got["failed_role"] == "judge"

    def status_error(kwargs: dict[str, Any]) -> Any:
        raise APIStatusError(500)

    opts4 = _options(
        tmp_path, lme_file, out=tmp_path / "s.jsonl", save_answers=tmp_path / "x.jsonl"
    )
    _run(opts4, FakeClient(status_error))
    assert {r["outcome"] for r in _rows(opts4.out).values()} == {"ERROR"}
    assert _rows(tmp_path / "x.jsonl")["lme-1"]["detail"] == "HTTP 500"


def test_unreadable_verdict_is_error(tmp_path: Path, lme_file: Path, sdk: types.ModuleType) -> None:
    def script(kwargs: dict[str, Any]) -> Any:
        if "format" in kwargs["output_config"]:
            return _response("I cannot decide")
        return default_script(kwargs)

    opts = _options(tmp_path, lme_file)
    _run(opts, FakeClient(script))
    assert {r["outcome"] for r in _rows(opts.out).values()} == {"ERROR"}


def test_resume_asks_only_unfinished(tmp_path: Path, lme_file: Path, sdk: types.ModuleType) -> None:
    failing = {"on": True}

    def script(kwargs: dict[str, Any]) -> Any:
        if failing["on"] and "supplier" in kwargs["messages"][0]["content"]:
            raise APIStatusError(500)
        return default_script(kwargs)

    opts = _options(tmp_path, lme_file, resume=True, save_answers=tmp_path / "a.jsonl")
    _run(opts, FakeClient(script))
    assert _rows(opts.out)["lme-1"]["outcome"] == "ERROR"
    failing["on"] = False
    second = FakeClient(script)
    text = _run(opts, second)
    assert "2 already done" in text
    assert len(second.calls) == 2  # lme-1 only: one answer and one judge call
    rows = _rows(opts.out)
    assert len(rows) == 3 and rows["lme-1"]["outcome"] == "CORRECT"
    lines = [x for x in opts.out.read_text(encoding="utf-8").splitlines() if x]
    assert len(lines) == 3  # the error row was replaced, not duplicated
    assert len(_rows(tmp_path / "a.jsonl")) == 3
    manifest = json.loads(opts.out.with_name("qa.manifest.json").read_text(encoding="utf-8"))
    assert manifest["questions"] == 3 and manifest["outcomes"]["CORRECT"] >= 1


def test_manifest_and_no_key_in_files(
    tmp_path: Path, lme_file: Path, sdk: types.ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", SECRET)
    opts = _options(tmp_path, lme_file, save_answers=tmp_path / "answers" / "a.jsonl")
    _run(opts, FakeClient())
    manifest = json.loads(opts.out.with_name("qa.manifest.json").read_text(encoding="utf-8"))
    assert manifest["dataset"] == "longmemeval" and manifest["context_mode"] == "ingatan"
    assert manifest["answerer"]["model"] == "claude-haiku-5-5"
    assert manifest["answerer"]["effort"] == "low" and manifest["judge"]["effort"] == "high"
    assert manifest["judge"]["provider"] == "anthropic"
    assert manifest["prompt_hash"] == prompts.prompt_hash()
    assert manifest["sdk_version"] == "1.2.3" and manifest["workers"] == 2
    assert manifest["max_context_chars"] == 24000 and manifest["questions"] == 3
    assert manifest["outcomes"] == {
        "CORRECT": 2, "WRONG": 1, "REFUSED": 0, "TRUNCATED": 0, "ERROR": 0
    }  # fmt: skip
    assert manifest["tokens"] == {
        "answerer_in": 30, "answerer_out": 15, "judge_in": 30, "judge_out": 15
    }  # fmt: skip
    assert len(manifest["data_file"]["sha256"]) == 64
    assert len(manifest["contexts_file"]["sha256"]) == 64
    assert manifest["started"] and manifest["ended"] and "git_commit" in manifest
    assert "ingatan_version" in manifest
    for path in tmp_path.rglob("*"):
        if path.is_file() and path.name != "lme.json":
            assert SECRET not in path.read_text(encoding="utf-8", errors="ignore")


def test_missing_sdk_gives_clear_message(
    tmp_path: Path, lme_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(sys.modules, "anthropic", None)  # makes `import anthropic` fail
    opts = _options(tmp_path, lme_file)
    with pytest.raises(QAError, match=r"pip install -r benchmarks/requirements.txt"):
        qa.execute(opts, yes=True, stdout=io.StringIO(), stderr=io.StringIO())
    assert not opts.out.exists()
    # planning needs no SDK
    assert qa.execute(opts, stdout=io.StringIO(), stderr=io.StringIO()) == 0
    assert cli.main(
        ["qa", "--dataset", "longmemeval", "--data", str(lme_file), "--context", "none",
         "--out", str(tmp_path / "z.jsonl"), "--answerer", "m", "--judge", "m", "--yes"]
    ) == 2  # fmt: skip


def test_openai_provider_path(
    tmp_path: Path, lme_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[tuple[str, str, str]] = []

    def fake_chat(cfg: Any, system: str, user: str) -> str:
        seen.append((cfg.provider, cfg.api_key_env, cfg.model))
        if system == prompts.JUDGE_SYSTEM:
            return 'Looks right.\n{"label": "CORRECT", "reason": "ok"}'
        return "synthetic"

    monkeypatch.setattr("benchmarks.llm.stdlib_llm.chat", fake_chat)
    spec = ModelSpec("cheap-model", "openai", api_base="https://example.test/v1", key_env="MY_KEY")
    opts = _options(tmp_path, lme_file, answerer=spec, judge=spec, context="none")
    _run(opts, FakeClient())  # the SDK client is never needed
    assert {r["outcome"] for r in _rows(opts.out).values()} == {"CORRECT"}
    assert ("openai", "MY_KEY", "cheap-model") in seen
    manifest = json.loads(opts.out.with_name("qa.manifest.json").read_text(encoding="utf-8"))
    assert manifest["answerer"]["api_base_host"] == "example.test"
    assert manifest["answerer"]["key_env"] == "MY_KEY" and manifest["answerer"]["effort"] is None


def test_locomo_abstention_and_types(tmp_path: Path, locomo_file: Path) -> None:
    ids = [
        p.question.id
        for p in qa.prepare(_options(tmp_path, locomo_file, dataset="locomo", context="none"))
    ]
    assert len(ids) == 5
    opts = _options(
        tmp_path, locomo_file, dataset="locomo", context="none", contexts=None,
        limit=3, out=tmp_path / "l.jsonl",
    )  # fmt: skip
    answer = qa.prepare(opts)
    assert [p.question.answerable for p in answer] == [True, True, False]
    judged = prompts.judge_user("locomo", answer[2].question, "x")
    assert "UNANSWERABLE" in judged


# -- qa-metrics ----------------------------------------------------------------------------


def _row(i: str, qtype: str, outcome: str, answerable: bool = True) -> dict[str, Any]:
    return {"id": i, "type": qtype, "answerable": answerable, "outcome": outcome}


def test_qa_metrics(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    rows = [
        _row("1", "a", "CORRECT"), _row("2", "a", "WRONG"), _row("3", "b", "CORRECT"),
        _row("4", "b", "REFUSED"), _row("5", "b", "TRUNCATED"), _row("6", "a", "ERROR"),
        _row("7", "a", "CORRECT", False), _row("8", "a", "WRONG", False),
        _row("8", "a", "CORRECT", False),  # a later row for the same id wins
    ]  # fmt: skip
    path = tmp_path / "r.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    result = qa_score.score(qa_score.read_rows(path))
    assert result["answerable"]["n"] == 6 and result["answerable"]["correct"] == 2
    assert result["answerable"]["accuracy"] == pytest.approx(2 / 6)
    assert result["by_type"]["a"]["n"] == 3 and result["by_type"]["b"]["accuracy"] == pytest.approx(
        1 / 3
    )
    assert result["by_type"]["b"]["refused"] == 1 and result["by_type"]["b"]["truncated"] == 1
    assert result["not_answerable"] == {
        "n": 2, "correct": 2, "accuracy": 1.0, "wrong": 0, "refused": 0, "truncated": 0, "error": 0
    }  # fmt: skip
    assert result["not_correct"] == {"WRONG": 1, "REFUSED": 1, "TRUNCATED": 1, "ERROR": 1}
    assert cli.main(["qa-metrics", str(path)]) == 0
    text = capsys.readouterr().out
    assert "33.3%" in text and "REFUSED 1" in text and "not answerable" in text
    assert cli.main(["qa-metrics", str(path), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["all"]["n"] == 8


# -- fail fast and interrupt ---------------------------------------------------------------


@pytest.mark.parametrize("failing", ["answerer", "judge"])
def test_probe_stops_on_http_401(
    tmp_path: Path,
    lme_file: Path,
    sdk: types.ModuleType,
    capsys: pytest.CaptureFixture[str],
    failing: str,
) -> None:
    def script(kwargs: dict[str, Any]) -> Any:
        is_judge = "format" in kwargs["output_config"]
        if is_judge == (failing == "judge"):
            raise APIStatusError(401)
        return default_script(kwargs)

    client = FakeClient(script)
    opts = _options(tmp_path, lme_file)
    with pytest.raises(QAError) as info:
        qa.execute(opts, yes=True, client=client, stdout=io.StringIO(), stderr=io.StringIO())
    message = str(info.value)
    assert failing in message and "HTTP 401" in message and "ant auth login" in message
    assert ("claude-sonnet-5-5" if failing == "judge" else "claude-haiku-5-5") in message
    assert len(client.calls) == (2 if failing == "judge" else 1)  # no later question was asked
    assert not opts.out.exists() and not opts.out.with_name("qa.manifest.json").exists()

    args = [
        "qa", "--dataset", "longmemeval", "--data", str(lme_file), "--context", "none",
        "--out", str(tmp_path / "c.jsonl"), "--answerer", "m", "--judge", "m", "--yes",
    ]  # fmt: skip
    sdk.Anthropic = lambda **kw: FakeClient(script)  # type: ignore[attr-defined]
    assert cli.main(args) == 2
    assert "HTTP 401" in capsys.readouterr().err


def test_probe_continues_after_5xx(tmp_path: Path, lme_file: Path, sdk: types.ModuleType) -> None:
    def script(kwargs: dict[str, Any]) -> Any:
        if (
            "format" not in kwargs["output_config"]
            and "supplier" in kwargs["messages"][0]["content"]
        ):
            raise APIStatusError(529)
        return default_script(kwargs)

    opts = _options(tmp_path, lme_file)
    _run(opts, FakeClient(script))
    rows = _rows(opts.out)
    assert rows["lme-1"]["outcome"] == "ERROR" and len(rows) == 3
    assert rows["lme-2_abs"]["outcome"] == "CORRECT"


def test_interrupt_keeps_finished_rows_and_resume_completes(
    tmp_path: Path, locomo_file: Path, sdk: types.ModuleType
) -> None:
    started, go = threading.Event(), threading.Event()
    answer_calls = [0]
    lock = threading.Lock()

    def script(kwargs: dict[str, Any]) -> Any:
        if "format" not in kwargs["output_config"]:
            with lock:
                answer_calls[0] += 1
                number = answer_calls[0]
            if number == 3:  # the second pooled question is in flight when Ctrl+C comes
                started.set()
                assert go.wait(10)
        return default_script(kwargs)

    class InterruptingStream(io.StringIO):
        def write(self, text: str) -> int:
            if text.startswith("[2/5]"):  # the first pooled question was just written
                assert started.wait(10)
                go.set()
                raise KeyboardInterrupt
            return super().write(text)

    opts = _options(
        tmp_path, locomo_file, dataset="locomo", context="none", contexts=None, workers=1,
        save_answers=tmp_path / "answers" / "a.jsonl",
    )  # fmt: skip
    client = FakeClient(script)
    err = InterruptingStream()
    with pytest.raises(KeyboardInterrupt):
        qa.execute(opts, yes=True, client=client, stdout=io.StringIO(), stderr=err)
    assert "interrupted: 3 of 5 questions finished" in err.getvalue()
    assert "--resume" in err.getvalue()
    assert len(client.calls) == 6  # three questions (answer + judge); the other two never started
    lines = opts.out.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 3 and all(isinstance(json.loads(x), dict) for x in lines)
    assert len(_rows(tmp_path / "answers" / "a.jsonl")) == 3
    manifest = json.loads(opts.out.with_name("qa.manifest.json").read_text(encoding="utf-8"))
    assert manifest["questions"] == 3

    after = FakeClient()
    resume = _options(
        tmp_path, locomo_file, dataset="locomo", context="none", contexts=None, workers=1,
        resume=True, save_answers=tmp_path / "answers" / "a.jsonl",
    )  # fmt: skip
    _run(resume, after)
    assert len(after.calls) == 4  # only the two missing questions
    final = [json.loads(x)["id"] for x in opts.out.read_text(encoding="utf-8").splitlines()]
    assert sorted(final) == sorted(set(final)) and len(final) == 5


def test_openai_reasoning_effort_usage_and_retry(
    tmp_path: Path, lme_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import urllib.error
    from email.message import Message

    from benchmarks import llm as bench_llm

    seen_payloads: list[dict[str, Any]] = []
    calls = 0

    def fake_post(
        url: str, payload: dict[str, Any], headers: dict[str, str], timeout: float
    ) -> Any:
        nonlocal calls
        calls += 1
        seen_payloads.append(payload)
        if calls == 1:
            hdrs = Message()
            hdrs["Retry-After"] = "1"
            raise urllib.error.HTTPError(url, 429, "Too Many Requests", hdrs, io.BytesIO(b""))
        is_judge = payload["messages"][0]["content"] == prompts.JUDGE_SYSTEM
        content = '{"label": "CORRECT", "reason": "ok"}' if is_judge else "synthetic"
        return {
            "choices": [{"message": {"content": content}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 50, "completion_tokens": 12},
        }

    monkeypatch.setattr(bench_llm.stdlib_llm, "_post_json", fake_post)
    monkeypatch.setattr(bench_llm.time, "sleep", lambda _s: None)
    monkeypatch.setenv("MODEL_API_KEY", SECRET)

    spec = ModelSpec(
        "muse-ember-1.1",
        "openai",
        effort="low",
        api_base="https://api.meta.ai/v1",
        key_env="MODEL_API_KEY",
    )
    opts = _options(tmp_path, lme_file, answerer=spec, judge=spec, context="none", workers=1)
    _run(opts, FakeClient())

    assert len(seen_payloads) == 7  # 1 retried 429 + 3*(answer + judge)
    assert all(p.get("reasoning_effort") == "low" for p in seen_payloads)
    assert all(p.get("max_completion_tokens") == 16000 for p in seen_payloads)
    manifest = json.loads(opts.out.with_name("qa.manifest.json").read_text(encoding="utf-8"))
    assert manifest["answerer"]["effort"] == "low"
    assert manifest["answerer"]["api_base_host"] == "api.meta.ai"
    assert manifest["tokens"]["answerer_in"] == 150
    assert manifest["tokens"]["answerer_out"] == 36
    assert SECRET not in opts.out.with_name("qa.manifest.json").read_text(encoding="utf-8")
