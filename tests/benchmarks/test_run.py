from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest
from benchmarks.run import RunOptions, manifest_path, parse_shard, run

from benchmarks import __main__ as cli


def _rows(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


@pytest.mark.parametrize("unit", ["turn", "session"])
def test_longmemeval_end_to_end(lme_file: Path, tmp_path: Path, unit: str) -> None:
    out = tmp_path / "res" / "lme.jsonl"
    work = tmp_path / "work"
    context = tmp_path / "ctx.jsonl"
    asked = run(
        RunOptions("longmemeval", lme_file, out, unit=unit, work_dir=work, save_context=context)
    )
    assert asked == 3
    rows = {r["id"]: r for r in _rows(out)}
    assert rows["lme-1"]["ranked_sessions"][0] == "sess-beans"
    assert rows["lme-2_abs"]["ranked_sessions"][0] == "sess-run"
    assert rows["lme-2_abs"]["answerable"] is False
    assert rows["lme-1"]["answerable"] is True
    assert rows["lme-1"]["sessions"] == 3
    assert rows["lme-1"]["facts"] == (5 if unit == "turn" else 3)
    assert rows["lme-3"]["gold_sessions"] == []

    # A row holds ids and numbers only: no question, answer or fact text.
    raw = out.read_text(encoding="utf-8").lower()
    for word in ("arabica", "marathon", "surabaya", "supplier", "synthetic"):
        assert word not in raw
    assert set(rows["lme-1"]) == {
        "id",
        "type",
        "answerable",
        "gold_sessions",
        "ranked_sessions",
        "hits",
        "sessions",
        "facts",
        "recall_ms",
    }

    manifest = json.loads(manifest_path(out).read_text(encoding="utf-8"))
    assert manifest["data_file"]["sha256"] == hashlib.sha256(lme_file.read_bytes()).hexdigest()
    assert manifest["data_file"]["size"] == lme_file.stat().st_size
    assert manifest["data_file"]["name"] == "lme.json"
    assert manifest["questions"] == 3
    assert manifest["unit"] == unit
    assert manifest["embeddings"] == {"provider": "none", "model": None}
    assert manifest["date_parse_failures"] == 2
    assert manifest["dataset"] == "longmemeval"
    assert manifest["facts_stored"] == sum(r["facts"] for r in rows.values())
    assert manifest["facts_refused"] == 0
    for key in ("ingatan_version", "git_commit", "python", "platform", "started", "ended"):
        assert key in manifest

    # The local-only file holds the text, in rank order.
    saved = {e["id"]: e for e in _rows(context)}
    assert saved["lme-1"]["hits"][0]["session"] == "sess-beans"
    assert "arabica" in saved["lme-1"]["hits"][0]["text"]

    # Each haystack's folder was deleted.
    assert list(work.iterdir()) == []


def test_a_session_dated_after_the_question_is_still_found(tmp_path: Path) -> None:
    item = {
        "question_id": "late-1",
        "question_type": "temporal-reasoning",
        "question": "Which supplier delivers the arabica beans for tokoku?",
        "answer": "x",
        "question_date": "2023/05/20 (Sat) 06:00",
        "haystack_session_ids": ["late"],
        "haystack_dates": ["2023/05/20 (Sat) 21:00"],
        "haystack_sessions": [[{"role": "user", "content": "arabica beans from toko-a, tokoku"}]],
        "answer_session_ids": ["late"],
    }
    data = tmp_path / "late.json"
    data.write_text(json.dumps([item]), encoding="utf-8")
    out = tmp_path / "late.jsonl"
    run(RunOptions("longmemeval", data, out, work_dir=tmp_path / "w"))
    assert _rows(out)[0]["ranked_sessions"] == ["late"]


def test_keep_leaves_one_folder_per_haystack(lme_file: Path, tmp_path: Path) -> None:
    work = tmp_path / "work"
    run(RunOptions("longmemeval", lme_file, tmp_path / "o.jsonl", work_dir=work, keep=True))
    folders = list(work.iterdir())
    assert len(folders) == 3
    assert all(any(f.glob("*.db")) for f in folders)


def test_locomo_end_to_end(locomo_file: Path, tmp_path: Path) -> None:
    out = tmp_path / "locomo.jsonl"
    run(RunOptions("locomo", locomo_file, out, work_dir=tmp_path / "w"))
    rows = {r["id"]: r for r in _rows(out)}
    assert len(rows) == 5
    assert rows["conv-x-q0"]["ranked_sessions"][0] == "session_1"
    assert rows["conv-x-q1"]["ranked_sessions"][0] == "session_2"
    assert rows["conv-x-q1"]["gold_sessions"] == ["session_2", "session_1"]
    assert rows["conv-x-q2"]["answerable"] is False
    assert rows["conv-x-q0"]["type"] == "single-hop"
    assert rows["conv-x-q0"]["sessions"] == 3
    assert rows["conv-x-q0"]["facts"] == 5


def test_top_limits_the_returned_facts(locomo_file: Path, tmp_path: Path) -> None:
    out = tmp_path / "top.jsonl"
    run(RunOptions("locomo", locomo_file, out, top=1, work_dir=tmp_path / "w"))
    assert all(r["hits"] <= 1 and len(r["ranked_sessions"]) <= 1 for r in _rows(out))


def test_shard_and_limit(lme_file: Path, tmp_path: Path) -> None:
    work = tmp_path / "w"
    even = tmp_path / "even.jsonl"
    odd = tmp_path / "odd.jsonl"
    run(RunOptions("longmemeval", lme_file, even, shard=(0, 2), work_dir=work))
    run(RunOptions("longmemeval", lme_file, odd, shard=(1, 2), work_dir=work))
    assert [r["id"] for r in _rows(even)] == ["lme-1", "lme-3"]
    assert [r["id"] for r in _rows(odd)] == ["lme-2_abs"]
    first = tmp_path / "first.jsonl"
    run(RunOptions("longmemeval", lme_file, first, limit=2, work_dir=work))
    assert [r["id"] for r in _rows(first)] == ["lme-1", "lme-2_abs"]


def test_resume_skips_what_is_done(lme_file: Path, tmp_path: Path) -> None:
    out = tmp_path / "r.jsonl"
    work = tmp_path / "w"
    assert run(RunOptions("longmemeval", lme_file, out, limit=1, work_dir=work)) == 1
    before = out.read_text(encoding="utf-8")
    assert run(RunOptions("longmemeval", lme_file, out, resume=True, work_dir=work)) == 2
    text = out.read_text(encoding="utf-8")
    assert text.startswith(before)
    assert [r["id"] for r in _rows(out)] == ["lme-1", "lme-2_abs", "lme-3"]
    assert json.loads(manifest_path(out).read_text(encoding="utf-8"))["questions"] == 3
    assert run(RunOptions("longmemeval", lme_file, out, resume=True, work_dir=work)) == 0
    # Without --resume the file starts over.
    assert run(RunOptions("longmemeval", lme_file, out, limit=1, work_dir=work)) == 1
    assert len(_rows(out)) == 1


def test_resume_inside_a_haystack(locomo_file: Path, tmp_path: Path) -> None:
    out = tmp_path / "r.jsonl"
    run(RunOptions("locomo", locomo_file, out, work_dir=tmp_path / "w"))
    kept = _rows(out)[:2]
    out.write_text("".join(json.dumps(r) + "\n" for r in kept), encoding="utf-8")
    assert run(RunOptions("locomo", locomo_file, out, resume=True, work_dir=tmp_path / "w")) == 3
    assert [r["id"] for r in _rows(out)] == [f"conv-x-q{i}" for i in range(5)]


def test_parse_shard() -> None:
    assert parse_shard("1/4") == (1, 4)
    for bad in ("4/4", "-1/2", "x", "1", "0/0", "1/2/3"):
        with pytest.raises(ValueError, match="--shard"):
            parse_shard(bad)


def test_cli_run_and_metrics(
    lme_file: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "cli.jsonl"
    argv = ["run", "longmemeval", "--data", str(lme_file), "--out", str(out)]
    assert cli.main([*argv, "--work-dir", str(tmp_path / "w"), "--shard", "0/1"]) == 0
    capsys.readouterr()
    assert cli.main(["metrics", str(out), "--k", "1,5", "--json"]) == 0
    printed = json.loads(capsys.readouterr().out)
    assert printed["ks"] == [1, 5]
    assert printed["questions"] == 3
    assert printed["left_out"] == 1
    assert printed["aggregates"]["answerable"]["n"] == 1
    assert printed["aggregates"]["answerable"]["recall_any"]["1"] == 1.0
    assert printed["aggregates"]["not answerable"]["n"] == 1
    assert cli.main(["metrics", str(out)]) == 0
    assert "recall_any" in capsys.readouterr().out


def test_cli_rejects_a_bad_top(lme_file: Path, tmp_path: Path) -> None:
    argv = ["run", "longmemeval", "--data", str(lme_file), "--out", str(tmp_path / "x.jsonl")]
    assert cli.main([*argv, "--top", "51"]) == 2
    assert cli.main([*argv, "--shard", "9/2"]) == 2
