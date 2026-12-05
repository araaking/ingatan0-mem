"""`ingatan export` / `import --import-retracted`: retracted tombstones round-trip."""

from __future__ import annotations

import json
from collections.abc import Callable
from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest
from typer.testing import Result

from ingatan import facts, proposals, timeutil
from ingatan.scope import Context

Invoke = Callable[..., Result]
MakeContext = Callable[..., Context]


def test_export_writes_jsonl_snapshot_of_visible_facts(
    invoke: Invoke, cli_ctx: Context, tmp_path: Path
) -> None:
    facts.remember(cli_ctx, "Harga kopi susu Rp 9.000", tier="business", keywords=["harga"])
    out = tmp_path / "snapshot.jsonl"
    result = invoke("export", str(out), "--business", "tokoku")
    assert result.exit_code == 0, result.output
    assert "1 fact(s) exported" in result.output
    lines = out.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1


def test_export_import_round_trip_with_retracted_tombstones(
    invoke: Invoke, make_ctx: MakeContext, tmp_path: Path
) -> None:
    toko_a = make_ctx(business="toko-a")
    wrong = facts.remember(toko_a, "Harga kopi susu Rp 9.000", tier="business", keywords=["harga"])
    assert wrong.fact_id is not None
    facts.retract(toko_a, wrong.fact_id, "Salah ketik", by_user=True)
    out = tmp_path / "snapshot.jsonl"
    exported = invoke("export", str(out), "--business", "toko-a", "--agent", "claude-code")
    assert exported.exit_code == 0, exported.output

    imported = invoke(
        "import", str(out), "--business", "toko-b", "--agent", "claude-code", "--import-retracted"
    )
    assert imported.exit_code == 0, imported.output
    assert "1 retracted tombstone(s) restored" in imported.stdout
    assert "refused" not in imported.stdout

    # Repeating `--import-retracted` skips the already-restored tombstone cleanly.
    repeat = invoke(
        "import", str(out), "--business", "toko-b", "--agent", "claude-code", "--import-retracted"
    )
    assert repeat.exit_code == 0, repeat.output
    assert "1 already imported (skipped)" in repeat.stdout

    toko_b = make_ctx(business="toko-b")
    refused = facts.remember(
        toko_b, "Harga kopi susu Rp 9.000", tier="business", keywords=["harga"]
    )
    assert refused.fact_id is None
    assert refused.similar and refused.similar[0]["status"] == "retracted"


def test_import_remaps_link_ids_between_businesses(
    invoke: Invoke, make_ctx: MakeContext, tmp_path: Path
) -> None:
    toko_a = make_ctx(business="toko-a")
    whole = facts.remember(
        toko_a,
        "Gudang utama di Jalan Mawar.",
        tier="business",
        entities=["gudang"],
        keywords=["gudang"],
    )
    assert whole.fact_id is not None
    part = facts.remember(
        toko_a, "Rak gula ada di gudang utama.", tier="business", entities=["rak"], keywords=["rak"]
    )
    assert part.fact_id is not None
    facts.link_facts(toko_a, part.fact_id, whole.fact_id, relation="part_of")
    out = tmp_path / "snapshot.jsonl"
    assert (
        invoke("export", str(out), "--business", "toko-a", "--agent", "claude-code").exit_code == 0
    )
    imported = invoke("import", str(out), "--business", "toko-b", "--agent", "claude-code")
    assert imported.exit_code == 0, imported.output
    toko_b = make_ctx(business="toko-b")
    edge = toko_b.business.execute(
        "SELECT relation FROM edges WHERE relation = 'part_of'"
    ).fetchone()
    assert edge is not None
    assert edge["relation"] == "part_of"


def test_default_export_then_default_import_skips_retracted_and_closed_facts(
    invoke: Invoke, make_ctx: MakeContext, tmp_path: Path
) -> None:
    toko_a = make_ctx(business="toko-a")
    facts.remember(toko_a, "Toko buka jam 8.", tier="business")
    wrong = facts.remember(toko_a, "Harga kopi susu Rp 9.000", tier="business").fact_id
    old = facts.remember(toko_a, "Harga teh Rp 5.000", tier="business").fact_id
    new = facts.remember(toko_a, "Harga teh Rp 6.000", tier="business").fact_id
    assert wrong and old and new
    facts.retract(toko_a, wrong, "Salah ketik", by_user=True)
    facts.supersede(toko_a, old, new)

    out = tmp_path / "snapshot.jsonl"
    assert (
        invoke(
            "export",
            str(out),
            "--business",
            "toko-a",
            "--agent",
            "claude-code",
            "--include-closed",
        ).exit_code
        == 0
    )

    dry = invoke("import", str(out), "--business", "toko-b", "--agent", "claude-code", "--dry-run")
    assert dry.exit_code == 0, dry.output
    assert "2 new" in dry.stdout
    assert "1 retracted in snapshot (skipped" in dry.stdout
    assert "1 closed (skipped)" in dry.stdout

    done = invoke("import", str(out), "--business", "toko-b", "--agent", "claude-code")
    assert done.exit_code == 0, done.output
    assert "Imported 2 fact(s) into toko-b." in done.stdout
    assert "1 retracted in snapshot (skipped)" in done.stdout
    assert "1 closed (skipped)" in done.stdout

    toko_b = make_ctx(business="toko-b")
    stored = [str(r["text"]) for r in toko_b.business.execute("SELECT text FROM facts").fetchall()]
    assert set(stored) == {"Toko buka jam 8.", "Harga teh Rp 6.000"}


def test_import_retracted_works_in_approval_mode_without_embeddings(
    invoke: Invoke, make_ctx: MakeContext, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    toko_a = make_ctx(business="toko-a")
    wrong = facts.remember(toko_a, "Ongkir gratis selamanya.", tier="business").fact_id
    assert wrong is not None
    facts.retract(toko_a, wrong, "Salah baca promo", by_user=True, retracted_at="2026-05-01")
    out = tmp_path / "snap.jsonl"
    assert (
        invoke("export", str(out), "--business", "toko-a", "--agent", "claude-code").exit_code == 0
    )

    monkeypatch.setenv("INGATAN_REQUIRE_APPROVAL", "1")
    from ingatan.search import embed as embed_store

    def forbid_embed(*_args: object, **_kwargs: object) -> object:
        raise AssertionError("embedding model must not be called while restoring tombstones")

    monkeypatch.setattr(embed_store, "embed_text", forbid_embed)

    dry = invoke(
        "import",
        str(out),
        "--business",
        "toko-b",
        "--agent",
        "claude-code",
        "--import-retracted",
        "--dry-run",
    )
    assert dry.exit_code == 0, dry.output
    assert "1 retracted tombstone(s) to restore" in dry.stdout

    done = invoke(
        "import",
        str(out),
        "--business",
        "toko-b",
        "--agent",
        "claude-code",
        "--import-retracted",
    )
    assert done.exit_code == 0, done.output
    assert "1 retracted tombstone(s) restored" in done.stdout

    toko_b = make_ctx(business="toko-b", require_approval=True)
    assert proposals.pending(toko_b) == []
    row = toko_b.business.execute(
        "SELECT retracted_at, valid_to, retract_reason FROM facts"
    ).fetchone()
    assert tuple(row) == ("2026-05-01T00:00:00Z", "2026-05-01T00:00:00Z", "Salah baca promo")


@pytest.mark.parametrize(
    ("bad_fields", "expected"),
    [
        ({"retracted_at": "2026-05-01", "retract_reason": "\x1b\x00"}, "retract_reason"),
        ({"retracted_at": "2099-01-01", "retract_reason": "Salah"}, "future"),
    ],
)
def test_import_rejects_bad_retracted_fields_before_writing_anything(
    invoke: Invoke,
    make_ctx: MakeContext,
    tmp_path: Path,
    bad_fields: dict[str, str],
    expected: str,
) -> None:
    snap = tmp_path / "bad.jsonl"
    snap.write_text(
        "\n".join(
            [
                json.dumps({"text": "Fakta pertama aman.", "tier": "business"}),
                json.dumps({"text": "Fakta kedua rusak.", "tier": "business", **bad_fields}),
            ]
        ),
        encoding="utf-8",
    )
    res = invoke(
        "import", str(snap), "--business", "toko-b", "--agent", "claude-code", "--import-retracted"
    )
    assert res.exit_code == 1
    assert expected in res.stderr
    assert "Traceback" not in res.output
    toko_b = make_ctx(business="toko-b")
    assert toko_b.business.execute("SELECT count(*) FROM facts").fetchone()[0] == 0


def test_cross_business_export_import_remaps_forward_edges_and_skips_unresolved_external_ids(
    invoke: Invoke, make_ctx: MakeContext, tmp_path: Path
) -> None:
    toko_a = make_ctx(business="toko-a")
    # Forward-order edge: `part` created first, `whole` created second, then linked.
    part = facts.remember(toko_a, "Rak gula di gudang.", tier="business", keywords=["rak"]).fact_id
    whole = facts.remember(
        toko_a, "Gudang utama toko.", tier="business", keywords=["gudang"]
    ).fact_id
    external = facts.remember(
        toko_a, "Catatan privat eksternal.", tier="agent", keywords=["eksternal"]
    ).fact_id
    assert part and whole and external
    facts.link_facts(toko_a, part, whole, relation="part_of")
    facts.link_facts(toko_a, part, external, relation="related_to")

    # Export only `business` tier: `part` keeps `part_of: [whole]` and also has an external
    # `related_to: [external]` target not included in the filtered snapshot.
    snap = tmp_path / "filtered.jsonl"
    assert (
        invoke(
            "export",
            str(snap),
            "--business",
            "toko-a",
            "--agent",
            "claude-code",
            "--tier",
            "business",
        ).exit_code
        == 0
    )

    imported = invoke("import", str(snap), "--business", "toko-b", "--agent", "claude-code")
    assert imported.exit_code == 0, imported.output
    assert "1 unresolved link(s) skipped" in imported.stdout

    toko_b = make_ctx(business="toko-b")
    edges = toko_b.business.execute("SELECT src_id, dst_id, relation FROM edges").fetchall()
    assert len(edges) == 1
    assert edges[0]["relation"] == "part_of"
    assert edges[0]["src_id"] != part and edges[0]["dst_id"] != whole


def test_export_unwritable_path_returns_clean_exit_one(
    invoke: Invoke, cli_ctx: Context, tmp_path: Path
) -> None:
    facts.remember(cli_ctx, "Fakta toko.", tier="business")
    missing_parent = tmp_path / "nonexistent-dir" / "snapshot.jsonl"
    res = invoke("export", str(missing_parent), "--business", "tokoku")
    assert res.exit_code == 1
    assert "Cannot write" in res.stderr
    assert "Traceback" not in res.output


def test_export_import_keeps_the_review_interval(
    invoke: Invoke, make_ctx: MakeContext, tmp_path: Path, frozen_clock: Any
) -> None:
    toko_a = make_ctx(business="toko-a")
    due = timeutil.iso(timeutil.now() + timedelta(days=90))
    saved = facts.remember(
        toko_a, "Harga kopi susu Rp 9.000", tier="business", review_after=due
    ).fact_id
    assert saved is not None
    frozen_clock.advance(days=88)  # two days before it is due
    out = tmp_path / "snapshot.jsonl"
    assert (
        invoke("export", str(out), "--business", "toko-a", "--agent", "claude-code").exit_code == 0
    )
    assert json.loads(out.read_text(encoding="utf-8"))["review_interval_days"] == 90

    imported = invoke("import", str(out), "--business", "toko-b", "--agent", "claude-code")
    assert imported.exit_code == 0, imported.output
    toko_b = make_ctx(business="toko-b")
    row = toko_b.business.execute("SELECT review_interval_days FROM facts").fetchone()
    assert row["review_interval_days"] == 90


def test_export_dash_writes_to_stdout_and_the_count_to_stderr(
    invoke: Invoke, cli_ctx: Context, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    facts.remember(cli_ctx, "Harga kopi susu Rp 9.000", tier="business", keywords=["harga"])
    monkeypatch.chdir(tmp_path)
    result = invoke("export", "-", "--business", "tokoku")
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout.strip())["text"] == "Harga kopi susu Rp 9.000"
    assert "1 fact(s) exported" in result.stderr
    assert not (tmp_path / "-").exists()


def test_export_does_not_replace_a_file_without_force(
    invoke: Invoke, cli_ctx: Context, tmp_path: Path
) -> None:
    facts.remember(cli_ctx, "Harga kopi susu Rp 9.000", tier="business", keywords=["harga"])
    out = tmp_path / "snapshot.jsonl"
    out.write_text("isi lama\n", encoding="utf-8")
    refused = invoke("export", str(out), "--business", "tokoku")
    assert refused.exit_code == 1 and "--force" in refused.stderr
    assert out.read_text(encoding="utf-8") == "isi lama\n"
    replaced = invoke("export", str(out), "--business", "tokoku", "--force")
    assert replaced.exit_code == 0, replaced.output
    assert "Harga kopi" in out.read_text(encoding="utf-8")
