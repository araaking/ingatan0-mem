"""Facts tied to a project file: `check first` once the file stops saying what they say."""

from __future__ import annotations

import os
import sqlite3
import time
from dataclasses import replace
from pathlib import Path

import pytest

from ingatan import audit, brief, db, facts, filerefs, search
from ingatan.mcp.formatters import _render_recall
from ingatan.scope import Context, Scope, open_context, resolve_scope

CONFIG = "MAX_RETRIES = 3\nTIMEOUT_SECONDS = 30\n\ndef send_report():\n    return MAX_RETRIES\n"
FACT = "In app/config.py MAX_RETRIES is 3 for send_report()."


@pytest.fixture
def project(tmp_path: Path) -> Path:
    root = tmp_path / "project"
    (root / ".git").mkdir(parents=True)
    write(root, "app/config.py", CONFIG)
    return root.resolve()


def write(root: Path, rel: str, content: str) -> Path:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path


def in_project(ctx: Context, root: Path | str) -> Context:
    ctx.scope = replace(ctx.scope, project_dir=str(root))
    return ctx


def save(ctx: Context, text: str = FACT, **kwargs: object) -> str:
    result = facts.remember(ctx, text, keywords=[], entities=[], **kwargs)  # type: ignore[arg-type]
    assert result.fact_id
    return result.fact_id


def shown(ctx: Context, query: str = "MAX_RETRIES send_report") -> search.FactHit:
    return search.recall(ctx, query).facts[0]


def stamp_of(ctx: Context, fact_id: str) -> str | None:
    row = ctx.business.execute("SELECT file_stamps FROM facts WHERE id = ?", (fact_id,)).fetchone()
    return row[0]


def change(root: Path) -> None:
    write(root, "app/config.py", CONFIG.replace("= 3", "= 5") + "WORKERS = 3\n")


def test_a_changed_value_is_check_first_with_the_file_named(make_ctx, project) -> None:
    ctx = in_project(make_ctx(), project)
    save(ctx)
    assert shown(ctx).status == "valid"
    change(project)
    hit = shown(ctx)
    assert hit.status == "check first"
    assert hit.file_note == "app/config.py no longer has MAX_RETRIES with 3"
    result = search.recall(ctx, "MAX_RETRIES")
    assert hit.file_note in _render_recall("MAX_RETRIES", result, False)[0]
    assert hit.file_note in brief.build(ctx)


def test_an_unrelated_change_and_a_touch_do_not_flag_and_write_nothing(make_ctx, project) -> None:
    ctx = in_project(make_ctx(), project)
    fact_id = save(ctx)
    before = stamp_of(ctx, fact_id)
    write(project, "app/config.py", "# note\n" + CONFIG.replace("= 30", "= 90"))
    assert shown(ctx).status == "valid"
    os.utime(project / "app/config.py", (1, 1))
    assert shown(ctx).status == "valid"
    assert "app/config.py no longer" not in brief.build(ctx)
    assert stamp_of(ctx, fact_id) == before


def test_a_removed_file_and_a_renamed_function_are_flagged(make_ctx, project) -> None:
    ctx = in_project(make_ctx(), project)
    save(ctx)
    write(project, "app/config.py", CONFIG.replace("send_report", "deliver_report"))
    assert shown(ctx).file_note == "app/config.py no longer contains send_report"
    (project / "app/config.py").unlink()
    assert shown(ctx).file_note == "app/config.py was removed or moved"


def test_a_stamp_counts_only_in_its_own_project(make_ctx, project, tmp_path) -> None:
    ctx = in_project(make_ctx(), project)
    save(ctx)
    change(project)
    other = tmp_path / "other"
    write(other, "app/config.py", "nothing here\n")
    assert shown(in_project(ctx, other)).status == "valid"
    # No project folder, as over HTTP: nothing is checked and nothing is stamped.
    assert shown(in_project(ctx, "")).status == "valid"
    assert stamp_of(ctx, save(ctx, "The shop opens at 9 and app/config.py holds it.")) is None


def test_nothing_of_the_file_or_the_folder_is_stored(make_ctx, project) -> None:
    ctx = in_project(make_ctx(), project)
    stamp = stamp_of(ctx, save(ctx))
    assert stamp is not None
    assert str(project) not in stamp and "TIMEOUT_SECONDS" not in stamp
    exported = facts.export_facts(ctx)
    assert "file_stamps" not in str(exported)
    logged = [tuple(r) for r in ctx.business.execute("SELECT * FROM log")]
    assert "file_stamps" not in str(logged)


def test_secret_large_outside_and_linked_files_are_not_stamped(project, tmp_path) -> None:
    write(project, ".env", "API_TOKEN=abc\n")
    write(project, "certs/server.pem", "API_TOKEN\n")
    write(project, "big.py", "API_TOKEN = 1\n" * 40_000)
    outside = write(tmp_path, "outside.py", "API_TOKEN = 1\n")
    names = [".env", "certs/server.pem", "big.py", str(outside), "../outside.py", "no_file.py"]
    try:
        (project / "link.py").symlink_to(outside)
        names.append("link.py")
    except (OSError, NotImplementedError):
        pass
    for name in names:
        assert filerefs.make_stamp(str(project), f"API_TOKEN is read from {name}") is None, name
    inside = str(project / "app" / "config.py")
    assert filerefs.make_stamp(str(project), f"Retries are set in {inside}") is not None


def test_confirm_restamps_and_undo_puts_the_old_stamp_back(make_ctx, project) -> None:
    ctx = in_project(make_ctx(), project)
    fact_id = save(ctx)
    old = stamp_of(ctx, fact_id)
    change(project)
    facts.confirm(ctx, fact_id, "Read the file with the user.")
    assert shown(ctx).status == "valid"
    assert stamp_of(ctx, fact_id) != old
    log_id = ctx.business.execute("SELECT max(id) FROM log").fetchone()[0]
    audit.undo(ctx, log_id)
    assert stamp_of(ctx, fact_id) == old
    assert shown(ctx).status == "check first"


def test_confirm_after_the_file_went_away_clears_the_stamp(make_ctx, project) -> None:
    ctx = in_project(make_ctx(), project)
    fact_id = save(ctx)
    (project / "app/config.py").unlink()
    facts.confirm(ctx, fact_id, "Still true, the file was folded into another one.")
    assert stamp_of(ctx, fact_id) is None
    assert shown(ctx).status == "valid"


def test_forget_leaves_no_byte_of_the_stamp(make_ctx, project, ingatan_home) -> None:
    ctx = in_project(make_ctx(), project)
    write(project, "app/zebra_quartz.py", "ZEBRA_QUARTZ_LIMIT = 7141\n")
    fact_id = save(ctx, "app/zebra_quartz.py sets ZEBRA_QUARTZ_LIMIT to 7141.")
    stamp = stamp_of(ctx, fact_id)
    assert stamp is not None
    project_id = stamp.split('"')[3]
    facts.confirm(ctx, fact_id, "Checked.")
    facts.forget(ctx, fact_id, by_user=True)
    for path in ingatan_home.glob("*.db*"):
        data = path.read_bytes()
        assert project_id.encode() not in data and b"zebra_quartz" not in data.lower(), path.name


def test_the_project_folder_is_the_nearest_marker_below_home(tmp_path) -> None:
    home = Path.home()
    (home / ".git").mkdir()
    (home / "notes").mkdir()
    assert filerefs.project_root(home / "notes") == ""
    repo = home / "code" / "proyekku"
    (repo / "src").mkdir(parents=True)
    (repo / ".ingatan.toml").write_text(
        'business = "proyekku"\nagent = "asisten"\n', encoding="utf-8"
    )
    assert filerefs.project_root(repo / "src") == str(repo.resolve())
    env = {"INGATAN_HOME": str(tmp_path / "data"), "INGATAN_BUSINESS": "a", "INGATAN_AGENT": "b"}
    assert resolve_scope(repo / "src", env).project_dir == str(repo.resolve())


def test_paths_are_picked_out_of_text_and_entities() -> None:
    text = "See docs/SETUP.md, cli\\doctor.py:12 and the Makefile; e.g. version 1.45.0."
    assert filerefs.named_files(text, ["sync_report.py"]) == [
        "docs/SETUP.md",
        "cli/doctor.py",
        "Makefile",
        "sync_report.py",
    ]


def test_a_file_without_the_column_keeps_working(ingatan_home, project) -> None:
    ingatan_home.mkdir(parents=True, exist_ok=True)
    older = [m for m in db.load_migrations() if m.version < 27]
    for name in ("tokoku.db", "global.db"):
        conn = sqlite3.connect(ingatan_home / name, isolation_level=None)
        conn.row_factory = sqlite3.Row
        db.migrate(conn, migrations=older)
        conn.close()
    scope = Scope(business="tokoku", agent="asisten", home=ingatan_home, project_dir=str(project))
    with open_context(scope, borrowed=True) as ctx:
        fact_id = save(ctx)
        change(project)
        assert shown(ctx).status == "valid"
        assert "check first" not in brief.build(ctx)
        facts.confirm(ctx, fact_id, "Checked.")


@pytest.mark.parametrize("piece", ["[", "]", "(", ")", "+", "[/", "a[", "(a", "a)/", "~", "a/"])
def test_looking_for_file_names_takes_one_pass(piece: str) -> None:
    """8,000 brackets took 1.7 seconds and 64,000 would have taken minutes."""
    text = piece * (64_000 // len(piece))
    started = time.perf_counter()
    assert filerefs.file_mentions(text) == []
    assert time.perf_counter() - started < 5


@pytest.mark.parametrize(
    ("text", "found"),
    [
        ("ubah (app.py) dulu", ["app.py"]),
        ("lihat [app.py](src/app.py)", ["[app.py](src/app.py"]),
        ("di [C:/toko/app.py]", ["C:/toko/app.py"]),
        ("di (C:/toko/app.py)", ["C:/toko/app.py"]),
        ("halaman app/[id]/page.tsx dan ([slug].tsx)", ["app/[id]/page.tsx", "[slug].tsx"]),
        ("app/(grup)/page.tsx, lib/util.ts.", ["app/(grup)/page.tsx", "lib/util.ts"]),
    ],
)
def test_file_names_beside_brackets_are_found(text: str, found: list[str]) -> None:
    assert filerefs.file_mentions(text) == found
