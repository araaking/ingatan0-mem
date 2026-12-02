"""`ingatan forget`: the source episode of a global fact that lies in another business, and
`e_<id>` for one captured episode."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from typer.testing import Result

from ingatan import audit, episodes, facts
from ingatan.scope import Context

Invoke = Callable[..., Result]
MakeContext = Callable[..., Context]

MARK = "zzgiliranrahasiazz"
OTHER_MARK = "zzgiliranlainzz"


def raw_bytes(home: Path, name: str) -> bytes:
    blob = b""
    for suffix in ("", "-wal", "-shm"):
        path = home / f"{name}.db{suffix}"
        if path.exists():
            blob += path.read_bytes()
    return blob


def global_fact_from_toko_a(make_ctx: MakeContext) -> tuple[str, int, Context, Context]:
    """A global fact digested in toko-a from an episode there; toko-b has an episode with
    the same number, which has nothing to do with it."""
    toko_a = make_ctx(business="toko-a")
    toko_b = make_ctx(business="toko-b")
    episode = episodes.record(toko_a, f"Catat ya: {MARK} pemilik suka kopi tanpa gula", "Baik.")
    same_number = episodes.record(toko_b, f"Pesan lain {OTHER_MARK}", "Oke.")
    assert same_number == episode
    saved = facts.remember(
        toko_a, "Pemilik suka kopi tanpa gula", tier="global", entities=["pemilik"], episode=episode
    )
    assert saved.fact_id is not None
    return saved.fact_id, episode, toko_a, toko_b


def episode_ids(ctx: Context) -> list[int]:
    return [int(r["id"]) for r in ctx.business.execute("SELECT id FROM episodes")]


def test_forgetting_from_another_business_names_the_kept_episode_and_its_command(
    configured: None, make_ctx: MakeContext, invoke: Invoke, ingatan_home: Path
) -> None:
    fact_id, episode, toko_a, toko_b = global_fact_from_toko_a(make_ctx)
    result = invoke("forget", fact_id, "--yes", "-b", "toko-b")
    assert result.exit_code == 0, result.output
    hint = f"To delete it too: ingatan forget e_{episode} --business toko-a"
    assert f"Its source episode e_{episode} is in business toko-a and was kept" in result.stdout
    assert hint in result.stdout
    assert episode_ids(toko_a) == [episode] and episode_ids(toko_b) == [episode]
    follow = invoke("forget", f"e_{episode}", "--yes", "--business", "toko-a")
    assert follow.exit_code == 0, follow.output
    assert f"Forgotten e_{episode} of business toko-a" in follow.stdout
    assert episode_ids(toko_a) == [] and episode_ids(toko_b) == [episode]
    assert MARK.encode() not in raw_bytes(ingatan_home, "toko-a")
    assert OTHER_MARK.encode() in raw_bytes(ingatan_home, "toko-b")


def test_also_episode_in_deletes_that_episode_down_to_the_bytes(
    configured: None, make_ctx: MakeContext, invoke: Invoke, ingatan_home: Path
) -> None:
    fact_id, episode, toko_a, toko_b = global_fact_from_toko_a(make_ctx)
    asked = invoke("forget", fact_id, "-b", "toko-b", "--also-episode-in", "toko-a", input="y\n")
    assert asked.exit_code == 0, asked.output
    assert f"and its source episode e_{episode} in business toko-a" in asked.stdout
    assert f"Forgotten e_{episode} of business toko-a, the episode it came from." in asked.stdout
    assert "To delete it too" not in asked.stdout
    assert episode_ids(toko_a) == [] and episode_ids(toko_b) == [episode]
    assert MARK.encode() not in raw_bytes(ingatan_home, "toko-a")
    [entry] = [e for e in audit.entries(toko_a) if e.fact_id == f"e_{episode}"]
    assert entry.op == "forget" and entry.change is None and entry.tier == "business"


def test_also_episode_in_deletes_other_turns_there_that_quote_the_fact(
    configured: None, make_ctx: MakeContext, invoke: Invoke, ingatan_home: Path
) -> None:
    fact_id, episode, toko_a, toko_b = global_fact_from_toko_a(make_ctx)
    quoting = episodes.record(toko_a, "Ingat: Pemilik suka kopi tanpa gula. Catat.", "Siap.")
    unrelated = episodes.record(toko_a, "Stok gula pasir tinggal dua karung", "Oke.")
    shown = invoke("forget", fact_id, "-b", "toko-b", input="n\n")
    assert "add --also-episode-in toko-a to delete it too" in shown.stdout
    done = invoke("forget", fact_id, "--yes", "-b", "toko-b", "--also-episode-in", "toko-a")
    assert done.exit_code == 0, done.output
    assert f"Forgotten 1 other turn(s) of business toko-a that quoted the fact: e_{quoting}." in (
        done.stdout
    )
    assert episode_ids(toko_a) == [unrelated] and episode_ids(toko_b) == [episode]
    assert b"Pemilik suka kopi tanpa gula" not in raw_bytes(ingatan_home, "toko-a")


def test_a_wrong_or_needless_also_episode_in_changes_nothing(
    configured: None, make_ctx: MakeContext, invoke: Invoke
) -> None:
    fact_id, episode, toko_a, _ = global_fact_from_toko_a(make_ctx)
    wrong = invoke("forget", fact_id, "--yes", "-b", "toko-b", "--also-episode-in", "toko-c")
    assert wrong.exit_code == 1
    assert "is in business toko-a, not toko-c" in wrong.stderr
    assert "Nothing was forgotten" in wrong.stderr
    bad_name = invoke("forget", fact_id, "--yes", "-b", "toko-b", "--also-episode-in", "Toko A")
    assert bad_name.exit_code == 1
    # From toko-a itself, forget deletes the episode on its own: the option has nothing to do.
    needless = invoke("forget", fact_id, "--yes", "-b", "toko-a", "--also-episode-in", "toko-a")
    assert needless.exit_code == 1 and "nothing to delete" in needless.stderr
    plain = facts.remember(toko_a, "Toko buka jam 8", tier="business", entities=["jam"])
    assert plain.fact_id is not None
    no_episode = invoke(
        "forget", plain.fact_id, "--yes", "-b", "toko-a", "--also-episode-in", "toko-b"
    )
    assert no_episode.exit_code == 1 and "names no source episode" in no_episode.stderr
    note = invoke("forget", "n_1", "--yes", "--also-episode-in", "toko-a")
    assert note.exit_code == 1 and "goes with a fact id" in note.stderr
    assert episode_ids(toko_a) == [episode]
    assert facts.history(toko_a, fact_id)  # the global fact is still there
    assert invoke("forget", fact_id, "--yes", "-b", "toko-a").exit_code == 0
    assert episode_ids(toko_a) == []  # same business: forget took the episode as before


def test_an_episode_already_gone_is_said_and_is_not_an_error(
    configured: None, make_ctx: MakeContext, invoke: Invoke
) -> None:
    fact_id, episode, toko_a, _ = global_fact_from_toko_a(make_ctx)
    assert episodes.forget(toko_a, episode) is not None
    result = invoke("forget", fact_id, "--yes", "-b", "toko-b", "--also-episode-in", "toko-a")
    assert result.exit_code == 0, result.output
    assert f"Episode e_{episode} is no longer in business toko-a" in result.stdout


def test_forget_one_episode_asks_first(
    configured: None, make_ctx: MakeContext, invoke: Invoke
) -> None:
    toko_a = make_ctx(business="toko-a")
    episode = episodes.record(toko_a, "Kata sandi wifi gudang diganti", "Baik.")
    declined = invoke("forget", f"e_{episode}", "-b", "toko-a", input="n\n")
    assert declined.exit_code == 1
    assert "Kata sandi wifi gudang diganti" in declined.stdout
    assert "Nothing was forgotten" in declined.stdout
    assert episode_ids(toko_a) == [episode]
    assert invoke("forget", f"e_{episode}", "-b", "toko-a", input="y\n").exit_code == 0
    assert episode_ids(toko_a) == []
    missing = invoke("forget", f"e_{episode}", "--yes", "-b", "toko-a")
    assert missing.exit_code == 1 and f"No episode e_{episode} in business toko-a" in missing.stderr


def test_parse_episode_id() -> None:
    assert episodes.parse_episode_id("e_17") == 17
    for value in ("e_0", "e_", "n_17", "f_17", "e_17x", "17"):
        assert episodes.parse_episode_id(value) is None
