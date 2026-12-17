from __future__ import annotations

import dataclasses
import json
import sqlite3
from typing import TYPE_CHECKING, Annotated, Any

import typer

from ingatan.cli._shared import (
    AgentOption,
    BusinessOption,
    app,
    cli_command,
    open_ctx,
)
from ingatan.cli.render import log_line, one_line, render_diff, safe, shorten
from ingatan.errors import ConfigError, IngatanError, NotFoundError, ValidationError

if TYPE_CHECKING:
    from ingatan.scope import Context, Scope

# ---- log, diff, undo -----------------------------------------------------------------


@app.command("log")
@cli_command
def log_command(
    limit: Annotated[int, typer.Option("--limit", "-n", min=1, help="How many entries.")] = 20,
    fact: Annotated[str | None, typer.Option("--fact", help="Only this fact or proposal.")] = None,
    pass_id: Annotated[
        int | None, typer.Option("--pass", min=1, help="Only entries from this consolidation pass.")
    ] = None,
    agent: AgentOption = None,
    business: BusinessOption = None,
) -> None:
    """List log entries, newest first."""
    from ingatan import audit, facts

    with open_ctx(business=business, agent=agent, must_exist=True) as ctx:
        if pass_id is not None:
            found = audit.entries(ctx, pass_id=pass_id, limit=limit, newest_first=True)
            if not found:
                raise NotFoundError(f"No log entries for consolidation pass {pass_id}.")
        elif fact is not None and fact.startswith("f_"):
            found = list(reversed(facts.history(ctx, fact)))[:limit]
        elif fact is not None:
            found = audit.entries(ctx, fact_id=fact, limit=limit, newest_first=True)
            if not found:
                raise NotFoundError(f"No log entries for {fact}.")
        else:
            found = audit.entries(ctx, limit=limit, newest_first=True)
        if not found:
            typer.echo("The log is empty.")
        for entry in found:
            typer.echo(log_line(entry))


@app.command()
@cli_command
def diff(
    log_id: Annotated[int, typer.Argument(help="Log entry id, as shown by `ingatan log`.")],
    agent: AgentOption = None,
    business: BusinessOption = None,
) -> None:
    """Show the before and after of one log entry, field by field."""
    from ingatan import audit

    with open_ctx(business=business, agent=agent, must_exist=True) as ctx:
        entry = audit.get(ctx, log_id)
        typer.echo(render_diff(audit.diff(ctx, log_id), entry))


@app.command()
@cli_command
def undo(
    log_id: Annotated[
        int | None, typer.Argument(help="Log entry id, as shown by `ingatan log`.")
    ] = None,
    pass_id: Annotated[
        int | None,
        typer.Option(
            "--pass", min=1, help="Undo every change written during consolidation pass N."
        ),
    ] = None,
    agent: AgentOption = None,
    business: BusinessOption = None,
) -> None:
    """Reverse one log entry or a whole consolidation pass (`--pass N`)."""
    from ingatan import audit

    if pass_id is not None and log_id is not None:
        raise ValidationError("Pass either a log entry id or --pass N, not both.")
    if pass_id is None and log_id is None:
        raise ValidationError("Provide a log entry id or --pass N.")
    with open_ctx(business=business, agent=agent) as ctx:
        if pass_id is not None:
            result = audit.undo_pass(ctx, pass_id)
            undone = result.undone
            if undone:
                typer.echo(
                    f"Undid consolidation pass #{pass_id} ({len(undone)} entry/entries). "
                    f"New log entries: {', '.join(str(i) for i in undone)}."
                )
            else:
                typer.echo(f"Nothing to undo in consolidation pass #{pass_id}.")
            if result.skipped:
                total = sum(result.skipped.values())
                ops = ", ".join(f"{op} x{n}" for op, n in sorted(result.skipped.items()))
                typer.echo(
                    f"{total} entries of this pass cannot be undone ({ops}): "
                    "review proposals with `ingatan proposals`."
                )
            return
        assert log_id is not None
        entry = audit.get(ctx, log_id)
        new_id = audit.undo(ctx, log_id)
    typer.echo(f"Undid entry {log_id} ({entry.op} of {entry.fact_id}). New log entry: {new_id}.")


# ---- retract -------------------------------------------------------------------------


@app.command()
@cli_command
def retract(
    fact_id: Annotated[str, typer.Argument(help="Fact id.")],
    reason: Annotated[
        str,
        typer.Option(
            "--reason", "-r", help="Why the fact was never true (who said so, which source)."
        ),
    ],
    yes: Annotated[bool, typer.Option("--yes", "-y", help="Do not ask for confirmation.")] = False,
    as_agent: Annotated[
        bool,
        typer.Option(
            "--as-agent",
            help="Respect require_approval instead of bypassing the queue as the user.",
        ),
    ] = False,
    json_out: Annotated[bool, typer.Option("--json", help="Emit JSON.")] = False,
    agent: AgentOption = None,
    business: BusinessOption = None,
) -> None:
    """Withdraw a fact that was never true (any tier).

    The fact is closed and kept with the reason; remembering the same statement again is
    refused. `ingatan undo` of the retract entry takes it back.
    """
    from ingatan import facts
    from ingatan.scope import find_fact

    with open_ctx(business=business, agent=agent) as ctx:
        found = find_fact(ctx, fact_id)
        if found is None:
            raise NotFoundError(f"No fact {fact_id}.")
        row = found[1]
        if not yes and not as_agent:
            typer.echo(f"{fact_id}  [{row['tier']}]  {safe(str(row['agent']))}")
            typer.echo(f"    {shorten(str(row['text']), 300)}")
            typer.echo(f"    reason: {shorten(reason, 300)}")
            if not typer.confirm("Retract this fact as never true?"):
                typer.echo("Nothing was retracted.")
                raise typer.Exit(1)
        result = facts.retract(ctx, fact_id, reason, by_user=not as_agent)
    if json_out:
        typer.echo(json.dumps(dataclasses.asdict(result), ensure_ascii=False, sort_keys=True))
        return
    typer.echo(one_line(result.message))


def _open_dependents(ctx: Context, fact_id: str) -> tuple[str, ...]:
    """Visible open facts that were derived from `fact_id` (`derived_from` edges)."""
    from ingatan.facts._util import is_closed
    from ingatan.scope import find_fact

    found: list[str] = []
    for row in ctx.business.execute(
        "SELECT src_id FROM edges WHERE dst_id = ? AND relation = 'derived_from' ORDER BY id",
        (fact_id,),
    ).fetchall():
        dep_id = str(row["src_id"])
        dep = find_fact(ctx, dep_id)
        if dep is not None and not is_closed(dep[1]) and dep_id not in found:
            found.append(dep_id)
    return tuple(found)


@app.command()
@cli_command
def forget(
    fact_id: Annotated[
        str,
        typer.Argument(
            help="Fact id; or n_<id> for a note of an ingested document, e_<id> for a "
            "captured episode (see `ingatan log` and the brief)."
        ),
    ],
    yes: Annotated[bool, typer.Option("--yes", "-y", help="Do not ask for confirmation.")] = False,
    also_episode_in: Annotated[
        str | None,
        typer.Option(
            "--also-episode-in",
            metavar="BUSINESS",
            help="For a global fact digested from an episode of another business: delete "
            "that episode too, in this business.",
        ),
    ] = None,
    cascade: Annotated[
        bool,
        typer.Option(
            "--cascade",
            help="Also forget facts derived from this one (each is shown and confirmed).",
        ),
    ] = False,
    agent: AgentOption = None,
    business: BusinessOption = None,
) -> None:
    """Forget a fact of any tier, an ingested note or a captured episode for good, as the user.

    This cannot be undone. A note (`n_<id>`, as `ingatan log` shows it for `ingest`) is one
    heading section of an ingested Markdown file; the file itself is not touched. An episode
    (`e_<id>`) is one captured turn of the business.

    A global fact can be forgotten from any business, and only the episode it was digested
    from in this business is deleted with it. When that episode is in another business, the
    command says so; `--also-episode-in BUSINESS` deletes it in the same run.
    """
    from ingatan import episodes, facts
    from ingatan import ingest as ingest_store
    from ingatan.scope import find_fact

    note_id = ingest_store.parse_note_id(fact_id)
    episode_id = episodes.parse_episode_id(fact_id)
    if also_episode_in is not None and (note_id is not None or episode_id is not None):
        raise ValidationError("--also-episode-in goes with a fact id, not a note or an episode.")
    if note_id is not None:
        _forget_note(note_id, yes=yes, agent=agent, business=business)
        return
    if episode_id is not None:
        _forget_episode(episode_id, yes=yes, agent=agent, business=business)
        return
    with open_ctx(business=business, agent=agent) as ctx:
        found = find_fact(ctx, fact_id)
        if found is None:
            raise NotFoundError(f"No fact {fact_id}.")
        row = found[1]
        # Read before the fact is gone: where its source episode is, if not in this business,
        # and the text that turns there may quote.
        elsewhere = _episode_elsewhere(ctx, row)
        fact_text = str(row["text"])
        target = None
        if also_episode_in is not None:
            target = _check_also_episode_in(ctx, fact_id, elsewhere, also_episode_in)
        if not yes:
            typer.echo(safe(f"{fact_id}  [{row['tier']}]  {row['agent']}"))
            typer.echo(f"    {shorten(str(row['text']), 300)}")
            if target is not None and elsewhere is not None:
                typer.echo(
                    f"    and its source episode e_{elsewhere[0]} in business {target}, with "
                    "any other turn there that quotes the fact"
                )
            elif elsewhere is not None:
                typer.echo(
                    f"    (its source episode e_{elsewhere[0]} is in business {elsewhere[1]} "
                    f"and is kept; add --also-episode-in {elsewhere[1]} to delete it too)"
                )
            if not typer.confirm("Forget this fact for good? This cannot be undone."):
                typer.echo("Nothing was forgotten.")
                raise typer.Exit(1)
        purge_notes: list[str] = []
        same_text: tuple[str, ...] = ()
        # Looked up before the fact goes, so a "database busy" note raised after the
        # deletion cannot hide the dependents from the cascade.
        derived_facts: tuple[str, ...] = _open_dependents(ctx, fact_id)
        try:
            fres = facts.forget(ctx, fact_id, by_user=True)
            same_text = fres.same_text_facts
            derived_facts = tuple(dict.fromkeys([*derived_facts, *fres.derived_facts]))
        except IngatanError as exc:
            # `forget` raises its "database busy" note AFTER the fact is gone. The deletion
            # of the other episode that was asked for must still happen: say the note last.
            if find_fact(ctx, fact_id) is not None:
                raise
            purge_notes.append(exc.message)
        cascaded: list[str] = []
        if cascade and derived_facts:
            for dep_id in derived_facts:
                dep = find_fact(ctx, dep_id)
                if dep is None:
                    continue
                dep_row = dep[1]
                should_delete = yes
                if not yes:
                    typer.echo(safe(f"{dep_id}  [{dep_row['tier']}]  (derived from {fact_id})"))
                    typer.echo(f"    {shorten(str(dep_row['text']), 300)}")
                    should_delete = typer.confirm(
                        f"Also forget derived fact {dep_id} for good? This cannot be undone."
                    )
                if should_delete:
                    try:
                        facts.forget(ctx, dep_id, by_user=True)
                    except IngatanError as exc:
                        # Same as the primary fact: the note comes after the deletion.
                        if find_fact(ctx, dep_id) is not None:
                            raise
                        purge_notes.append(exc.message)
                    cascaded.append(dep_id)
        other_scope = dataclasses.replace(ctx.scope, business=target) if target else None
    typer.echo(f"Forgotten {fact_id}. Its content is gone from the database and the log.")
    if cascaded:
        typer.echo(f"Also forgotten derived fact(s): {', '.join(cascaded)}.")
    remaining_derived = [d for d in derived_facts if d not in cascaded]
    if remaining_derived:
        typer.echo(
            f"Derived fact(s) marked 'check first' (may still restate it): "
            f"{', '.join(remaining_derived)}. Use `ingatan forget --cascade` or forget them too."
        )
    if same_text:
        typer.echo(
            f"The same statement is still stored as {', '.join(same_text)} (not removed): "
            "forget those too if it must be gone."
        )
    if elsewhere is not None:
        _forget_episode_elsewhere(elsewhere, other_scope, fact_text)
    if purge_notes:
        for note in dict.fromkeys(purge_notes):
            typer.echo(f"ingatan: {safe(note, keep_newlines=True)}", err=True)
        raise typer.Exit(1)


def _forget_episode_elsewhere(
    elsewhere: tuple[int, str], other_scope: Scope | None, fact_text: str
) -> None:
    """What happens to the source episode of a forgotten fact that lies in another business."""
    from ingatan import episodes
    from ingatan.scope import open_context

    episode, origin = elsewhere
    if other_scope is None:
        typer.echo(
            f"Its source episode e_{episode} is in business {origin} and was kept; it may "
            f"quote the fact. To delete it too: ingatan forget e_{episode} --business {origin}"
        )
        return
    with open_context(other_scope) as other:
        gone = episodes.forget(other, episode)
        quoting = episodes.forget_quoting(other, fact_text)
    if gone is None:
        typer.echo(
            f"Episode e_{episode} is no longer in business {origin}: nothing more to delete."
        )
    else:
        typer.echo(f"Forgotten e_{episode} of business {origin}, the episode it came from.")
    if quoting:
        typer.echo(
            f"Forgotten {len(quoting)} other turn(s) of business {origin} that quoted the "
            f"fact: {', '.join(f'e_{i}' for i in quoting)}."
        )


def _episode_elsewhere(ctx: Context, row: sqlite3.Row) -> tuple[int, str] | None:
    """`(episode id, business)` of the fact's source episode when it lies in another business.

    `facts.forget` deletes the source episode only in the business it runs for: an episode id
    counts the rows of one business file. A global fact can come from any business.
    """
    try:
        source: Any = json.loads(str(row["source"]))
    except ValueError:
        return None
    if not isinstance(source, dict):
        return None
    episode: Any = source.get("episode")  # pyright: ignore[reportUnknownMemberType]
    origin: Any = source.get("episode_business")  # pyright: ignore[reportUnknownMemberType]
    if isinstance(episode, bool) or not isinstance(episode, int) or not isinstance(origin, str):
        return None
    from ingatan.scope import validate_business

    try:
        origin = validate_business(origin)
    except ConfigError:
        return None
    return None if origin == ctx.scope.business else (episode, origin)


def _check_also_episode_in(
    ctx: Context, fact_id: str, elsewhere: tuple[int, str] | None, requested: str
) -> str:
    """The business named by `--also-episode-in`, once it is the one the fact names.

    Checked before anything is forgotten: a wrong name changes nothing.
    """
    from ingatan.scope import db_path, validate_business

    target = validate_business(requested)
    if elsewhere is None:
        raise ValidationError(
            f"{fact_id} names no source episode in another business, so --also-episode-in "
            "has nothing to delete. Nothing was forgotten."
        )
    if elsewhere[1] != target:
        raise ValidationError(
            f"The source episode of {fact_id} is in business {elsewhere[1]}, not {target}. "
            "Nothing was forgotten."
        )
    if not db_path(ctx.scope.home, target).is_file():
        raise NotFoundError(
            f"Business {target} has no database in {ctx.scope.home}. Nothing was forgotten."
        )
    return target


def _forget_episode(episode_id: int, *, yes: bool, agent: str | None, business: str | None) -> None:
    from ingatan import episodes

    with open_ctx(business=business, agent=agent) as ctx:
        episode = episodes.find(ctx, episode_id)
        if episode is None:
            raise NotFoundError(f"No episode e_{episode_id} in business {ctx.scope.business}.")
        name = ctx.scope.business
        if not yes:
            typer.echo(
                safe(f"e_{episode.id}  [episode]  {episode.agent}  {episode.created_at[:10]}")
            )
            typer.echo(f"    User: {shorten(episode.user_text, 200)}")
            typer.echo(f"    Assistant: {shorten(episode.assistant_text, 200)}")
            if not typer.confirm("Forget this episode for good? This cannot be undone."):
                typer.echo("Nothing was forgotten.")
                raise typer.Exit(1)
        episodes.forget(ctx, episode_id)
    typer.echo(f"Forgotten e_{episode_id} of business {name}. The captured turn is gone.")


def _forget_note(note_id: int, *, yes: bool, agent: str | None, business: str | None) -> None:
    from ingatan import ingest as ingest_store

    with open_ctx(business=business, agent=agent) as ctx:
        note = ingest_store.find_note(ctx, note_id)
        if note is None:
            raise NotFoundError(f"No note n_{note_id}.")
        if not yes:
            typer.echo(f"n_{note.id}  [note]  {one_line(note.path)} > {one_line(note.heading)}")
            typer.echo(f"    {shorten(note.text, 300)}")
            if not typer.confirm("Forget this note for good? This cannot be undone."):
                typer.echo("Nothing was forgotten.")
                raise typer.Exit(1)
        ingest_store.forget_note(ctx, note_id)
    typer.echo(
        f"Forgotten n_{note_id}. Its content is gone from the database and the log; "
        "the file on disk is unchanged."
    )
