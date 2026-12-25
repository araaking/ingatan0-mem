from __future__ import annotations

import contextlib
import dataclasses
import json
import math
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any

import typer

from ingatan.cli._shared import (
    AgentOption,
    BusinessOption,
    app,
    cli_command,
    open_ctx,
    require_database,
)
from ingatan.cli.render import one_line, shorten
from ingatan.errors import IngatanError, NotFoundError, ValidationError
from ingatan.scope import data_home

if TYPE_CHECKING:
    from ingatan.scope import Context

# ---- ingest, import, move, conflicts, hook -------------------------------------------


# ---- extract --------------------------------------------------------------------------


@app.command()
@cli_command
def extract(
    limit: Annotated[
        int, typer.Option("--limit", min=1, help="How many pending episodes to read.")
    ] = 10,
    dry_run: Annotated[
        bool,
        typer.Option("--dry-run", help="Show what would be proposed and write nothing."),
    ] = False,
    documents: Annotated[
        bool,
        typer.Option(
            "--documents", help="Read ingested notes that were not read yet, not episodes."
        ),
    ] = False,
    retry_failed: Annotated[
        bool,
        typer.Option(
            "--retry-failed",
            help="Also read the texts that were left out after repeated failed readings.",
        ),
    ] = False,
    send_all: Annotated[
        bool,
        typer.Option(
            "--all",
            help="Send every pending episode, including greetings and other trivial turns.",
        ),
    ] = False,
    agent: AgentOption = None,
    business: BusinessOption = None,
) -> None:
    """Let the configured model read captured conversations and propose facts (optional).

    Off by default: it needs `[llm] provider` and `model` (an Ollama model, or any
    OpenAI-compatible endpoint). The model reads this agent's pending episodes (or, with
    --documents, the ingested notes it has not read), and what it finds goes to the proposal
    queue, marked with the model's name. Trivial turns (greetings, "ok", bare questions) are
    not sent: they are marked as handled and counted, and `--all` sends them anyway.
    Nothing becomes a fact until you approve it with `ingatan proposals approve`.
    """
    with open_ctx(business=business, agent=agent) as ctx:
        from ingatan import extract as extraction

        report = extraction.extract_pending(
            ctx,
            limit=limit,
            dry_run=dry_run,
            documents=documents,
            retry_failed=retry_failed,
            admit_all=send_all,
        )
    verb = "would be proposed" if dry_run else "proposed"
    read = report.notes_read if documents else report.episodes_read
    what = "note(s)" if documents else "episode(s)"
    typer.echo(
        f"Read {read} {what} with {report.model}: "
        f"{report.proposed} fact(s) {verb}, {report.rejected} dropped, "
        f"{report.known} already known, {report.errors} failed."
    )
    if report.episodes_skipped:
        typer.echo(
            f"{report.episodes_skipped} trivial episode(s) "
            f"{'would be skipped' if dry_run else 'skipped'} (not sent to the model"
            f"{'' if dry_run else ', marked handled'}; `ingatan extract --all` sends them)."
        )
    if report.withdrawn:
        typer.echo(f"{report.withdrawn} retracted before (skipped)")
    for text in report.texts:
        typer.echo(f"  {'would propose' if dry_run else 'proposed'}: {shorten(text, 100)}")
    if report.errors:
        typer.echo(f"ingatan: the model failed on a text: {one_line(report.last_error)}", err=True)
    if report.proposed and not dry_run:
        typer.echo(
            "Nothing is a fact yet. Review with `ingatan proposals list`, then "
            "`ingatan proposals approve <id>` or `reject <id>`."
        )
    if report.left_out:
        again = "ingatan extract --documents" if documents else "ingatan extract"
        typer.echo(
            f"{report.left_out} {what} left out after {extraction.MAX_READ_FAILURES} failed "
            f"readings. `{again} --retry-failed` reads them again."
        )
    if report.unreachable:
        typer.echo(
            f"ingatan: stopped after {extraction.MAX_UNREACHABLE} calls in a row without an "
            "answer. A call that timed out counts as a failed reading of its text; a model "
            "that could not be reached is held against no text. Run it again when it answers.",
            err=True,
        )
    if report.unreachable or (report.errors and report.errors == read):
        raise typer.Exit(1)


@app.command()
@cli_command
def ingest(
    paths: Annotated[
        list[Path] | None, typer.Argument(help="One or more Markdown files or folders.")
    ] = None,
    claude_memory: Annotated[
        bool,
        typer.Option(
            "--claude-memory",
            help="Import Markdown files from Claude Code's memory folder for the current project.",
        ),
    ] = False,
    connector: Annotated[
        str | None,
        typer.Option(
            "--connector",
            help="Named local folder connector preset (github, notion, drive).",
        ),
    ] = None,
    force: Annotated[
        bool,
        typer.Option("--force", help="Read every file again, even one that has not changed."),
    ] = False,
    prune: Annotated[
        bool,
        typer.Option(
            "--prune",
            help="Forget the notes of files under the given folders that no longer exist. "
            "This cannot be undone.",
        ),
    ] = False,
    business: BusinessOption = None,
    agent: AgentOption = None,
) -> None:
    """Read Markdown documents into searchable notes.

    Links to files outside a folder are not followed. One run writes at most 1,000
    changed files per path given; run it again to go on with the rest. Pass
    `--claude-memory` to import Claude Code's project memory files (64 KiB cap per file).

    The notes of a file that was deleted or renamed stay until you pass `--prune`.
    """
    from ingatan.ingest.connectors import KNOWN_CONNECTORS, ingest_connector

    target_paths = list(paths or [])
    connector_name: str | None = None
    if connector is not None:
        connector_name = connector.strip()
        if connector_name not in KNOWN_CONNECTORS:
            raise ValidationError(
                f"Unknown connector '{connector}'. Use one of: {', '.join(KNOWN_CONNECTORS)}."
            )
        if claude_memory:
            raise ValidationError("Cannot combine --connector with --claude-memory.")
        if not target_paths:
            raise ValidationError("Pass one or more paths when using --connector.")
    elif not target_paths and not claude_memory:
        raise ValidationError("Pass one or more Markdown paths, or --claude-memory.")
    missing = [str(path) for path in target_paths if not path.exists()]
    if missing:
        raise NotFoundError(f"No such file or folder: {', '.join(missing)}")
    files = created = replaced = not_read = 0
    from ingatan import ingest as ingest_store

    skipped: list[ingest_store.Skipped] = []
    gone: list[str] = []
    pruned = 0
    with open_ctx(business=business, agent=agent) as ctx:
        folders = list(dict.fromkeys(target_paths))
        if claude_memory:
            from ingatan.ingest.claude_memory import ingest_claude_memory, locate_claude_memory_dir

            memory_folder = locate_claude_memory_dir()
            if memory_folder is not None:
                folders.append(memory_folder)
            report = ingest_claude_memory(ctx, force=force)
            files += report.files
            created += report.created
            replaced += report.replaced
            not_read += report.not_read
            skipped.extend(report.skipped)
        for path in dict.fromkeys(target_paths):
            if connector_name is not None:
                report = ingest_connector(ctx, connector_name, str(path), force=force)
            else:
                report = ingest_store.ingest_path(ctx, path, force=force)
            files += report.files
            created += report.created
            replaced += report.replaced
            not_read += report.not_read
            skipped.extend(report.skipped)
        for folder in folders:
            if prune:
                paths_gone, count = ingest_store.prune_missing(ctx, folder)
                pruned += count
            else:
                paths_gone = ingest_store.find_missing(ctx, folder)
            gone.extend(path for path in paths_gone if path not in gone)
    typer.echo(f"Files: {files}  created: {created}  replaced: {replaced}  skipped: {len(skipped)}")
    for item in skipped:
        typer.echo(f"  skipped: {one_line(str(item))}")
    if gone:
        names = ", ".join(one_line(path) for path in gone[:5])
        if len(gone) > 5:
            names += f" and {len(gone) - 5} more"
        if prune:
            typer.echo(f"Forgot {pruned} note(s) of {len(gone)} file(s) that are gone: {names}")
        else:
            typer.echo(
                f"ingatan: {len(gone)} ingested file(s) no longer exist, and recall still finds "
                f"their text: {names}. Pass --prune to forget them.",
                err=True,
            )
    if not_read:
        typer.echo(
            f"ingatan: {not_read} file(s) were not read: one run writes at most "
            f"{ingest_store.MAX_INGEST_FILES} files per path. Run the same command again "
            "to go on.",
            err=True,
        )


def _split_aliases(
    records: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[tuple[str, str]]]:
    """Take the alias records of `export --aliases` out of the fact records."""
    from ingatan.search.aliases import clean_pair

    rest: list[dict[str, Any]] = []
    pairs: list[tuple[str, str]] = []
    for idx, rec in enumerate(records, start=1):
        if rec.get("type") != "alias" or "text" in rec:
            rest.append(rec)
            continue
        term, canonical = rec.get("term"), rec.get("canonical")
        if not isinstance(term, str) or not isinstance(canonical, str):
            raise ValidationError(f"Record #{idx}: an alias needs `term` and `canonical` as text.")
        pairs.append(clean_pair(term, canonical))
    return rest, pairs


def _load_import_records(path: Path) -> list[dict[str, Any]]:
    from ingatan.facts.foreign import records_of_object

    try:
        raw = path.read_text(encoding="utf-8-sig").strip()
    except (OSError, UnicodeDecodeError) as exc:
        raise ValidationError(f"Cannot read {path}: {exc}") from exc
    if not raw:
        return []
    if raw.startswith("["):
        try:
            data = json.loads(raw)
        except ValueError as exc:
            raise ValidationError(f"{path} is not valid JSON: {exc}") from exc
        if not isinstance(data, list):
            raise ValidationError(f"{path} must contain a JSON array or JSONL lines.")
        out: list[dict[str, Any]] = []
        for idx, item in enumerate(data, start=1):  # pyright: ignore[reportUnknownVariableType]
            if not isinstance(item, dict):
                raise ValidationError(f"{path} item #{idx} must be a JSON object.")
            out.append(item)  # pyright: ignore[reportUnknownArgumentType]
        return out
    if raw.startswith("{"):
        # One object over several lines, or one line that wraps all records.
        with contextlib.suppress(ValueError):
            whole = json.loads(raw)
            wrapped = records_of_object(whole) if isinstance(whole, dict) else None
            if wrapped is not None:
                return [rec if isinstance(rec, dict) else {} for rec in wrapped]
    records: list[dict[str, Any]] = []
    for line_no, line in enumerate(raw.splitlines(), start=1):
        stripped = line.strip()
        if not stripped:
            continue
        try:
            obj = json.loads(stripped)
        except ValueError as exc:
            raise ValidationError(f"{path}:{line_no} is not valid JSON: {exc}") from exc
        if not isinstance(obj, dict):
            raise ValidationError(f"{path}:{line_no} must be a JSON object.")
        records.append(obj)  # pyright: ignore[reportUnknownArgumentType]
    return records


@dataclass(frozen=True)
class _ImportRecord:
    """One record of an import file, checked, in the form `facts.remember` takes it."""

    index: int
    text: str
    clean_text: str
    tier: str
    kind: str | None
    category: str
    pinned: bool
    dedup: bool
    keywords: list[str]
    entities: list[str]
    review_after: str | None
    review_interval_days: int | None
    valid_from: str | None
    source: dict[str, Any]
    retracted_at: str | None
    retract_reason: str | None
    status: str | None
    export_id: str | None
    closed_non_retracted: bool
    related_to: list[str]
    part_of: list[str]
    derived_from: list[str]
    basis: str | None = None
    slot: str | None = None
    valid_until: str | None = None

    @property
    def is_retracted(self) -> bool:
        return (
            self.status == "retracted"
            or self.retracted_at is not None
            or self.retract_reason is not None
        )


def _record_flag(rec: dict[str, Any], name: str, default: bool, idx: int) -> bool:
    value = rec.get(name)
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, int) and value in (0, 1):
        return bool(value)
    raise ValidationError(f"Record #{idx}: `{name}` must be true or false.")


def _record_list(rec: dict[str, Any], label: str, idx: int) -> list[str]:
    from ingatan.facts.create import MAX_FIELD_CHARS, MAX_FIELDS_PER_CALL

    value = rec.get(label)
    if value is None:
        return []
    if not isinstance(value, (str, list, tuple)):
        raise ValidationError(f"Record #{idx}: `{label}` must be a string or list.")
    items: list[Any] = [value] if isinstance(value, str) else list(value)  # pyright: ignore[reportUnknownArgumentType]
    if len(items) > MAX_FIELDS_PER_CALL:
        raise ValidationError(f"Record #{idx}: too many {label} (max {MAX_FIELDS_PER_CALL}).")
    out: list[str] = []
    for item in items:
        if isinstance(item, bool) or not isinstance(item, (str, int, float)):
            raise ValidationError(f"Record #{idx}: `{label}` entries must be text.")
        if len(str(item)) > MAX_FIELD_CHARS:
            raise ValidationError(
                f"Record #{idx}: a {label} entry exceeds {MAX_FIELD_CHARS} characters."
            )
        out.append(str(item))
    return out


def _record_date(value: Any, name: str, idx: int) -> str | None:
    """A date or ISO timestamp in the stored form, or None when the field is empty."""
    from ingatan import timeutil

    if value is None or (isinstance(value, str) and not value.strip()):
        return None
    if not isinstance(value, str):
        raise ValidationError(
            f"Record #{idx}: `{name}` must be a date (YYYY-MM-DD) or an ISO timestamp, as text."
        )
    try:
        return timeutil.normalize(value.strip())
    except ValidationError as exc:
        raise ValidationError(f"Record #{idx}: `{name}`: {exc.message}") from exc


def _record_interval(value: Any, idx: int) -> int | None:
    """`review_interval_days` of an exported record: a whole number of days, or None."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= 36500:
        raise ValidationError(
            f"Record #{idx}: `review_interval_days` must be a whole number from 1 to 36500."
        )
    return value


def _validate_import_records(
    ctx: Context, records: list[dict[str, Any]], default_tier: str
) -> list[_ImportRecord]:
    """Check every record before anything is written, and put each in the exact form
    `facts.remember` takes: what passes here cannot be refused there for its fields."""
    from ingatan import search
    from ingatan.facts._util import clean_text as clean_fact_text
    from ingatan.facts._util import now_iso
    from ingatan.facts.change import MAX_REASON_CHARS
    from ingatan.facts.create import KINDS, MAX_FACT_CHARS, TIERS
    from ingatan.redact import redact
    from ingatan.scope import find_fact

    if default_tier not in TIERS:
        raise ValidationError(
            f"Unknown default tier '{default_tier}'. Use agent, business or global."
        )
    # Exported ids are the source business's ids; they never exist in this business.
    # Records may link to them only through the same file (remapped at import time).
    declared_ids: set[str] = set()
    for idx, rec in enumerate(records, start=1):
        raw_id = rec.get("id")
        if raw_id is not None and not isinstance(raw_id, str):
            raise ValidationError(f"Record #{idx}: `id` must be a string.")
        if isinstance(raw_id, str) and raw_id.strip():
            declared_ids.add(raw_id.strip())
    now = now_iso()
    prepared: list[_ImportRecord] = []
    for idx, rec in enumerate(records, start=1):
        raw_val = rec.get("text")
        if raw_val is not None and not isinstance(raw_val, str):
            raise ValidationError(f"Record #{idx}: `text` must be a string.")
        raw_text = str(raw_val or "").strip()
        if not raw_text:
            raise ValidationError(f"Record #{idx} has empty `text`.")
        clean_text = redact(raw_text).strip()
        if not clean_text:
            raise ValidationError(f"Record #{idx} has empty `text`.")
        if len(clean_text) > MAX_FACT_CHARS:
            raise ValidationError(
                f"Record #{idx}: fact text is too long ({len(clean_text)} chars; "
                f"max {MAX_FACT_CHARS})."
            )
        tier = rec.get("tier") or default_tier
        if tier not in TIERS:
            raise ValidationError(f"Record #{idx}: unknown tier '{tier}'.")
        kind = rec.get("kind")
        if kind is not None and kind not in KINDS:
            raise ValidationError(f"Record #{idx}: unknown kind '{kind}'.")
        category = rec.get("category") or "fact"
        if category not in search.CATEGORIES:
            raise ValidationError(f"Record #{idx}: unknown category '{category}'.")
        keywords = _record_list(rec, "keywords", idx)
        entities = _record_list(rec, "entities", idx)
        has_export_id = isinstance(rec.get("id"), str) and bool(str(rec.get("id")).strip())
        relations: dict[str, list[str]] = {}
        for rel_label in ("related_to", "part_of", "derived_from"):
            rel_val = rec.get(rel_label)
            relations[rel_label] = []
            if rel_val is None:
                continue
            if not isinstance(rel_val, (list, tuple)):
                raise ValidationError(f"Record #{idx}: `{rel_label}` must be a list of fact ids.")
            for target_id in rel_val:  # pyright: ignore[reportUnknownVariableType]
                if not isinstance(target_id, str):
                    raise ValidationError(
                        f"Record #{idx}: `{rel_label}` entries must be fact id strings."
                    )
                tid = target_id.strip()
                if not tid:
                    continue
                if not has_export_id and tid not in declared_ids and find_fact(ctx, tid) is None:
                    raise NotFoundError(f"Record #{idx}: no related fact {tid}.")
                relations[rel_label].append(tid)
        src = rec.get("source")
        if src is not None and not isinstance(src, (dict, str)):
            raise ValidationError(f"Record #{idx}: `source` must be a string or object.")
        source_dict: dict[str, Any] = (
            dict(src)  # pyright: ignore[reportUnknownArgumentType]
            if isinstance(src, dict)
            else ({"document": src} if isinstance(src, str) and src else {})
        )
        record_date = rec.get("date")
        if record_date is not None and not isinstance(record_date, str):
            _record_date(record_date, "date", idx)  # raises: a date is written as text
        raw_date = record_date or source_dict.get("date")
        date = _record_date(raw_date, "date", idx) if isinstance(raw_date, str) else None
        if date is not None and isinstance(raw_date, str):
            source_dict["date"] = raw_date.strip()
        valid_from = _record_date(rec.get("valid_from"), "valid_from", idx) or date
        retracted_at = _record_date(rec.get("retracted_at"), "retracted_at", idx)
        if retracted_at is not None and retracted_at > now:
            raise ValidationError(f"Record #{idx}: `retracted_at` cannot be in the future.")
        raw_reason = rec.get("retract_reason")
        if raw_reason is not None and not isinstance(raw_reason, str):
            raise ValidationError(f"Record #{idx}: `retract_reason` must be a string.")
        retract_reason: str | None = None
        if isinstance(raw_reason, str):
            if len(raw_reason) > MAX_REASON_CHARS:
                raise ValidationError(
                    f"Record #{idx}: `retract_reason` is too long ({len(raw_reason)} chars; "
                    f"max {MAX_REASON_CHARS})."
                )
            cleaned_reason = clean_fact_text(raw_reason)
            if not cleaned_reason:
                raise ValidationError(
                    f"Record #{idx}: `retract_reason` cannot be blank or control characters only."
                )
            retract_reason = cleaned_reason
        raw_status = rec.get("status")
        if raw_status is not None and not isinstance(raw_status, str):
            raise ValidationError(f"Record #{idx}: `status` must be a string.")
        status = raw_status.strip().lower() or None if isinstance(raw_status, str) else None
        if status is not None and status not in (
            "open",
            "scheduled",
            "retracted",
            "superseded",
            "expired",
        ):
            raise ValidationError(f"Record #{idx}: unknown `status` '{raw_status}'.")
        valid_to = _record_date(rec.get("valid_to"), "valid_to", idx)
        raw_superseded = rec.get("superseded_by")
        if raw_superseded is not None and not isinstance(raw_superseded, str):
            raise ValidationError(f"Record #{idx}: `superseded_by` must be a string.")
        superseded_by = raw_superseded.strip() or None if isinstance(raw_superseded, str) else None
        is_retracted = (
            status == "retracted" or retracted_at is not None or retract_reason is not None
        )
        closed_non_retracted = not is_retracted and (
            status in ("superseded", "expired")
            or superseded_by is not None
            or (valid_to is not None and valid_to <= now)
        )
        raw_id = rec.get("id")
        export_id = str(raw_id).strip() if isinstance(raw_id, str) and raw_id.strip() else None
        raw_basis = rec.get("basis")
        if raw_basis is not None and raw_basis not in ("stated", "inferred"):
            raise ValidationError(f"Record #{idx}: unknown `basis` '{raw_basis}'.")
        raw_slot = rec.get("slot")
        if raw_slot is not None and not isinstance(raw_slot, str):
            raise ValidationError(f"Record #{idx}: `slot` must be a string.")
        from ingatan.facts.create import validate_slot as _validate_slot

        validated_slot = _validate_slot(raw_slot) if raw_slot is not None else None
        prepared.append(
            _ImportRecord(
                index=idx,
                text=raw_text,
                clean_text=clean_text,
                tier=str(tier),
                kind=None if kind is None else str(kind),
                category=str(category),
                pinned=_record_flag(rec, "pinned", False, idx),
                dedup=_record_flag(rec, "dedup", True, idx),
                keywords=keywords,
                entities=entities,
                review_after=_record_date(rec.get("review_after"), "review_after", idx),
                review_interval_days=_record_interval(rec.get("review_interval_days"), idx),
                valid_from=valid_from,
                source=source_dict,
                retracted_at=retracted_at,
                retract_reason=retract_reason,
                status=status,
                export_id=export_id,
                closed_non_retracted=closed_non_retracted,
                related_to=relations["related_to"],
                part_of=relations["part_of"],
                derived_from=relations["derived_from"],
                basis=str(raw_basis) if raw_basis is not None else None,
                slot=validated_slot,
                # As written: `remember` reads a date without a time as that whole day.
                valid_until=str(rec["valid_to"]) if valid_to is not None else None,
            )
        )
    return prepared


def _same_fact_id(ctx: Context, rec: _ImportRecord, *, dated: bool) -> str | None:
    """Id of an open fact saying what `rec` says, word for word, with the same entities.

    `dated`: also with the same `valid_from`, and still open whether or not that date has
    come. A dated record is never refreshed by `remember`, so this is what keeps a second
    run of the same file from writing it twice.
    """
    from ingatan import search
    from ingatan.db import fact_text_key, normalize_fact_text
    from ingatan.facts._util import clean_list, loads_list, now_iso

    conn = ctx.conn_for_tier(rec.tier)
    if dated:
        open_sql = "valid_from = :vf AND (valid_to IS NULL OR valid_to > :now) "
        open_sql += "AND superseded_by IS NULL AND retracted_at IS NULL"
    else:
        open_sql = search.is_valid_sql()
    where = (
        f"text_key = :key AND tier = :tier AND category = :cat AND {open_sql} "
        f"AND {ctx.visible_sql(conn)}"
    )
    if rec.tier == "agent":
        where += " AND agent = :agent"
    ent_set = {e.casefold() for e in clean_list(rec.entities)}
    norm = normalize_fact_text(rec.clean_text)
    params = {
        "key": fact_text_key(rec.clean_text),
        "tier": rec.tier,
        "cat": rec.category,
        "vf": rec.valid_from,
        "now": now_iso(),
        **ctx.params,
    }
    for existing in conn.execute(
        "SELECT id, text, entities FROM facts INDEXED BY facts_text_key "
        f"WHERE {where} ORDER BY seq DESC",
        params,
    ):
        existing_ents = {e.casefold() for e in loads_list(str(existing["entities"]))}
        if normalize_fact_text(str(existing["text"])) == norm and existing_ents == ent_set:
            return str(existing["id"])
    return None


def _same_fact_exists(ctx: Context, rec: _ImportRecord, *, dated: bool) -> bool:
    return _same_fact_id(ctx, rec, dated=dated) is not None


def _same_proposal_pending(ctx: Context, rec: _ImportRecord) -> bool:
    conn = ctx.conn_for_tier(rec.tier)
    row = conn.execute(
        "SELECT 1 FROM proposals WHERE status = 'pending' AND tier = :tier "
        "AND json_extract(payload, '$.text') = :text "
        "AND coalesce(json_extract(payload, '$.valid_from'), '') = :vf LIMIT 1",
        {"tier": rec.tier, "text": rec.clean_text, "vf": rec.valid_from or ""},
    ).fetchone()
    return row is not None


def _already_imported(ctx: Context, rec: _ImportRecord) -> bool:
    """Whether `rec` is in the store already in a form `remember` would not notice: a dated
    fact (never refreshed) or a pending proposal (never compared); in approval mode also an
    approved one. An undated repeat is `remember`'s to refresh."""
    if not rec.dedup:
        return False
    if rec.tier != "agent" and ctx.scope.require_approval:
        # Here `remember` only queues a proposal, never refreshes. So a record counts as
        # imported while its proposal waits, and also once it was approved (the fact is
        # there): otherwise a second run would queue every record again.
        return _same_proposal_pending(ctx, rec) or _same_fact_exists(
            ctx, rec, dated=rec.valid_from is not None
        )
    return rec.valid_from is not None and _same_fact_exists(ctx, rec, dated=True)


def _import_outcome(ctx: Context, rec: _ImportRecord, *, import_retracted: bool = False) -> str:
    """What importing `rec` would do: `skip_closed`, `skip_retracted`, `restore`, `skip`,
    `withdrawn`, `propose`, `refresh` or `create`."""
    from ingatan import facts

    if rec.closed_non_retracted:
        return "skip_closed"
    if rec.is_retracted:
        if not import_retracted:
            return "skip_retracted"
        if (
            facts.withdrawn_statement(
                ctx, rec.text, tier=rec.tier, category=rec.category, entities=rec.entities
            )
            is not None
        ):
            return "skip"
        return "restore"
    if _already_imported(ctx, rec):
        return "skip"
    if (
        facts.withdrawn_statement(
            ctx, rec.text, tier=rec.tier, category=rec.category, entities=rec.entities
        )
        is not None
    ):
        return "withdrawn"
    if rec.tier != "agent" and ctx.scope.require_approval:
        return "propose"
    if rec.dedup and rec.valid_from is None and _same_fact_exists(ctx, rec, dated=False):
        return "refresh"
    return "create"


def _retracted_fact_fields(ctx: Context, rec: _ImportRecord) -> dict[str, Any]:
    from ingatan import timeutil
    from ingatan.facts._util import DEFAULT_REVIEW_DAYS, clean_list, now_iso
    from ingatan.facts._util import clean_text as clean_fact_text
    from ingatan.search.stopwords import extract_auto_keywords

    kind = rec.kind or "volatile"
    entities = clean_list(rec.entities)
    keywords = clean_list(rec.keywords)
    if not keywords:
        keywords = clean_list(extract_auto_keywords(rec.clean_text, entities))
    interval: int | None = None
    if kind == "volatile":
        interval = DEFAULT_REVIEW_DAYS
        if rec.review_interval_days is not None:
            interval = rec.review_interval_days
        elif rec.review_after is not None:
            seconds = (timeutil.parse(rec.review_after) - timeutil.now()).total_seconds()
            interval = max(1, math.ceil(seconds / 86400)) if seconds > 0 else DEFAULT_REVIEW_DAYS
    source_extra = dict(rec.source)
    raw_date = source_extra.get("date")
    date_value = (
        timeutil.iso(timeutil.parse(raw_date))[:10]
        if isinstance(raw_date, str) and raw_date.strip()
        else (rec.valid_from or now_iso())[:10]
    )
    source: dict[str, Any] = {"agent": ctx.scope.agent, "date": date_value}
    for key in ("session", "document", "extracted_by"):
        value = source_extra.get(key)
        if value:
            cleaned = clean_fact_text(str(value))
            if cleaned:
                source[key] = cleaned
    fields: dict[str, Any] = {
        "text": rec.clean_text,
        "entities": entities,
        "keywords": keywords,
        "tier": rec.tier,
        "agent": ctx.scope.agent,
        "kind": kind,
        "category": rec.category,
        "pinned": rec.pinned,
        "review_after": rec.review_after if kind == "volatile" else None,
        "review_interval_days": interval,
        "source": source,
        "similar": [],
    }
    if rec.valid_from is not None:
        fields["valid_from"] = rec.valid_from
    return fields


def _restore_retracted_fact(ctx: Context, rec: _ImportRecord) -> tuple[bool, str | None]:
    """Atomically create and retract a tombstone record (bypassing approval queue/embeddings)."""
    from ingatan import facts
    from ingatan.db import transaction
    from ingatan.facts.create import create_fact
    from ingatan.facts.retract import apply_retraction

    conn = ctx.conn_for_tier(rec.tier)
    with transaction(ctx.business), transaction(conn):
        existing_id = facts.withdrawn_statement(
            ctx,
            rec.text,
            tier=rec.tier,
            category=rec.category,
            entities=rec.entities,
        )
        if existing_id is not None:
            return False, existing_id
        fact_id = create_fact(conn, ctx, _retracted_fact_fields(ctx, rec), _write_audit=True)
        apply_retraction(
            ctx,
            conn,
            fact_id,
            rec.retract_reason or "restored by export import",
            retracted_at=rec.retracted_at,
        )
        return True, fact_id


def _refuse_database_target(path: Path) -> None:
    """Refuse an export path that is one of the store's own database files."""
    home = Path(os.path.realpath(data_home()))
    target = Path(os.path.realpath(path))
    database = re.compile(r"\.db(-wal|-shm|-journal)?$", re.IGNORECASE)
    inside = target.is_relative_to(home) and database.search(target.name) is not None
    if not inside and path.exists():  # a hard link to one of them
        inside = any(
            database.search(own.name) is not None and os.path.samefile(path, own)
            for own in home.glob("*.db*")
        )
    if inside:
        raise ValidationError(
            f"{path} is a database of Ingatan's data folder. Export to another file."
        )


@app.command()
@cli_command
def export(
    path: Annotated[
        Path, typer.Argument(help="Destination file for the snapshot, or - for stdout.")
    ],
    tier: Annotated[
        list[str] | None,
        typer.Option("--tier", help="Include only this tier; repeatable."),
    ] = None,
    category: Annotated[
        list[str] | None,
        typer.Option("--category", help="Include only this category; repeatable."),
    ] = None,
    force: Annotated[
        bool, typer.Option("--force", help="Replace the destination file if it exists.")
    ] = False,
    entity: Annotated[
        list[str] | None,
        typer.Option("--entity", help="Include only facts mentioning this entity; repeatable."),
    ] = None,
    include_retracted: Annotated[
        bool,
        typer.Option(
            "--include-retracted/--no-include-retracted",
            help="Include retracted tombstones (default on).",
        ),
    ] = True,
    include_closed: Annotated[
        bool,
        typer.Option("--include-closed", help="Include superseded and expired facts."),
    ] = False,
    format: Annotated[
        str, typer.Option("--format", help="Output format: jsonl (default) or json.")
    ] = "jsonl",
    aliases: Annotated[
        bool,
        typer.Option(
            "--aliases",
            help="Add the glossary aliases, one record each. Ingatan before 0.6 cannot import "
            "a file that has them.",
        ),
    ] = False,
    business: BusinessOption = None,
    agent: AgentOption = None,
) -> None:
    """Export a portable snapshot of the facts visible to the caller.

    Writes JSONL (default) or a JSON array; tombstones round-trip with
    `import --import-retracted`.
    """
    from ingatan import facts, search
    from ingatan.facts.create import TIERS

    if tier is not None:
        for name in tier:
            if name not in TIERS:
                raise ValidationError(f"Unknown tier '{name}'. Use agent, business or global.")
    if category is not None:
        for name in category:
            if name not in search.CATEGORIES:
                raise ValidationError(f"Unknown category '{name}'.")
    if format not in ("jsonl", "json"):
        raise ValidationError(f"Unknown format '{format}'. Use jsonl or json.")
    to_stdout = str(path) == "-"
    if not to_stdout:
        _refuse_database_target(path)
    if not to_stdout and path.exists() and not force:
        raise ValidationError(f"{path} already exists. Pass --force to replace it.")
    with open_ctx(business=business, agent=agent, must_exist=True) as ctx:
        records = facts.export_facts(
            ctx,
            tiers=tier,
            categories=category,
            entities=entity,
            include_retracted=include_retracted,
            include_closed=include_closed,
        )
        pairs = search.list_aliases(ctx)
    fact_count = len(records)
    done = f"{fact_count} fact(s)"
    if aliases and pairs:
        records.extend({"type": "alias", "term": t, "canonical": c} for t, c in pairs)
        done += f" and {len(pairs)} alias(es)"
    if format == "json":
        text = json.dumps(records, ensure_ascii=False, indent=2) + "\n"
    else:
        text = "".join(json.dumps(rec, ensure_ascii=False) + "\n" for rec in records)
    if to_stdout:
        # UTF-8 whatever the terminal's encoding: a snapshot must survive a pipe, and a
        # stdout that cannot encode a character must not end in a traceback.
        buffer = getattr(sys.stdout, "buffer", None)
        if buffer is not None:
            sys.stdout.flush()
            buffer.write(text.encode("utf-8"))
            buffer.flush()
        else:
            sys.stdout.write(text)
            sys.stdout.flush()
        typer.echo(f"{done} exported.", err=True)
        _note_left_out_aliases(pairs, aliases)
        return
    try:
        # Only the user may read it: a snapshot holds the text of every exported fact.
        flags = os.O_WRONLY | os.O_CREAT | (os.O_TRUNC if force else os.O_EXCL)
        fd = os.open(path, flags, 0o600)
        if os.name == "posix":
            # `os.open` keeps the mode of a file that already exists (`--force`).
            os.chmod(fd, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
    except FileExistsError as exc:
        raise ValidationError(f"{path} already exists. Pass --force to replace it.") from exc
    except OSError as exc:
        raise ValidationError(f"Cannot write {path}: {exc}") from exc
    typer.echo(f"{done} exported to {path}.")
    _note_left_out_aliases(pairs, aliases)


def _note_left_out_aliases(pairs: list[tuple[str, str]], included: bool) -> None:
    if pairs and not included:
        typer.echo(
            f"ingatan: {len(pairs)} alias(es) are not in the file. Pass --aliases to add them.",
            err=True,
        )


@app.command("import")
@cli_command
def import_facts(
    path: Annotated[Path, typer.Argument(help="JSONL or JSON array file of facts to import.")],
    default_tier: Annotated[
        str, typer.Option("--tier", help="Default tier when a record omits `tier`.")
    ] = "business",
    scan: Annotated[
        bool,
        typer.Option(
            "--scan-conflicts", help="Scan for conflicts across imported facts at the end."
        ),
    ] = False,
    check_conflicts: Annotated[
        bool,
        typer.Option("--check-conflicts/--no-check-conflicts", help="Check conflicts per item."),
    ] = True,
    dry_run: Annotated[
        bool,
        typer.Option("--dry-run", help="Validate records and preview counts without writing."),
    ] = False,
    import_retracted: Annotated[
        bool,
        typer.Option(
            "--import-retracted",
            help="Restore records that carry `retracted_at` + `retract_reason` as withdrawn facts.",
        ),
    ] = False,
    business: BusinessOption = None,
    agent: AgentOption = None,
) -> None:
    """Bulk-import facts from a JSONL or JSON file, preserving original dates.

    Every record is checked before anything is written. A record that is already in the
    store (the same text, entities and date, or the same pending proposal) is not written
    again, so a run that stopped part way can simply be repeated.

    Also reads the files of two other tools: the JSONL (or the graph as one object) of the
    MCP knowledge-graph memory server, and the list of memories of mem0.
    """
    if not path.is_file():
        raise NotFoundError(f"No such file: {path}")
    records, alias_pairs = _split_aliases(_load_import_records(path))
    if not records and not alias_pairs:
        typer.echo("No records to import.")
        return
    from ingatan import facts, search
    from ingatan.cli.conflicts import scan_conflicts
    from ingatan.facts._util import is_closed
    from ingatan.facts.foreign import adapt_records
    from ingatan.scope import find_fact

    records, foreign = adapt_records(records)
    if foreign:
        typer.echo(
            f"{foreign} record(s) come from another memory tool: read as {len(records)} fact(s).",
            err=True,
        )
    with open_ctx(business=business, agent=agent) as ctx:
        prepared = _validate_import_records(ctx, records, default_tier)
        if dry_run:
            outcomes = [
                _import_outcome(ctx, rec, import_retracted=import_retracted) for rec in prepared
            ]
            summary = (
                f"Dry run ({ctx.scope.business}): {len(records)} record(s) valid — "
                f"{outcomes.count('create')} new, "
                f"{outcomes.count('refresh')} exact duplicate(s) to refresh, "
                f"{outcomes.count('propose')} proposal(s)"
            )
            if outcomes.count("restore"):
                summary += f", {outcomes.count('restore')} retracted tombstone(s) to restore"
            if outcomes.count("skip"):
                summary += f", {outcomes.count('skip')} already imported (skipped)"
            if outcomes.count("skip_retracted"):
                summary += (
                    f", {outcomes.count('skip_retracted')} retracted in snapshot "
                    "(skipped; pass --import-retracted to restore)"
                )
            if outcomes.count("skip_closed"):
                summary += f", {outcomes.count('skip_closed')} closed (skipped)"
            if outcomes.count("withdrawn"):
                summary += (
                    f", {outcomes.count('withdrawn')} retracted before (would be refused, "
                    "see `ingatan history`)"
                )
            if alias_pairs:
                summary += f", {len(alias_pairs)} alias(es)"
            typer.echo(summary + ".")
            return

        imported = refreshed = proposed = restored = 0
        skipped = skipped_retracted = skipped_closed = withdrawn = skipped_links = 0

        def details() -> str:
            parts = [
                f"{count} {label}"
                for count, label in (
                    (refreshed, "refreshed"),
                    (proposed, "queued as proposal(s)"),
                    (restored, "retracted tombstone(s) restored"),
                    (skipped, "already imported (skipped)"),
                    (skipped_retracted, "retracted in snapshot (skipped)"),
                    (skipped_closed, "closed (skipped)"),
                    (withdrawn, "refused: retracted before, see `ingatan history`"),
                    (skipped_links, "unresolved link(s) skipped"),
                )
                if count
            ]
            return f" ({', '.join(parts)})" if parts else ""

        declared_ids = {rec.export_id for rec in prepared if rec.export_id is not None}
        new_ids: dict[str, str] = {}
        pending_links: list[tuple[str, str, str]] = []
        try:
            for rec in prepared:
                try:
                    if rec.closed_non_retracted:
                        skipped_closed += 1
                        continue
                    if rec.is_retracted:
                        if not import_retracted:
                            skipped_retracted += 1
                            continue
                        did_restore, fact_id = _restore_retracted_fact(ctx, rec)
                        if did_restore:
                            restored += 1
                        else:
                            skipped += 1
                        if fact_id is not None and rec.export_id is not None:
                            new_ids[rec.export_id] = fact_id
                        continue
                    if _already_imported(ctx, rec):
                        skipped += 1
                        existing_id = _same_fact_id(ctx, rec, dated=rec.valid_from is not None)
                        if existing_id is not None:
                            if rec.export_id is not None:
                                new_ids[rec.export_id] = existing_id
                            # Its links may be the ones an earlier, stopped run never made:
                            # `link_facts` does nothing for a link that is there already.
                            pending_links.extend(
                                (existing_id, relation, tid)
                                for relation, tids in (
                                    ("related_to", rec.related_to),
                                    ("part_of", rec.part_of),
                                    ("derived_from", rec.derived_from),
                                )
                                for tid in tids
                            )
                        continue
                    immediate_links: dict[str, list[str]] = {
                        "related_to": [],
                        "part_of": [],
                        "derived_from": [],
                    }
                    deferred_rec_links: list[tuple[str, str]] = []
                    for relation, tids in (
                        ("related_to", rec.related_to),
                        ("part_of", rec.part_of),
                        ("derived_from", rec.derived_from),
                    ):
                        for tid in tids:
                            mapped = new_ids.get(tid)
                            if mapped is not None:
                                found = find_fact(ctx, mapped)
                                if found is not None and not is_closed(found[1]):
                                    immediate_links[relation].append(mapped)
                                else:
                                    deferred_rec_links.append((relation, tid))
                            elif tid in declared_ids:
                                deferred_rec_links.append((relation, tid))
                            else:
                                found = find_fact(ctx, tid)
                                if found is not None and not is_closed(found[1]):
                                    immediate_links[relation].append(tid)
                                else:
                                    deferred_rec_links.append((relation, tid))
                    res = facts.remember(
                        ctx,
                        rec.text,
                        keywords=rec.keywords,
                        entities=rec.entities,
                        tier=rec.tier,
                        kind=rec.kind,
                        category=rec.category,
                        pinned=rec.pinned,
                        review_after=rec.review_after,
                        review_interval_days=rec.review_interval_days,
                        source=rec.source or None,
                        valid_from=rec.valid_from,
                        check_conflicts=check_conflicts and not scan,
                        related_to=immediate_links["related_to"],
                        part_of=immediate_links["part_of"],
                        derived_from=immediate_links["derived_from"],
                        basis=rec.basis,
                        slot=rec.slot,
                        dedup=rec.dedup,
                        valid_until=rec.valid_until,
                    )
                except Exception as exc:
                    message = exc.message if isinstance(exc, IngatanError) else f"{exc}"
                    written = imported + refreshed + proposed + restored
                    typer.echo(
                        f"ingatan: record #{rec.index} was not imported: {one_line(message)}",
                        err=True,
                    )
                    typer.echo(
                        f"ingatan: {written} record(s) before it were written and stay in "
                        f"{ctx.scope.business}{details()}. Fix the record and run the same import "
                        "again: a record that is already there is not written twice "
                        '(unless it says "dedup": false).',
                        err=True,
                    )
                    raise typer.Exit(1) from exc
                if res.fact_id is not None:
                    if rec.export_id is not None:
                        new_ids[rec.export_id] = res.fact_id
                    for relation, tid in deferred_rec_links:
                        pending_links.append((res.fact_id, relation, tid))
                    if "(refreshed)" in res.message:
                        refreshed += 1
                    else:
                        imported += 1
                elif res.proposal_id is not None:
                    skipped_links += len(deferred_rec_links)
                    proposed += 1
                else:
                    # Not saved: the statement was retracted before (`remember` said so).
                    withdrawn += 1
        finally:
            # Also when a record failed or the run was interrupted: the links of the records
            # already written must not be lost, since the rerun skips those records.
            for src_fact_id, relation, tid in pending_links:
                dst = new_ids.get(tid)
                if dst is None and tid not in declared_ids:
                    found_ext = find_fact(ctx, tid)
                    if found_ext is not None:
                        dst = tid
                if dst is None or dst == src_fact_id:
                    skipped_links += 1
                    continue
                found_dst = find_fact(ctx, dst)
                if found_dst is None or is_closed(found_dst[1]):
                    skipped_links += 1
                    continue
                facts.link_facts(ctx, src_fact_id, dst, relation=relation)
        total = imported + refreshed + proposed + restored
        typer.echo(f"Imported {total} fact(s) into {ctx.scope.business}.{details()}")
        for term, canonical in alias_pairs:
            search.add_alias(ctx, term, canonical)
        if alias_pairs:
            typer.echo(f"Aliases in the file: {len(alias_pairs)}, all in place.")
        if scan:
            res_scan = scan_conflicts(ctx)
            typer.echo(
                f"Conflict scan: scanned {res_scan.facts_scanned} fact(s), "
                f"recorded {res_scan.pairs_recorded} new conflict pair(s)."
            )


@app.command()
@cli_command
def move(
    fact_id: Annotated[str, typer.Argument(help="Fact id to move.")],
    to_business: Annotated[str, typer.Option("--to", help="Destination business name.")],
    tier: Annotated[
        str | None, typer.Option("--tier", help="Destination tier (default: keep original tier).")
    ] = None,
    yes: Annotated[bool, typer.Option("--yes", "-y", help="Do not ask for confirmation.")] = False,
    business: BusinessOption = None,
    agent: AgentOption = None,
) -> None:
    """Move a misplaced fact from one business database to another."""
    from ingatan import facts
    from ingatan.facts._util import fact_dict, is_closed
    from ingatan.scope import find_fact, open_context, validate_business

    dest_name = validate_business(to_business)
    with open_ctx(business=business, agent=agent) as src_ctx:
        if dest_name == src_ctx.scope.business:
            raise ValidationError(f"Source and destination business are both '{dest_name}'.")
        found = find_fact(src_ctx, fact_id)
        if found is None:
            raise NotFoundError(f"No fact {fact_id}.")
        row = found[1]
        if row["tier"] == "global":
            raise ValidationError("Global facts are already shared across all businesses.")
        if is_closed(row):
            raise ValidationError(
                f"Fact {fact_id} is closed (superseded or expired) and cannot be moved."
            )
        # A mistyped `--to` must not create `<typo>.db` and move the fact into it.
        require_database(src_ctx.scope.home, dest_name)
        data = fact_dict(row)
        dest_tier = tier or str(data["tier"])
        if not yes:
            typer.echo(
                f"Move {fact_id} [{data['tier']}] from {src_ctx.scope.business} -> "
                f"{dest_name} [{dest_tier}]:"
            )
            typer.echo(f"    {shorten(str(data['text']), 300)}")
            if not typer.confirm(
                "Copy to destination and forget it from the source for good? "
                "The source copy cannot be undone."
            ):
                typer.echo("Nothing was moved.")
                raise typer.Exit(1)
        dest_scope = dataclasses.replace(
            src_ctx.scope,
            business=dest_name,
            agent=str(data["agent"]),
            require_approval=False,
        )
        with open_context(dest_scope) as dst_ctx:
            saved = facts.remember(
                dst_ctx,
                str(data["text"]),
                keywords=data["keywords"],
                entities=data["entities"],
                tier=dest_tier,
                kind=str(data["kind"]),
                category=str(data.get("category") or "fact"),
                pinned=bool(data.get("pinned", False)),
                review_after=data["review_after"],
                review_interval_days=data.get("review_interval_days"),
                source=data["source"],
                valid_from=str(data["valid_from"]),
                basis=data.get("basis"),
                slot=data.get("slot"),
                dedup=False,
                valid_until=data.get("valid_to"),
            )
        if saved.fact_id is None:
            # The destination saved nothing (it holds a retracted tombstone of this text).
            # `forget` scrubs the source for good, so it must not run.
            raise ValidationError(
                f"{one_line(saved.message)} Nothing was moved; {fact_id} is still in "
                f"{src_ctx.scope.business}."
            )
        facts.forget(src_ctx, fact_id, by_user=True)
    typer.echo(f"Moved {fact_id} from {src_ctx.scope.business} to {dest_name} as {saved.fact_id}.")
