"""CLI commands for generic episode capture (`ingatan episode capture`)."""

from __future__ import annotations

import json
import sys
from typing import Annotated, Any

import typer

from ingatan.cli._shared import (
    AgentOption,
    BusinessOption,
    cli_command,
    episode_app,
    open_ctx,
)
from ingatan.errors import ConfigError, ValidationError


def _read_stdin_json() -> dict[str, Any]:
    raw = sys.stdin.buffer.read().decode("utf-8", errors="replace").lstrip("\ufeff")
    if not raw.strip():
        raise ValidationError("--stdin-json requires a JSON object on stdin.")
    try:
        parsed = json.loads(raw)
        if "\\ud" in raw or "\\uD" in raw:  # half an emoji, which cannot be stored
            parsed = json.loads(json.dumps(parsed, ensure_ascii=False).encode("utf-8", "replace"))
    except (ValueError, RecursionError) as exc:
        raise ValidationError(f"Invalid JSON on stdin: {exc}") from exc
    if not isinstance(parsed, dict):
        raise ValidationError("Stdin payload must be a JSON object.")
    return parsed  # pyright: ignore[reportUnknownVariableType]


@episode_app.command("capture")
@cli_command
def episode_capture(
    user_text: Annotated[
        str | None,
        typer.Option("--user", help="User prompt text from the conversation turn."),
    ] = None,
    assistant_text: Annotated[
        str | None,
        typer.Option("--assistant", help="Final assistant reply text from the turn."),
    ] = None,
    session: Annotated[
        str | None,
        typer.Option("--session", help="Optional session identifier."),
    ] = None,
    stdin_json: Annotated[
        bool,
        typer.Option(
            "--stdin-json",
            help='Read {"user_text", "assistant_text", "session_id?"} JSON from stdin.',
        ),
    ] = False,
    quiet_unscoped: Annotated[
        bool,
        typer.Option(
            "--quiet-unscoped",
            help="Exit 0 with a no-op when the current folder has no configured business.",
        ),
    ] = False,
    json_out: Annotated[bool, typer.Option("--json", help="Emit JSON.")] = False,
    business: BusinessOption = None,
    agent: AgentOption = None,
) -> None:
    """Capture one conversation turn into `episodes` for any harness or script."""
    u_text = user_text or ""
    a_text = assistant_text or ""
    sess = session
    if stdin_json:
        payload = _read_stdin_json()
        raw_u = payload.get("user_text")
        raw_a = payload.get("assistant_text")
        raw_s = payload.get("session_id")
        if raw_u is not None:
            u_text = str(raw_u)
        if raw_a is not None:
            a_text = str(raw_a)
        if sess is None and raw_s is not None:
            sess = str(raw_s)

    try:
        from ingatan import episodes

        with open_ctx(business=business, agent=agent) as ctx:
            captured, episode_id, signal = episodes.capture_turn(
                ctx, user_text=u_text, assistant_text=a_text, session=sess
            )
    except ConfigError:
        if not quiet_unscoped:
            raise
        if json_out:
            typer.echo(json.dumps({"captured": False, "reason": "unscoped"}, sort_keys=True))
        return

    if json_out:
        typer.echo(
            json.dumps(
                {
                    "captured": captured,
                    "episode_id": episode_id,
                    "signal": signal,
                },
                sort_keys=True,
            )
        )
        return
    if not captured:
        typer.echo("Nothing captured (empty turn).")
        return
    suffix = f" (signal: {signal})" if signal else ""
    typer.echo(f"Captured episode e_{episode_id}{suffix}.")
