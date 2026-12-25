"""Tell what a person typed from what the harness itself submits as a prompt.

Claude Code runs UserPromptSubmit for its own messages too: the notice that a background task
ended, the output of a local command, a message of another agent. Nobody asked those, so they
are no turn to remember, and nothing in them is an instruction to store. A slash command
arrives in wrapper tags; what the user typed behind it is in them.
"""

from __future__ import annotations

import re

from ingatan.redact.tags import strip_blocks

__all__ = ["typed_text"]

_NOTICE_TAGS = (
    "task-notification",
    "teammate-message",
    "mcp-polling-update",
    "mcp-resource-update",
    "local-command-caveat",
    "local-command-stdout",
    "local-command-stderr",
    "bash-input",
    "bash-stdout",
    "bash-stderr",
    "command-name",
    "command-message",
    "command-args",
)
# `strip_blocks` knows bare tags only; these come with attributes.
_WITH_ATTRIBUTES = re.compile(
    r"<(teammate-message|mcp-polling-update|mcp-resource-update)\s[^<>]{1,600}>"
)
_COMMAND = re.compile(r"<command-name>\s*([^<]{1,200}?)\s*</command-name>")
_ARGS_OPEN, _ARGS_CLOSE = "<command-args>", "</command-args>"


# How the prompts begin that Codex gives its own threads when it tidies up its memories (0.179).
_CODEX_THREADS = (
    "## Memory Writing Agent: Phase 2 (Consolidation)",
    "Consolidate the supplied rollout summaries into `memory_summary.md`",
)


def typed_text(prompt: str, harness: str = "claude-code") -> tuple[str, bool]:
    """`(what a person typed, whether something of the harness was taken out)`."""
    text = prompt.lstrip()
    if harness == "codex" and text.startswith(_CODEX_THREADS):
        return "", True
    if not text.startswith("<"):  # the harness writes nothing of its own behind typed text
        return prompt, False
    command = _COMMAND.search(text)
    typed_with_command = ""
    if command is not None:
        start, end = text.find(_ARGS_OPEN), text.rfind(_ARGS_CLOSE)
        if 0 <= start < end:
            args = text[start + len(_ARGS_OPEN) : end].strip()
            typed_with_command = f"{command.group(1)} {args}" if args else ""
            text = text[:start] + text[end + len(_ARGS_CLOSE) :]
    rest, taken = strip_blocks(_WITH_ATTRIBUTES.sub(r"<\1>", text), tags=_NOTICE_TAGS)
    if not taken:
        return prompt, False
    return "\n".join(part for part in (typed_with_command, rest.strip()) if part), True
