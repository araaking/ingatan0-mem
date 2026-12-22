"""Ask an installed Claude Code (`claude -p`) in place of an `[llm]` endpoint, for the eval.

For a machine with no Ollama model and no API key. It is not part of the product. The system
message replaces Claude Code's own, and tools, customizations and saved sessions are off.
It differs from a plain endpoint in ways a result must be read with: Claude Code adds the
date and the working folder to the context (the run uses an empty temporary one), and the
model may think before it answers.
"""

from __future__ import annotations

import json
import subprocess
import tempfile

__all__ = ["chat"]

_FLAGS = (
    "--tools",
    "",
    "--safe-mode",
    "--strict-mcp-config",
    "--no-session-persistence",
    "--output-format",
    "json",
)


def chat(model: str, system: str, user: str) -> tuple[str, float]:
    """The answer and what it cost in US dollars. Raises `RuntimeError`."""
    command = ["claude", "-p", "--model", model, "--system-prompt", system, *_FLAGS]
    with tempfile.TemporaryDirectory(prefix="ingatan-claude-") as folder:
        try:
            done = subprocess.run(
                command,
                input=user,
                capture_output=True,
                text=True,
                encoding="utf-8",
                cwd=folder,
                timeout=120,
                check=True,
            )
            data = json.loads(done.stdout)
        except (OSError, subprocess.SubprocessError, ValueError) as exc:
            raise RuntimeError(f"claude -p failed: {type(exc).__name__}") from exc
    if data.get("is_error") or not data.get("result"):
        raise RuntimeError("claude -p gave no answer")
    return str(data["result"]), float(data.get("total_cost_usd") or 0.0)
