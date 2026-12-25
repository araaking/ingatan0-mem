"""What the TypeScript plugins of OpenCode and Pi have in common."""

from __future__ import annotations

__all__ = ["NEUTRALIZE_TAGS"]

# The counterpart of `redact.tags.neutralize_context_tags`: tags that mean something to an
# agent, in any spelling a model may read as one, become text in square brackets.
NEUTRALIZE_TAGS = r"""
const WRAPPER_NAMES =
  "ingatan[-_ ]context|system[-_]reminder|system|task[-_]notification|" +
  "user[-_]prompt[-_]submit[-_]hook|function_calls|function_results|" +
  "tool_use|tool_results?";
const WRAPPER_TAG_RE = new RegExp(
  "[<\\uff1c\\u2039\\u3008\\ufe64]\\s{0,20}(/?)\\s{0,20}(" +
    WRAPPER_NAMES +
    ")(?:[\\s/][^<>\\uff1c\\uff1e]{0,200})?[>\\uff1e\\u203a\\u3009\\ufe65]",
  "gi",
);

// Stored text must not open or close a block of the host or of Ingatan.
function neutralizeTags(text: string): string {
  return text.replace(WRAPPER_TAG_RE, (_tag: string, slash: string, name: string) =>
    /^ingatan/i.test(name) ? "[ingatan-context]" : `[${slash}${name.toLowerCase()}]`,
  );
}
""".strip("\n")
