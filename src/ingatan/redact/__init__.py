"""Replace secrets (API keys, tokens, passwords) with a marker before anything is stored.

The marker is the literal text `[redacted]` (constant `MARKER`). Provider keys, JWTs,
PEM private keys and bearer tokens are replaced whole. In assignments such as
`password=hunter2` or `kata sandi: rahasia` the key name stays and only the value is
replaced. The pattern list is fixed (no allow-list in the MVP), so a sentence like
`token: habis` is redacted too.

Forms covered:
- `key: value`, `key=value`, `key = value` (value runs to the next comma,
  semicolon or end of line, so `api-key: abcd efgh` redacts both tokens).
- `key value` where *value* looks secret-like (contains a digit), so ordinary
  prose such as `Token listrik habis` or `secret santa` is left alone.

Not covered (documented limits): secrets split across lines, base64-encoded
blobs, or a secret whose value contains no digit introduced only by a space
(`password rahasia` with no digit). Redaction is pattern matching, not a
guarantee (see SECURITY.md).
"""

from __future__ import annotations

import re

__all__ = ["MARKER", "redact"]

MARKER = "[redacted]"

_WHOLE_PATTERNS = [
    # PEM private key blocks, including a block that was cut off before its END line.
    r"-----BEGIN [A-Z ]*PRIVATE KEY-----(?:.*?-----END [A-Z ]*PRIVATE KEY-----|[\s\S]*\Z)",
    # JWT: three base64url parts, header and payload start with "eyJ" ({"...).
    r"\beyJ[A-Za-z0-9_-]{5,}\.eyJ[A-Za-z0-9_-]{5,}\.[A-Za-z0-9_-]{5,}",
    # Provider key prefixes.
    r"\bsk-ant-[A-Za-z0-9_-]{16,}",
    r"\bsk-[A-Za-z0-9_-]{20,}",
    r"\bgh[pousr]_[A-Za-z0-9]{20,}",
    r"\bgithub_pat_[A-Za-z0-9_]{20,}",
    r"\bxox[abprs]-[A-Za-z0-9-]{10,}",
    r"\b(?:AKIA|ASIA)[A-Z0-9]{16}\b",
    r"\bAIza[A-Za-z0-9_-]{35}",
    r"\bglpat-[A-Za-z0-9_-]{20,}",
    r"\bhf_[A-Za-z0-9]{30,}",
    r"\b(?:sk|rk|pk)_live_[A-Za-z0-9]{16,}",
    # Other common provider prefixes (same shape, no live keys here).
    r"\bpplx-[A-Za-z0-9_-]{20,}",
    r"\bgsk_[A-Za-z0-9_-]{20,}",
    r"\bcsk-[A-Za-z0-9_-]{20,}",
    r"\bxai-[A-Za-z0-9_-]{20,}",
    r"\bdapi[A-Za-z0-9_-]{20,}",
    # AWS secret access key is 40 chars of the base64 alphabet; only as a whole
    # token (assignment contexts are handled below as well).
    r"\baws_secret_access_key\s*[:=]\s*[A-Za-z0-9/+=]{40}\b",
]
_WHOLE = re.compile("|".join(f"(?:{p})" for p in _WHOLE_PATTERNS), re.DOTALL)

# "Bearer <token>": the token must contain a digit or be long, so prose such as
# "bearer authentication" is left alone. The word "Bearer" stays.
_TOKEN_CHARS = r"[A-Za-z0-9._~+/=-]"
_BEARER = re.compile(
    rf"(\bBearer[ \t]+)(?:(?=[A-Za-z0-9._~+/=-]*\d){_TOKEN_CHARS}{{8,}}|{_TOKEN_CHARS}{{20,}})",
    re.IGNORECASE,
)

_KEY_WORDS = (
    r"password|passwd|passcode|secret|token|api[_-]?key|access[_-]?key|"
    r"private[_-]?key|credential|sandi|kunci|pin|kode|rahasia"
)

# key (name stays) + separator + value (replaced). The value runs to the next
# comma, semicolon or end of line, so a space-separated secret value is fully
# removed (`api-key: abcd efgh` -> `api-key: [redacted]`). Quoted values keep
# their quotes handled first so JSON stays readable.
_ASSIGNMENT = re.compile(
    r"(?P<key>\b[\w.-]*?(?:" + _KEY_WORDS + r"))"
    r"(?P<sep>[\"']?[ \t]*[:=][ \t]*)"
    r"(?P<value>\"[^\"\n]*\"|'[^'\n]*'|[^\n,;]+)",
    re.IGNORECASE,
)

# Longer key phrases: `kunci server saya: abcd12345`. The keyword is at the
# start, up to three ordinary words follow before the separator. Only when the
# value carries a digit and its first token is at least 4 chars, so
# `Kata kunci pencarian: kopi` and `Kode gudang 77` are left alone.
_ASSIGNMENT_WORDY = re.compile(
    r"(?P<key>\b[\w.-]*?(?:" + _KEY_WORDS + r")(?:[ \t]+[\w.-]+){1,3})"
    r"(?P<sep>[\"']?[ \t]*[:=][ \t]*)"
    r"(?P<value>(?=(?:\"[^\"\n]*\"|'[^'\n]*'|[^\n,;]*\d))(?=\S{4,})[^\n,;]+)",
    re.IGNORECASE,
)

# `key value` with no separator. Only when the value contains a digit, so
# ordinary prose (`Token listrik habis`, `secret santa`, `Password manager`)
# survives. `password hunter2` is caught directly; `pin ATM 123456` via the
# optional middle word (`ATM`).
_SPACE_ASSIGNMENT = re.compile(
    r"(?P<key>\b[\w.-]*?(?:password|passwd|passcode|secret|token|api[_-]?key|sandi|kunci|pin|kode|rahasia))"
    r"(?P<sep>[ \t]{1,3}(?:[^\s\"']+[ \t]+)?)"
    r"(?P<value>(?=[^\s\"']*\d)[^\s\"']{4,})",
    re.IGNORECASE,
)


def redact(text: str) -> str:
    """Return `text` with every secret-looking part replaced by `MARKER`."""
    text = _WHOLE.sub(MARKER, text)
    text = _BEARER.sub(lambda m: f"{m.group(1)}{MARKER}", text)
    # Trim trailing spaces that a greedy value would swallow before the marker.
    text = _ASSIGNMENT.sub(lambda m: f"{m.group('key')}{m.group('sep')}{MARKER}", text)
    text = _ASSIGNMENT_WORDY.sub(lambda m: f"{m.group('key')}{m.group('sep')}{MARKER}", text)
    text = _SPACE_ASSIGNMENT.sub(lambda m: f"{m.group('key')}{m.group('sep')}{MARKER}", text)
    return text
