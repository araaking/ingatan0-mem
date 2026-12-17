"""Replace secrets (API keys, tokens, passwords) with a marker before anything is stored.

The marker is the literal text `[redacted]` (constant `MARKER`). Provider keys, JWTs,
PEM/PGP private keys and bearer tokens are replaced whole. In assignments such as
`password=hunter2` or `kata sandi: rahasia` the key name stays and only the value is
replaced; in a URL such as `postgres://app:pw@host` only the password is replaced. The
pattern list is fixed (no allow-list in the MVP), so a sentence like `token: habis` is
redacted too.

Forms covered:
- `key: value`, `key=value`, `key = value` (value runs to the end of the line or to a
  comma or semicolon followed by a space, so `api-key: abcd efgh` redacts both tokens
  and `password=abc,def1` redacts the whole password).
- `key value` where *value* looks secret-like (contains a digit), so ordinary
  prose such as `Token listrik habis` or `secret santa` is left alone.
- `scheme://user:password@host`, `Authorization: Basic <credentials>` and the value of a
  `Cookie:` / `Set-Cookie:` header.
- Settings named after a key word with a suffix: `SECRET_KEY`, `secret_key_base`,
  `AZURE_STORAGE_KEY`, `AccountKey`.

Short or everyday key words only count as a word of their own: `pin` does not match
inside `spin`; `kode` only with a word that makes it a secret (`kode akses`, `kode OTP`,
not `kode pos` or `kode produk`); `pwd`, `pass` and `auth` only in a config shape
(`pass=...`, `db_pass: ...`, a line that starts with `pass:`); and `token` not when it is
an amount of model tokens (`token budget: 1000`).

Every pattern runs in time linear in the length of the text: none of them scans an
unbounded stretch of text again from each position where it could start.

Not covered (documented limits): secrets split across lines, base64-encoded
blobs, or a secret whose value contains no digit introduced only by a space
(`password rahasia` with no digit). Redaction is pattern matching, not a
guarantee (see SECURITY.md).
"""

from __future__ import annotations

import re

from ingatan.redact.poisoning import POISON_PHRASES, is_poisoning

__all__ = ["MARKER", "POISON_PHRASES", "is_poisoning", "redact"]

MARKER = "[redacted]"

# A digit within the next 200 characters. Bounded, so a long run of `sk-sk-sk-...` is not
# scanned to its end again from every start.
_HAS_DIGIT = r"(?=[A-Za-z0-9_-]{0,200}\d)"

_WHOLE_PATTERNS = [
    # PEM and PGP private key blocks, including a block that was cut off before its END line
    # (only when key material follows the header, so a sentence that merely names the
    # header does not lose the rest of the text).
    # The body stops at the next BEGIN line: a header with no END line then scans only up to
    # the following header, not to the end of the text again from each of them. (A BEGIN
    # inside a body is not valid; the block is then redacted from the later header, or to
    # the end when key material follows.)
    r"-----BEGIN [A-Z ]*PRIVATE KEY(?: BLOCK)?-----"
    r"(?:(?:(?!-----BEGIN )[\s\S])*?-----END [A-Z ]*PRIVATE KEY(?: BLOCK)?-----"
    r"|(?=\s*(?:[A-Za-z0-9-]+:[^\n]*\n\s*)*[A-Za-z0-9+/=]{16})[\s\S]*\Z)",
    # JWT: three base64url parts, header and payload start with "eyJ" ({"...). `-` is in the
    # class and `\b` falls between `-` and `e`, so a new start can occur only at a `-eyJ`.
    # The header part stops there (a tempered class): each start scans up to the next possible
    # start, not to the end of the run, so the cost is linear with no limit on the header's
    # length (an `x5c` chain makes it thousands of characters). A header that itself
    # contains the literal `-eyJ` is not a real case; the match then begins at that `eyJ`.
    r"\beyJ(?:(?!-eyJ)[A-Za-z0-9_-]){5,}\.eyJ[A-Za-z0-9_-]{5,}\.[A-Za-z0-9_-]{5,}",
    # Provider key prefixes.
    r"\bsk-ant-[A-Za-z0-9_-]{16,}",
    rf"\bsk-{_HAS_DIGIT}[A-Za-z0-9_-]{{20,}}",
    r"\bgh[pousr]_[A-Za-z0-9]{20,}",
    r"\bgithub_pat_[A-Za-z0-9_]{20,}",
    r"\bxox[abprs]-[A-Za-z0-9-]{10,}",
    r"\b(?:AKIA|ASIA)[A-Z0-9]{16}\b",
    r"\bAIza[A-Za-z0-9_-]{35}",
    r"\bglpat-[A-Za-z0-9_-]{20,}",
    r"\bhf_[A-Za-z0-9]{30,}",
    r"\b(?:sk|rk|pk)_live_[A-Za-z0-9]{16,}",
    r"\bnpm_[A-Za-z0-9]{36,}",
    r"\bSG\.[A-Za-z0-9_-]{16,}\.[A-Za-z0-9_-]{16,}",
    # Ingatan's own HTTP access token (`ingatan token add`): `igt_` + 43 base64url chars.
    r"\bigt_[A-Za-z0-9_-]{40,}",
    # Slack incoming webhook: the path after /services/ is the secret.
    r"\bhooks\.slack\.com/services/[A-Za-z0-9/_-]{10,}",
    # Other common provider prefixes (same shape, no live keys here).
    # These prefixes are also the start of ordinary hyphenated words (`sk-learn-...`,
    # `xai-grok-model-...`), so the key must hold a digit; a random key always does.
    rf"\bpplx-{_HAS_DIGIT}[A-Za-z0-9_-]{{20,}}",
    rf"\bgsk_{_HAS_DIGIT}[A-Za-z0-9_-]{{20,}}",
    rf"\bcsk-{_HAS_DIGIT}[A-Za-z0-9_-]{{20,}}",
    rf"\bxai-{_HAS_DIGIT}[A-Za-z0-9_-]{{20,}}",
    rf"\bdapi{_HAS_DIGIT}[A-Za-z0-9_-]{{20,}}",
    r"\bxapp-[A-Za-z0-9-]{10,}",
    r"\b(?:sk|rk)_test_[A-Za-z0-9]{16,}",
    r"\bwhsec_[A-Za-z0-9]{24,}",
    r"\bshp(?:at|ca|pa|ss)_[A-Fa-f0-9]{32}",
    r"\bSK[0-9a-fA-F]{32}\b",
    r"\bdo[por]_v1_[A-Fa-f0-9]{64}",
    r"\bAGE-SECRET-KEY-1[0-9A-Z]{50,}",
    r"\bya29\.[A-Za-z0-9_-]{20,}",
    # Telegram bot token: the bot id, a colon, then 35 characters starting with "AA".
    r"\b\d{6,12}:AA[A-Za-z0-9_-]{30,}",
    # Payment gateways common in Indonesia: Midtrans server/client keys, Xendit keys.
    r"\b(?:SB-)?Mid-(?:server|client)-[A-Za-z0-9_-]{16,}",
    r"\bxnd_(?:public_)?(?:production|development)_[A-Za-z0-9_-]{16,}",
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

# `Authorization: Basic <base64 user:password>`. Only after an Authorization header name,
# so prose such as "basic plan 2024" is left alone. The scheme name stays.
_BASIC = re.compile(
    r"(\bauthorization[\"']?[ \t]*[:=][ \t]*[\"']?Basic[ \t]+)[A-Za-z0-9+/=._~-]{8,}",
    re.IGNORECASE,
)

# Other `Authorization:` schemes or raw tokens (`Authorization: Custom <secret>`,
# `Authorization: <secret>`). Runs after `_BEARER` and `_BASIC` so those keep their
# exact prefixes; ordinary prose like `Authorization: required` is left alone.
_AUTH_HEADER = re.compile(
    r"(\bauthorization[\"']?[ \t]*[:=][ \t]*[\"']?"
    r"(?:(?!Bearer[ \t]|Basic[ \t])[A-Za-z][A-Za-z0-9._-]{0,31}[ \t]+)?)"
    rf"(?:(?=[A-Za-z0-9._~+/=-]{{0,200}}\d){_TOKEN_CHARS}{{8,}}|{_TOKEN_CHARS}{{20,}})",
    re.IGNORECASE,
)

# A password inside a URL: `postgres://user:password@host`, `redis://:password@host`.
# The scheme, the user name and the host stay. The password stops at `/`, so a port
# followed by a path (`http://host:8080/a@b`) is not mistaken for one. It runs to the last
# `@` before the host, so an unescaped `@` inside it (`user:p@ss@host`) is not left half.
_URL_PASSWORD = re.compile(
    r"(\b[A-Za-z][A-Za-z0-9+.-]{0,19}://[^\s:/@?#]{0,256}:)[^\s/?#]{1,1024}(?=@)"
)

# A `Cookie:` or `Set-Cookie:` header with a `name=value` pair: the header name stays and
# the rest of the line goes (session ids). `cookie: enak` (no `=`) is left alone.
_COOKIE = re.compile(r"(\b(?:Set-)?Cookie[ \t]*:[ \t]*)[^\s=;]{1,256}=[^\n]*", re.IGNORECASE)

# Key words that are unambiguous wherever they appear in an identifier (`db_password`,
# `GITHUB_TOKEN`, `clientSecret`, `katasandi`). `token` is not a key when it names an
# amount of model tokens (`token budget: 1000`).
_TOKEN_WORD = r"token(?![ \t_-]*(?:budget|limit|count|usage|window)\b)"
_LONG_KEYS = (
    r"password|passwd|passcode|secret|" + _TOKEN_WORD + r"|api[_-]?key|access[_-]?key|"
    r"private[_-]?key|credential|sandi|storage[_-]?key|account[_-]?key|"
    r"signing[_-]?key|encryption[_-]?key|master[_-]?key"
)
# What may follow a key word in the same identifier: `SECRET_KEY`, `secretKey`,
# `secret_key_base`, `TOKEN_ID` (Django, Rails and Flask settings).
_KEY_TAIL = r"(?:[_-]?(?:key|base|value|id)){0,2}"
_LONG_SPACE_KEYS = r"password|passwd|passcode|secret|" + _TOKEN_WORD + r"|api[_-]?key|sandi"
# Everyday words: only as a word of their own (start of a word, after `_`, `.` or `-`, or
# a camelCase hump), so `spin 2000` is not a PIN. `kode` (code) only with a word that makes
# it a secret: `kode akses 884211`, not `kode pos 40115` or `kode produk KP-12`.
_OWN_WORD = r"(?:(?<![A-Za-z0-9])|(?-i:(?<=[a-z0-9])(?=[A-Z])))"
_SECRET_KODE = (
    r"kode[ \t_-]?(?:akses|otp|verifikasi|rahasia|keamanan|pin|aktivasi|login|masuk|"
    r"brankas|pintu|gembok)\b"
)
_SHORT_KEYS = _OWN_WORD + r"(?:" + _SECRET_KODE + r"|pin|kunci|rahasia)"

_KEY_WORDS = r"(?:" + _LONG_KEYS + r"|" + _SHORT_KEYS + r")"
_SPACE_KEY_WORDS = r"(?:" + _LONG_SPACE_KEYS + r"|" + _SHORT_KEYS + r")"

# The value of an assignment: a quoted string (supporting backslash-escaped quotes), or text
# up to the end of the line or to a comma or semicolon followed by a space or a quote (as
# between JSON fields). A comma inside a value (`password=abc,def1`) stays part of it.
# Skip values starting with `[redacted]@` (already produced by `_URL_PASSWORD` when the URL
# username contains a key word like `https://api_key:secret@host/v1`) so the host/path stay.
_QUOTED_DQ = r"\"(?:[^\"\\\n]|\\[^\n])*\""
_QUOTED_SQ = r"'(?:[^'\\\n]|\\[^\n])*'"
_VALUE = (
    r"(?!\[redacted\]@)"
    r"(?:" + _QUOTED_DQ + r"|" + _QUOTED_SQ + r"|(?:[^\n,;]|[,;](?=[^\s,;\"']))+)"
)

# key (name stays) + separator + value (replaced). The match starts at the key word; what
# comes before it in the same identifier is left as it is anyway. Starting there keeps the
# match linear: a lazy `[\w.-]*?` prefix in front of the key word was tried from every word
# start of a long `a.b.c.d...` run and scanned the rest of the run each time (quadratic).
_ASSIGNMENT = re.compile(
    r"(?P<key>" + _KEY_WORDS + _KEY_TAIL + r")"
    r"(?P<sep>[\"']?[ \t]*[:=][ \t]*)"
    r"(?P<value>" + _VALUE + r")",
    re.IGNORECASE,
)

# `pwd`, `pass` and `auth` are everyday words, so only in a config or query-string shape:
# right before `=` (`pass=...`), as the last part of an identifier (`db_pass: ...`), at the
# start of a line (`pass: ...`, `- auth: ...`) or right after `{ , ; & ? " '` (JSON, query
# strings). `Day pass: Rp50.000` is left alone.
_SHORT_KEYS_CFG = r"pwd|pass|auth"
_SHORT_ASSIGNMENT = re.compile(
    r"(?P<key>(?:^[ \t]*(?:[-*][ \t]+)?|(?<=[_.\-{,;&?\"'])|(?<![A-Za-z0-9])(?=(?:"
    + _SHORT_KEYS_CFG
    + r")=))"
    r"(?:" + _SHORT_KEYS_CFG + r"))"
    r"(?P<sep>[\"']?[ \t]*[:=][ \t]*)"
    r"(?P<value>" + _VALUE + r")",
    re.IGNORECASE | re.MULTILINE,
)

# Longer key phrases: `kunci server saya: abcd12345`. The keyword is at the
# start, up to three ordinary words follow before the separator. Only when the
# value carries a digit (in its first 256 characters) and its first token is at least
# 4 chars, so `Kata kunci pencarian: kopi` and `Kode gudang 77` are left alone.
_ASSIGNMENT_WORDY = re.compile(
    r"(?P<key>" + _KEY_WORDS + r"(?:[ \t]+[\w.-]+){1,3})"
    r"(?P<sep>[\"']?[ \t]*[:=][ \t]*)"
    r"(?P<value>(?=(?:"
    + _QUOTED_DQ
    + r"|"
    + _QUOTED_SQ
    + r"|[^\n,;]{0,256}?\d))(?=\S{4,})"
    + _VALUE
    + r")",
    re.IGNORECASE,
)

# `key value` with no separator. Only when the value contains a digit, so
# ordinary prose (`Token listrik habis`, `secret santa`, `Password manager`)
# survives. `password hunter2` and `password "hunter2"` are caught directly;
# `pin ATM 123456` via the optional middle word (`ATM`).
_SPACE_ASSIGNMENT = re.compile(
    r"(?P<key>" + _SPACE_KEY_WORDS + r")"
    r"(?P<sep>[ \t]{1,3}(?:[^\s\"']+[ \t]+)?)"
    r"(?P<value>"
    r"\"(?=(?:[^\"\\\n]|\\[^\n]){0,200}\d)(?:[^\"\\\n]|\\[^\n]){4,}\""
    r"|'(?=(?:[^'\\\n]|\\[^\n]){0,200}\d)(?:[^'\\\n]|\\[^\n]){4,}'"
    r"|(?=[^\s\"']{0,200}\d)[^\s\"']{4,}"
    r")",
    re.IGNORECASE,
)


def _keep_key(match: re.Match[str]) -> str:
    return f"{match.group('key')}{match.group('sep')}{MARKER}"


def _keep_prefix(match: re.Match[str]) -> str:
    return f"{match.group(1)}{MARKER}"


def redact(text: str) -> str:
    """Return `text` with every secret-looking part replaced by `MARKER`."""
    text = _WHOLE.sub(MARKER, text)
    text = _URL_PASSWORD.sub(_keep_prefix, text)
    text = _BEARER.sub(_keep_prefix, text)
    text = _BASIC.sub(_keep_prefix, text)
    text = _AUTH_HEADER.sub(_keep_prefix, text)
    text = _COOKIE.sub(_keep_prefix, text)
    text = _ASSIGNMENT.sub(_keep_key, text)
    text = _SHORT_ASSIGNMENT.sub(_keep_key, text)
    text = _ASSIGNMENT_WORDY.sub(_keep_key, text)
    text = _SPACE_ASSIGNMENT.sub(_keep_key, text)
    return text
