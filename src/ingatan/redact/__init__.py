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
  prose such as `Token listrik habis` or `secret santa` is left alone. A price, a date or a
  measure is not a value (`Token listrik 50.000`).
- The way people say it: `passwordnya Kopi123`, `kata sandi wifi kantor adalah Kopi123`,
  `PIN ATM saya 482913`, `kode OTP-nya 482913`. The words between key and value come from a
  fixed list, so `Password minimal 12 karakter` is left alone.
- A value on the line after `Password:`, in `<password>...</password>`, in
  `define('DB_PASSWORD', '...')`, after `curl -u user:` and `sshpass -p`.
- Around 90 key and token formats that name their issuer (`providers.py`).
- `scheme://user:password@host`, `Authorization: Basic <credentials>` and the value of a
  `Cookie:` / `Set-Cookie:` header.
- Settings named after a key word with a suffix: `SECRET_KEY`, `secret_key_base`,
  `AZURE_STORAGE_KEY`, `AccountKey`.

Short or everyday key words only count as a word of their own: `pin` does not match
inside `spin`; `kode` only with a word that makes it a secret (`kode akses`, `kode OTP`,
not `kode pos` or `kode produk`); `pwd`, `pass` and `auth` only in a config shape
(`pass=...`, `db_pass: ...`, a line that starts with `pass:`); and `token` not when it is
an amount of model tokens (`token budget: 1000`).

Characters that are not drawn are removed first (`hidden.py`): one of them inside a key would
hide it from every pattern.

Every pattern runs in time linear in the length of the text: none of them scans an
unbounded stretch of text again from each position where it could start.

Not covered (documented limits): secrets split across lines (but for the cases above),
base64-encoded blobs, a key with no known prefix and no key word before it, or a secret
whose value contains no digit introduced only by a space (`password rahasia` with no
digit). Redaction is pattern matching, not a guarantee (see SECURITY.md).
"""

from __future__ import annotations

import re
from collections.abc import Callable

from ingatan.redact._lazy import LazyPattern
from ingatan.redact.hidden import strip_hidden
from ingatan.redact.poisoning import POISON_PHRASES, is_poisoning
from ingatan.redact.providers import PROVIDER_SECRETS

__all__ = ["MARKER", "POISON_PHRASES", "is_poisoning", "redact", "strip_hidden"]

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
    # The key lines of a PuTTY key file; the public lines above them stay.
    r"(?<=Private-Lines: )\d{1,4}\r?\n(?:[A-Za-z0-9+/=]{4,128}(?:\r?\n|\Z))+",
    # JWT: three base64url parts, header and payload start with "eyJ" ({"...). `-` and `_` are
    # in the class and a match may start after either (`ghs_<app id>_eyJ...`), so a new start
    # can occur only at a `-eyJ` or `_eyJ`. The header part stops there (a tempered class):
    # each start scans up to the next possible start, not to the end of the run, so the cost
    # is linear with no limit on the header's length (an `x5c` chain makes it thousands of
    # characters). A header that itself contains the literal `-eyJ` is not a real case; the
    # match then begins at that `eyJ`. The second form is an encrypted token of five parts.
    r"(?<![A-Za-z0-9])eyJ(?:(?![-_]eyJ)[A-Za-z0-9_-]){5,}\."
    r"(?:eyJ[A-Za-z0-9_-]{5,}\.[A-Za-z0-9_-]{5,}"
    r"|[A-Za-z0-9_-]{0,1024}\.[A-Za-z0-9_-]{8,64}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,})",
    # Provider key prefixes.
    r"\bsk-ant-[A-Za-z0-9_-]{16,}",
    rf"\bsk-{_HAS_DIGIT}[A-Za-z0-9_-]{{20,}}",
    r"\bgh[pousr]_[A-Za-z0-9]{20,}",
    r"\bgithub_pat_[A-Za-z0-9_]{20,}",
    r"\b(?:AKIA|ASIA)[A-Z0-9]{16}\b",
    r"\bAIza[A-Za-z0-9_-]{35}",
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
    r"\bshp(?:at|ca|pa|ss)_[A-Fa-f0-9]{32}",
    r"\bSK[0-9a-fA-F]{32}\b",
    r"\bdo[por]_v1_[A-Fa-f0-9]{64}",
    r"\bAGE-SECRET-KEY-1[0-9A-Z]{50,}",
    r"\bya29\.[A-Za-z0-9_-]{20,}",
    # Telegram bot token: the bot id, a colon, then 35 characters starting with "AA".
    # Not `\b`: in an API address it follows the word `bot` (`/bot123456:AA.../getMe`).
    r"(?<!\d)\d{6,12}:AA[A-Za-z0-9_-]{30,}",
    # Payment gateways common in Indonesia: Midtrans server/client keys, Xendit keys.
    r"\b(?:SB-)?Mid-(?:server|client)-[A-Za-z0-9_-]{16,}",
    r"\bxnd_(?:public_)?(?:production|development)_[A-Za-z0-9_-]{16,}",
    # AWS secret access key is 40 chars of the base64 alphabet; only as a whole
    # token (assignment contexts are handled below as well).
    r"\baws_secret_access_key\s*[:=]\s*[A-Za-z0-9/+=]{40}\b",
]
_WHOLE = LazyPattern("|".join(f"(?:{p})" for p in _WHOLE_PATTERNS), re.DOTALL)

# "Bearer <token>": the token must contain a digit or be long, so prose such as
# "bearer authentication" is left alone. The word "Bearer" stays.
_TOKEN_CHARS = r"[A-Za-z0-9._~+/=-]"
_BEARER = LazyPattern(
    rf"(\bBearer[ \t]+)(?:(?=[A-Za-z0-9._~+/=-]*\d){_TOKEN_CHARS}{{8,}}|{_TOKEN_CHARS}{{20,}})",
    re.IGNORECASE,
)

# A space, also the ones that text copied from a web page or a chat holds.
_SP = r"[ \t\u00a0\u2007\u202f\u3000]"
# What may stand between a key and its value: `:` or `=`, also full width or percent-encoded,
# after closing quotes (`"key":`, `\\"key\\":`) or Markdown emphasis (`**key**:`).
_SIGN = _SP + r"*(?:[:=：＝]|%3[ADad])" + _SP + r"*"
_SEP = r"[\\\"'*]{0,4}" + _SIGN

# `Authorization: Basic <base64 user:password>`. Only after an Authorization header name,
# so prose such as "basic plan 2024" is left alone. The scheme name stays.
_BASIC = LazyPattern(
    r"(\bauthorization[\"']?[ \t]*[:=][ \t]*[\"']?Basic[ \t]+)[A-Za-z0-9+/=._~-]{8,}",
    re.IGNORECASE,
)

# Other `Authorization:` schemes or raw tokens (`Authorization: Custom <secret>`,
# `Authorization: <secret>`). Runs after `_BEARER` and `_BASIC` so those keep their
# exact prefixes; ordinary prose like `Authorization: required` is left alone.
_AUTH_HEADER = LazyPattern(
    r"(\bauthorization[\"']?[ \t]*[:=][ \t]*[\"']?"
    r"(?:(?!Bearer[ \t]|Basic[ \t])[A-Za-z][A-Za-z0-9._-]{0,31}[ \t]+)?)"
    rf"(?:(?=[A-Za-z0-9._~+/=-]{{0,200}}\d){_TOKEN_CHARS}{{8,}}|{_TOKEN_CHARS}{{20,}})",
    re.IGNORECASE,
)

# A password inside a URL: `postgres://user:password@host`, `redis://:password@host`.
# The scheme, the user name and the host stay. The password stops at `/`, so a port
# followed by a path (`http://host:8080/a@b`) is not mistaken for one. It runs to the last
# `@` before the host, so an unescaped `@` inside it (`user:p@ss@host`) is not left half.
_URL_PASSWORD = LazyPattern(
    r"(\b[A-Za-z][A-Za-z0-9+.-]{0,19}://[^\s:/@?#]{0,256}:)[^\s/?#]{1,1024}(?=@)"
    # In a database address an unescaped `/`, `?` or `#` in the password is a common mistake.
    # Digits up to the `/` are a port, not a password.
    r"|(\b(?:postgres(?:ql)?|mysql|mariadb|mongodb|rediss?|amqps?|mssql|clickhouse)"
    r"(?:\+[a-z0-9]{1,16})?://[^\s:/@?#]{0,256}:)(?!\d{1,5}/)[^\s\"'<>]{1,256}(?=@)",
    re.IGNORECASE,
)
# A key in place of the user name (`https://<token>@host`): long, with a digit.
_URL_TOKEN = LazyPattern(
    r"(\bhttps?://)(?=[A-Za-z0-9_-]{0,200}\d)[A-Za-z0-9_-]{20,256}(?=@)", re.IGNORECASE
)
# Values in the address itself: the signature of a signed link, and the last part of a
# webhook address, which is all that anyone needs to post there.
_URL_SECRET = LazyPattern(
    r"([?&;](?:sig|signature|x-amz-signature|x-goog-signature|hmac)=)[A-Za-z0-9%/+=_-]{16,}"
    r"|(\bdiscord(?:app)?\.com/api/(?:v\d{1,2}/)?webhooks/\d{15,21}/)[A-Za-z0-9_-]{30,}"
    r"|(\bwebhook\.office\.com/webhookb2/)[^\s\"'<>]{20,}",
    re.IGNORECASE,
)

# A `Cookie:` or `Set-Cookie:` header with a `name=value` pair: the header name stays and
# the rest of the line goes (session ids). `cookie: enak` (no `=`) is left alone.
# Session cookies are also redacted by name alone.
_COOKIE = LazyPattern(
    r"(\b(?:Set-)?Cookie[\"']?[ \t]*:[ \t]*[\"']?)[^\s=;]{1,256}=[^\n]*"
    r"|(\b(?:PHPSESSID|JSESSIONID|ASP\.NET_SessionId|connect\.sid|sessionid|laravel_session)=)"
    r"[^\s;,\"'&]{6,}",
    re.IGNORECASE,
)

# Passwords on a command line: `curl -u user:password`, `sshpass -p password`, `mysql
# -ppassword`, the `login ... password ...` of a .netrc file, `user budi pass Kopi123`. A
# numeric pair after `-u` is a user and a group id (`docker run -u 1000:1000`).
_COMMAND = LazyPattern(
    r"(\B(?:(?-i:-u)|--user|--proxy-user)[ \t=]+[\"']?(?!\d+:\d+\b|UID:)[^\s:\"'/+${]{1,128}:)"
    r"(?![$%{-])[^\s\"']{3,}"
    r"|(\bsshpass[ \t]+-p[ \t]*[\"']?)[^\s\"'`,]+"
    r"|(\b(?:mysql|mariadb)(?:dump|admin)?(?:[ \t]+(?!-p)[^\s]{1,64}){0,8}[ \t]+-p)[^\s\"'`,]{3,}"
    r"|(\blogin[ \t]+[^\s]{1,128}[ \t]+password[ \t]+)[^\s]+"
    r"|(\b(?:user(?:name)?|login)[ \t:=]+[^\s,:;/]{1,64}[ \t,;/]+(?:pass|pwd|pw)[ \t:=]+)"
    r"(?=[^\s]{0,200}\d)[^\s]{4,}",
    re.IGNORECASE,
)

# Key words that are unambiguous wherever they appear in an identifier (`db_password`,
# `GITHUB_TOKEN`, `clientSecret`, `katasandi`). `token` is not a key when it names an
# amount of model tokens (`token budget: 1000`) or prepaid electricity (`token listrik`).
_TOKEN_WORD = r"token(?![ \t_-]*(?:budget|limit|count|usage|window|listrik|pln)\b)"
_SURE_KEYS = r"password|passwd|passcode|sandi"
_LONG_KEYS = (
    _SURE_KEYS + r"|secret|" + _TOKEN_WORD + r"|(?:api|access|private)[_-]?key|"
    r"credential|storage[_-]?key|account[_-]?key|signing[_-]?key|encryption[_-]?key|"
    r"master[_-]?key|preshared[_-]?key|mnemonic|(?:seed|recovery)[ _-]phrase"
)
# What may follow a key word in the same identifier: `SECRET_KEY`, `secretKey`,
# `secret_key_base`, `TOKEN_ID` (Django, Rails and Flask settings).
_KEY_TAIL = r"(?:[_-]?(?:key|base|value|id)){0,2}"
_LONG_SPACE_KEYS = _SURE_KEYS + r"|(?:api|access|private)[_-]?key"
# Written as two words these are ordinary prose ("Get an API key at ...", "API key: sent as a
# header"), so what follows must look like a key itself.
_SPACED_KEYS = r"(?:api|access|private|secret) key"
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
_SPACE_KEY_WORDS = r"(?:" + _LONG_SPACE_KEYS + r"|" + _OWN_WORD + r"(?:" + _SECRET_KODE + r"|pin))"
# Key words that also have an everyday sense (a door key, the secret of a recipe, a prepaid
# electricity token), so a bare year after them is a year.
_EVERYDAY_KEY_WORDS = r"(?:secret|" + _TOKEN_WORD + r"|" + _OWN_WORD + r"(?:kunci|rahasia))"
# `passwordnya`, `password-nya`, `sandiku`: "the", "my" and "your" are endings in Indonesian.
_NYA = r"(?:-?(?:nya|ku|mu)\b)?"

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
_ASSIGNMENT = LazyPattern(
    r"(?P<key>" + _KEY_WORDS + _KEY_TAIL + r"|(?:" + _SURE_KEYS + r")" + _NYA + r")"
    r"(?P<sep>" + _SEP + r")"
    r"(?P<value>" + _VALUE + r")",
    re.IGNORECASE,
)

# `OPENAI_KEY=...`, `WEBHOOK_KEY: ...`: a setting in capitals whose name ends in KEY. Only with
# a long value that looks random, so `PRIMARY_KEY = id` and `MODEL_KEY: e5-small-v2` stay.
_CAPITAL_KEY = LazyPattern(
    r"((?<=[A-Z0-9])_KEY[\"']?[ \t]*[:=][ \t]*[\"']?)"
    r"(?:[0-9a-f]{32,}(?![\w-])|(?=[^\s\"',;]{0,200}\d)(?=[^\s\"',;]{0,200}[a-z])"
    r"(?=[^\s\"',;]{0,200}[A-Z])[^\s\"',;]{16,})"
)

# `pwd`, `pass` and `auth` are everyday words, so only in a config or query-string shape:
# right before `=` (`pass=...`), as the last part of an identifier (`db_pass: ...`), at the
# start of a line (`pass: ...`, `- auth: ...`) or right after `{ , ; & ? " '` (JSON, query
# strings). `Day pass: Rp50.000` is left alone.
_SHORT_KEYS_CFG = r"pwd|pw|pass|auth"
_SHORT_ASSIGNMENT = LazyPattern(
    r"(?P<key>(?:^[ \t]*(?:[-*][ \t]+)?|(?<=[_.\-{,;&?\"'])|(?<![A-Za-z0-9])(?=(?:"
    + _SHORT_KEYS_CFG
    + r")=))"
    r"(?:" + _SHORT_KEYS_CFG + r"))"
    r"(?P<sep>" + _SEP + r")"
    r"(?P<value>" + _VALUE + r")",
    re.IGNORECASE | re.MULTILINE,
)

# Not a secret although it has a digit: a price, a date, a time, a measure, the name of an
# algorithm, an id of Ingatan's own. Nor what is already redacted.
_PLAIN_VALUE = (
    r"(?:(?:https?:)?//|Rp[ .]?\d|\d{1,3}(?:[.,]\d{3})+(?![\w-])|\d{4}-\d\d-\d\d"
    r"|\d{1,2}[/.:]\d{1,2}(?!\w)"
    r"|\d{1,2}/\d{1,2}/\d{2,4}"
    r"|\d+(?:[.,-]\d+)? ?(?:mm|cm|m|kg|g|ml|gb|mb|x|rb|ribu|jt|juta|k|%)(?!\w)"
    r"|(?:ed25519|x25519|secp256k1|oauth2|base64|(?:rsa|aes|sha|hs|rs|es)-?\d{1,4})(?!\w)"
    r"|[fpn]_[0-9a-f]{12}(?!\w)|\[redacted\])"
)
_YEAR = r"(?:19|20)\d\d(?!\w)"

# Longer key phrases: `kunci server saya: abcd12345`. The keyword is at the
# start, up to three ordinary words follow before the separator. Only when the
# value carries a digit (in its first 256 characters) and its first token is at least
# 4 chars, so `Kata kunci pencarian: kopi` and `Kode gudang 77` are left alone. The digit is
# in that first token, or the text is quoted: `Secret rotation: every 90 days` names no secret.
_ASSIGNMENT_WORDY = LazyPattern(
    r"(?P<key>" + _KEY_WORDS + r"(?:[ \t]+[\w.-]+){1,3}"
    # The same test for two-word keys and for a name in code marks (`` `API_KEY`: ... ``),
    # which a description follows as often as a value.
    r"|" + _SPACED_KEYS + r"(?:[ \t]+[\w.-]+){0,3}|" + _KEY_WORDS + _KEY_TAIL + r"(?=`))"
    r"(?P<sep>[\\\"'`*]{0,4}" + _SIGN + r"[`*]{0,3})"
    r"(?P<value>(?=(?:"
    + _QUOTED_DQ
    + r"|"
    + _QUOTED_SQ
    + r"|[^\s,;]{0,256}?\d))(?=\S{4,})(?!"
    + _PLAIN_VALUE
    + r")"
    + _VALUE
    + r")",
    re.IGNORECASE,
)

# `key value` with no separator. Only when the value contains a digit, so
# ordinary prose (`Token listrik habis`, `secret santa`, `Password manager`)
# survives. `password hunter2` and `password "hunter2"` are caught directly;
# `pin ATM 123456` via the optional middle word (`ATM`).
_SPACE_VALUE = (
    r"(?P<value>"
    r"\"(?=(?:[^\"\\\n]|\\[^\n]){0,200}\d)(?:[^\"\\\n]|\\[^\n]){4,}\""
    r"|'(?=(?:[^'\\\n]|\\[^\n]){0,200}\d)(?:[^'\\\n]|\\[^\n]){4,}'"
    r"|(?=[^\s\"']{0,200}\d)[^\s\"']{4,}"
    r")"
)
_SPACE_SEP = r"(?P<sep>" + _SP + r"{1,3}(?:[^\s\"']+" + _SP + r"+)?)"
_SPACE_ASSIGNMENT = LazyPattern(
    r"(?P<key>" + _SPACE_KEY_WORDS + r")" + _SPACE_SEP + rf"(?!{_PLAIN_VALUE})" + _SPACE_VALUE,
    re.IGNORECASE,
)
_EVERYDAY_ASSIGNMENT = LazyPattern(
    r"(?P<key>"
    + _EVERYDAY_KEY_WORDS
    + r")"
    + _SPACE_SEP
    + rf"(?!{_PLAIN_VALUE}|{_YEAR})"
    + _SPACE_VALUE,
    re.IGNORECASE,
)

# The way a person says it: `passwordnya Kopi123`, `password wifi kantor adalah Kopi123`,
# `pass wifi: Kopi123`. Between the key and the value stand only words of this list, which
# say whose password it is or that it is, was or became something.
_FILLER = (
    r"(?:(?:wi-?fi|hotspot|e?mail|gmail|akun|account|admin|administrator|login|server|router|"
    r"kantor|toko|rumah|gudang|user|root|database|db|atm|bca|bri|bni|mandiri|bank|"
    r"m-?banking|mobile|banking|hp|laptop|komputer|saya|kamu|anda|kita|kami|lama|baru|"
    r"adalah|ialah|yaitu|itu|ini|is|was|are|the|my|our|your|new|old|for|of|to|untuk|ke|"
    rf"jadi|menjadi|diganti|diubah|ganti|ubah|changed|set|now|sekarang){_NYA}(?!\w))"
)
_FILLERS = rf"(?:{_SP}+{_FILLER}){{0,6}}"
# An optional sign. The spaces around it are bounded: two open runs of spaces next to each
# other would be tried in every split.
_MAYBE_SIGN = rf"{_SP}{{0,4}}[:=]?{_SP}{{0,4}}"
_SPOKEN = LazyPattern(
    rf"(?P<key>(?:{_SURE_KEYS}|{_SPACED_KEYS}|(?:api|access|private)[_-]?key|{_TOKEN_WORD}"
    rf"|{_OWN_WORD}(?:kunci|rahasia|pw)){_NYA}"
    # `pass` and `pwd` have other meanings: only with one of the words right after them.
    rf"|(?<![\w.-])(?:pass|pwd)(?={_SP}+{_FILLER}))"
    rf"(?P<sep>{_FILLERS}{_MAYBE_SIGN}[\"'“‘`(]?)(?<=[\s:=\"'“‘`(])"
    rf"(?!{_PLAIN_VALUE}|{_YEAR})"
    r"(?P<value>(?=[^\s\"'”’`]{0,200}\d)[^\s\"'”’`]{4,})",
    re.IGNORECASE,
)
# The same with a separator needs no digit: `password wifi: kopisusu`.
_SPOKEN_ASSIGNMENT = LazyPattern(
    rf"(?P<key>(?:{_SURE_KEYS}){_NYA}(?:{_SP}+{_FILLER}){{1,4}})"
    rf"(?P<sep>{_SEP})(?P<value>{_VALUE})",
    re.IGNORECASE,
)
# Codes made of digits: `PIN ATM BCA 482913`, `kode OTP-nya 482913`, `OTP: 482913`, `CVV 913`.
_CODE_END = r"(?![\w-]|[.,:/]\d)"
_CODE = LazyPattern(
    rf"(?P<key>{_OWN_WORD}(?:{_SECRET_KODE}|m?pin|otp){_NYA})"
    rf"(?P<sep>{_FILLERS}{_MAYBE_SIGN})(?<=[\s:=])(?P<value>\d{{4,10}}){_CODE_END}"
    rf"|(?<!\w)(?P<key2>cv[vc]2?)(?P<sep2>{_MAYBE_SIGN})(?<=[\s:=])(?P<value2>\d{{3,4}}){_CODE_END}",
    re.IGNORECASE,
)

# The value on the line below its label, alone on that line and with a digit.
_NEXT_LINE = LazyPattern(
    r"(?P<key>(?:" + _SURE_KEYS + r"|(?:api|access|private)[ _-]?key|secret|token|"
    r"(?<!\w)(?:pin|pass|pwd|pw)))"
    r"(?P<sep>" + _SEP + r"(?:[|>]-?[ \t]*)?\r?\n[ \t]*)"
    rf"(?!{_PLAIN_VALUE}|{_YEAR})"
    r"(?P<value>(?=[^\s:]{0,200}\d)[^\s:]{4,256})(?=[ \t]*(?:\r?\n|\Z))",
    re.IGNORECASE,
)

# `<password>value</password>`, and a key and a value as two strings of a call
# (`define('DB_PASSWORD', 'value')`). Names have a limit, so each start scans a fixed stretch.
_NAMED = r"[\w:.-]{0,64}?(?:" + _SURE_KEYS + r"|secret|token(?!s)|api[_-]?key)[\w:.-]{0,32}"
_XML = LazyPattern(rf"(<{_NAMED}(?:\s[^<>\n]{{0,200}})?>)[^<>\n]{{1,1024}}(?=</)", re.IGNORECASE)
_PAIR = LazyPattern(
    rf"([\"']{_NAMED}[\"'][ \t]*,[ \t]*[\"'])(?=[^\"'\n]{{0,200}}\d)[^\"'\n]{{4,1024}}(?=[\"'])",
    re.IGNORECASE,
)


def _keep_key(match: re.Match[str]) -> str:
    return f"{match.group('key')}{match.group('sep')}{MARKER}"


def _keep_prefix(match: re.Match[str]) -> str:
    """The one group that matched stays: each pattern has a group per form it covers."""
    return f"{match.group(match.lastindex or 0)}{MARKER}"


def _keep_code(match: re.Match[str]) -> str:
    key, sep = match.group("key", "sep") if match.group("key") else match.group("key2", "sep2")
    return f"{key}{sep}{MARKER}"


# The words that a text must hold for a pattern to match at all. Most texts hold none of
# them, and then the pattern is neither run nor compiled.
_KEYS = (
    *("pass", "sandi", "secret", "token", "key", "credential", "mnemonic", "phrase"),
    *("kode", "pin", "kunci", "rahasia"),
)
_Replace = Callable[[re.Match[str]], str]
# In order: (pattern, how to replace, words of which one must be there, needs a digit).
_KEYED: tuple[tuple[LazyPattern, _Replace, tuple[str, ...], bool], ...] = (
    (_URL_PASSWORD, _keep_prefix, ("://",), False),
    (_URL_TOKEN, _keep_prefix, ("://",), True),
    (_URL_SECRET, _keep_prefix, ("webhook", "sig", "hmac"), False),
    (_BEARER, _keep_prefix, ("bearer",), False),
    (_BASIC, _keep_prefix, ("authorization",), False),
    (_AUTH_HEADER, _keep_prefix, ("authorization",), False),
    (_COOKIE, _keep_prefix, ("cookie", "sess", "connect.sid"), False),
    (_COMMAND, _keep_prefix, ("-u", "user", "login", "sshpass", "mysql", "mariadb"), False),
    (_NEXT_LINE, _keep_key, (*_KEYS, "pwd", "pw"), True),
    (_XML, _keep_prefix, ("</",), False),
    (_PAIR, _keep_prefix, _KEYS, True),
    (_ASSIGNMENT, _keep_key, _KEYS, False),
    (_CAPITAL_KEY, _keep_prefix, ("_key",), True),
    (_SHORT_ASSIGNMENT, _keep_key, ("pwd", "pw", "pass", "auth"), False),
    (_SPOKEN_ASSIGNMENT, _keep_key, ("pass", "sandi"), False),
    (_ASSIGNMENT_WORDY, _keep_key, _KEYS, True),
    (_SPACE_ASSIGNMENT, _keep_key, _KEYS, True),
    (_EVERYDAY_ASSIGNMENT, _keep_key, _KEYS, True),
    (_SPOKEN, _keep_key, (*_KEYS, "pwd", "pw"), True),
    (_CODE, _keep_code, ("kode", "pin", "otp", "cvv", "cvc"), True),
)
# Every secret found by its own shape has this many characters in a row, but for a private
# key, which has a header.
_LONG_RUN = re.compile(r"[A-Za-z0-9+/=_.:$%|~-]{15}")
_ANY_DIGIT = re.compile(r"\d")


def redact(text: str) -> str:
    """Return `text` with every secret-looking part replaced by `MARKER`."""
    text = strip_hidden(text)
    folded = text.casefold()
    if _LONG_RUN.search(text) or "private" in folded:
        text = _WHOLE.sub(MARKER, text)
        text = PROVIDER_SECRETS.sub(MARKER, text)
    has_digit = _ANY_DIGIT.search(text) is not None
    for pattern, replace, words, needs_digit in _KEYED:
        if (has_digit or not needs_digit) and any(word in folded for word in words):
            text = pattern.sub(replace, text)
    return text
