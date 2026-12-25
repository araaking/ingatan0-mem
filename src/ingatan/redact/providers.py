"""Key and token formats that name their issuer, so they are secrets wherever they stand.

Each entry is the whole secret. A prefix that is also the start of ordinary words or code
(`tvly-`, `fw_`, `glagent-`) asks for a digit in the rest: a random key always has one.
Lengths are a little under what the issuer uses, never so short that a name fits. Repeats
that something must follow are bounded, which keeps a scan of adversarial text linear.
"""

from __future__ import annotations

from ingatan.redact._lazy import LazyPattern

__all__ = ["PROVIDER_SECRETS"]

_DIGIT = r"(?=[A-Za-z0-9_-]{0,200}\d)"

_TOKENS = (
    # Cloud platforms.
    r"(?:ABIA|ACCA)[A-Z0-9]{16}\b",
    r"ABSK[A-Za-z0-9+/]{60,}={0,2}",  # Amazon Bedrock API key
    r"bedrock-api-key-[A-Za-z0-9+/=]{40,}",
    r"AQ\.[A-Za-z0-9_-]{35,}",  # Google API key bound to a service account
    r"GOCSPX-[A-Za-z0-9_-]{20,}",
    r"1//0[A-Za-z0-9_-]{30,}",  # Google OAuth refresh token
    r"[A-Za-z0-9_~.-]{3}\dQ~[A-Za-z0-9_~.-]{31,40}",  # Microsoft Entra client secret
    r"[A-Za-z0-9]{52}JQQJ99[A-Za-z0-9]{26}\b",  # Azure AI and Azure DevOps keys
    r"HRKU-[A-Za-z0-9_-]{40,}",
    # Source control and packages.
    rf"gl(?:pat|oas|dt|rt|rtr|cbt|ptt|ft|imt|agent|wt|soat|ffct)-{_DIGIT}[A-Za-z0-9_-]{{20,}}"
    r"(?:\.[0-9a-z]{2})?(?:\.[A-Za-z0-9]{6,20})?",
    r"ATBB[A-Za-z0-9]{28,}",
    r"AT[AC]TT3[A-Za-z0-9_=-]{60,}",
    r"pypi-Ag[A-Za-z0-9_-]{50,}",
    r"rubygems_[a-f0-9]{48}",
    r"dckr_[po]at_[A-Za-z0-9_-]{20,}",
    rf"cio{_DIGIT}[A-Za-z0-9]{{32}}\b",
    # Chat and social.
    r"xoxe\.xox[a-z]-[A-Za-z0-9-]{10,}",
    r"xox[a-z]-[A-Za-z0-9%/+=-]{10,}",
    r"[MNO][A-Za-z0-9_-]{23,27}\.[A-Za-z0-9_-]{6}\.[A-Za-z0-9_-]{27,}",  # Discord bot
    rf"EAA{_DIGIT}[A-Za-z0-9_-]{{50,}}",  # Meta (WhatsApp, Instagram) and Square
    r"\d{13,17}\|[A-Za-z0-9_-]{27}(?![A-Za-z0-9_-])",  # Meta app access token
    # Payments.
    r"sq0[a-z]{3}-[A-Za-z0-9_-]{22,}",
    r"access_token\$(?:production|sandbox)\$[A-Za-z0-9]{16}\$[a-f0-9]{32}",
    r"whsec_[A-Za-z0-9+/=]{24,}",
    # Models and AI tools.
    r"api_org_[A-Za-z0-9]{30,}",
    r"sk_[a-f0-9]{40,}",  # ElevenLabs
    r"r8_[A-Za-z0-9]{30,}",
    rf"pcsk_{_DIGIT}[A-Za-z0-9_]{{40,}}",
    r"lsv2_(?:pt|sk)_[a-f0-9]{32}_[a-f0-9]{10}",
    rf"tvly-{_DIGIT}[A-Za-z0-9-]{{20,}}",
    r"fc-[a-f0-9]{32}\b",
    rf"tgp_v1_{_DIGIT}[A-Za-z0-9_-]{{30,}}",
    rf"fw_{_DIGIT}[A-Za-z0-9]{{22,}}",
    r"e2b_[a-f0-9]{40}\b",
    r"(?:crsr|key)_[a-f0-9]{40,}",
    # Hosting and databases.
    rf"vc[aikpr]_{_DIGIT}[A-Za-z0-9]{{24,}}",
    r"vercel_blob_rw_[A-Za-z0-9]{8,40}_[A-Za-z0-9]{20,}",
    r"sbp_(?:v0_)?[a-f0-9]{40}",
    r"sb_secret_[A-Za-z0-9_-]{20,}",
    rf"nfp_{_DIGIT}[A-Za-z0-9]{{30,}}",
    r"fm[12][ar]?_[A-Za-z0-9+/=]{50,}",
    rf"fo1_{_DIGIT}[A-Za-z0-9_-]{{40,}}",
    rf"rnd_{_DIGIT}[A-Za-z0-9]{{26,}}",
    rf"napi_{_DIGIT}[A-Za-z0-9]{{40,}}",
    rf"pscale_(?:tkn|pw|oauth)_{_DIGIT}[A-Za-z0-9_.-]{{32,}}",
    rf"cf(?:ut|at|k)_{_DIGIT}[A-Za-z0-9]{{40,}}",
    r"v1\.0-[a-f0-9]{24}-[a-f0-9]{100,}",  # Cloudflare origin CA key
    # Developer services.
    rf"ntn_{_DIGIT}[A-Za-z0-9]{{40,}}",
    rf"secret_{_DIGIT}[A-Za-z0-9]{{40,}}",
    r"lin_(?:api|oauth)_[A-Za-z0-9]{32,}",
    rf"fig[dour]_{_DIGIT}[A-Za-z0-9_-]{{36,}}",
    r"pat[A-Za-z0-9]{14}\.[a-f0-9]{64}",
    r"PMAK-[a-f0-9]{24}-[a-f0-9]{34}",
    r"sntr(?:ys|yu)_[A-Za-z0-9+/=_-]{40,}",
    r"glsa_[A-Za-z0-9]{32}_[A-Fa-f0-9]{8}",
    r"glc_[A-Za-z0-9+/=]{32,}",
    r"NRAK-[A-Z0-9]{27}",
    r"hv[bsr]\.[A-Za-z0-9_-]{24,}",
    r"[A-Za-z0-9]{14}\.atlasv1\.[A-Za-z0-9_-]{60,}",
    r"dp\.(?:pt|st|ct|sa|scim|audit)\.(?:[a-z0-9_-]{2,35}\.)?[A-Za-z0-9]{40,}",
    r"pul-[a-f0-9]{40}\b",
    rf"tskey-[a-z]{{2,12}}-{_DIGIT}[A-Za-z0-9-]{{20,}}",
    r"ops_eyJ[A-Za-z0-9_-]{40,}",
    r"sl\.(?:u\.)?[A-Za-z0-9_-]{100,}",
    r"key-[a-f0-9]{32}\b",
    r"[a-f0-9]{32}-us\d{1,2}\b",
    r"re_[A-Za-z0-9]{6,10}_[A-Za-z0-9]{20,}",
    r"sk\.eyJ[A-Za-z0-9_-]{40,}\.[A-Za-z0-9_-]{20,}",
)

# Not after a letter or a digit, so a prefix never starts inside a word. `_` may come before
# it (`KEY_ghp_...`), unlike with `\b`.
PROVIDER_SECRETS = LazyPattern(
    r"(?<![A-Za-z0-9])(?:" + "|".join(_TOKENS) + r")"
    # Password hashes: bcrypt, Argon2, sha-crypt, yescrypt.
    r"|\$2[abxy]\$\d{2}\$[./A-Za-z0-9]{53}"
    r"|\$(?:argon2(?:id|i|d)|5|6|y|7|scrypt)\$[^\s\"'<>]{20,}"
)
