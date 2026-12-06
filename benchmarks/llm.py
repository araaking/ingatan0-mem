"""One call to a model for the question-answering layer, over two kinds of provider.

- `anthropic` (the default): the official SDK, imported only when a call is made. The SDK
  finds its credentials itself (`ANTHROPIC_API_KEY`, or a profile from `ant auth login`);
  nothing here reads, takes or stores a key.
- `openai` / `ollama`: the stdlib client of Ingatan's own extraction, `ingatan.extract.llm`.
  The key, when the endpoint wants one, is read from the environment variable *named* by
  `--...-key-env`; the name is all this module ever sees.

Every call comes back as a `Reply` and never raises for a failure of the model or the
network: the question becomes an error row and the run goes on.
"""

from __future__ import annotations

import importlib
import re
import urllib.parse
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from ingatan.errors import IngatanError
from ingatan.extract import llm as stdlib_llm
from ingatan.scope import LlmConfig

__all__ = [
    "MAX_OUTPUT_TOKENS",
    "PROVIDERS",
    "Caller",
    "ModelSpec",
    "QAError",
    "Reply",
    "make_caller",
    "sdk_version",
    "validate_spec",
]

PROVIDERS = ("anthropic", "openai", "ollama")
MAX_OUTPUT_TOKENS = 16000
SDK_RETRIES = 5
STDLIB_TIMEOUT = 300.0
MISSING_SDK = (
    "the `anthropic` package is not installed: install it with "
    "`pip install -r benchmarks/requirements.txt`"
)
_ENV_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


class QAError(ValueError):
    """A problem with the request (bad options, missing package), not with one question."""


@dataclass(frozen=True)
class ModelSpec:
    model: str
    provider: str = "anthropic"
    effort: str = "medium"
    api_base: str = ""
    key_env: str = ""  # the NAME of an environment variable, never a key


@dataclass(frozen=True)
class Reply:
    status: str  # "ok", "refused", "truncated" or "error"
    text: str = ""
    tokens_in: int = 0
    tokens_out: int = 0
    detail: str = ""  # an error class or status, never a message that could carry a secret


# (system, user, json schema or None) -> Reply
Caller = Callable[[str, str, "dict[str, object] | None"], Reply]


def validate_spec(role: str, spec: ModelSpec) -> None:
    """Refuse an unusable spec. The error never repeats the value of `key_env`: a key
    pasted there by mistake must not be printed."""
    if spec.provider not in PROVIDERS:
        raise QAError(f"--{role}-provider must be one of: {', '.join(PROVIDERS)}")
    if not spec.model.strip():
        raise QAError(f"--{role} needs a model name")
    if spec.provider == "anthropic":
        if spec.api_base or spec.key_env:
            raise QAError(
                f"--{role}-api-base and --{role}-key-env are for the openai and ollama "
                "providers; the anthropic provider signs in through the SDK"
            )
        return
    if spec.key_env and not _ENV_NAME.match(spec.key_env):
        raise QAError(
            f"--{role}-key-env must be the NAME of an environment variable, never the key itself"
        )


def _anthropic_module() -> Any:
    try:
        return importlib.import_module("anthropic")
    except ImportError:
        raise QAError(MISSING_SDK) from None


def sdk_version() -> str | None:
    try:
        return str(getattr(importlib.import_module("anthropic"), "__version__", None) or "") or None
    except ImportError:
        return None


def make_caller(spec: ModelSpec, client: Any = None) -> Caller:
    """The function that sends one system and one user message to `spec`'s model.

    `client` stands in for `anthropic.Anthropic()` (tests pass a fake of the same shape).
    """
    if spec.provider == "anthropic":
        return _anthropic_caller(spec, client)
    return _stdlib_caller(spec)


def _anthropic_caller(spec: ModelSpec, client: Any) -> Caller:
    sdk = _anthropic_module()
    if client is None:
        # No key argument: the SDK resolves ANTHROPIC_API_KEY or an `ant auth login` profile.
        client = sdk.Anthropic(max_retries=SDK_RETRIES)

    def call(system: str, user: str, schema: dict[str, object] | None = None) -> Reply:
        config: dict[str, Any] = {"effort": spec.effort}
        if schema is not None:
            config["format"] = {"type": "json_schema", "schema": schema}
        # No temperature, top_p, top_k or thinking parameter: current models reject the
        # sampling ones and adaptive thinking is the default. No `fallbacks` either: in a
        # benchmark the named model is the one that answers. A refusal is counted and
        # reported as such, never answered by another model behind the scenes.
        try:
            response = client.messages.create(
                model=spec.model,
                max_tokens=MAX_OUTPUT_TOKENS,
                system=system,
                messages=[{"role": "user", "content": user}],
                output_config=config,
            )
        except sdk.RateLimitError as exc:
            return Reply("error", detail=f"rate limit (HTTP {getattr(exc, 'status_code', '?')})")
        except sdk.APIStatusError as exc:
            return Reply("error", detail=f"HTTP {getattr(exc, 'status_code', '?')}")
        except sdk.APIConnectionError:
            return Reply("error", detail="connection error")
        usage = getattr(response, "usage", None)
        tokens_in = int(getattr(usage, "input_tokens", 0) or 0)
        tokens_out = int(getattr(usage, "output_tokens", 0) or 0)
        stop = getattr(response, "stop_reason", None)
        if stop == "refusal":
            return Reply("refused", tokens_in=tokens_in, tokens_out=tokens_out, detail="refusal")
        if stop == "max_tokens":
            return Reply("truncated", tokens_in=tokens_in, tokens_out=tokens_out, detail=stop)
        text = "".join(
            str(block.text) for block in response.content if getattr(block, "type", "") == "text"
        ).strip()
        if not text:
            return Reply("error", tokens_in=tokens_in, tokens_out=tokens_out, detail="empty reply")
        return Reply("ok", text, tokens_in, tokens_out)

    return call


def _stdlib_caller(spec: ModelSpec) -> Caller:
    cfg = LlmConfig(
        provider=spec.provider,
        model=spec.model,
        api_base=spec.api_base,
        api_key_env=spec.key_env,
        timeout=STDLIB_TIMEOUT,
    )

    def call(system: str, user: str, schema: dict[str, object] | None = None) -> Reply:
        # No structured output on this path: the prompt asks for JSON and the parser is lenient.
        # The endpoint reports no usage through this client, so tokens stay 0.
        try:
            text = stdlib_llm.chat(cfg, system, user)
        except IngatanError as exc:
            return Reply("error", detail=type(exc).__name__)
        except (OSError, ValueError) as exc:
            return Reply("error", detail=type(exc).__name__)
        return Reply("ok", text) if text.strip() else Reply("error", detail="empty reply")

    return call


def api_base_host(spec: ModelSpec) -> str | None:
    """The host of a custom endpoint, for the manifest (no path, no credentials)."""
    return urllib.parse.urlsplit(spec.api_base).hostname if spec.api_base else None
