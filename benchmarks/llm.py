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

import http.client
import importlib
import os
import re
import time
import urllib.error
import urllib.parse
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from ingatan.errors import IngatanError
from ingatan.extract import llm as stdlib_llm
from ingatan.scope import LlmConfig, validate_api_base, validate_api_key_env
from ingatan.scope._net import RedirectRefused

__all__ = [
    "MAX_OUTPUT_TOKENS",
    "PROVIDERS",
    "Caller",
    "ModelSpec",
    "QAError",
    "Reply",
    "make_caller",
    "sdk_version",
    "sends_reasoning_effort",
    "validate_spec",
]

PROVIDERS = ("anthropic", "openai", "ollama")
MAX_OUTPUT_TOKENS = 16000
SDK_RETRIES = 5
STDLIB_TIMEOUT = 300.0
_RETRYABLE_HTTP = frozenset({429, 500, 502, 503, 504})
_DEFAULT_STDLIB_CHAT = stdlib_llm.chat
_REASONING_MODELS = ("muse-", "o1", "o3", "o4-")
_OPENAI_EFFORT_HOSTS = frozenset({"api.meta.ai"})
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


def sends_reasoning_effort(spec: ModelSpec) -> bool:
    """Whether `spec` forwards `spec.effort` as top-level `reasoning_effort` over OpenAI chat."""
    if spec.provider != "openai":
        return False
    host = (api_base_host(spec) or "").lower()
    if host in _OPENAI_EFFORT_HOSTS:
        return True
    name = spec.model.strip().lower().split("/")[-1]
    return name.startswith(_REASONING_MODELS)


def _retry_delay(attempt: int, retry_after: str | None = None) -> float:
    if retry_after:
        try:
            parsed = float(retry_after.strip())
        except ValueError:
            parsed = 0.0
        if parsed > 0:
            return min(parsed, 30.0)
    return min(float(2**attempt), 30.0)


def _openai_caller(spec: ModelSpec, cfg: LlmConfig) -> Caller:
    stdlib_llm.ensure_configured(cfg)
    model = cfg.model.strip()
    base = validate_api_base(
        cfg.api_base or stdlib_llm.DEFAULT_BASES["openai"],
        section="llm",
        env_name="INGATAN_LLM_API_BASE",
    ).rstrip("/")
    url = f"{base}/chat/completions"
    key_env = validate_api_key_env(cfg.api_key_env or stdlib_llm.DEFAULT_KEY_ENV, section="llm")
    send_effort = sends_reasoning_effort(spec)

    def call(system: str, user: str, schema: dict[str, object] | None = None) -> Reply:
        payload: dict[str, Any] = {
            "model": model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "max_completion_tokens": MAX_OUTPUT_TOKENS,
            "stream": False,
        }
        if send_effort and spec.effort:
            payload["reasoning_effort"] = spec.effort
        headers: dict[str, str] = {}
        key = (os.environ.get(key_env) or "").strip()
        if key:
            headers["Authorization"] = f"Bearer {key}"

        data: Any = None
        for attempt in range(SDK_RETRIES + 1):
            try:
                data = stdlib_llm._post_json(  # pyright: ignore[reportPrivateUsage]
                    url, payload, headers, cfg.timeout
                )
                break
            except RedirectRefused as exc:
                return Reply("error", detail=f"HTTP {exc.code}")
            except urllib.error.HTTPError as exc:
                code = int(getattr(exc, "code", 0) or 0)
                if code in _RETRYABLE_HTTP and attempt < SDK_RETRIES:
                    retry_after = exc.headers.get("Retry-After") if exc.headers else None
                    time.sleep(_retry_delay(attempt, retry_after))
                    continue
                if code == 429:
                    return Reply("error", detail="rate limit (HTTP 429)")
                return Reply("error", detail=f"HTTP {code or '?'}")
            except (
                TimeoutError,
                urllib.error.URLError,
                http.client.HTTPException,
                OSError,
            ):
                if attempt < SDK_RETRIES:
                    time.sleep(_retry_delay(attempt))
                    continue
                return Reply("error", detail="connection error")
            except ValueError:
                return Reply("error", detail="invalid json")

        usage = data.get("usage") if isinstance(data, dict) else None
        tokens_in = int(usage.get("prompt_tokens", 0) or 0) if isinstance(usage, dict) else 0
        tokens_out = int(usage.get("completion_tokens", 0) or 0) if isinstance(usage, dict) else 0
        choices = data.get("choices") if isinstance(data, dict) else None
        first = (
            choices[0]
            if isinstance(choices, list) and choices and isinstance(choices[0], dict)
            else {}
        )
        finish = first.get("finish_reason")
        if finish == "content_filter":
            return Reply("refused", tokens_in=tokens_in, tokens_out=tokens_out, detail="refusal")
        if finish == "length":
            return Reply("truncated", tokens_in=tokens_in, tokens_out=tokens_out, detail="length")
        text = stdlib_llm._content("openai", data)  # pyright: ignore[reportPrivateUsage]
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
    if spec.provider == "openai" and stdlib_llm.chat is _DEFAULT_STDLIB_CHAT:
        return _openai_caller(spec, cfg)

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
