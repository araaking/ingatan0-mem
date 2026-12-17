"""One chat call to the configured model, over the standard library alone.

Two providers, the same choice the embedding providers offer for a model of your own:
`ollama` (a model on this machine, `/api/chat`) and `openai` (any OpenAI-compatible
endpoint, `/chat/completions`). Nothing is sent unless a provider and a model are set, the
key travels in a header and never in a URL, and every failure is one `IngatanError`.

A failure is `Unreachable` when it says nothing about the text that was sent: the endpoint
cannot be connected to, is busy or refuses the key. A request the endpoint refuses as such
(HTTP 400, 413, 422: too long, malformed for this model) and an empty answer are about the
text, and are a plain `IngatanError`. `TimedOut` is in between: the request went out and the
model did not finish in time, which a long text on a slow model does and a hung endpoint
does too. The caller counts the second and the third kind against the text.

The request goes to the configured endpoint and nowhere else:

- A redirect is refused, never followed: following one would send the key header to
  whatever host the redirect names, and trust that host's answer as the model's.
- A loopback or private endpoint (a local Ollama) is reached directly, never through the
  `HTTP_PROXY` of the environment, which would carry the conversation off the machine.
- `[llm] timeout` bounds the whole call, not each socket read: an endpoint that sends one
  byte at a time cannot keep a pass waiting for ever.
"""

from __future__ import annotations

import http.client
import json
import os
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

from ingatan.errors import IngatanError
from ingatan.scope import (
    Deadline as _Deadline,
)
from ingatan.scope import (
    LlmConfig,
    RedirectRefused,
    build_opener,
    is_private_or_loopback_host,
    validate_api_base,
    validate_api_key_env,
)

__all__ = [
    "DEFAULT_BASES",
    "DEFAULT_KEY_ENV",
    "MAX_RESPONSE_BYTES",
    "RedirectRefused",
    "TimedOut",
    "Unreachable",
    "chat",
    "ensure_configured",
    "is_local_host",
    "model_label",
]

DEFAULT_BASES = {
    "ollama": "http://localhost:11434",
    "openai": "https://api.openai.com/v1",
}
DEFAULT_KEY_ENV = "OPENAI_API_KEY"
MAX_RESPONSE_BYTES = 2 * 1024 * 1024
# Bad request, payload too large, unprocessable: the endpoint read the request and said no.
_REFUSED_REQUEST = (400, 413, 422)


class _LlmError(IngatanError):
    """LLM error carrying a safe remote-facing message without internal URLs or OS errors."""

    def __init__(self, message: str, *, remote_message: str | None = None) -> None:
        super().__init__(message)
        self.remote_message = remote_message


class Unreachable(_LlmError):
    """The endpoint gave no answer, for a reason that has nothing to do with the text."""


class TimedOut(_LlmError):
    """The request was sent and no answer came within `[llm] timeout`."""


def model_label(cfg: LlmConfig) -> str:
    """`provider/model`, the name an extracted fact carries as its origin."""
    return f"{cfg.provider}/{cfg.model.strip()}"


def is_local_host(host: str | None) -> bool:
    """Whether `host` is this machine or a private network: such a request skips proxies.

    Link-local hosts are not skipped: they are reached through the proxy like any other
    public host (and are refused by the plain-http SSRF guards)."""
    return is_private_or_loopback_host(host, allow_link_local=False)


def _opener(url: str, deadline: _Deadline) -> urllib.request.OpenerDirector:
    return build_opener(deadline, skip_proxy=is_local_host(urllib.parse.urlsplit(url).hostname))


def _post_json(url: str, payload: dict[str, Any], headers: dict[str, str], timeout: float) -> Any:
    request = urllib.request.Request(
        url,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json", **headers},
        method="POST",
    )
    with _Deadline(timeout) as deadline:
        try:
            with _opener(url, deadline).open(request, timeout=timeout) as response:
                raw = response.read(MAX_RESPONSE_BYTES + 1)
        except (OSError, http.client.HTTPException) as exc:
            # urllib wraps in URLError what fails while connecting and sending: then the
            # request never went out, and that stays a failure to reach the endpoint.
            if deadline.expired and not isinstance(exc, urllib.error.URLError):
                raise TimeoutError(f"no complete answer within {timeout:g} s") from exc
            raise
        if deadline.expired:
            # The socket was shut while the answer came in: what arrived may be cut short.
            raise TimeoutError(f"no complete answer within {timeout:g} s")
    if len(raw) > MAX_RESPONSE_BYTES:
        raise ValueError(f"response exceeded {MAX_RESPONSE_BYTES} bytes")
    try:
        return json.loads(raw.decode("utf-8"))
    except RecursionError as exc:  # nested past what Python will parse
        raise ValueError("the answer is nested too deeply to read") from exc


def _content(provider: str, data: Any) -> str:
    if not isinstance(data, dict):
        return ""
    message: Any = None
    if provider == "ollama":
        message = data.get("message")  # pyright: ignore[reportUnknownMemberType]
    else:
        choices = data.get("choices")  # pyright: ignore[reportUnknownMemberType]
        if isinstance(choices, list) and choices and isinstance(choices[0], dict):
            message = choices[0].get("message")  # pyright: ignore[reportUnknownMemberType]
    if not isinstance(message, dict):
        return ""
    content = message.get("content")  # pyright: ignore[reportUnknownMemberType]
    return content.strip() if isinstance(content, str) else ""


def ensure_configured(cfg: LlmConfig) -> None:
    """Raise `IngatanError` unless a provider and a model are set. Sends nothing."""
    if cfg.provider == "none":
        raise IngatanError(
            'Fact extraction is off: [llm] provider is "none". To use it, set [llm] provider '
            "(ollama or openai) and model in .ingatan.toml or in config.toml of the data folder."
        )
    if not cfg.model.strip():
        raise IngatanError(
            f"[llm] model is not set. Name the {cfg.provider} model that should read the "
            "conversations: Ingatan picks none for you."
        )
    validate_api_base(cfg.api_base, section="llm", env_name="INGATAN_LLM_API_BASE")
    validate_api_key_env(cfg.api_key_env, section="llm")


def chat(cfg: LlmConfig, system: str, user: str) -> str:
    """The model's answer to one system and one user message. Raises `IngatanError`."""
    ensure_configured(cfg)
    model = cfg.model.strip()
    base = validate_api_base(
        cfg.api_base or DEFAULT_BASES[cfg.provider],
        section="llm",
        env_name="INGATAN_LLM_API_BASE",
    ).rstrip("/")
    payload: dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "stream": False,
    }
    headers: dict[str, str] = {}
    if cfg.provider == "ollama":
        url = f"{base}/api/chat"
    else:
        url = f"{base}/chat/completions"
        key_env = validate_api_key_env(cfg.api_key_env or DEFAULT_KEY_ENV, section="llm")
        key = (os.environ.get(key_env) or "").strip()
        if key:
            headers["Authorization"] = f"Bearer {key}"
    try:
        data = _post_json(url, payload, headers, cfg.timeout)
    except RedirectRefused as exc:
        raise Unreachable(
            f"The {cfg.provider} model {model} at {base} answered with a redirect "
            f"(HTTP {exc.code} to {exc.target}). Ingatan does not follow redirects, so neither "
            "the key nor the text goes to a host you did not configure: set [llm] api_base "
            "to the final address.",
            remote_message="The configured LLM endpoint rejected the request.",
        ) from exc
    except urllib.error.HTTPError as exc:
        if exc.code in _REFUSED_REQUEST:
            raise _LlmError(
                f"The {cfg.provider} model {model} at {base} refused the request "
                f"(HTTP {exc.code}). The text may be too long for it.",
                remote_message="The configured LLM endpoint refused the request.",
            ) from exc
        raise Unreachable(
            f"The {cfg.provider} model {model} at {base} did not answer: HTTP {exc.code}",
            remote_message="The configured LLM endpoint could not be reached.",
        ) from exc
    except TimeoutError as exc:
        # Not wrapped in URLError: urllib wraps what fails while connecting and sending, so
        # a bare timeout is one that ran out while waiting for the answer.
        raise TimedOut(
            f"The {cfg.provider} model {model} at {base} did not finish within {cfg.timeout:g} s.",
            remote_message="The configured LLM endpoint timed out.",
        ) from exc
    except (urllib.error.URLError, http.client.HTTPException, OSError, ValueError) as exc:
        raise Unreachable(
            f"The {cfg.provider} model {model} at {base} did not answer: "
            f"{type(exc).__name__}: {exc}",
            remote_message="The configured LLM endpoint could not be reached.",
        ) from exc
    answer = _content(cfg.provider, data)
    if not answer:
        raise _LlmError(
            f"The {cfg.provider} model {model} returned an empty answer.",
            remote_message="The configured LLM returned an empty answer.",
        )
    return answer
