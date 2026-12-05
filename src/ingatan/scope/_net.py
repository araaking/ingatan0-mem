"""Shared host classification for loopback/private URL validation (SSRF guards).

One canonical pair of helpers, used by the HTTP validation in `scope`, `search.embed`,
`extract.llm`, `search.local` and `mcp.http`, so every plain-http allowance decides the
same way. Pure stdlib; nothing in this module imports a higher layer.
"""

from __future__ import annotations

import ipaddress

__all__ = ["is_loopback_host", "is_private_or_loopback_host"]


def _normalize(host: str | None) -> str:
    return (host or "").strip().rstrip(".").strip("[]").casefold()


def _address(name: str) -> ipaddress.IPv4Address | ipaddress.IPv6Address | None:
    try:
        addr = ipaddress.ip_address(name)
    except ValueError:
        return None
    mapped = getattr(addr, "ipv4_mapped", None)
    if mapped is not None:
        return mapped
    return addr


def is_loopback_host(host: str | None) -> bool:
    """Whether `host` names this machine: `localhost` (or any `*.localhost`) or a loopback IP."""
    name = _normalize(host)
    if not name:
        return False
    if name == "localhost" or name.endswith(".localhost"):
        return True
    addr = _address(name)
    return addr is not None and addr.is_loopback


def is_private_or_loopback_host(host: str | None, *, allow_link_local: bool = False) -> bool:
    """Whether `host` is loopback or private (RFC 1918), excluding link-local and `0.0.0.0`.

    `is_link_local` is excluded for plain-http SSRF guards (cloud metadata lives at
    `169.254.169.254`, which `ipaddress` reports as `is_private`); callers that only
    bypass a proxy may pass `allow_link_local=True`.
    """
    name = _normalize(host)
    if not name:
        return False
    if name == "localhost" or name.endswith(".localhost"):
        return True
    addr = _address(name)
    if addr is None or addr.is_unspecified:
        return False
    if addr.is_loopback:
        return True
    if addr.is_link_local and not allow_link_local:
        return False
    return addr.is_private
