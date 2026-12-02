"""`hermes ingatan <command>` subcommands (optional companion to the provider).

Only visible when Ingatan is the active `memory.provider`. The commands
never raise: a broken store reports its error on stdout and exits cleanly,
so `hermes --help` and the provider itself are unaffected. Import must not
require Hermes: `IngatanProvider` falls back to `object` outside Hermes.
"""

from __future__ import annotations

from typing import Any


def _status(_args: Any) -> None:
    try:
        from ingatan.integrations.hermes import IngatanProvider

        provider = IngatanProvider()
        if not provider.is_available():
            print(provider.unavailable_reason())
            return
        scope = provider._scope()
        print(f"Ingatan: {scope.business} / {scope.agent}")
        print(f"Data: {scope.home}")
    except Exception as exc:  # keep the CLI tree loadable even if the store is broken
        print(f"Ingatan status failed: {type(exc).__name__}: {exc}")


def register_cli(subparser: Any) -> None:
    """Build the `hermes ingatan` argparse tree."""
    subs = subparser.add_subparsers(dest="ingatan_command")
    subs.add_parser("status", help="Show Ingatan scope and data folder")
    subparser.set_defaults(func=_status)
