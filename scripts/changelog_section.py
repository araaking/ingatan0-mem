"""Print the body of one version's section of CHANGELOG.md, for GitHub Release notes.

    python scripts/changelog_section.py 0.2.0 [--file CHANGELOG.md]

The body is everything under the `## [<version>]` heading (the heading itself is left out)
up to the next `## [` heading, or the end of the file. Exits 1 with a message on stderr
when the version has no section.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def section(text: str, version: str) -> str | None:
    """The body of the `## [version]` section, stripped, or None when there is none."""
    prefix = f"## [{version}]"
    body: list[str] = []
    found = False
    for line in text.splitlines():
        if found:
            if line.startswith("## ["):
                break
            body.append(line)
        elif line.startswith(prefix):
            found = True
    return "\n".join(body).strip() if found else None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Print one CHANGELOG.md section.")
    parser.add_argument("version", help="for example 0.2.0, without a leading v")
    parser.add_argument("--file", type=Path, default=ROOT / "CHANGELOG.md")
    args = parser.parse_args(argv)
    text = args.file.read_text(encoding="utf-8")
    body = section(text, args.version.removeprefix("v"))
    if body is None:
        print(f"no section '## [{args.version}]' in {args.file}", file=sys.stderr)
        return 1
    print(body)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
