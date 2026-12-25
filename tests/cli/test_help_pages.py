"""Every help page shows its text as written: `[stats]` is not a colour."""

from __future__ import annotations

import inspect
import re
from collections.abc import Iterator
from typing import Any

import click
import pytest
import typer
from typer.testing import CliRunner

from ingatan.cli import app


def _pages(command: Any, path: tuple[str, ...] = ()) -> Iterator[tuple[tuple[str, ...], Any]]:
    yield path, command
    for name, sub in getattr(command, "commands", {}).items():
        yield from _pages(sub, (*path, name))


PAGES = dict(_pages(typer.main.get_command(app)))


def _words(text: str) -> str:
    """Without the frame, the line breaks and the spaces that depend on the width."""
    return re.sub(r"[\s│╭╮╰╯─]+", "", text)


@pytest.mark.parametrize("path", PAGES, ids=lambda path: " ".join(path) or "ingatan")
def test_help_page_loses_no_text(path: tuple[str, ...], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("typer.rich_utils.MAX_WIDTH", 300)  # no text broken into columns
    result = CliRunner().invoke(app, [*path, "--help"])
    assert result.exit_code == 0
    shown = _words(click.unstyle(result.output))  # CI makes typer colour its help
    command = PAGES[path]
    texts = [command.help, *(getattr(param, "help", None) for param in command.params)]
    if not getattr(command, "commands", None) or command.help:
        assert texts[0], f"{path} has no help"
    for text in filter(None, texts):
        assert _words(inspect.cleandoc(text)) in shown
