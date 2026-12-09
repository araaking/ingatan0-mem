from __future__ import annotations

import re

from ingatan.integrations.opencode.plugin_ts import render_opencode_plugin
from ingatan.integrations.pi.extension_ts import render_pi_extension


def _pi() -> str:
    return render_pi_extension("ingatan", {"INGATAN_AGENT": "pi"})


def test_pi_every_positional_follows_a_double_dash_separator() -> None:
    src = _pi()
    blocks = src.split("pi.registerTool(")[1:]
    by_name = {re.search(r'name: "(\w+)"', b).group(1): b for b in blocks}  # type: ignore[union-attr]
    for name, positional in {
        "ingatan_recall": "params.query",
        "ingatan_remember": "params.text",
        "ingatan_supersede": "params.old_id",
        "ingatan_confirm": "params.fact_id",
        "ingatan_retract": "params.fact_id",
        "ingatan_history": "params.target",
    }.items():
        block = by_name[name]
        sep = block.index('"--"')
        assert sep < block.index(f"String({positional})"), name
        # Nothing model-supplied may come before the separator.
        assert f"String({positional})" not in block[:sep], name


def test_pi_numeric_options_require_finite_integers() -> None:
    src = _pi()
    assert "Number.isInteger" in src
    assert 'typeof params?.limit === "number"' not in src
    assert 'typeof params?.budget === "number"' not in src


def test_capture_episode_has_timeout_and_stdin_error_handler() -> None:
    for src in (_pi(), render_opencode_plugin("ingatan", {})):
        assert 'child.stdin.on("error"' in src
        assert "child.kill()" in src
        assert "setTimeout" in src
        assert "clearTimeout" in src
