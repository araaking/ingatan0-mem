"""Guard for F17: verify every reference in `docs/INVARIANTS.md` and enforce module layering."""

from __future__ import annotations

import ast
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INVARIANTS_DOC = ROOT / "docs" / "INVARIANTS.md"

_REF_RE = re.compile(r"`((?:tests|evals)/[A-Za-z0-9_./-]+\.(?:py|json)(?:::[A-Za-z0-9_]+)?)`")

# Strict module layering from AGENTS.md. `errors` and `timeutil` sit together as the
# zero-DB base utilities, and `cli` invokes `integrations` for hook/setup subcommands; all
# core library layers in between are strictly ordered with zero upward imports.
LAYER_RANK: dict[str, int] = {
    "errors": 0,
    "timeutil": 0,
    "filerefs": 0,
    "db": 1,
    "redact": 2,
    "scope": 3,
    "tokens": 4,
    "audit": 5,
    "search": 6,
    "facts": 7,
    "proposals": 8,
    "episodes": 9,
    "brief": 10,
    "ingest": 11,
    "extract": 12,
    "reflect": 12,
    "studio": 12,
    "mcp": 13,
    "cli": 14,
    "integrations": 14,
}


def test_invariants_page_references_exist() -> None:
    assert INVARIANTS_DOC.is_file(), "docs/INVARIANTS.md is missing"
    text = INVARIANTS_DOC.read_text(encoding="utf-8")
    refs = _REF_RE.findall(text)
    assert len(refs) >= 20, f"Expected >= 20 references in docs/INVARIANTS.md, found {len(refs)}"

    missing: list[str] = []
    for ref in refs:
        rel_path, _, func_name = ref.partition("::")
        target = ROOT / rel_path
        if not target.is_file():
            missing.append(f"{ref} (file not found)")
            continue
        if func_name:
            tree = ast.parse(target.read_text(encoding="utf-8"), filename=str(target))
            defined = {
                node.name
                for node in ast.walk(tree)
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            }
            if func_name not in defined:
                missing.append(f"{ref} (function {func_name!r} not found in {rel_path})")

    assert not missing, "Broken references in docs/INVARIANTS.md:\n" + "\n".join(missing)


def test_module_layering_has_no_upward_imports() -> None:
    rank = LAYER_RANK
    src_root = ROOT / "src" / "ingatan"
    violations: list[str] = []

    for py_file in sorted(src_root.rglob("*.py")):
        rel = py_file.relative_to(src_root)
        top = rel.parts[0].removesuffix(".py")
        if top not in rank:
            continue
        src_rank = rank[top]
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                targets = [alias.name for alias in node.names]
                lineno = node.lineno
            elif isinstance(node, ast.ImportFrom) and node.module:
                if node.module == "ingatan":
                    targets = [f"ingatan.{alias.name}" for alias in node.names]
                else:
                    targets = [node.module]
                lineno = node.lineno
            else:
                continue
            for mod in targets:
                if not mod.startswith("ingatan."):
                    continue
                dst = mod.split(".")[1]
                if dst in rank and rank[dst] > src_rank:
                    violations.append(
                        f"{rel.as_posix()}:{lineno} imports ingatan.{dst} "
                        f"({top}[{src_rank}] -> {dst}[{rank[dst]}])"
                    )

    assert not violations, "Module layering violations:\n" + "\n".join(violations)
