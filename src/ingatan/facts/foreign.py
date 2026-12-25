"""Reads the export files of other memory tools as Ingatan import records.

Two shapes are known: the knowledge graph of the reference MCP memory server (`entity` and
`relation` lines, or one object with `entities` and `relations`) and the list of memories that
mem0 returns (`memory` instead of `text`). Everything else passes through unchanged. Nothing is
trusted here: the import checks and redacts what comes out like any other record.
"""

from __future__ import annotations

from typing import Any

__all__ = ["adapt_records", "records_of_object"]


def records_of_object(data: dict[str, Any]) -> list[Any] | None:
    """The records inside one JSON object that wraps them, or None when it wraps none."""
    if isinstance(data.get("entities"), list) and isinstance(data.get("relations"), list):
        return [
            *({"type": "entity", **e} if isinstance(e, dict) else e for e in data["entities"]),
            *({"type": "relation", **r} if isinstance(r, dict) else r for r in data["relations"]),
        ]
    for key in ("results", "memories"):
        rows = data.get(key)
        if isinstance(rows, list) and all(isinstance(r, dict) and "memory" in r for r in rows):
            return list(rows)
    return None


def _text(value: Any) -> str:
    return " ".join(value.split()) if isinstance(value, str) else ""


def _entity(rec: dict[str, Any]) -> list[dict[str, Any]] | None:
    name, observations = _text(rec.get("name")), rec.get("observations")
    if not name or not isinstance(observations, list):
        return None
    kind = _text(rec.get("entityType"))
    out: list[dict[str, Any]] = []
    for item in observations:
        said = _text(item)
        if not said:
            continue
        # An observation often leaves out whom it is about: "likes tea".
        text = said if name.casefold() in said.casefold() else f"{name}: {said}"
        out.append({"text": text, "entities": [name], "keywords": [kind] if kind else []})
    return out


def _relation(rec: dict[str, Any]) -> list[dict[str, Any]] | None:
    source, target = _text(rec.get("from")), _text(rec.get("to"))
    verb = _text(rec.get("relationType")).replace("_", " ")
    if not (source and target and verb):
        return None
    return [{"text": f"{source} {verb} {target}", "entities": [source, target]}]


def _mem0(rec: dict[str, Any]) -> list[dict[str, Any]] | None:
    text = rec.get("memory")
    if not isinstance(text, str) or not text.strip():
        return None
    labels = rec.get("categories")
    out: dict[str, Any] = {"text": text}
    if isinstance(labels, list):
        out["keywords"] = [_text(label) for label in labels if _text(label)]
    if isinstance(rec.get("created_at"), str):
        out["valid_from"] = rec["created_at"]
    return [out]


def adapt_records(records: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
    """The records with foreign ones translated, and how many were foreign.

    One entity gives one fact per observation, so the two counts can differ.
    """
    out: list[dict[str, Any]] = []
    foreign = 0
    for rec in records:
        found: list[dict[str, Any]] | None = None
        if "text" not in rec:
            if rec.get("type") == "entity":
                found = _entity(rec)
            elif rec.get("type") == "relation":
                found = _relation(rec)
            elif "memory" in rec:
                found = _mem0(rec)
        if found is None:
            out.append(rec)
        else:
            foreign += 1
            out.extend(found)
    return out, foreign
