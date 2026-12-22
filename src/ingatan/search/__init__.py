"""Search: `recall` (facts and document notes), `similar_facts`, and fact status."""

from __future__ import annotations

from ingatan.search.aliases import (
    add_alias,
    expand_query_with_aliases,
    list_aliases,
    remove_alias,
)
from ingatan.search.assemble import (
    AssembledRecall,
    RecallLedger,
    assemble_recall,
    brief_fact_ids,
    fact_fingerprint,
)
from ingatan.search.core import (
    CATEGORIES,
    CONFIDENCE_CHECK_FIRST,
    FactHit,
    NoteHit,
    RecallExplain,
    RecallResult,
    SignalDetail,
    clear_caches,
    drop_connection_caches,
    entity_counts,
    is_valid_sql,
    open_conflict_ids,
    recall,
    similar_facts,
    similar_facts_after_seq,
    status_of,
    touch_facts,
)
from ingatan.search.embed import (
    ReindexReport,
    last_embed_error,
    probe_embedding,
    reindex,
    unload_local_models,
)
from ingatan.search.entities import find_entity_drift_hints, normalize_entity
from ingatan.search.gaps import MissMemory
from ingatan.search.router import QueryIntent, classify_query_intent

__all__ = [
    "CATEGORIES",
    "CONFIDENCE_CHECK_FIRST",
    "AssembledRecall",
    "FactHit",
    "MissMemory",
    "NoteHit",
    "QueryIntent",
    "RecallExplain",
    "RecallLedger",
    "RecallResult",
    "ReindexReport",
    "SignalDetail",
    "add_alias",
    "assemble_recall",
    "brief_fact_ids",
    "classify_query_intent",
    "clear_caches",
    "drop_connection_caches",
    "entity_counts",
    "expand_query_with_aliases",
    "fact_fingerprint",
    "find_entity_drift_hints",
    "is_valid_sql",
    "last_embed_error",
    "list_aliases",
    "normalize_entity",
    "open_conflict_ids",
    "probe_embedding",
    "recall",
    "reindex",
    "remove_alias",
    "similar_facts",
    "similar_facts_after_seq",
    "status_of",
    "touch_facts",
    "unload_local_models",
]
