"""Search: `recall` (facts and document notes), `similar_facts`, and fact status."""

from __future__ import annotations

from ingatan.search.aliases import (
    add_alias,
    expand_query_with_aliases,
    list_aliases,
    remove_alias,
)
from ingatan.search.core import (
    CATEGORIES,
    FactHit,
    NoteHit,
    RecallExplain,
    RecallResult,
    SignalDetail,
    clear_caches,
    drop_connection_caches,
    is_valid_sql,
    open_conflict_ids,
    recall,
    similar_facts,
    similar_facts_after_seq,
    status_of,
)
from ingatan.search.embed import (
    ReindexReport,
    last_embed_error,
    probe_embedding,
    reindex,
    unload_local_models,
)

__all__ = [
    "CATEGORIES",
    "FactHit",
    "NoteHit",
    "RecallExplain",
    "RecallResult",
    "ReindexReport",
    "SignalDetail",
    "add_alias",
    "clear_caches",
    "drop_connection_caches",
    "expand_query_with_aliases",
    "is_valid_sql",
    "last_embed_error",
    "list_aliases",
    "open_conflict_ids",
    "probe_embedding",
    "recall",
    "reindex",
    "remove_alias",
    "similar_facts",
    "similar_facts_after_seq",
    "status_of",
    "unload_local_models",
]
