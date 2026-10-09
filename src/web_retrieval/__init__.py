"""
web_retrieval package

Depends on input_layer.models for TableSpec, AttributeSchema, etc.

Public surface:

    from web_retrieval import (
        ExaRetriever,
        QueryConfig,
        RetrievalResult,
        SearchResult,
        retrieve_for_cells,
        retrieve_for_entities,
        retrieve_single_query,
        format_context_for_prompt,
        build_exclusion_list,
        GLOBAL_EXCLUSION_LIST,
        DATASET_EXCLUSION_MAP,
    )
"""

from .query_builder import QueryConfig, build_cell_query, build_entity_query, build_queries_for_spec
from .retriever import (
    DATASET_EXCLUSION_MAP,
    GLOBAL_EXCLUSION_LIST,
    ExaRetriever,
    RetrievalCache,
    RetrievalResult,
    SearchResult,
    build_exclusion_list,
    url_to_exclude_entry,
)
from .web_retrieval import (
    format_context_for_prompt,
    retrieve_for_cells,
    retrieve_for_entities,
    retrieve_single_query,
)

__all__ = [
    # Config
    "QueryConfig",
    # Retriever
    "ExaRetriever",
    "RetrievalCache",
    "RetrievalResult",
    "SearchResult",
    "build_exclusion_list",
    "GLOBAL_EXCLUSION_LIST",
    "DATASET_EXCLUSION_MAP",
    "url_to_exclude_entry",
    # Query building
    "build_cell_query",
    "build_entity_query",
    "build_queries_for_spec",
    # Pipeline-facing
    "retrieve_for_cells",
    "retrieve_for_entities",
    "retrieve_single_query",
    "format_context_for_prompt",
]