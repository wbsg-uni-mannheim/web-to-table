"""
Web Retrieval Module: the system's only access to the web.

All pipelines search through one shared, cached Exa client. Every search
excludes a global and a dataset-specific list of domains, so that the
sources the ground truth was compiled from cannot be retrieved. Each result
carries its publication date, a best-effort language tag and a domain
reputation score. The language tag and the reputation score are metadata
only and never filter or drop a result.

Modules:
    query_builder      TableSpec -> natural-language template queries
    retriever          Exa client, result cache, exclusion lists, result models
    source_reputation  domain -> OpenPageRank score in [0, 1]
    web_retrieval      pipeline-facing entry points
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