"""
web_retrieval.py

Public facade for the Web Retrieval Module.

Pipelines import only this file.  They never touch TavilyRetriever,
QueryConfig, or build_*_query directly.

Two pipeline-oriented entry points:

    retrieve_for_cells(spec, retriever, ...)
        → Dict[entity_name, Dict[attr_key, RetrievalResult]]
        Used by Pipeline 1 (value-oriented / claim verification).

    retrieve_for_entities(spec, retriever, ...)
        → Dict[entity_name, RetrievalResult]
        Used by Pipeline 2 (record-oriented IE+DI) and
        Pipeline 3 (agentic deep research).
"""

from __future__ import annotations

import logging
from typing import Dict, Optional

from input_layer.models import TableSpec
from .query_builder import QueryConfig, build_queries_for_spec
from .retriever import RetrievalResult, TavilyRetriever

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Pipeline 1 entry point: per-cell retrieval
# ---------------------------------------------------------------------------

def retrieve_for_cells(
    spec: TableSpec,
    retriever: TavilyRetriever,
    *,
    config: Optional[QueryConfig] = None,
    top_k: Optional[int] = None,
) -> Dict[str, Dict[str, RetrievalResult]]:
    """
    Retrieve web documents for every missing (entity, attribute) cell.

    Returns
    -------
    {
        entity_name: {
            attr_key: RetrievalResult,
            ...
        },
        ...
    }

    Only missing cells are included.  Pre-filled cells are skipped.

    Parameters
    ----------
    spec:
        The normalized TableSpec from the input layer.
    retriever:
        A configured TavilyRetriever instance.
    config:
        Optional QueryConfig to tune query construction.
    top_k:
        Override per-call top_k (e.g. increase for harder attributes).
    """
    cfg = config or QueryConfig()
    cell_queries: Dict[str, Dict[str, str]] = build_queries_for_spec(
        spec, mode="cell", config=cfg
    )

    results: Dict[str, Dict[str, RetrievalResult]] = {}
    total = sum(len(aq) for aq in cell_queries.values())
    done = 0

    for entity_name, attr_queries in cell_queries.items():
        results[entity_name] = {}
        for attr_key, query in attr_queries.items():
            logger.debug(
                "P1 retrieval [%d/%d] entity=%r attr=%r query=%r",
                done + 1, total, entity_name, attr_key, query,
            )
            results[entity_name][attr_key] = retriever.search(
                query, top_k=top_k
            )
            done += 1

    logger.info(
        "retrieve_for_cells complete: %d entities, %d queries issued.",
        len(results),
        total,
    )
    return results


# ---------------------------------------------------------------------------
# Pipeline 2 / 3 entry point: per-entity retrieval
# ---------------------------------------------------------------------------

def retrieve_for_entities(
    spec: TableSpec,
    retriever: TavilyRetriever,
    *,
    config: Optional[QueryConfig] = None,
    top_k: Optional[int] = None,
) -> Dict[str, RetrievalResult]:
    """
    Retrieve web documents for each entity as a whole.

    One query per entity covers all attributes in a single Tavily call,
    which is more cost-efficient than per-cell retrieval.

    Returns
    -------
    {entity_name: RetrievalResult, ...}

    Parameters
    ----------
    spec:
        The normalized TableSpec from the input layer.
    retriever:
        A configured TavilyRetriever instance.
    config:
        Optional QueryConfig to tune query construction.
    top_k:
        Override per-call top_k.
    """
    cfg = config or QueryConfig()
    entity_queries: Dict[str, str] = build_queries_for_spec(
        spec, mode="entity", config=cfg
    )

    results: Dict[str, RetrievalResult] = {}
    total = len(entity_queries)

    for i, (entity_name, query) in enumerate(entity_queries.items(), start=1):
        logger.debug(
            "P2/P3 retrieval [%d/%d] entity=%r query=%r",
            i, total, entity_name, query,
        )
        results[entity_name] = retriever.search(query, top_k=top_k)

    logger.info(
        "retrieve_for_entities complete: %d entities, %d queries issued.",
        total,
        total,
    )
    return results


# ---------------------------------------------------------------------------
# Convenience: format retrieved context for prompt injection
# ---------------------------------------------------------------------------

def format_context_for_prompt(
    retrieval_result: RetrievalResult,
    *,
    top_k: Optional[int] = None,
    separator: str = "\n\n---\n\n",
) -> str:
    """
    Flatten a RetrievalResult into a text block ready for LLM prompt injection.

    Each document is formatted as:
        [Source N] <title> (<url>)
        <content>

    Parameters
    ----------
    retrieval_result:
        The result from retriever.search().
    top_k:
        Limit the number of documents included (defaults to all).
    separator:
        String placed between documents.

    Returns
    -------
    A single string.  Returns "" if the result is empty or errored.
    """
    if retrieval_result.error or retrieval_result.is_empty:
        return ""

    docs = retrieval_result.top_k(top_k) if top_k else retrieval_result.results
    blocks: list[str] = []
    for i, doc in enumerate(docs, start=1):
        header = f"[Source {i}] {doc.title} ({doc.url})"
        # if doc.published_date:
        #     header += f" — {doc.published_date}"
        blocks.append(f"{header}\n{doc.content}")

    return separator.join(blocks)
