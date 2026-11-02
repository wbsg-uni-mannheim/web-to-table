"""
Pipeline-facing entry points of the Web Retrieval Module.

    retrieve_for_cells(spec, retriever, ...)
        -> {entity_name: {attr_key: RetrievalResult}}
        One cell query per open cell (P1).

    retrieve_for_entities(spec, retriever, ...)
        -> {entity_name: RetrievalResult}
        One entity query per entity with open cells (P2).

    retrieve_single_query(query, retriever, ...)
        -> RetrievalResult
        One query built by the caller (P3, both entity and cell turns),
        optionally excluding domains already used.

    format_context_for_prompt(retrieval_result, ...)
        -> str
        The numbered source blocks given to the language-model stages.

Each entry point attaches reputation once per call, across all results it
produced, so that domains are scored in bulk.
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional

from input_layer.models import TableSpec
from .query_builder import QueryConfig, build_queries_for_spec
from .retriever import ExaRetriever, RetrievalResult, url_to_exclude_entry

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Internal helper
# ---------------------------------------------------------------------------

def _attach_reputation_batch(retriever: ExaRetriever, retrievals: List[RetrievalResult]) -> None:
    """Attach reputation to all results of several retrievals in one call."""
    all_results = [sr for rr in retrievals for sr in rr.results]
    retriever.attach_reputation(all_results)


# ---------------------------------------------------------------------------
# Per-cell retrieval
# ---------------------------------------------------------------------------

def retrieve_for_cells(
    spec: TableSpec,
    retriever: ExaRetriever,
    *,
    config: Optional[QueryConfig] = None,
    top_k: Optional[int] = None,
    exclude_urls: Optional[List[str]] = None,
    start_published_date: Optional[str] = None,
    end_published_date: Optional[str] = None,
) -> Dict[str, Dict[str, RetrievalResult]]:
    """Run one cell query per open cell (P1).

    Args:
        spec: The TableSpec from the Input Layer.
        retriever: The shared ExaRetriever.
        config: Query settings. Defaults to QueryConfig().
        top_k: Overrides the retriever's top_k.
        exclude_urls: URLs whose domains are excluded from every query.
        start_published_date: Optional lower bound on the publication date.
        end_published_date: Optional upper bound on the publication date.

    Returns:
        {entity_name: {attr_key: RetrievalResult}} for open cells only.
    """
    cfg = config or QueryConfig()
    extra_exclude = [url_to_exclude_entry(u) for u in (exclude_urls or [])] or None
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
                "Per-cell retrieval [%d/%d] entity=%r attr=%r query=%r",
                done + 1, total, entity_name, attr_key, query,
            )
            results[entity_name][attr_key] = retriever.search(
                query,
                top_k=top_k,
                extra_exclude_domains=extra_exclude,
                start_published_date=start_published_date,
                end_published_date=end_published_date,
            )
            done += 1

    _attach_reputation_batch(
        retriever, [rr for attr_map in results.values() for rr in attr_map.values()]
    )

    logger.info(
        "retrieve_for_cells complete: %d entities, %d queries issued.",
        len(results),
        total,
    )
    return results


# ---------------------------------------------------------------------------
# Per-entity retrieval
# ---------------------------------------------------------------------------

def retrieve_for_entities(
    spec: TableSpec,
    retriever: ExaRetriever,
    *,
    config: Optional[QueryConfig] = None,
    top_k: Optional[int] = None,
    exclude_urls: Optional[List[str]] = None,
    start_published_date: Optional[str] = None,
    end_published_date: Optional[str] = None,
) -> Dict[str, RetrievalResult]:
    """Run one entity query per entity with open cells (P2).

    Args:
        spec: The TableSpec from the Input Layer.
        retriever: The shared ExaRetriever.
        config: Query settings. Defaults to QueryConfig().
        top_k: Overrides the retriever's top_k.
        exclude_urls: URLs whose domains are excluded from every query.
        start_published_date: Optional lower bound on the publication date.
        end_published_date: Optional upper bound on the publication date.

    Returns:
        {entity_name: RetrievalResult}. Fully prefilled entities are
        skipped.
    """
    cfg = config or QueryConfig()
    extra_exclude = [url_to_exclude_entry(u) for u in (exclude_urls or [])] or None
    entity_queries: Dict[str, str] = build_queries_for_spec(
        spec, mode="entity", config=cfg
    )

    results: Dict[str, RetrievalResult] = {}
    total = len(entity_queries)

    for i, (entity_name, query) in enumerate(entity_queries.items(), start=1):
        logger.debug(
            "Per-entity retrieval [%d/%d] entity=%r query=%r",
            i, total, entity_name, query,
        )
        results[entity_name] = retriever.search(
            query,
            top_k=top_k,
            extra_exclude_domains=extra_exclude,
            start_published_date=start_published_date,
            end_published_date=end_published_date,
        )

    _attach_reputation_batch(retriever, list(results.values()))

    logger.info(
        "retrieve_for_entities complete: %d entities, %d queries issued.",
        total,
        total,
    )
    return results


# ---------------------------------------------------------------------------
# Single query (P3)
# ---------------------------------------------------------------------------

def retrieve_single_query(
    query: str,
    retriever: ExaRetriever,
    *,
    seen_urls: Optional[List[str]] = None,
    top_k: Optional[int] = None,
    start_published_date: Optional[str] = None,
    end_published_date: Optional[str] = None,
) -> RetrievalResult:
    """Run one query built by the caller (P3).

    The query is either an entity query for the attributes of an entity
    turn, or a language-model query for a cell turn. No query is built
    here.

    Args:
        query: The query string.
        retriever: The shared ExaRetriever.
        seen_urls: URLs whose domains are excluded, i.e. the domains P3 has
            already used for the attributes of this turn.
        top_k: Overrides the retriever's top_k.
        start_published_date: Optional lower bound on the publication date.
        end_published_date: Optional upper bound on the publication date.

    Returns:
        The RetrievalResult, with reputation attached.
    """
    extra_exclude = [url_to_exclude_entry(u) for u in (seen_urls or [])] or None
    result = retriever.search(
        query,
        top_k=top_k,
        extra_exclude_domains=extra_exclude,
        start_published_date=start_published_date,
        end_published_date=end_published_date,
    )
    retriever.attach_reputation(result.results)
    return result


# ---------------------------------------------------------------------------
# Prompt context
# ---------------------------------------------------------------------------

def format_context_for_prompt(
    retrieval_result: RetrievalResult,
    *,
    top_k: Optional[int] = None,
    separator: str = "\n\n---\n\n",
    include_language_tag: bool = False,
) -> str:
    """Format a RetrievalResult as numbered source blocks for a prompt.

    Each block reads:

        [Source N] <title> (<url>) — Published: <published_date>
        <content>

    The "Published" part is omitted when Exa returns no date.

    Args:
        retrieval_result: The result to format.
        top_k: Maximum number of sources. Defaults to all.
        separator: String placed between blocks.
        include_language_tag: If True, append " — Language: <code>" to the
            header. Off by default, so the language tag stays out of the
            prompt.

    Returns:
        The formatted context, or "" if the result is empty or errored.
    """
    if retrieval_result.error or retrieval_result.is_empty:
        return ""

    docs = retrieval_result.top_k(top_k) if top_k else retrieval_result.results
    blocks: list[str] = []
    for i, doc in enumerate(docs, start=1):
        header = f"[Source {i}] {doc.title} ({doc.url})"
        if doc.published_date:
            header += f" — Published: {doc.published_date}"
        if include_language_tag and doc.detected_language:
            header += f" — Language: {doc.detected_language}"
        blocks.append(f"{header}\n{doc.content}")

    return separator.join(blocks)