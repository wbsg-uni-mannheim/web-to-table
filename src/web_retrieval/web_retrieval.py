"""
web_retrieval.py

Public facade for the Web Retrieval Module.

Pipelines import only this file.  They never touch ExaRetriever,
QueryConfig, build_*_query, or url_to_exclude_entry directly.

Three pipeline-oriented entry points:

    retrieve_for_cells(spec, retriever, ...)
        → Dict[entity_name, Dict[attr_key, RetrievalResult]]
        Used by Pipeline 1 (value-oriented / claim verification).

    retrieve_for_entities(spec, retriever, ...)
        → Dict[entity_name, RetrievalResult]
        Used by Pipeline 2 (record-oriented IE+DI) and
        Pipeline 3 (agentic deep research) for their initial per-entity query.

    retrieve_single_query(query, retriever, ...)
        → RetrievalResult
        Used by Pipeline 3's iterative search loop to re-issue a
        follow-up query, optionally excluding domains already seen in an
        earlier turn. Kept here (rather than P3 calling ExaRetriever and
        url_to_exclude_entry directly) so this file stays the only
        pipeline-facing surface of the module.

Reputation scoring: ExaRetriever.search() never attaches reputation_score
itself (see retriever.py's module docstring) — it's batched here instead,
once per call to any of the three entry points above, across every
SearchResult the call produced. This lets ReputationScorer.score_urls()
dedupe domains and use OpenPageRank's 100-domain bulk endpoint, instead of
scoring ~top_k domains at a time per query.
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
    """
    Flatten every SearchResult across a batch of RetrievalResults and
    attach reputation in one call, so score_urls() sees the whole batch's
    domains at once rather than one query's worth at a time.
    """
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
        A configured ExaRetriever instance.
    config:
        Optional QueryConfig to tune query construction.
    top_k:
        Override per-call top_k (e.g. increase for harder attributes).
    start_published_date / end_published_date:
        Optional YYYY-MM-DD bounds applied to every cell query in this call.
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
    """
    Retrieve web documents for each entity as a whole.

    One query per entity covers all attributes in a single Exa call,
    which is more cost-efficient than per-cell retrieval.

    Returns
    -------
    {entity_name: RetrievalResult, ...}

    Parameters
    ----------
    spec:
        The normalized TableSpec from the input layer.
    retriever:
        A configured ExaRetriever instance.
    config:
        Optional QueryConfig to tune query construction.
    top_k:
        Override per-call top_k.
    start_published_date / end_published_date:
        Optional YYYY-MM-DD bounds applied to every entity query in this call.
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
# Single ad hoc query (P3's iterative re-search entry point)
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
    """
    Issue one already-built query. Unlike retrieve_for_cells /
    retrieve_for_entities, which build queries from a TableSpec, the
    query here is fully formed by the caller — P3's agent-generated
    free-form query for a cell-level turn, or a P2-style entity-level
    query for P3's current batch of attributes. This function just runs
    it and attaches reputation; it does no query construction itself.

    seen_urls excludes domains already seen in an earlier turn for this
    entity (P3's Memory) so back-to-back turns don't keep resurfacing the
    same pages. Reputation is attached per-call rather than batched,
    since a lone query has no other SearchResults in this call to batch
    against (see module docstring on _attach_reputation_batch).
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
# Convenience: format retrieved context for prompt injection
# ---------------------------------------------------------------------------

def format_context_for_prompt(
    retrieval_result: RetrievalResult,
    *,
    top_k: Optional[int] = None,
    separator: str = "\n\n---\n\n",
    include_language_tag: bool = False,
) -> str:
    """
    Flatten a RetrievalResult into a text block ready for LLM prompt injection.

    Each document is formatted as:
        [Source N] <title> (<url>) — Published: <published_date>
        <content>

    published_date is surfaced explicitly in the header so the extraction/
    fusion LLM can apply recency-based fusion methods (recency,
    recency_precision) — this was the whole point of the Exa migration.
    When Exa doesn't return a date for a given result (it's optional,
    not every page carries reliable metadata), the "— Published:" suffix
    is simply omitted for that source rather than printing an empty value.

    Parameters
    ----------
    retrieval_result:
        The result from retriever.search().
    top_k:
        Limit the number of documents included (defaults to all).
    separator:
        String placed between documents.
    include_language_tag:
        If True, append the best-effort detected language to the header
        (e.g. "— Language: ja"). Off by default: detected_language is
        logged on SearchResult for post-hoc analysis, but injecting it
        into the prompt risks nudging the LLM's handling of non-English
        sources rather than just informing your evaluation.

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
        if doc.published_date:
            header += f" — Published: {doc.published_date}"
        if include_language_tag and doc.detected_language:
            header += f" — Language: {doc.detected_language}"
        blocks.append(f"{header}\n{doc.content}")

    return separator.join(blocks)