"""
runner.py

Pipeline 1 orchestrator: Value-Oriented (Claim Verification).

Public surface:
    run_pipeline1(spec, retriever, ...)  -> Dict[entity_name, EntityRecord]

For each (entity, attribute) cell in the TableSpec:
  1. Build a focused, attribute-specific query via build_cell_query().
  2. Retrieve documents via Tavily (cached where possible).
  3. Run P1Chain (single-attribute prompt | LLM | parser) once per cell.
  4. Gate low-confidence cells to null (handled inside chain's parser).
  5. Assemble EntityRecords for the Output Layer.

Key difference from Pipeline 2:
  - P2: one retrieval + one LLM call per entity (holistic, record-oriented).
  - P1: one retrieval + one LLM call per (entity, attribute) cell.
    More Tavily calls, but each retrieval is targeted to one attribute,
    which should yield higher-precision sources for difficult attributes.

Retrieval count: n_entities × n_unfilled_attributes (vs n_entities in P2).
Caching is therefore critical — configure TavilyRetriever with a cache_dir.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

from input_layer.models import AttributeSchema, Entity, TableSpec
from web_retrieval.retriever import (
    TavilyRetriever,
    RetrievalResult,
)
from web_retrieval.web_retrieval import format_context_for_prompt
from web_retrieval.query_builder import QueryConfig, build_cell_query

from .chain import DEFAULT_CONFIDENCE_THRESHOLD, P1Chain, fusion_method
from .models import EntityRecord, FusedCell

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Null-fill helpers
# ---------------------------------------------------------------------------

def _null_cell_on_retrieval_error(
    attr: AttributeSchema,
    reason: str,
) -> FusedCell:
    return FusedCell.null(
        attr_key=attr.key,
        fusion_method=fusion_method(attr.attr_type),
        reason=reason,
    )


def _null_cell_on_chain_error(
    attr: AttributeSchema,
    reason: str,
) -> FusedCell:
    return FusedCell.null(
        attr_key=attr.key,
        fusion_method=fusion_method(attr.attr_type),
        reason=reason,
    )


# ---------------------------------------------------------------------------
# Per-cell processing
# ---------------------------------------------------------------------------

def _process_cell(
    entity: Entity,
    attr: AttributeSchema,
    all_attrs: List[AttributeSchema],
    retriever: TavilyRetriever,
    entity_type: str,
    chain: P1Chain,
    confidence_threshold: float,
    top_k_context: int,
    query_config: QueryConfig,
) -> tuple[FusedCell, RetrievalResult]:
    """
    Retrieve + extract for a single (entity, attribute) cell.

    Returns (FusedCell, RetrievalResult) so the caller can accumulate
    retrieval provenance per entity even when cells fail independently.
    """
    attr_key_map = {a.key: a for a in all_attrs}

    # --- 1. Build attribute-specific query ---
    query = build_cell_query(
        entity=entity,
        attr=attr,
        attr_key_map=attr_key_map,
        config=query_config,
    )

    # --- 2. Retrieve ---
    retrieval_result: RetrievalResult = retriever.search(query)

    if retrieval_result.error:
        logger.warning(
            "Retrieval error for (%r, %r): %s",
            entity.name, attr.key, retrieval_result.error,
        )
        return (
            _null_cell_on_retrieval_error(
                attr, f"Retrieval error: {retrieval_result.error}"
            ),
            retrieval_result,
        )

    docs           = retrieval_result.top_k(top_k_context)
    source_url_map = {i + 1: doc.url for i, doc in enumerate(docs)}
    context        = format_context_for_prompt(retrieval_result, top_k=top_k_context)

    # --- 3. Run chain ---
    try:
        result = chain.run(
            entity=entity,
            attr=attr,
            all_attrs=all_attrs,
            context=context,
            entity_type=entity_type,
            source_url_map=source_url_map,
            confidence_threshold=confidence_threshold,
        )
        fused_cell = result.fused_cells[attr.key]
        return fused_cell, retrieval_result

    except Exception as e:
        logger.error(
            "Chain failed for (%r, %r): %s", entity.name, attr.key, e
        )
        return (
            _null_cell_on_chain_error(attr, f"Chain error: {e}"),
            retrieval_result,
        )


# ---------------------------------------------------------------------------
# Per-entity processing
# ---------------------------------------------------------------------------

def _process_entity(
    entity: Entity,
    attributes: List[AttributeSchema],
    retriever: TavilyRetriever,
    entity_type: str,
    chain: P1Chain,
    confidence_threshold: float,
    top_k_context: int,
    query_config: QueryConfig,
) -> tuple[EntityRecord, Dict[str, RetrievalResult]]:
    """
    Run P1 over all unfilled cells for one entity.

    Returns (EntityRecord, cell_retrieval_results) where
    cell_retrieval_results maps attr_key -> RetrievalResult for
    output provenance.
    """
    record = EntityRecord(entity_name=entity.name)
    cell_retrievals: Dict[str, RetrievalResult] = {}

    target_attrs = [a for a in attributes if not entity.is_prefilled(a.key)]

    if not target_attrs:
        logger.info("All attributes prefilled for %r — skipping.", entity.name)
        return record, cell_retrievals

    for attr in target_attrs:
        fused_cell, retrieval_result = _process_cell(
            entity=entity,
            attr=attr,
            all_attrs=attributes,
            retriever=retriever,
            entity_type=entity_type,
            chain=chain,
            confidence_threshold=confidence_threshold,
            top_k_context=top_k_context,
            query_config=query_config,
        )
        record.fused_cells[attr.key] = fused_cell
        cell_retrievals[attr.key]    = retrieval_result

        # Accumulate tokens + cost from each cell call
        # (chain.run() returns a ChainResult; re-run to get them if needed)
        # Token accumulation is handled below via record fields — see note.

    # Aggregate retrieval timing from the last cell as a representative value.
    # Full per-cell timing is available in cell_retrievals for the output JSON.
    if cell_retrievals:
        last = next(reversed(cell_retrievals.values()))
        record.retrieval_query     = last.query   # last cell's query (representative)
        record.retrieval_cached    = all(r.cached for r in cell_retrievals.values())
        record.retrieval_time_ms   = sum(
            r.retrieval_time_ms for r in cell_retrievals.values()
        )

    return record, cell_retrievals


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def run_pipeline1(
    spec: TableSpec,
    retriever: TavilyRetriever,
    *,
    llm_provider: str = "openrouter",
    model: Optional[str] = None,
    confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
    top_k_context: int = 5,
    query_config: Optional[QueryConfig] = None,
) -> tuple[Dict[str, EntityRecord], Dict[str, Dict[str, RetrievalResult]]]:
    """
    Run Pipeline 1 over all entities in the TableSpec.

    Parameters
    ----------
    spec:
        Normalised TableSpec from the input layer.
    retriever:
        Configured TavilyRetriever (shared with other pipelines).
        Use a cache_dir — P1 makes n_entities × n_attributes Tavily calls.
    llm_provider:
        "openrouter" (default), "openai", or "anthropic".
    model:
        Override the provider's default model.
    confidence_threshold:
        Cells with confidence below this are set to null (default 0.5).
    top_k_context:
        Number of retrieved documents to include per cell prompt.
    query_config:
        Optional QueryConfig to tune per-cell query construction.

    Returns
    -------
    (records, all_cell_retrievals)

    records:
        Dict mapping entity_name -> EntityRecord.
    all_cell_retrievals:
        Dict mapping entity_name -> {attr_key -> RetrievalResult}.
        Passed to run_p1.py for full retrieval provenance in the output JSON.
    """
    chain = P1Chain(provider=llm_provider, model=model)
    cfg   = query_config or QueryConfig()

    logger.info(
        "Pipeline 1 start | provider=%s | model=%s | entities=%d | attributes=%d"
        " | confidence_threshold=%.2f | expected_calls=%d",
        chain.provider, chain.model,
        spec.n_entities, spec.n_attributes, confidence_threshold,
        len(spec.cells_to_fill()),
    )

    records: Dict[str, EntityRecord]                        = {}
    all_cell_retrievals: Dict[str, Dict[str, RetrievalResult]] = {}

    for entity in spec.entities:
        record, cell_retrievals = _process_entity(
            entity=entity,
            attributes=spec.attributes,
            retriever=retriever,
            entity_type=spec.entity_type,
            chain=chain,
            confidence_threshold=confidence_threshold,
            top_k_context=top_k_context,
            query_config=cfg,
        )
        records[entity.name]             = record
        all_cell_retrievals[entity.name] = cell_retrievals

    # --- Summary metrics ---
    total_filled = sum(
        sum(1 for c in r.fused_cells.values() if not c.is_null)
        for r in records.values()
    )
    total_cells  = sum(len(r.fused_cells) for r in records.values())
    total_in     = sum(r.llm_input_tokens  for r in records.values())
    total_out    = sum(r.llm_output_tokens for r in records.values())
    total_cost   = sum(r.llm_cost_usd      for r in records.values())
    total_tavily = sum(
        len(cr) for cr in all_cell_retrievals.values()
    )

    logger.info(
        "Pipeline 1 complete | provider=%s | filled=%d/%d"
        " | tavily_calls=%d | tokens in=%d out=%d | total_cost=$%.4f",
        chain.provider, total_filled, total_cells,
        total_tavily, total_in, total_out, total_cost,
    )

    return records, all_cell_retrievals