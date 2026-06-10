"""
runner.py

Pipeline 2 orchestrator: Record-Oriented (Information Extraction + Data Integration).

Public surface:
    run_pipeline2(spec, retriever, ...)  -> Dict[entity_name, EntityRecord]
    records_to_table(records, spec)      -> Dict[entity_name, Dict[attr_key, value]]

For each entity in the TableSpec:
  1. Retrieve documents via a single holistic Tavily query.
  2. Run the P2Chain (prompt | LLM | parser) once per entity.
  3. Gate low-confidence cells to null (handled inside the chain's parser).
  4. Assemble EntityRecords for the Output Layer.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

from numpy import record

from input_layer.models import AttributeSchema, Entity, TableSpec
from web_retrieval.retriever import TavilyRetriever, RetrievalResult
from web_retrieval.web_retrieval import format_context_for_prompt, retrieve_for_entities
from web_retrieval.query_builder import QueryConfig

from .chain import DEFAULT_CONFIDENCE_THRESHOLD, P2Chain, fusion_method
from .models import EntityRecord, FusedCell

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Null-fill helpers
# ---------------------------------------------------------------------------

# def _null_cell(attr: AttributeSchema, reason: str) -> FusedCell:
#     return FusedCell(
#         attr_key=attr.key,
#         value=None,
#         confidence=0.0,
#         fusion_method=fusion_method(attr.attr_type),
#         rationale=reason,
#         winning_source_url=None,
#         null_reason=reason,
#     )


# def _is_prefilled(entity: Entity, attr_key: str) -> bool:
#     cell = entity.get_cell(attr_key)
#     return cell is not None and not cell.is_missing()


def _null_record_on_retrieval_error(
    entity: Entity,
    attributes: List[AttributeSchema],
    retrieval_result,
    error_msg: str,
) -> EntityRecord:
    record = EntityRecord(
        entity_name=entity.name,
        retrieval_query=retrieval_result.query,
        retrieval_cached=retrieval_result.cached,
        retrieval_time_ms=retrieval_result.retrieval_time_ms,
        error=error_msg,
    )
    for attr in attributes:
        if entity.is_prefilled(attr.key):
            continue
        record.fused_cells[attr.key] = FusedCell.null(
            attr_key=attr.key,
            fusion_method=fusion_method(attr.attr_type),
            reason="Retrieval error",
        )
    return record


def _null_record_on_chain_error(
    record: EntityRecord,
    target_attrs: List[AttributeSchema],
    error_msg: str,
) -> EntityRecord:
    record.error = error_msg
    for attr in target_attrs:
        record.fused_cells[attr.key] = FusedCell.null(
            attr_key=attr.key,
            fusion_method=fusion_method(attr.attr_type),
            reason="Chain error",
        )
    return record


# ---------------------------------------------------------------------------
# Per-entity processing
# ---------------------------------------------------------------------------

def _process_entity(
    entity: Entity,
    attributes: List[AttributeSchema],
    retrieval_result,
    entity_type: str,
    chain: P2Chain,
    confidence_threshold: float,
    top_k_context: int,
) -> EntityRecord:
    """Run IE + DI for a single entity via the P2Chain."""

    record = EntityRecord(
        entity_name=entity.name,
        retrieval_query=retrieval_result.query,
        retrieval_cached=retrieval_result.cached,
        retrieval_time_ms=retrieval_result.retrieval_time_ms,
    )

    if retrieval_result.error:
        logger.warning("Retrieval error for %r: %s", entity.name, retrieval_result.error)
        return _null_record_on_retrieval_error(
            entity, attributes, retrieval_result,
            f"Retrieval error: {retrieval_result.error}",
        )

    docs = retrieval_result.top_k(top_k_context)
    source_url_map: Dict[int, str] = {i + 1: doc.url for i, doc in enumerate(docs)}
    context = format_context_for_prompt(retrieval_result, top_k=top_k_context)

    target_attrs = [a for a in attributes if not entity.is_prefilled(a.key)]
    if not target_attrs:
        logger.info("All attributes prefilled for %r — skipping chain.", entity.name)
        return record

    try:
        result = chain.run(
            entity=entity,
            target_attrs=target_attrs,
            all_attrs=attributes,
            context=context,
            entity_type=entity_type,
            source_url_map=source_url_map,
            confidence_threshold=confidence_threshold,
        )
        record.fused_cells       = result.fused_cells
        record.llm_input_tokens  = result.input_tokens
        record.llm_output_tokens = result.output_tokens
        record.llm_cost_usd      = result.cost_usd
        record.prompt            = result.prompt
        record.retrieval_context = context
    except Exception as e:
        logger.error("Chain failed for %r: %s", entity.name, e)
        return _null_record_on_chain_error(record, target_attrs, f"Chain error: {e}")

    return record


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def run_pipeline2(
    spec: TableSpec,
    retriever: TavilyRetriever,
    *,
    retrieval_results: Optional[Dict[str, RetrievalResult]] = None,
    llm_provider: str = "openrouter",
    model: Optional[str] = None,
    confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
    top_k_context: int = 5,
    query_config: Optional[QueryConfig] = None,
) -> Dict[str, EntityRecord]:
    """
    Run Pipeline 2 over all entities in the TableSpec.

    Parameters
    ----------
    spec:
        Normalised TableSpec from the input layer.
    retriever:
        Configured TavilyRetriever (shared with other pipelines).
    llm_provider:
        "openai" (default) or "anthropic".
    model:
        Override the provider's default model.
    confidence_threshold:
        Cells with confidence below this are set to null (default 0.5).
    top_k_context:
        Number of retrieved documents to include in the LLM prompt.
    query_config:
        Optional QueryConfig to tune query construction.

    Returns
    -------
    Dict mapping entity_name -> EntityRecord.
    """
    chain   = P2Chain(provider=llm_provider, model=model)

    logger.info(
        "Pipeline 2 start | provider=%s | model=%s | entities=%d | attributes=%d"
        " | confidence_threshold=%.2f",
        chain.provider, chain.model,
        spec.n_entities, spec.n_attributes, confidence_threshold,
    )

    if retrieval_results is None:
        cfg = query_config or QueryConfig()
        retrieval_results = retrieve_for_entities(spec, retriever, config=cfg)

    records: Dict[str, EntityRecord] = {}
    for entity in spec.entities:
        records[entity.name] = _process_entity(
            entity=entity,
            attributes=spec.attributes,
            retrieval_result=retrieval_results[entity.name],
            entity_type=spec.entity_type,
            chain=chain,
            confidence_threshold=confidence_threshold,
            top_k_context=top_k_context,
        )

    total_filled = sum(
        sum(1 for c in r.fused_cells.values() if not c.is_null)
        for r in records.values()
    )
    total_cells = sum(len(r.fused_cells) for r in records.values())
    total_in    = sum(r.llm_input_tokens  for r in records.values())
    total_out   = sum(r.llm_output_tokens for r in records.values())
    total_cost  = sum(r.llm_cost_usd      for r in records.values())

    logger.info(
        "Pipeline 2 complete | provider=%s | filled=%d/%d"
        " | tokens in=%d out=%d | total_cost=$%.4f",
        chain.provider, total_filled, total_cells, total_in, total_out, total_cost,
    )

    return records


# ---------------------------------------------------------------------------
# Output Layer bridge
# ---------------------------------------------------------------------------

# def records_to_table(
#     records: Dict[str, EntityRecord],
#     spec: TableSpec,
# ) -> Dict[str, Dict[str, Any]]:
#     """
#     Flatten EntityRecords into a plain dict for the Output Layer.

#     Pre-filled values from the original TableSpec are merged in so the
#     Output Layer receives a complete row for every entity.

#     Returns
#     -------
#     { entity_name: { attr_key: value, ... } }
#     """
#     table: Dict[str, Dict[str, Any]] = {}

#     for entity in spec.entities:
#         row: Dict[str, Any] = {}

#         for key, cell in entity.prefilled_values.items():
#             if not cell.is_missing():
#                 row[key] = cell.value

#         record = records.get(entity.name)
#         if record:
#             for attr_key, fused in record.fused_cells.items():
#                 row[attr_key] = fused.value

#         for attr in spec.attributes:
#             if attr.key not in row:
#                 row[attr.key] = None

#         table[entity.name] = row

#     return table