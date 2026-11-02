"""
Runner of P1 Value-Oriented, plus the adapters that hand its results to
the Output Layer.

For every open (entity, attribute) cell: one cell query, one query-aware
entity-matching call and one extraction call with CELL_ORIENTED_TEMPLATE.
P2 runs the same three steps once per entity, so the two pipelines differ
in granularity, not in their stages.
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional

from input_layer.models import AttributeSchema, Entity, TableSpec
from core.models import CandidateValue, ExtractionResult, RetrievalCallMeta, StageCall, sources_from_results
from core.source_context import build_source_index, filter_context
from core.entity_match import EntityMatchChain, DEFAULT_MATCH_THRESHOLD
from core.extraction import ExtractionChain, CELL_ORIENTED_TEMPLATE
from web_retrieval.retriever import ExaRetriever, RetrievalResult
from web_retrieval.web_retrieval import format_context_for_prompt, retrieve_for_cells
from web_retrieval.query_builder import QueryConfig

from .models import CellRecord
from .few_shots import get_few_shot_cell

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Error-record helper
# ---------------------------------------------------------------------------

def _error_record(entity: Entity, attr_key: str, retrieval_result: RetrievalResult, error_msg: str) -> CellRecord:
    """Record for a cell whose retrieval failed: metadata and error only."""
    return CellRecord(
        entity_name=entity.name,
        attr_key=attr_key,
        retrieval_query=retrieval_result.query,
        retrieval_cached=retrieval_result.cached,
        retrieval_time_ms=retrieval_result.retrieval_time_ms,
        retrieval_sources=sources_from_results(retrieval_result.results),
        error=error_msg,
    )


# ---------------------------------------------------------------------------
# Per-cell processing
# ---------------------------------------------------------------------------

def _process_cell(
    entity: Entity,
    attr: AttributeSchema,
    all_attrs: List[AttributeSchema],
    retrieval_result: RetrievalResult,
    entity_type: str,
    entity_match_chain: EntityMatchChain,
    extraction_chain: ExtractionChain,
    top_k_context: int,
) -> CellRecord:
    """Run entity matching and extraction for one cell.

    In order:
    - retrieval error: error record, no model call,
    - no sources: empty extraction, no model call,
    - cell already prefilled (defensive): empty record,
    - entity matching with the query. If it fails, extraction gets the
      full context,
    - every source dropped: empty extraction, no model call,
    - extraction of the one attribute, with the few-shot example for its
      type. The cached prefix is read only if matching kept every source.
    """

    record = CellRecord(
        entity_name=entity.name,
        attr_key=attr.key,
        retrieval_query=retrieval_result.query,
        retrieval_cached=retrieval_result.cached,
        retrieval_time_ms=retrieval_result.retrieval_time_ms,
        retrieval_sources=sources_from_results(retrieval_result.results),
    )

    # ── Retrieval error gate ────────────────────────────────────────────────
    if retrieval_result.error:
        logger.warning("Retrieval error for %r/%r: %s", entity.name, attr.key, retrieval_result.error)
        return _error_record(entity, attr.key, retrieval_result, f"Retrieval error: {retrieval_result.error}")
    if retrieval_result.is_empty:
        logger.info("%r/%r | no sources retrieved — skipping LLM stages.", entity.name, attr.key)
        record.extraction = ExtractionResult(attributes={attr.key: []})
        record.error = "No sources retrieved."
        return record

    # ── Already-prefilled gate ──────────────────────────────────────────────
    # Defensive: retrieve_for_cells() only queries open cells, so this
    # should not fire.
    if entity.is_prefilled(attr.key):
        logger.info("%r/%r already prefilled — skipping.", entity.name, attr.key)
        return record

    full_context = format_context_for_prompt(retrieval_result, top_k=top_k_context)
    source_index = build_source_index(retrieval_result, top_k=top_k_context)

    # ── Stage 1: Entity Matching ────────────────────────────────────────────
    # The full schema labels all known values of the entity. The query
    # switches matching to query-aware mode.
    entity_match = entity_match_chain.run(
        entity=entity,
        entity_type=entity_type,
        query=retrieval_result.query,
        context=full_context,
        all_attrs=all_attrs,
        source_index=source_index,
    )
    record.entity_match             = entity_match
    record.llm_input_tokens        += entity_match.llm_input_tokens
    record.llm_cached_input_tokens += entity_match.llm_cached_input_tokens
    record.llm_cache_write_tokens  += entity_match.llm_cache_write_tokens
    record.llm_output_tokens       += entity_match.llm_output_tokens
    record.llm_cost_usd            += entity_match.llm_cost_usd

    if entity_match.error:
        logger.warning(
            "Stage 1 (entity match) failed for %r/%r: %s — falling back to full context.",
            entity.name, attr.key, entity_match.error,
        )
        matched_context = full_context
        source_matches  = []
    else:
        n_match = len(entity_match.matching_indices)
        n_total = len(entity_match.source_matches)
        logger.info(
            "Stage 1 %r/%r | %d/%d sources kept (match+no_signal)",
            entity.name, attr.key, n_match, n_total,
        )
        if n_match == n_total:
            matched_context = full_context  # nothing dropped — reuse original string for cache hit
        else:
            matched_context = filter_context(full_context, entity_match.matching_indices)
        source_matches  = entity_match.source_matches

    if not matched_context.strip():
        # Every source was a conflict. An empty ExtractionResult (rather
        # than None) lets fusion report the cell as not found in the
        # sources instead of as missing.
        logger.warning("Stage 1 %r/%r | all sources dropped.", entity.name, attr.key)
        record.extraction = ExtractionResult(attributes={attr.key: []})
        record.error = "Entity matching dropped all retrieved sources."
        return record

    # ── Stage 2: Extraction + Normalisation (cross-source reasoning allowed) ─
    extraction = extraction_chain.run(
        entity=entity,
        target_attrs=[attr],
        all_attrs=all_attrs,
        context=matched_context,
        entity_type=entity_type,
        source_matches=source_matches,
        source_index=source_index,
        few_shot=get_few_shot_cell(attr.attr_type),
        call_id=f"{entity.name}::{attr.key}::t0::extraction",
        reuse_cached_prefix=(not entity_match.error and matched_context is full_context),
    )
    record.extraction               = extraction
    record.llm_input_tokens        += extraction.llm_input_tokens
    record.llm_cached_input_tokens += extraction.llm_cached_input_tokens
    record.llm_cache_write_tokens  += extraction.llm_cache_write_tokens
    record.llm_output_tokens       += extraction.llm_output_tokens
    record.llm_cost_usd            += extraction.llm_cost_usd

    if extraction.error:
        logger.error("Stage 2 (extraction) failed for %r/%r: %s", entity.name, attr.key, extraction.error)
        record.error = f"Extraction error: {extraction.error}"
        return record

    n_candidates = len(extraction.attributes.get(attr.key, []))
    logger.info("Stage 2 (extraction) %r/%r | %d candidates", entity.name, attr.key, n_candidates)

    return record


# ---------------------------------------------------------------------------
# Output-Layer adapter
# ---------------------------------------------------------------------------

def candidates_by_entity(
    records: Dict[str, Dict[str, CellRecord]]
) -> Dict[str, Dict[str, List[CandidateValue]]]:
    """Reshape P1 records into {entity_name: {attr_key: candidates}} for
    output_layer.assembler.assemble(). A cell without an extraction gets
    an empty list."""
    return {
        entity_name: {
            attr_key: (record.extraction.attributes.get(attr_key, []) if record.extraction else [])
            for attr_key, record in cells.items()
        }
        for entity_name, cells in records.items()
    }


def build_stage_calls(records: Dict[str, Dict[str, CellRecord]]) -> List[StageCall]:
    """Turn P1 records into the StageCalls of the run trace.

    Per cell, one entity_match and one extraction call, both with
    turn_index=0 and query_mode=None. call_id is
    "<entity>::<attr_key>::t0::<stage>", since P1 makes several calls per
    entity. Only real model calls are emitted, so an extraction without a
    prompt or error (synthetic empty result) is skipped.
    """
    calls: List[StageCall] = []

    for entity_name, cells in records.items():
        for attr_key, record in cells.items():
            if record.entity_match is not None:
                em = record.entity_match
                calls.append(StageCall(
                    call_id=f"{entity_name}::{attr_key}::t0::entity_match",
                    stage="entity_match",
                    entity_name=entity_name,
                    attr_keys=[attr_key],
                    turn_index=0,
                    query_mode=None,
                    prompt=em.prompt,
                    source_matches=em.source_matches,
                    llm_input_tokens=em.llm_input_tokens,
                    llm_cached_input_tokens=em.llm_cached_input_tokens,
                    llm_cache_write_tokens=em.llm_cache_write_tokens,
                    llm_output_tokens=em.llm_output_tokens,
                    llm_cost_usd=em.llm_cost_usd,
                    error=em.error,
                ))

            ex = record.extraction
            # Skip synthetic results (no model call: no sources, or all dropped)
            if ex is not None and (ex.prompt is not None or ex.error is not None):
                calls.append(StageCall(
                    call_id=f"{entity_name}::{attr_key}::t0::extraction",
                    stage="extraction",
                    entity_name=entity_name,
                    attr_keys=[attr_key],
                    turn_index=0,
                    query_mode=None,
                    prompt=ex.prompt,
                    candidates_by_attr=ex.attributes,
                    llm_input_tokens=ex.llm_input_tokens,
                    llm_cached_input_tokens=ex.llm_cached_input_tokens,
                    llm_cache_write_tokens=ex.llm_cache_write_tokens,
                    llm_output_tokens=ex.llm_output_tokens,
                    llm_cost_usd=ex.llm_cost_usd,
                    error=ex.error,
                ))

    return calls


def build_retrieval_meta(records: Dict[str, Dict[str, CellRecord]]) -> Dict[str, List[RetrievalCallMeta]]:
    """Turn P1 records into the retrieval records of the run trace: one
    RetrievalCallMeta per cell, with turn_index=0 and
    query_mode="cell_level", grouped by entity."""
    retrieval: Dict[str, List[RetrievalCallMeta]] = {}
    for entity_name, cells in records.items():
        retrieval[entity_name] = [
            RetrievalCallMeta(
                entity_name=entity_name,
                attr_key=record.attr_key,
                query=record.retrieval_query,
                cached=record.retrieval_cached,
                n_results=len(record.retrieval_sources),
                sources=record.retrieval_sources,
                retrieval_time_ms=record.retrieval_time_ms,
                turn_index=0,
                query_mode="cell_level",
            )
            for record in cells.values()
        ]
    return retrieval


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def run_pipeline1_value_oriented(
    spec: TableSpec,
    retriever: ExaRetriever,
    *,
    retrieval_results: Optional[Dict[str, Dict[str, RetrievalResult]]] = None,
    llm_provider: str = "openrouter",
    model: Optional[str] = None,
    match_threshold: float = DEFAULT_MATCH_THRESHOLD,
    top_k_context: int = 5,
    query_config: Optional[QueryConfig] = None,
    prompt_cache_key: Optional[str] = None,
) -> Dict[str, Dict[str, CellRecord]]:
    """Run P1 over every open cell of the TableSpec.

    Args:
        spec: The TableSpec from the Input Layer.
        retriever: The shared ExaRetriever.
        retrieval_results: Results of retrieve_for_cells(). If None, the
            runner retrieves them itself with query_config.
        llm_provider: "openai" or "openrouter".
        model: Model name (falls back to the provider default).
        match_threshold: Confidence below which a conflict is kept.
        top_k_context: Number of sources shown to the model.
        query_config: Query settings, used only when retrieving here.
        prompt_cache_key: OpenAI prompt-cache routing key.

    Returns:
        {entity_name: {attr_key: CellRecord}} for every cell with a
        retrieval result. The table-level entity_type is shown in the
        prompts.
    """
    chain_kwargs = dict(provider=llm_provider, model=model, prompt_cache_key=prompt_cache_key)
    entity_match_chain = EntityMatchChain(**chain_kwargs, match_threshold=match_threshold)
    extraction_chain   = ExtractionChain(**chain_kwargs, prompt_template=CELL_ORIENTED_TEMPLATE)

    logger.info(
        "Pipeline 1 (Value-Oriented) start | provider=%s | model=%s | entities=%d | attributes=%d"
        " | match_threshold=%.2f",
        entity_match_chain.provider, entity_match_chain.model,
        spec.n_entities, spec.n_attributes, match_threshold,
    )

    if retrieval_results is None:
        cfg = query_config or QueryConfig()
        retrieval_results = retrieve_for_cells(spec, retriever, config=cfg)

    attr_key_map = {a.key: a for a in spec.attributes}
    records: Dict[str, Dict[str, CellRecord]] = {}

    for entity in spec.entities:
        cell_records: Dict[str, CellRecord] = {}
        entity_cell_results = retrieval_results.get(entity.name, {})

        for attr_key, retrieval_result in entity_cell_results.items():
            attr = attr_key_map[attr_key]
            cell_records[attr_key] = _process_cell(
                entity=entity,
                attr=attr,
                all_attrs=spec.attributes,
                retrieval_result=retrieval_result,
                entity_type=spec.entity_type,
                entity_match_chain=entity_match_chain,
                extraction_chain=extraction_chain,
                top_k_context=top_k_context,
            )

        records[entity.name] = cell_records

    total_candidates = sum(
        len(record.extraction.attributes.get(attr_key, []))
        for cells in records.values()
        for attr_key, record in cells.items()
        if record.extraction
    )
    total_in     = sum(r.llm_input_tokens        for cells in records.values() for r in cells.values())
    total_cached = sum(r.llm_cached_input_tokens  for cells in records.values() for r in cells.values())
    total_out    = sum(r.llm_output_tokens        for cells in records.values() for r in cells.values())
    total_cost   = sum(r.llm_cost_usd             for cells in records.values() for r in cells.values())
    total_write  = sum(r.llm_cache_write_tokens for cells in records.values() for r in cells.values())

    logger.info(
        "Pipeline 1 (Value-Oriented) complete | provider=%s | total_candidates=%d"
        " | tokens in=%d (cached=%d, write=%d) out=%d | total_cost=$%.4f",
        entity_match_chain.provider, total_candidates, total_in, total_cached, total_write, total_out, total_cost,
    )

    return records