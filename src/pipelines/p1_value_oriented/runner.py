"""
pipelines/p1_value_oriented/runner.py

Pipeline 1 (Value-Oriented / Claim Verification) orchestrator. For each
(entity, attribute) pair: retrieve, entity-match, extract — with
cross-source reasoning permitted within that single attribute's evidence
(core.extraction.CELL_ORIENTED_TEMPLATE). Ends at extracted candidates —
fusion is handled by the Output Layer, shared across P1/P2/P3.

Differs from P2 in granularity, not in stage composition: P2 runs one
retrieval + one entity_match + one extraction call per ENTITY (covering
every outstanding attribute at once); P1 runs the identical three steps
once per (entity, attribute) CELL. The two chains (EntityMatchChain,
ExtractionChain) are reused unmodified — only target_attrs narrows to a
single-element list and the prompt_template switches to
CELL_ORIENTED_TEMPLATE.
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
    """Run both stages for a single (entity, attribute) cell."""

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
    # Defensive: retrieve_for_cells() already builds queries only for
    # non-prefilled cells, so this should not fire in practice, but a
    # cell-level runner processes one attribute in isolation and should
    # not assume upstream filtering was exhaustive.
    if entity.is_prefilled(attr.key):
        logger.info("%r/%r already prefilled — skipping.", entity.name, attr.key)
        return record

    full_context = format_context_for_prompt(retrieval_result, top_k=top_k_context)
    source_index = build_source_index(retrieval_result, top_k=top_k_context)

    # ── Stage 1: Entity Matching ────────────────────────────────────────────
    # all_attrs (full schema) passed so the prefilled-value block shown to
    # the LLM reflects everything known about the entity, not just this
    # one target attribute — identical to P2's usage.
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
        # Sources were retrieved and evaluated, but none referenced the
        # target entity — a genuine "not found in matched sources"
        # outcome, distinct from "stage never ran." Emitting an empty
        # ExtractionResult (rather than leaving extraction=None) lets
        # this reach fusion as NULL_REASON_NOT_IN_SOURCES instead of
        # assembler's generic "missing" fallback. See P2 runner.py for
        # the identical rationale.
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
    """
    Shapes P1 results into the plain Dict[entity_name, Dict[attr_key,
    List[CandidateValue]]] that output_layer.assembler.assemble() expects.
    Output Layer never imports from this module directly — this adapter
    is the one-way handoff.
    """
    return {
        entity_name: {
            attr_key: (record.extraction.attributes.get(attr_key, []) if record.extraction else [])
            for attr_key, record in cells.items()
        }
        for entity_name, cells in records.items()
    }


def build_stage_calls(records: Dict[str, Dict[str, CellRecord]]) -> List[StageCall]:
    """
    Flatten P1's Dict[entity_name, Dict[attr_key, CellRecord]] into the
    pipeline-agnostic List[StageCall] that output_layer.trace.build_run_trace()
    expects.

    Unlike P2 (one call pair per entity), P1 makes one entity_match +
    one extraction call PER (entity, attribute) pair, all at turn_index=0
    and query_mode=None (P1 is always cell-level — not worth repeating
    per StageCall). call_id is therefore built from (entity_name,
    attr_key, turn_index, stage) rather than P2's (entity_name,
    turn_index, stage): at turn_index=0, P1 makes multiple calls per
    entity (one per attribute), which the P2 convention alone cannot
    disambiguate.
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
            # Skip synthetic results (no LLM call made: all sources dropped / empty context)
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
    """
    P1-specific adapter producing the uniform RetrievalCallMeta shape
    consumed by build_run_trace(). One RetrievalCallMeta per (entity,
    attribute) cell, all under that entity's key — P1 issues one
    retrieval per outstanding attribute, unlike P2's single per-entity
    retrieval.
    """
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
    """Run Pipeline 1 (Value-Oriented) over all (entity, attribute) cells
    in the TableSpec. Returns per-cell records ending at extracted
    candidates; fusion runs separately in the Output Layer (see
    candidates_by_entity() for the handoff shape)."""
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