"""
runner.py

Pipeline 2 (Record-Oriented) orchestrator. Ends at extracted candidates —
fusion is handled by the Output Layer, shared across P1/P2/P3.
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional

from input_layer.models import AttributeSchema, Entity, TableSpec
from core.models import CandidateValue, ExtractionResult, RetrievalCallMeta, StageCall, sources_from_results
from core.source_context import build_source_index, filter_context
from core.entity_match import EntityMatchChain, DEFAULT_MATCH_THRESHOLD
from core.extraction import ExtractionChain
from web_retrieval.retriever import ExaRetriever, RetrievalResult
from web_retrieval.web_retrieval import format_context_for_prompt, retrieve_for_entities
from web_retrieval.query_builder import QueryConfig

from .models import EntityRecord
from .few_shots import get_few_shot_entity

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Error-record helper
# ---------------------------------------------------------------------------

def _error_record(entity: Entity, retrieval_result: RetrievalResult, error_msg: str) -> EntityRecord:
    return EntityRecord(
        entity_name=entity.name,
        retrieval_query=retrieval_result.query,
        retrieval_cached=retrieval_result.cached,
        retrieval_time_ms=retrieval_result.retrieval_time_ms,
        retrieval_sources=sources_from_results(retrieval_result.results),
        error=error_msg,
    )


# ---------------------------------------------------------------------------
# Per-entity processing
# ---------------------------------------------------------------------------

def _process_entity(
    entity: Entity,
    attributes: List[AttributeSchema],
    retrieval_result: RetrievalResult,
    entity_type: str,
    entity_match_chain: EntityMatchChain,
    extraction_chain: ExtractionChain,
    top_k_context: int,
) -> EntityRecord:
    """Run both stages for a single entity."""

    record = EntityRecord(
        entity_name=entity.name,
        retrieval_query=retrieval_result.query,
        retrieval_cached=retrieval_result.cached,
        retrieval_time_ms=retrieval_result.retrieval_time_ms,
        retrieval_sources=sources_from_results(retrieval_result.results),
    )

    # ── Retrieval error gate ────────────────────────────────────────────────
    if retrieval_result.error:
        logger.warning("Retrieval error for %r: %s", entity.name, retrieval_result.error)
        return _error_record(entity, retrieval_result, f"Retrieval error: {retrieval_result.error}")

    full_context = format_context_for_prompt(retrieval_result, top_k=top_k_context)
    # Canonical per-source metadata (url, published_date, reputation_score,
    # detected_language), read directly off RetrievalResult rather than
    # regex-parsed back out of formatted text. top_k must match what was
    # passed to format_context_for_prompt() above, or index entries can
    # outnumber the [Source N] blocks actually in the prompt text.
    source_index = build_source_index(retrieval_result, top_k=top_k_context)

    target_attrs = [a for a in attributes if not entity.is_prefilled(a.key)]
    record.target_attr_keys = [a.key for a in target_attrs]
    if not target_attrs:
        logger.info("All attributes prefilled for %r — skipping all stages.", entity.name)
        return record

    if retrieval_result.is_empty:
        logger.info("%r | no sources retrieved — skipping LLM stages.", entity.name)
        record.extraction = ExtractionResult(attributes={a.key: [] for a in target_attrs})
        record.error = "No sources retrieved."
        return record

    # ── Stage 1: Entity Matching ────────────────────────────────────────────
    entity_match = entity_match_chain.run(
        entity=entity,
        entity_type=entity_type,
        context=full_context,
        all_attrs=attributes,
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
            "Stage 1 (entity match) failed for %r: %s — falling back to full context.",
            entity.name, entity_match.error,
        )
        matched_context = full_context
        source_matches  = []   # no per-source match_status available on fallback
    else:
        n_match = len(entity_match.matching_indices)
        n_total = len(entity_match.source_matches)
        logger.info(
            "Stage 1 %r | %d/%d sources kept (match+no_signal)", entity.name, n_match, n_total,
        )
        if len(entity_match.matching_indices) == len(entity_match.source_matches):
            matched_context = full_context  # nothing dropped — reuse original string verbatim
        else:
            matched_context = filter_context(full_context, entity_match.matching_indices)
        source_matches  = entity_match.source_matches

    if not matched_context.strip():
        logger.warning("Stage 1 %r | all sources dropped.", entity.name)
        record.extraction = ExtractionResult(attributes={a.key: [] for a in target_attrs})
        record.error = "Entity matching dropped all retrieved sources."
        return record

    # ── Stage 2: Extraction + Normalisation ────────────────────────────────
    extraction = extraction_chain.run(
        entity=entity,
        target_attrs=target_attrs,
        all_attrs=attributes,
        context=matched_context,
        entity_type=entity_type,
        source_matches=source_matches,
        source_index=source_index,
        few_shot=get_few_shot_entity(entity_type),
        call_id=f"{entity.name}::t0::extraction",
        reuse_cached_prefix=(not entity_match.error and matched_context is full_context),
    )
    record.extraction               = extraction
    record.llm_input_tokens        += extraction.llm_input_tokens
    record.llm_cached_input_tokens += extraction.llm_cached_input_tokens
    record.llm_cache_write_tokens  += extraction.llm_cache_write_tokens
    record.llm_output_tokens       += extraction.llm_output_tokens
    record.llm_cost_usd            += extraction.llm_cost_usd

    if extraction.error:
        logger.error("Stage 2 (extraction) failed for %r: %s", entity.name, extraction.error)
        record.error = f"Extraction error: {extraction.error}"
        return record

    n_total = sum(len(v) for v in extraction.attributes.values())
    logger.info("Stage 2 (extraction) %r | %d candidates across %d attributes", entity.name, n_total, len(extraction.attributes))

    return record


# ---------------------------------------------------------------------------
# Output-Layer adapter
# ---------------------------------------------------------------------------

def candidates_by_entity(records: Dict[str, EntityRecord]) -> Dict[str, Dict[str, List[CandidateValue]]]:
    """
    Shapes P2 results into the plain Dict[entity_name, Dict[attr_key,
    List[CandidateValue]]] that output_layer.assembler.assemble() expects.
    Output Layer never imports from this module directly — this adapter
    is the one-way handoff.
    """
    return {
        name: (r.extraction.attributes if r.extraction else {})
        for name, r in records.items()
    }


def build_stage_calls(records: Dict[str, EntityRecord]) -> List[StageCall]:
    """
    Flatten P2's Dict[entity_name, EntityRecord] into the pipeline-agnostic
    List[StageCall] that output_layer.trace.build_run_trace() expects.

    P2 makes at most two calls per entity -- one entity_match call and one
    extraction call, both at turn_index=0 (no agent loop) and
    query_mode=None (P2 is always entity-level; the field only matters
    for P3, which mixes entity-level and cell-level queries per turn).

    A record with neither entity_match nor extraction set (retrieval
    failed before any LLM call) contributes no StageCall -- that failure
    is visible via this entity's retrieval metadata instead.
    """
    calls: List[StageCall] = []

    for entity_name, record in records.items():
        attr_keys = record.target_attr_keys

        if record.entity_match is not None:
            em = record.entity_match
            calls.append(StageCall(
                call_id=f"{entity_name}::t0::entity_match",
                stage="entity_match",
                entity_name=entity_name,
                attr_keys=attr_keys,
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
                    call_id=f"{entity_name}::t0::extraction",
                    stage="extraction",
                    entity_name=entity_name,
                    attr_keys=attr_keys,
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


def build_retrieval_meta(records: Dict[str, EntityRecord]) -> Dict[str, List[RetrievalCallMeta]]:
    """
    P2-specific adapter producing the uniform RetrievalCallMeta shape
    consumed by build_run_trace(). One call per entity (P2's single
    initial retrieval; no re-search).
    """
    retrieval: Dict[str, List[RetrievalCallMeta]] = {}
    for entity_name, record in records.items():
        retrieval[entity_name] = [RetrievalCallMeta(
            entity_name=entity_name,
            attr_key=None,  # P2's retrieval is entity-level, not per-attribute
            query=record.retrieval_query,
            cached=record.retrieval_cached,
            n_results=len(record.retrieval_sources),
            sources=record.retrieval_sources,
            retrieval_time_ms=record.retrieval_time_ms,
            turn_index=0,
            query_mode="entity_level",
        )]
    return retrieval


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def run_pipeline2_record_oriented(
    spec: TableSpec,
    retriever: ExaRetriever,
    *,
    retrieval_results: Optional[Dict[str, RetrievalResult]] = None,
    llm_provider: str = "openrouter",
    model: Optional[str] = None,
    match_threshold: float = DEFAULT_MATCH_THRESHOLD,
    top_k_context: int = 5,
    query_config: Optional[QueryConfig] = None,
    prompt_cache_key: Optional[str] = None,
) -> Dict[str, EntityRecord]:
    """Run Pipeline 2 (Record-Oriented) over all entities in the TableSpec.
    Returns per-entity records ending at extracted candidates; fusion runs
    separately in the Output Layer (see candidates_by_entity() for the
    handoff shape)."""
    chain_kwargs = dict(provider=llm_provider, model=model, prompt_cache_key=prompt_cache_key)
    entity_match_chain = EntityMatchChain(**chain_kwargs, match_threshold=match_threshold)
    extraction_chain   = ExtractionChain(**chain_kwargs)

    logger.info(
        "Pipeline 2 (Record-Oriented) start | provider=%s | model=%s | entities=%d | attributes=%d"
        " | match_threshold=%.2f",
        entity_match_chain.provider, entity_match_chain.model,
        spec.n_entities, spec.n_attributes, match_threshold,
    )

    if retrieval_results is None:
        cfg = query_config or QueryConfig()
        retrieval_results = retrieve_for_entities(spec, retriever, config=cfg)

    records: Dict[str, EntityRecord] = {}
    for entity in spec.entities:
        rr = retrieval_results.get(entity.name)
        if rr is None:
            records[entity.name] = EntityRecord(entity_name=entity.name)
            continue
        records[entity.name] = _process_entity(
            entity=entity,
            attributes=spec.attributes,
            retrieval_result=rr,
            entity_type=spec.entity_type,
            entity_match_chain=entity_match_chain,
            extraction_chain=extraction_chain,
            top_k_context=top_k_context,
        )

    total_candidates = sum(
        len(c)
        for r in records.values() if r.extraction
        for c in r.extraction.attributes.values()
    )
    total_in     = sum(r.llm_input_tokens        for r in records.values())
    total_cached = sum(r.llm_cached_input_tokens  for r in records.values())
    total_out    = sum(r.llm_output_tokens        for r in records.values())
    total_cost   = sum(r.llm_cost_usd             for r in records.values())
    total_write  = sum(r.llm_cache_write_tokens for r in records.values())

    logger.info(
        "Pipeline 2 (Record-Oriented) complete | provider=%s | total_candidates=%d"
        " | tokens in=%d (cached=%d, write=%d) out=%d | total_cost=$%.4f",
        entity_match_chain.provider, total_candidates, total_in, total_cached, total_write, total_out, total_cost,
    )

    return records