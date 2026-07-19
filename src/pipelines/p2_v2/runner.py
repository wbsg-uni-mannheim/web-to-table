"""
runner.py

Pipeline 2 V2 orchestrator.
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional

from input_layer.models import AttributeSchema, AttributeType, Entity, TableSpec
from web_retrieval.retriever import ExaRetriever, RetrievalResult
from web_retrieval.web_retrieval import format_context_for_prompt, retrieve_for_entities
from web_retrieval.query_builder import QueryConfig

from .models import EntityRecord, FusedCell
from .entity_match import EntityMatchChain, DEFAULT_MATCH_THRESHOLD, filter_context
from .extraction   import ExtractionChain
from .fusion       import FusionRunner
from .helpers      import resolver_name_for

logger = logging.getLogger(__name__)

DEFAULT_CONFIDENCE_THRESHOLD = 0.5


# ---------------------------------------------------------------------------
# Null-fill helpers
# ---------------------------------------------------------------------------

def _null_record_on_retrieval_error(
    entity: Entity,
    attributes: List[AttributeSchema],
    retrieval_result: RetrievalResult,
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
            resolver=resolver_name_for(attr),
            fusion_reason="Retrieval error",
        )
    return record


def _null_record_on_stage_error(
    record: EntityRecord,
    target_attrs: List[AttributeSchema],
    error_msg: str,
) -> EntityRecord:
    record.error = error_msg
    for attr in target_attrs:
        if attr.key not in record.fused_cells:
            record.fused_cells[attr.key] = FusedCell.null(
                attr_key=attr.key,
                resolver=resolver_name_for(attr),
                fusion_reason=error_msg,
            )
    return record


# ---------------------------------------------------------------------------
# Published-date lookup
#
# NOTE: currently unused downstream — extraction.py and fusion.py don't yet
# consume per-source published_date (only the LLM's extracted in-text
# `timestamp` is used). Kept here since retrieval already provides it and
# it's cheap to compute; wire it into extraction.py's prompt/schema and
# CandidateValue if/when most_recent-style resolvers need real publish dates
# rather than extracted text timestamps.
#
# ASSUMPTION (flagged, verify against your Web Retrieval Module): source
# ordering in retrieval_result.results matches [Source N] numbering from
# format_context_for_prompt. Check this invariant before trusting it in eval.
# ---------------------------------------------------------------------------

def _build_published_dates(retrieval_result: RetrievalResult) -> Dict[int, Optional[str]]:
    return {
        i + 1: getattr(r, "published_date", None)
        for i, r in enumerate(retrieval_result.results)
    }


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
    fusion_runner: FusionRunner,
    confidence_threshold: float,
    top_k_context: int,
) -> EntityRecord:
    """Run all three stages for a single entity."""

    record = EntityRecord(
        entity_name=entity.name,
        retrieval_query=retrieval_result.query,
        retrieval_cached=retrieval_result.cached,
        retrieval_time_ms=retrieval_result.retrieval_time_ms,
    )

    # ── Retrieval error gate ────────────────────────────────────────────────
    if retrieval_result.error:
        logger.warning("Retrieval error for %r: %s", entity.name, retrieval_result.error)
        return _null_record_on_retrieval_error(
            entity, attributes, retrieval_result,
            f"Retrieval error: {retrieval_result.error}",
        )

    full_context = format_context_for_prompt(retrieval_result, top_k=top_k_context)
    record.retrieval_context = full_context
    published_dates = _build_published_dates(retrieval_result)  # noqa: F841 — see note above, not yet consumed

    target_attrs = [a for a in attributes if not entity.is_prefilled(a.key)]
    if not target_attrs:
        logger.info("All attributes prefilled for %r — skipping all stages.", entity.name)
        return record

    # ── Stage 1: Entity Matching ────────────────────────────────────────────
    # entity_match_chain builds its own prefilled block internally from
    # all_attrs (full prefilled values, including numerical — see
    # entity_match.py); no separate prefilled_context needed here anymore.
    entity_match = entity_match_chain.run(
        entity=entity,
        entity_type=entity_type,
        context=full_context,
        all_attrs=attributes,
    )
    record.entity_match      = entity_match
    record.llm_input_tokens  += entity_match.llm_input_tokens
    record.llm_output_tokens += entity_match.llm_output_tokens
    record.llm_cost_usd      += entity_match.llm_cost_usd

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
        matched_context = filter_context(full_context, entity_match.matching_indices)
        source_matches  = entity_match.source_matches

    if not matched_context.strip():
        logger.warning(
            "Stage 1 %r | all sources dropped — nulling all attributes.", entity.name,
        )
        return _null_record_on_stage_error(
            record, target_attrs,
            "Entity matching dropped all retrieved sources.",
        )

    # ── Stage 2: Extraction + Normalisation ────────────────────────────────
    extraction = extraction_chain.run(
        entity=entity,
        target_attrs=target_attrs,
        all_attrs=attributes,
        context=matched_context,
        entity_type=entity_type,
        source_matches=source_matches,
    )
    record.extraction        = extraction
    record.prompt            = extraction.prompt
    record.llm_input_tokens  += extraction.llm_input_tokens
    record.llm_output_tokens += extraction.llm_output_tokens
    record.llm_cost_usd      += extraction.llm_cost_usd

    if extraction.error:
        logger.error("Stage 2 (extraction) failed for %r: %s", entity.name, extraction.error)
        return _null_record_on_stage_error(
            record, target_attrs, f"Extraction error: {extraction.error}"
        )

    # ── Stage 3: Fusion (PyDI-backed) ──────────────────────────────────────
    fused_cells = fusion_runner.run(
        entity_name=entity.name,
        schemas=target_attrs,
        candidates=extraction.attributes,
    )
    record.fused_cells = fused_cells

    n_filled = sum(1 for c in fused_cells.values() if not c.is_null)
    logger.info(
        "Stage 3 (fusion) %r | %d/%d cells filled",
        entity.name, n_filled, len(fused_cells),
    )

    return record


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def run_pipeline2_v2(
    spec: TableSpec,
    retriever: ExaRetriever,
    *,
    retrieval_results: Optional[Dict[str, RetrievalResult]] = None,
    llm_provider: str = "openrouter",
    model: Optional[str] = None,
    confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
    match_threshold: float = DEFAULT_MATCH_THRESHOLD,
    top_k_context: int = 5,
    query_config: Optional[QueryConfig] = None,
) -> Dict[str, EntityRecord]:
    """Run Pipeline 2 V2 over all entities in the TableSpec."""
    chain_kwargs = dict(provider=llm_provider, model=model)
    entity_match_chain = EntityMatchChain(**chain_kwargs, match_threshold=match_threshold)
    extraction_chain   = ExtractionChain(**chain_kwargs)
    fusion_runner      = FusionRunner(confidence_threshold=confidence_threshold)

    logger.info(
        "Pipeline 2 V2 start | provider=%s | model=%s | entities=%d | attributes=%d"
        " | confidence_threshold=%.2f | match_threshold=%.2f",
        entity_match_chain.provider, entity_match_chain.model,
        spec.n_entities, spec.n_attributes,
        confidence_threshold, match_threshold,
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
            entity_match_chain=entity_match_chain,
            extraction_chain=extraction_chain,
            fusion_runner=fusion_runner,
            confidence_threshold=confidence_threshold,
            top_k_context=top_k_context,
        )

    total_filled = sum(
        sum(1 for c in r.fused_cells.values() if not c.is_null)
        for r in records.values()
    )
    total_cells  = sum(len(r.fused_cells) for r in records.values())
    total_in     = sum(r.llm_input_tokens  for r in records.values())
    total_out    = sum(r.llm_output_tokens for r in records.values())
    total_cost   = sum(r.llm_cost_usd      for r in records.values())

    logger.info(
        "Pipeline 2 V2 complete | provider=%s | filled=%d/%d"
        " | tokens in=%d out=%d | total_cost=$%.4f",
        entity_match_chain.provider,
        total_filled, total_cells,
        total_in, total_out, total_cost,
    )

    return records