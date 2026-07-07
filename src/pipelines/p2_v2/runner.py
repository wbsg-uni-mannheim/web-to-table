"""
runner.py

Pipeline 2 V2 orchestrator.

Public surface (mirrors P2-V1 runner.py):
    run_pipeline2_v2(spec, retriever, ...)  ->  Dict[entity_name, EntityRecord]

Three-stage flow per entity:
    1. EntityMatchChain — LLM: label each source as match/non-match for the target entity
                          → filter_context() produces a cleaned context string
    2. ExtractionChain  — LLM: extract + normalise candidates from matched sources only
    3. FusionRunner     — deterministic: resolve candidates into one value per attribute

Stage ordering rationale:
    Entity matching runs first so extraction only ever sees sources about the right entity.
    This eliminates the need to instruct the extraction LLM to "ignore irrelevant sources"
    and avoids wasting tokens on wrong-entity pages. Empty candidates after extraction
    mean a retrieval coverage gap (those pages didn't mention the attribute), not an
    entity disambiguation failure — the two failure modes are now cleanly separated.
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional

from input_layer.models import AttributeSchema, AttributeType, Entity, TableSpec
from web_retrieval.retriever import TavilyRetriever, RetrievalResult
from web_retrieval.web_retrieval import format_context_for_prompt, retrieve_for_entities
from web_retrieval.query_builder import QueryConfig

from .models import EntityRecord, FusedCell
from .entity_match import EntityMatchChain, DEFAULT_MATCH_THRESHOLD, filter_context
from .extraction   import ExtractionChain
from .fusion       import FusionRunner, fusion_method

logger = logging.getLogger(__name__)

DEFAULT_CONFIDENCE_THRESHOLD = 0.5


# ---------------------------------------------------------------------------
# Null-fill helpers (mirrors P2-V1 runner.py)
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
            fusion_method=fusion_method(attr.attr_type),
            reason="Retrieval error",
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
                fusion_method=fusion_method(attr.attr_type),
                reason=error_msg,
            )
    return record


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

    target_attrs = [a for a in attributes if not entity.is_prefilled(a.key)]
    if not target_attrs:
        logger.info("All attributes prefilled for %r — skipping all stages.", entity.name)
        return record

    # ── Stage 1: Entity Matching ────────────────────────────────────────────
    # Categorical/temporal prefilled values only — they help identify the right
    # entity. Numerical prefills (e.g. population) are excluded: a number alone
    # doesn't tell us which Berlin we mean and may appear in both.
    prefilled_context = {
        k: str(v.value)
        for k, v in entity.prefilled_values.items()
        if not v.is_missing()
        and any(
            a.key == k and a.attr_type in {AttributeType.CATEGORICAL, AttributeType.TEMPORAL}
            for a in attributes
        )
    }

    entity_match = entity_match_chain.run(
        entity=entity,
        entity_type=entity_type,
        context=full_context,
        prefilled_values=prefilled_context,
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
        matched_context = full_context   # fall back: treat all sources as matching
    else:
        n_match = len(entity_match.matching_indices)
        n_total = len(entity_match.source_matches)
        logger.info(
            "Stage 1 %r | %d/%d sources matched", entity.name, n_match, n_total,
        )
        matched_context = filter_context(full_context, entity_match.matching_indices)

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
        context=matched_context,    # clean: only entity-matched sources
        entity_type=entity_type,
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

    # ── Stage 3: Fusion (deterministic) ────────────────────────────────────
    fused_cells = fusion_runner.run(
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
    retriever: TavilyRetriever,
    *,
    retrieval_results: Optional[Dict[str, RetrievalResult]] = None,
    llm_provider: str = "openrouter",
    model: Optional[str] = None,
    confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
    match_threshold: float = DEFAULT_MATCH_THRESHOLD,
    top_k_context: int = 5,
    query_config: Optional[QueryConfig] = None,
) -> Dict[str, EntityRecord]:
    """
    Run Pipeline 2 V2 over all entities in the TableSpec.

    Parameters
    ----------
    spec : TableSpec
        Normalised TableSpec from the input layer.
    retriever : TavilyRetriever
        Configured Tavily retriever (shared with P2-V1 and P1).
    retrieval_results : optional
        Pre-computed retrieval results. If None, retrieval runs here.
    llm_provider : str
        "openrouter" (default) | "openai" | "anthropic"
    model : str | None
        Override the provider's default model.
    confidence_threshold : float
        Fusion cells below this are set to null (default 0.5).
    match_threshold : float
        Entity match sources below this confidence are dropped (default 0.6).
    top_k_context : int
        Number of retrieved documents included in prompts (default 5).
    query_config : QueryConfig | None
        Optional query construction config.

    Returns
    -------
    Dict mapping entity_name -> EntityRecord.
    """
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
