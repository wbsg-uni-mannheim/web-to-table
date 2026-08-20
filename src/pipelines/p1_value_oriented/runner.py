"""
runner.py

Pipeline 1 (Value-Oriented) orchestrator.

Same overall shape as p2_v2/runner.py (retrieve -> stage(s) -> assemble
per-entity records), but the unit of work is a (entity, attribute) CELL
rather than an entity:

    P2-V2: for each entity      -> retrieve once, run entity_match once,
                                    run extraction once for ALL target
                                    attributes, fuse per attribute.
    P1:    for each (entity, attribute) cell -> retrieve once for that
                                    cell, run the combined entity-check +
                                    extraction call once, fuse once.

Per-cell CellRecords are grouped back into one EntityRecord per entity
(models.EntityRecord) purely so the Output Layer can consume P1 results
the same way it consumes P2's — assemble()/write_all() only look at
entity_name + fused_cells.
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional, Tuple

from input_layer.models import AttributeSchema, Entity, TableSpec
from web_retrieval.retriever import ExaRetriever, RetrievalResult
from web_retrieval.web_retrieval import format_context_for_prompt, retrieve_for_cells
from web_retrieval.query_builder import QueryConfig

from .extraction import CellExtractionChain
from .fusion import FusionRunner, resolve_cell
from .helpers import resolver_name_for
from .models import CellRecord, EntityRecord, FusedCell

logger = logging.getLogger(__name__)

DEFAULT_CONFIDENCE_THRESHOLD = 0.5

CellKey = Tuple[str, str]  # (entity_name, attr_key)


def _cell_key(entity_name: str, attr_key: str) -> CellKey:
    return (entity_name, attr_key)


# ---------------------------------------------------------------------------
# Null-fill helper
# ---------------------------------------------------------------------------

def _null_cell_on_retrieval_error(
    entity: Entity,
    attr: AttributeSchema,
    retrieval_result: RetrievalResult,
    error_msg: str,
) -> CellRecord:
    record = CellRecord(
        entity_name=entity.name,
        attr_key=attr.key,
        retrieval_query=retrieval_result.query,
        retrieval_cached=retrieval_result.cached,
        retrieval_time_ms=retrieval_result.retrieval_time_ms,
        error=error_msg,
    )
    record.fused_cell = FusedCell.null(
        attr_key=attr.key,
        resolver=resolver_name_for(attr),
        fusion_reason="Retrieval error",
    )
    return record


# ---------------------------------------------------------------------------
# Per-cell processing
# ---------------------------------------------------------------------------

def _process_cell(
    entity: Entity,
    attr: AttributeSchema,
    all_attrs: List[AttributeSchema],
    retrieval_result: RetrievalResult,
    entity_type: str,
    extraction_chain: CellExtractionChain,
    fusion_runner: FusionRunner,
    top_k_context: int,
) -> CellRecord:
    """Run the single extraction stage + fusion for one (entity, attribute) cell."""

    # ── Retrieval error gate ────────────────────────────────────────────────
    if retrieval_result.error:
        logger.warning(
            "Retrieval error for %r/%s: %s", entity.name, attr.key, retrieval_result.error,
        )
        return _null_cell_on_retrieval_error(
            entity, attr, retrieval_result, f"Retrieval error: {retrieval_result.error}",
        )

    record = CellRecord(
        entity_name=entity.name,
        attr_key=attr.key,
        retrieval_query=retrieval_result.query,
        retrieval_cached=retrieval_result.cached,
        retrieval_time_ms=retrieval_result.retrieval_time_ms,
    )

    full_context = format_context_for_prompt(retrieval_result, top_k=top_k_context)
    record.retrieval_context = full_context

    # ── Stage: combined entity-check + extraction ──────────────────────────
    extraction = extraction_chain.run(
        entity=entity,
        attr=attr,
        all_attrs=all_attrs,
        context=full_context,
        entity_type=entity_type,
    )
    record.extraction        = extraction
    record.prompt            = extraction.prompt
    record.llm_input_tokens  += extraction.llm_input_tokens
    record.llm_output_tokens += extraction.llm_output_tokens
    record.llm_cost_usd      += extraction.llm_cost_usd

    if extraction.error:
        logger.error("Extraction failed for %r/%s: %s", entity.name, attr.key, extraction.error)
        record.error = f"Extraction error: {extraction.error}"
        record.fused_cell = FusedCell.null(
            attr_key=attr.key,
            resolver=resolver_name_for(attr),
            fusion_reason=record.error,
        )
        return record

    # ── Stage: fusion (drops conflict candidates, then PyDI/local resolve) ─
    record.fused_cell = resolve_cell(
        fusion_runner,
        entity_name=entity.name,
        attr=attr,
        candidates=extraction.candidates,
    )

    logger.info(
        "Cell %r/%s | filled=%s | resolver=%s",
        entity.name, attr.key,
        not record.fused_cell.is_null, record.fused_cell.resolver,
    )

    return record


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def run_pipeline1(
    spec: TableSpec,
    retriever: ExaRetriever,
    *,
    retrieval_results: Optional[Dict[CellKey, RetrievalResult]] = None,
    llm_provider: str = "openrouter",
    model: Optional[str] = None,
    confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
    top_k_context: int = 5,
    query_config: Optional[QueryConfig] = None,
) -> Dict[str, EntityRecord]:
    """
    Run Pipeline 1 over every missing cell in the TableSpec.

    ASSUMPTION (flagged, verify against your Web Retrieval Module, same
    caveat as p2_v2/runner.py's _build_published_dates note): this assumes
    web_retrieval.web_retrieval.retrieve_for_cells returns a mapping keyed
    by (entity.name, attr.key) tuples, mirroring how retrieve_for_entities
    is keyed by entity.name alone. If your actual implementation keys
    cells differently (e.g. a composed string "entity::attr"), adjust
    _cell_key()/the lookup below — it's the only place that assumption is
    used.

    Returns one EntityRecord per entity (Output-Layer-compatible shape),
    each carrying the per-cell CellRecords under `.cells` and the
    flattened `.fused_cells` used by assemble()/write_all().
    """
    extraction_chain = CellExtractionChain(provider=llm_provider, model=model)
    fusion_runner     = FusionRunner(confidence_threshold=confidence_threshold)

    logger.info(
        "Pipeline 1 start | provider=%s | model=%s | entities=%d | attributes=%d"
        " | confidence_threshold=%.2f",
        extraction_chain.provider, extraction_chain.model,
        spec.n_entities, spec.n_attributes, confidence_threshold,
    )

    if retrieval_results is None:
        cfg = query_config or QueryConfig()
        retrieval_results = retrieve_for_cells(spec, retriever, config=cfg)

    entity_records: Dict[str, EntityRecord] = {
        entity.name: EntityRecord(entity_name=entity.name) for entity in spec.entities
    }

    for entity in spec.entities:
        target_attrs = [a for a in spec.attributes if not entity.is_prefilled(a.key)]
        if not target_attrs:
            logger.info("All attributes prefilled for %r — skipping.", entity.name)
            continue

        for attr in target_attrs:
            key = _cell_key(entity.name, attr.key)
            retrieval_result = retrieval_results.get(key)
            if retrieval_result is None:
                logger.warning(
                    "No retrieval result found for cell %r/%s — treating as retrieval error.",
                    entity.name, attr.key,
                )
                cell = _null_cell_on_retrieval_error(
                    entity, attr,
                    RetrievalResult(query="", results=[], cached=False, retrieval_time_ms=0.0,
                                     error="No retrieval result available for this cell."),
                    "No retrieval result available for this cell.",
                )
            else:
                cell = _process_cell(
                    entity=entity,
                    attr=attr,
                    all_attrs=spec.attributes,
                    retrieval_result=retrieval_result,
                    entity_type=spec.entity_type,
                    extraction_chain=extraction_chain,
                    fusion_runner=fusion_runner,
                    top_k_context=top_k_context,
                )

            rec = entity_records[entity.name]
            rec.cells[attr.key]       = cell
            rec.fused_cells[attr.key] = cell.fused_cell
            rec.llm_input_tokens     += cell.llm_input_tokens
            rec.llm_output_tokens    += cell.llm_output_tokens
            rec.llm_cost_usd         += cell.llm_cost_usd
            if cell.error and not rec.error:
                # Keep the first cell-level error visible at the entity level
                # without masking that other cells for this entity may have
                # succeeded independently.
                rec.error = f"{attr.key}: {cell.error}"

    total_filled = sum(
        sum(1 for c in r.fused_cells.values() if c is not None and not c.is_null)
        for r in entity_records.values()
    )
    total_cells = sum(len(r.fused_cells) for r in entity_records.values())
    total_in    = sum(r.llm_input_tokens  for r in entity_records.values())
    total_out   = sum(r.llm_output_tokens for r in entity_records.values())
    total_cost  = sum(r.llm_cost_usd      for r in entity_records.values())

    logger.info(
        "Pipeline 1 complete | provider=%s | filled=%d/%d"
        " | tokens in=%d out=%d | total_cost=$%.4f",
        extraction_chain.provider,
        total_filled, total_cells,
        total_in, total_out, total_cost,
    )

    return entity_records
