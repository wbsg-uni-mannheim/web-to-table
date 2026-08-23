"""
assembler.py

Assembles per-entity candidate lists + TableSpec prefilled values into a
single AssembledTable, running fusion internally and applying type casting
per attribute.

Decoupled from any pipeline's Record model: callers pass a plain
Dict[entity_name, Dict[attr_key, List[CandidateValue]]] rather than a
pipeline-specific EntityRecord. Each pipeline runner (P1/P2/P3) is
responsible for shaping its own results into this form before calling
assemble() — Output Layer never imports from a pipeline module, and
CandidateValue itself comes from shared/candidate.py, not from any
pipeline.

Assembly order (per cell):
  1. Prefilled value from TableSpec (source = "input").
  2. Fused candidates for that (entity, attribute) — fusion runs here.
  3. If neither exists -> null AssembledCell.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

from input_layer.models import TableSpec
from core.models import CandidateValue

from .caster import cast_value
from .fusion import DEFAULT_CONFIDENCE_THRESHOLD, FusionRunner
from .models import AssembledCell, AssembledRow, AssembledTable

logger = logging.getLogger(__name__)

# Candidates keyed by entity name -> attr key -> list of candidates.
CandidatesByEntity = Dict[str, Dict[str, List[CandidateValue]]]


def to_value_table(
    spec: TableSpec,
    candidates_by_entity: CandidatesByEntity,
    *,
    fusion_runner: Optional[FusionRunner] = None,
) -> Dict[str, Dict[str, Any]]:
    """Flatten prefilled + fused values into {entity_name: {attr_key: value}}."""
    return {
        row.entity_name: row.to_value_dict()
        for row in assemble(spec, candidates_by_entity, fusion_runner=fusion_runner).rows
    }


def assemble(
    spec: TableSpec,
    candidates_by_entity: CandidatesByEntity,
    *,
    pipeline: str = "",
    confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
    fusion_runner: Optional[FusionRunner] = None,
) -> AssembledTable:
    """
    Merge TableSpec prefilled values and per-entity candidate lists into an
    AssembledTable with type-cast, fused cell values.
    """
    runner = fusion_runner or FusionRunner(confidence_threshold=confidence_threshold)
    attribute_names = {a.key: a.name for a in spec.attributes}
    rows = []

    for entity in spec.entities:
        entity_candidates = candidates_by_entity.get(entity.name, {})
        target_attrs = [a for a in spec.attributes if not entity.is_prefilled(a.key)]

        fused_cells = (
            runner.run(entity_name=entity.name, schemas=target_attrs, candidates=entity_candidates)
            if target_attrs else {}
        )

        assembled_cells: Dict[str, AssembledCell] = {}

        for attr in spec.attributes:
            key, attr_type = attr.key, attr.attr_type

            # --- Priority 1: prefilled from input ---
            if entity.is_prefilled(key):
                cell    = entity.get_cell(key)
                raw_val = cell.value if cell else None
                cast_val, cast_err = cast_value(raw_val, attr_type, key)
                assembled_cells[key] = AssembledCell(
                    value=cast_val, raw_value=raw_val, source="input",
                    confidence=cell.confidence if cell else None, cast_error=cast_err,
                )
                continue

            # --- Priority 2: fused candidates ---
            fused = fused_cells.get(key)
            if fused is not None:
                raw_val = fused.value
                cast_val, cast_err = cast_value(raw_val, attr_type, key)
                assembled_cells[key] = AssembledCell(
                    value=None if fused.is_null else cast_val,
                    raw_value=raw_val,
                    source=pipeline or "pipeline",
                    confidence=fused.confidence,
                    fusion_method=fused.resolver,
                    rationale=fused.fusion_reason,
                    winning_url=None if fused.is_null else fused.winning_source_url,
                    null_reason=fused.fusion_reason if fused.is_null else None,
                    cast_error=cast_err,
                )
                continue

            # --- Priority 3: no value available ---
            logger.debug("No value for (%r, %r) — assembling null cell.", entity.name, key)
            assembled_cells[key] = AssembledCell(
                value=None, source="missing", null_reason="No pipeline result and not prefilled.",
            )

        rows.append(AssembledRow(entity_name=entity.name, cells=assembled_cells))

    table = AssembledTable(
        rows=rows, attribute_keys=[a.key for a in spec.attributes],
        attribute_names=attribute_names, pipeline=pipeline,
        entity_type=spec.entity_type, table_title=spec.table_title,
    )

    logger.info(
        "Assembly complete | pipeline=%r | shape=(%d, %d) | fill_rate=%.2f",
        pipeline, table.n_rows, table.n_cols, table.fill_rate(),
    )
    return table