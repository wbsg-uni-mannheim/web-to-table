"""
Assembly: merges prefilled values and fused candidates into one
AssembledTable.

Per cell, in order:
1. Prefilled cell (confirmed absences included): taken from the input,
   source "input".
2. Otherwise the fused value, with its resolver, rationale and winning
   URL, or the reason it is empty.
3. A missing fusion result (a software defect) gets the null reason
   "fusion_contract_violation" and source "missing".

All values are cast to the attribute type, and a failed cast keeps the
raw value with cast_error set.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

from input_layer.models import TableSpec
from core.models import CandidateValue

from .caster import cast_value
from .fusion import FusionRunner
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
    """Return {entity_name: {attr_key: value}}: assemble() without the
    per-cell provenance."""
    return {
        row.entity_name: row.to_value_dict()
        for row in assemble(spec, candidates_by_entity, fusion_runner=fusion_runner).rows
    }


def assemble(
    spec: TableSpec,
    candidates_by_entity: CandidatesByEntity,
    *,
    pipeline: str = "",
    fusion_runner: Optional[FusionRunner] = None,
) -> AssembledTable:
    """Fuse, cast and assemble the table.

    Args:
        spec: The TableSpec with entities, attributes and prefilled values.
        candidates_by_entity: {entity_name: {attr_key: candidates}} from a
            pipeline. Candidates for prefilled cells are ignored.
        pipeline: Label recorded as the source of fused cells (e.g.
            "p1_value_oriented"). "pipeline" if empty.
        fusion_runner: A FusionRunner to reuse. A new one if None.

    Returns:
        One row per entity and one cell per attribute, values cast to the
        attribute type.
    """
    runner = fusion_runner or FusionRunner()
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
                    cast_error=cast_err,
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
                    fusion_method=fused.resolver,
                    rationale=fused.fusion_reason,
                    winning_url=None if fused.is_null else fused.winning_source_url,
                    null_reason=fused.fusion_reason if fused.is_null else None,
                    cast_error=cast_err,
                )
                continue

            # --- Priority 3: no fused cell (should be unreachable) ---
            # FusionRunner.run() returns one cell per requested attribute, so
            # this indicates a software defect. It gets its own null reason, so
            # that a defect is not counted as missing evidence.
            logger.error(
                "FusionRunner returned no cell for (%r, %r) despite it being in "
                "target_attrs -- this indicates a bug in FusionRunner.run(), not a "
                "missing pipeline result.",
                entity.name, key,
            )
            assembled_cells[key] = AssembledCell(
                value=None, source="missing",
                null_reason="fusion_contract_violation: FusionRunner returned no cell for a requested attribute.",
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