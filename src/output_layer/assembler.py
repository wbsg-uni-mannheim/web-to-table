"""
assembler.py

Assembles per-entity candidate lists + TableSpec prefilled values into a
single AssembledTable, running fusion internally and applying type casting
per attribute.

Decoupled from any pipeline's Record model: callers pass a plain
Dict[entity_name, Dict[attr_key, List[CandidateValue]]] rather than a
pipeline-specific EntityRecord. Each pipeline runner (P1/P2/P3) is
responsible for shaping its own results into this form before calling
assemble() -- Output Layer never imports from a pipeline module, and
CandidateValue itself comes from core/models.py, not from any
pipeline.

Assembly order (per cell):
  1. Prefilled value from TableSpec (source = "input").
  2. Fused candidates for that (entity, attribute) -- fusion runs here.
  3. If neither exists -> null AssembledCell.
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
    """Flatten prefilled + fused values into {entity_name: {attr_key: value}}.

    Thin convenience wrapper around assemble() for callers that only need
    final values and don't care about provenance (source, resolver,
    rationale, null_reason, etc.) carried on each AssembledCell.
    """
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
    """
    Merge TableSpec prefilled values and per-entity candidate lists into an
    AssembledTable with type-cast, fused cell values.

    Parameters
    ----------
    spec
        The TableSpec defining entities, attributes, and any prefilled
        (Type II input) values.
    candidates_by_entity
        Pipeline-produced candidates, keyed by entity name then attribute
        key. Only attributes not already prefilled are looked up here
        (see entity.is_prefilled()) -- a pipeline's candidates for an
        already-prefilled cell are never consulted, since prefilled input
        always wins per the assembly-order contract above.
    pipeline
        Label stamped onto AssembledCell.source / AssembledTable.pipeline
        for cells resolved via fusion (e.g. "p1_value_oriented"). Ignored
        for prefilled cells, which are always source="input".
    fusion_runner
        Optional FusionRunner to reuse across calls (it caches PyDI
        strategy/engine objects per attribute-set); a fresh one is
        constructed if omitted. FusionRunner takes no configuration
        arguments -- see fusion.py's module docstring for why confidence
        thresholding was removed.

    Returns
    -------
    AssembledTable
        One AssembledRow per entity, one AssembledCell per attribute per
        row, with fusion already applied and values cast to their
        schema's attr_type.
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

            # --- Priority 3: fusion contract violation (should be unreachable) ---
            # FusionRunner.run() is given exactly `target_attrs` as schemas and is
            # contracted to return one FusedCell per schema (including an explicit
            # null cell for zero-candidate attributes -- see fusion.py's "0
            # candidates -> null" rule). Reaching here means fusion silently
            # dropped an attribute it was asked to resolve, not that the pipeline
            # legitimately produced no result for it.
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