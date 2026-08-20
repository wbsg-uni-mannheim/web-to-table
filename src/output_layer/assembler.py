"""
assembler.py

Assembles pipeline EntityRecords + TableSpec prefilled values into a
single AssembledTable, applying type casting per attribute.

Works identically for Pipeline 1 and Pipeline 2 — both produce
Dict[entity_name, EntityRecord] with the same FusedCell structure.

Public functions
----------------
records_to_table(records, spec)       -> Dict[entity_name, Dict[attr_key, value]]
assemble(spec, records, pipeline=...) -> AssembledTable

Assembly order (per cell):
  1. Prefilled value from TableSpec (source = "input").
  2. Pipeline FusedCell (source = pipeline label).
  3. If neither exists → null AssembledCell.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional

from input_layer.models import TableSpec
from pipelines.p2_record_oriented.models import EntityRecord   # NOTE: was p2_record_oriented (P2-V1, removed)

from .caster import cast_value
from .models import AssembledCell, AssembledRow, AssembledTable

logger = logging.getLogger(__name__)


def records_to_table(
    records: Dict[str, EntityRecord],
    spec: TableSpec,
) -> Dict[str, Dict[str, Any]]:
    """
    Flatten EntityRecords into {entity_name: {attr_key: value}}.
    """
    table: Dict[str, Dict[str, Any]] = {}

    for entity in spec.entities:
        record = records.get(entity.name)
        row: Dict[str, Any] = {}

        for attr in spec.attributes:
            key = attr.key
            if entity.is_prefilled(key):
                cell = entity.get_cell(key)
                row[key] = cell.value if cell else None
            elif record and key in record.fused_cells:
                row[key] = record.fused_cells[key].value
            else:
                row[key] = None

        table[entity.name] = row

    return table


def assemble(
    spec: TableSpec,
    records: Dict[str, EntityRecord],
    *,
    pipeline: str = "",
) -> AssembledTable:
    """
    Merge TableSpec prefilled values and pipeline EntityRecords into an
    AssembledTable with type-cast cell values.
    """
    attribute_names = {a.key: a.name for a in spec.attributes}

    rows = []

    for entity in spec.entities:
        record = records.get(entity.name)
        assembled_cells: Dict[str, AssembledCell] = {}

        for attr in spec.attributes:
            key       = attr.key
            attr_type = attr.attr_type

            # --- Priority 1: prefilled from input ---
            if entity.is_prefilled(key):
                cell     = entity.get_cell(key)
                raw_val  = cell.value if cell else None
                cast_val, cast_err = cast_value(raw_val, attr_type, key)
                assembled_cells[key] = AssembledCell(
                    value=cast_val,
                    raw_value=raw_val,
                    source="input",
                    confidence=cell.confidence if cell else None,
                    cast_error=cast_err,
                )
                continue

            # --- Priority 2: pipeline FusedCell ---
            fused = record.fused_cells.get(key) if record else None

            if fused is not None:
                raw_val  = fused.value
                cast_val, cast_err = cast_value(raw_val, attr_type, key)

                if fused.is_null:
                    assembled_cells[key] = AssembledCell(
                        value=None,
                        raw_value=raw_val,
                        source=pipeline or "pipeline",
                        confidence=fused.confidence,
                        fusion_method=fused.resolver,       # was fused.fusion_method
                        rationale=fused.fusion_reason,      # was fused.rationale
                        null_reason=fused.fusion_reason,    # was fused.null_reason — same merged field
                        cast_error=cast_err,
                    )
                else:
                    assembled_cells[key] = AssembledCell(
                        value=cast_val,
                        raw_value=raw_val,
                        source=pipeline or "pipeline",
                        confidence=fused.confidence,
                        fusion_method=fused.resolver,        # was fused.fusion_method
                        rationale=fused.fusion_reason,       # was fused.rationale
                        winning_url=fused.winning_source_url,
                        null_reason=None,                    # non-null cell — nothing to explain away
                        cast_error=cast_err,
                    )
                continue

            # --- Priority 3: no value available ---
            logger.debug(
                "No value for (%r, %r) — assembling null cell.",
                entity.name, key,
            )
            assembled_cells[key] = AssembledCell(
                value=None,
                source="missing",
                null_reason="No pipeline result and not prefilled.",
            )

        rows.append(AssembledRow(entity_name=entity.name, cells=assembled_cells))

    table = AssembledTable(
        rows=rows,
        attribute_keys=[a.key for a in spec.attributes],
        attribute_names=attribute_names,
        pipeline=pipeline,
        entity_type=spec.entity_type,
        table_title=spec.table_title,
    )

    logger.info(
        "Assembly complete | pipeline=%r | shape=(%d, %d) | fill_rate=%.2f",
        pipeline, table.n_rows, table.n_cols, table.fill_rate(),
    )
    return table