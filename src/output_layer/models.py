"""
models.py

Output Layer data models.

AssembledCell   — one final cell in the assembled table, with optional provenance.
AssembledRow    — one entity row: dict of attr_key -> AssembledCell.
AssembledTable  — the complete output table, ready for serialization or PyDI fusion.

These are the only types that cross module boundaries in the output_layer.
The evaluation framework consumes AssembledTable via serializers.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# AssembledCell
# ---------------------------------------------------------------------------

class AssembledCell(BaseModel):
    """
    One final cell value with full provenance.

    value          — the cast, normalized cell value (None if null).
    raw_value      — the value as returned by the pipeline before casting.
    source         — "input" for prefilled cells, "pipeline1/2" for LLM-filled.
    confidence     — from the pipeline's FusedCell; None for prefilled.
    fusion_method  — majority_vote / recency_precision / recency; None for prefilled.
    rationale      — one-sentence LLM rationale; None for prefilled.
    winning_url    — winning source URL from the pipeline; None for prefilled/null.
    null_reason    — set when value is None.
    cast_error     — set if type casting failed; raw_value is used instead.
    """
    value: Any
    raw_value: Any                          = None
    source: str                             = "unknown"
    confidence: Optional[float]             = None
    fusion_method: Optional[str]            = None
    rationale: Optional[str]               = None
    winning_url: Optional[str]             = None
    null_reason: Optional[str]             = None
    cast_error: Optional[str]              = None

    @property
    def is_null(self) -> bool:
        return self.value is None


# ---------------------------------------------------------------------------
# AssembledRow
# ---------------------------------------------------------------------------

class AssembledRow(BaseModel):
    """All assembled cells for one entity."""
    entity_name: str
    cells: Dict[str, AssembledCell] = Field(default_factory=dict)

    def to_value_dict(self) -> Dict[str, Any]:
        """Flat {attr_key: value} dict for serialization / evaluation."""
        return {k: c.value for k, c in self.cells.items()}

    def to_provenance_dict(self) -> Dict[str, Any]:
        """Full provenance dict per attribute for the provenance output format."""
        return {k: c.model_dump() for k, c in self.cells.items()}


# ---------------------------------------------------------------------------
# AssembledTable
# ---------------------------------------------------------------------------

class AssembledTable(BaseModel):
    """
    The complete output table.

    rows            — ordered list of AssembledRows (entity order preserved).
    attribute_keys  — ordered list of attribute keys (column order preserved).
    attribute_names — display names matching attribute_keys.
    pipeline        — "p1_value_oriented" or "p2_record_oriented".
    entity_type     — from TableSpec (city, product, athlete…).
    table_title     — from TableSpec.
    """
    rows: List[AssembledRow]
    attribute_keys: List[str]
    attribute_names: Dict[str, str]     # key -> display name
    pipeline: str = ""
    entity_type: str = ""
    table_title: str = ""

    # ------------------------------------------------------------------
    # Convenience accessors
    # ------------------------------------------------------------------

    @property
    def entity_names(self) -> List[str]:
        return [r.entity_name for r in self.rows]

    @property
    def n_rows(self) -> int:
        return len(self.rows)

    @property
    def n_cols(self) -> int:
        return len(self.attribute_keys)

    def get_row(self, entity_name: str) -> Optional[AssembledRow]:
        for row in self.rows:
            if row.entity_name == entity_name:
                return row
        return None

    def fill_rate(self) -> float:
        total = self.n_rows * self.n_cols
        if total == 0:
            return 0.0
        filled = sum(
            1
            for row in self.rows
            for key in self.attribute_keys
            if not row.cells.get(key, AssembledCell(value=None)).is_null
        )
        return filled / total
