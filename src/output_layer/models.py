"""
Data models of the Output Layer.

FusedCell       fusion result for one (entity, attribute) cell.
AssembledCell   one cell of the final table, with provenance.
AssembledRow    the cells of one entity.
AssembledTable  the final table.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field

from core.models import CandidateValue, MatchStatus  # re-exported

__all__ = [
    "CandidateValue", "MatchStatus",
    "FusedCell", "AssembledCell", "AssembledRow", "AssembledTable",
]


# ---------------------------------------------------------------------------
# FusedCell — output of fusion.py
# ---------------------------------------------------------------------------

class FusedCell(BaseModel):
    """Fusion result for one cell: the value (None if empty), the resolver
    used, the reason, the winning URL and the candidates considered."""
    attr_key:            str
    value:               Any
    resolver:            str
    fusion_reason:       str = ""
    winning_source_url:  Optional[str] = None
    candidates:          List[CandidateValue] = Field(default_factory=list)

    @property
    def is_null(self) -> bool:
        """True if the cell has no value."""
        return self.value is None

    @classmethod
    def null(cls, *, attr_key: str, resolver: str, fusion_reason: str) -> "FusedCell":
        """Build an empty cell with the given reason."""
        return cls(attr_key=attr_key, value=None, resolver=resolver, fusion_reason=fusion_reason)


# ---------------------------------------------------------------------------
# AssembledCell
# ---------------------------------------------------------------------------

class AssembledCell(BaseModel):
    """One cell of the final table, with provenance.

    value          the cast value (None if empty).
    raw_value      the value before casting.
    source         "input" for prefilled cells, the pipeline label for
                   fused cells, "missing" for a missing fusion result.
    fusion_method  resolver used, e.g. "voting" or
                   "voting+reputation_fallback". None for prefilled cells.
    rationale      fusion reason. None for prefilled cells.
    winning_url    URL of the winning source. None if prefilled, empty or
                   computed (median, average).
    null_reason    why a fused cell is empty, e.g. "not_in_sources".
    cast_error     set if casting failed. value then holds the raw value.
    """
    value: Any
    raw_value: Any               = None
    source: str                  = "unknown"
    fusion_method: Optional[str] = None
    rationale: Optional[str]     = None
    winning_url: Optional[str]   = None
    null_reason: Optional[str]   = None
    cast_error: Optional[str]    = None

    @property
    def is_null(self) -> bool:
        """True if the cell has no value."""
        return self.value is None


# ---------------------------------------------------------------------------
# AssembledRow
# ---------------------------------------------------------------------------

class AssembledRow(BaseModel):
    """All assembled cells for one entity."""
    entity_name: str
    cells: Dict[str, AssembledCell] = Field(default_factory=dict)

    def to_value_dict(self) -> Dict[str, Any]:
        """Return {attr_key: value}."""
        return {k: c.value for k, c in self.cells.items()}


# ---------------------------------------------------------------------------
# AssembledTable
# ---------------------------------------------------------------------------

class AssembledTable(BaseModel):
    """The final table.

    rows            one row per entity, in input order.
    attribute_keys  attribute keys, in schema order.
    attribute_names {key: display name}.
    pipeline        e.g. "p1_value_oriented".
    entity_type     from the TableSpec.
    table_title     from the TableSpec.
    """
    rows: List[AssembledRow]
    attribute_keys: List[str]
    attribute_names: Dict[str, str]
    pipeline: str = ""
    entity_type: str = ""
    table_title: str = ""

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
        """Return the row of an entity, or None."""
        for row in self.rows:
            if row.entity_name == entity_name:
                return row
        return None

    def fill_rate(self) -> float:
        """Share of non-empty cells in the whole table, prefilled cells
        included. 0.0 for an empty table."""
        total = self.n_rows * self.n_cols
        if total == 0:
            return 0.0
        filled = sum(
            1
            for row in self.rows
            for key in self.attribute_keys
            for cell in [row.cells.get(key)]
            if cell is not None and not cell.is_null
        )
        return filled / total