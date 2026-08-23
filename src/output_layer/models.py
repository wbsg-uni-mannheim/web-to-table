"""
models.py

Output Layer data models.

FusedCell       — one resolved (entity, attribute) cell, output of fusion.py.
AssembledCell   — one final cell in the assembled table, with optional provenance.
AssembledRow    — one entity row: dict of attr_key -> AssembledCell.
AssembledTable  — the complete output table, ready for serialization.

CandidateValue/MatchStatus are NOT defined here — they live in
shared/candidate.py so pipelines can depend on them without depending on
Output Layer (see shared/candidate.py docstring for the dependency-graph
rationale). Re-exported below for convenience so existing
`from output_layer.models import CandidateValue` call sites still work.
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
    """Final resolved value for one (entity, attribute) cell."""
    attr_key:            str
    value:               Any
    confidence:          float = Field(ge=0.0, le=1.0)
    resolver:            str
    fusion_reason:       str = ""
    winning_source_url:  Optional[str] = None
    candidates:          List[CandidateValue] = Field(default_factory=list)

    @property
    def is_null(self) -> bool:
        return self.value is None

    @classmethod
    def null(cls, *, attr_key: str, resolver: str, fusion_reason: str) -> "FusedCell":
        return cls(attr_key=attr_key, value=None, confidence=0.0,
                    resolver=resolver, fusion_reason=fusion_reason)


# ---------------------------------------------------------------------------
# AssembledCell
# ---------------------------------------------------------------------------

class AssembledCell(BaseModel):
    """
    One final cell value with full provenance.

    value          — the cast, normalized cell value (None if null).
    raw_value      — the value as returned by the pipeline before casting.
    source         — "input" for prefilled cells, pipeline label for LLM-filled.
    confidence     — from the pipeline's FusedCell; None for prefilled.
    fusion_method  — resolver name (voting / median / most_recent /
                     prefer_higher_reputation / *+reputation_fallback / ...).
    rationale      — one-sentence fusion rationale; None for prefilled.
    winning_url    — winning source URL from the pipeline; None for prefilled/null.
    null_reason    — set when value is None.
    cast_error     — set if type casting failed; raw_value is used instead.
    """
    value: Any
    raw_value: Any               = None
    source: str                  = "unknown"
    confidence: Optional[float]  = None
    fusion_method: Optional[str] = None
    rationale: Optional[str]     = None
    winning_url: Optional[str]   = None
    null_reason: Optional[str]   = None
    cast_error: Optional[str]    = None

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
    pipeline        — "p1_value_oriented" / "p2_record_oriented" / "p3_agentic_oriented".
    entity_type     — from TableSpec (city, product, athlete…).
    table_title     — from TableSpec.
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