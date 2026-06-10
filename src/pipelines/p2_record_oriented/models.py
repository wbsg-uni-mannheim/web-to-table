"""
models.py

Output dataclasses for Pipeline 2.

CandidateValue  — one extracted value from a single source document.
FusedCell       — final resolved value for one (entity, attribute) cell.
EntityRecord    — all fused cells for one entity, with retrieval + LLM provenance.

These are the only types that cross module boundaries within p2_record_oriented.
The Output Layer consumes EntityRecord via records_to_table() in runner.py.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field, field_validator, model_validator

from input_layer.models import CellValue

VALID_FUSION_METHODS = {"majority_vote", "recency_precision", "recency"}


# ---------------------------------------------------------------------------
# CandidateValue
# ---------------------------------------------------------------------------

class CandidateValue(BaseModel):
    """
    A single value extracted from one source document.

    Preserved for auditability — traces which source drove the
    final fused value during qualitative error analysis.
    """
    source_index: int           # 1-based, matching [Source N] in the prompt
    source_url: str
    raw_value: Any              # as extracted, before semantic normalisation
    unit: Optional[str] = None
    timestamp: Optional[str] = None     # e.g. "2026", "Q1 2026"


# ---------------------------------------------------------------------------
# FusedCell
# ---------------------------------------------------------------------------

class FusedCell(BaseModel):
    """
    The final resolved value for one (entity, attribute) cell.

    value is None when:
      - no source provided the information,
      - sources conflicted irreconcilably, or
      - confidence fell below the configured threshold.
    """
    attr_key: str
    value: Any                              # null-able; semantically normalised by LLM
    confidence: float = Field(ge=0.0, le=1.0)
    fusion_method: str
    rationale: str                          # one-sentence explanation from LLM
    winning_source_url: Optional[str] = None
    candidates: List[CandidateValue] = Field(default_factory=list)
    null_reason: Optional[str] = None       # set whenever value is None

    @field_validator("fusion_method")
    @classmethod
    def check_fusion_method(cls, v: str) -> str:
        if v not in VALID_FUSION_METHODS:
            raise ValueError(
                f"fusion_method must be one of {VALID_FUSION_METHODS}, got {v!r}"
            )
        return v
    
    @classmethod
    def null(
        cls,
        *,
        attr_key: str,
        fusion_method: str,
        reason: str,
    ) -> "FusedCell":
        return cls(
            attr_key=attr_key,
            value=None,
            confidence=0.0,
            fusion_method=fusion_method,
            rationale=reason,
            winning_source_url=None,
            null_reason=reason,
        )

    @model_validator(mode="after")
    def null_reason_required_when_null(self) -> FusedCell:
        if self.value is None and not self.null_reason:
            raise ValueError("null_reason must be set when value is None")
        return self

    @property
    def is_null(self) -> bool:
        return self.value is None

    def to_cell_value(self) -> CellValue:
        """Convert to a CellValue for TableSpec injection."""
        return CellValue(
            value=self.value,
            source=self.winning_source_url or "pipeline2",
            confidence=self.confidence,
        )


# ---------------------------------------------------------------------------
# EntityRecord
# ---------------------------------------------------------------------------

class EntityRecord(BaseModel):
    """
    All fused cells for one entity, plus retrieval and LLM provenance.

    llm_input_tokens / llm_output_tokens feed the efficiency metrics
    in the evaluation framework.
    """
    entity_name: str
    fused_cells: Dict[str, FusedCell] = Field(default_factory=dict)
    retrieval_query: str = ""
    retrieval_cached: bool = False
    retrieval_time_ms: float = 0.0
    llm_input_tokens: int = 0
    llm_output_tokens: int = 0
    llm_cost_usd: float = 0.0
    error: Optional[str] = None
    prompt: Optional[str] = None          # exact prompt string sent to the LLM
    retrieval_context: Optional[str] = None  # formatted source docs injected into prompt

# ---------------------------------------------------------------------------
# ChainResult
# ---------------------------------------------------------------------------

class ChainResult(BaseModel):
    fused_cells: Dict[str, FusedCell]
    input_tokens: int
    output_tokens: int
    cost_usd: float
    prompt: str