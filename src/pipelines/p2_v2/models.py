"""
models.py

Pydantic models for Pipeline 2 V2 — three-stage staged pipeline:
    1. extraction.py  — LLM extracts + normalises candidates from all sources
    2. entity_match.py — LLM filters sources to those describing the target entity
    3. fusion.py      — deterministic per-attribute fusion (no LLM call)

These models are intentionally kept compatible with P2-V1's output layer
contracts (FusedCell, EntityRecord) so the Output Layer assembler needs no
changes when switching between V1 and V2.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field

# Re-use AttributeType from the shared input layer
# (imported here for convenience — stages import from this module)
from input_layer.models import AttributeSchema, AttributeType, Entity


# ---------------------------------------------------------------------------
# Shared candidate model (output of extraction, input to fusion)
# ---------------------------------------------------------------------------

class CandidateValue(BaseModel):
    """
    One normalised candidate value from a single source document.
    Mirrors P2-V1's CandidateValue for Output Layer compatibility.
    """
    source_index: int            # 1-based, matching [Source N] in the prompt
    source_url:   str
    value:        Any            # semantically normalised by the LLM at extraction time
    unit:         Optional[str] = None
    timestamp:    Optional[str] = None   # e.g. "2026", "Q1 2026"
    excerpt:      Optional[str] = None   # short verbatim snippet used as grounding evidence
    match_status: Optional[str] = None   # "match" | "no_signal" — set post-hoc

# ---------------------------------------------------------------------------
# Stage outputs
# ---------------------------------------------------------------------------

class ExtractionResult(BaseModel):
    """
    Output of extraction.py.
    Maps attr_key -> list of normalised candidates across all retrieved sources.
    """
    entity_name:       str
    attributes:        Dict[str, List[CandidateValue]] = Field(default_factory=dict)
    prompt:            Optional[str] = None
    llm_input_tokens:  int   = 0
    llm_output_tokens: int   = 0
    llm_cost_usd:      float = 0.0
    error:             Optional[str] = None


class SourceMatch(BaseModel):
    """
    Match decision for one source document (output of entity_match.py).
    """
    source_index:   int
    source_url:     str
    is_match:       bool
    confidence:     float = Field(ge=0.0, le=1.0)
    match_reason:   str = ""
    entity_variant: Optional[str] = None  # e.g. "Berlin, NH" when target is "Berlin (Germany)"


class EntityMatchResult(BaseModel):
    """
    Output of entity_match.py: per-source match decisions for one entity.
    """
    entity_name:      str
    source_matches:   List[SourceMatch] = Field(default_factory=list)
    prompt:           Optional[str] = None
    llm_input_tokens:  int   = 0
    llm_output_tokens: int   = 0
    llm_cost_usd:      float = 0.0
    error:             Optional[str] = None

    @property
    def matching_indices(self) -> set[int]:
        return {m.source_index for m in self.source_matches if m.is_match}


# ---------------------------------------------------------------------------
# Fused cell — compatible with P2-V1 FusedCell interface
# ---------------------------------------------------------------------------

VALID_FUSION_METHODS = {"majority_vote", "recency_precision", "recency"}


class FusedCell(BaseModel):
    """
    Final resolved value for one (entity, attribute) cell.
    Identical public interface to P2-V1 FusedCell.
    """
    attr_key:            str
    value:               Any
    confidence:          float = Field(ge=0.0, le=1.0)
    fusion_method:       str
    rationale:           str = ""
    winning_source_url:  Optional[str] = None
    candidates:  List[CandidateValue] = Field(default_factory=list)  # candidates from entity-matched sources
    null_reason:  Optional[str] = None

    @property
    def is_null(self) -> bool:
        return self.value is None

    @classmethod
    def null(cls, *, attr_key: str, fusion_method: str, reason: str) -> "FusedCell":
        return cls(
            attr_key=attr_key,
            value=None,
            confidence=0.0,
            fusion_method=fusion_method,
            rationale=reason,
            null_reason=reason,
        )


# ---------------------------------------------------------------------------
# Per-entity record — compatible with P2-V1 EntityRecord
# ---------------------------------------------------------------------------

class EntityRecord(BaseModel):
    """
    Complete P2-V2 output for one entity.
    Carries all stage provenance so failures can be traced to a specific step.
    """
    entity_name:      str
    fused_cells:      Dict[str, FusedCell] = Field(default_factory=dict)

    # Stage provenance
    extraction:   Optional[ExtractionResult]  = None
    entity_match: Optional[EntityMatchResult] = None

    # Retrieval provenance (mirrors P2-V1)
    retrieval_query:   str   = ""
    retrieval_cached:  bool  = False
    retrieval_time_ms: float = 0.0

    # Aggregate token / cost stats
    llm_input_tokens:  int   = 0
    llm_output_tokens: int   = 0
    llm_cost_usd:      float = 0.0

    # Debug
    prompt:            Optional[str] = None   # extraction prompt (primary LLM call)
    retrieval_context: Optional[str] = None
    error:             Optional[str] = None

    @property
    def total_llm_cost_usd(self) -> float:
        stages = [self.extraction, self.entity_match]
        return sum(s.llm_cost_usd for s in stages if s is not None)


# ---------------------------------------------------------------------------
# Chain result wrapper (mirrors P2-V1 ChainResult)
# ---------------------------------------------------------------------------

class ChainResult(BaseModel):
    fused_cells:   Dict[str, FusedCell]
    input_tokens:  int   = 0
    output_tokens: int   = 0
    cost_usd:      float = 0.0
    prompt:        Optional[str] = None
