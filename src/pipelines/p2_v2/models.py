"""
models.py

Pydantic models for Pipeline 2 V2 — three-stage pipeline:
    1. entity_match.py  — LLM filters sources to those describing the target entity
    2. extraction.py    — LLM extracts + normalises candidates from all sources
    3. fusion.py        — deterministic per-attribute fusion (no LLM call)
"""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field


MatchStatus = Literal["match", "conflict", "no_signal"]

# ---------------------------------------------------------------------------
# Entity Matching Models
# ---------------------------------------------------------------------------

class SourceMatch(BaseModel):
    """
    Match decision for one source document (output of entity_match.py).
    """
    source_index:       int
    source_url:         str
    match_status:       MatchStatus
    confidence:         float = Field(ge=0.0, le=1.0)
    match_reason:       str = ""
    found_identifier:   Optional[str] = None

    @property
    def is_match(self) -> bool:
        """Only 'conflict' sources are dropped; 'match' and 'no_signal' pass through."""
        return self.match_status != "conflict"

class EntityMatchResult(BaseModel):
    """
    Output of entity_match.py: per-source match decisions for one entity.
    """
    source_matches:     List[SourceMatch] = Field(default_factory=list)
    prompt:             Optional[str] = None
    llm_input_tokens:   int   = 0
    llm_output_tokens:  int   = 0
    llm_cost_usd:       float = 0.0
    error:              Optional[str] = None

    @property
    def matching_indices(self) -> set[int]:
        return {m.source_index for m in self.source_matches if m.is_match}

# ---------------------------------------------------------------------------
# Extraction Models
# ---------------------------------------------------------------------------

class CandidateValue(BaseModel):
    """
    One normalised candidate value from a single source document.
    Mirrors P2-V1's CandidateValue for Output Layer compatibility.
    """
    source_index: int
    source_url:   str
    value:        Any            # semantically normalised by the LLM at extraction time
    unit:         Optional[str] = None
    timestamp:    Optional[str] = None   # in-text year the LLM extracted (data's own date)
    rationale:    str = ""
    excerpt:      Optional[str] = None   # short verbatim snippet used as grounding evidence
    match_status: Optional[MatchStatus] = None   # "match" | "no_signal" — set post-hoc

class ExtractionResult(BaseModel):
    """
    Output of extraction.py.
    Maps attr_key -> list of normalised candidates across all retrieved sources.
    """
    attributes:        Dict[str, List[CandidateValue]] = Field(default_factory=dict)
    prompt:            Optional[str] = None
    llm_input_tokens:  int   = 0
    llm_output_tokens: int   = 0
    llm_cost_usd:      float = 0.0
    error:             Optional[str] = None

# ---------------------------------------------------------------------------
# Fusion Models
# ---------------------------------------------------------------------------

class FusedCell(BaseModel):
    """
    Final resolved value for one (entity, attribute) cell.
    """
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
        return cls(attr_key=attr_key, 
                   value=None, 
                   confidence=0.0,
                   resolver=resolver, 
                   fusion_reason=fusion_reason
                   )


# ---------------------------------------------------------------------------
# Per-entity record
# ---------------------------------------------------------------------------

class EntityRecord(BaseModel):
    """
    Complete P2-V2 output for one entity.
    Carries all stage provenance so failures can be traced to a specific step.
    """
    entity_name:      str
    fused_cells:      Dict[str, FusedCell] = Field(default_factory=dict)

    # Stage provenance
    entity_match: Optional[EntityMatchResult] = None
    extraction:   Optional[ExtractionResult]  = None

    # Retrieval provenance (mirrors P2-V1)
    retrieval_query:   str   = ""
    retrieval_cached:  bool  = False
    retrieval_time_ms: float = 0.0

    # Aggregate token / cost stats
    llm_input_tokens:  int   = 0
    llm_output_tokens: int   = 0
    llm_cost_usd:      float = 0.0

    # Debug
    prompt:            Optional[str] = None
    retrieval_context: Optional[str] = None
    error:             Optional[str] = None

    @property
    def total_llm_cost_usd(self) -> float:
        stages = [self.extraction, self.entity_match]
        return sum(s.llm_cost_usd for s in stages if s is not None)