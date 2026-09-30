"""
pipelines/p1_value_oriented/models.py

Pydantic models for Pipeline 1 (P1 Value-Oriented / Claim Verification).
"""

from __future__ import annotations

from typing import List, Optional

from pydantic import BaseModel, Field

from core.models import EntityMatchResult, ExtractionResult, SourceMeta


class CellRecord(BaseModel):
    """
    Complete P1 output for one (entity, attribute) cell: stage provenance
    only. Fusion happens in the Output Layer, not here — mirrors P2's
    EntityRecord, but at cell granularity: P1 issues one retrieval, one
    entity-match call, and one extraction call PER ATTRIBUTE, rather than
    once per entity.
    """
    entity_name: str
    attr_key:    str

    entity_match: Optional[EntityMatchResult] = None
    extraction:   Optional[ExtractionResult]  = None

    retrieval_query:   str   = ""
    retrieval_cached:  bool  = False
    retrieval_time_ms: float = 0.0
    retrieval_sources: List[SourceMeta] = Field(default_factory=list)

    llm_input_tokens:        int   = 0
    llm_cached_input_tokens: int   = 0
    llm_cache_write_tokens:  int   = 0
    llm_output_tokens:       int   = 0
    llm_cost_usd:            float = 0.0

    error: Optional[str] = None

    @property
    def total_llm_cost_usd(self) -> float:
        """Alias for llm_cost_usd, accumulated incrementally per stage in
        the runner — single source of truth, not re-summed here."""
        return self.llm_cost_usd