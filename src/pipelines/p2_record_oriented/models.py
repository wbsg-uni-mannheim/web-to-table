"""
models.py

Pydantic models for Pipeline 2 (P2 Record-Oriented)
"""

from __future__ import annotations

from typing import List, Optional

from pydantic import BaseModel, Field

from core.models import EntityMatchResult, ExtractionResult, SourceMeta


# ---------------------------------------------------------------------------
# Per-entity record
# ---------------------------------------------------------------------------

class EntityRecord(BaseModel):
    """
    Complete P2 output for one entity: stage provenance only. Fusion happens
    in the Output Layer, not here — no fused_cells, and no top-level
    prompt/retrieval_context since those are already stored per-stage
    (entity_match.prompt, extraction.prompt) and retrieval context is
    presented elsewhere.
    """
    entity_name:      str
    target_attr_keys: List[str] = Field(default_factory=list)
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

    error:             Optional[str] = None

    @property
    def total_llm_cost_usd(self) -> float:
        """Alias for llm_cost_usd, which the runner already accumulates
        incrementally per stage — kept as a single source of truth rather
        than re-summing stages here, which could drift from the runner's
        accumulation if either changes independently."""
        return self.llm_cost_usd