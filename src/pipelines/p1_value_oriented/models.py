"""
Data model of P1 Value-Oriented.
"""

from __future__ import annotations

from typing import List, Optional

from pydantic import BaseModel, Field

from core.models import EntityMatchResult, ExtractionResult, SourceMeta


class CellRecord(BaseModel):
    """Everything P1 produced for one (entity, attribute) cell.

    Holds the retrieval metadata, the entity-matching and extraction
    results, and the token counts and cost summed over both calls.
    extraction is an empty result, with error set, when no source was
    retrieved or matching dropped every source, so that no model call is
    made. It stays None if retrieval failed or the cell was skipped as
    prefilled.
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
        """Same as llm_cost_usd."""
        return self.llm_cost_usd