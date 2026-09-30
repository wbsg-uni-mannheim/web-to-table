"""models.py

Mirrors pipelines/p2/models.py's EntityRecord: one aggregate result per
entity, holding everything runner.py accumulates during the agent loop,
plus the adapters output_layer.assemble() and trace-building need.
"""
 
from __future__ import annotations
 
from typing import Dict, List, Optional
 
from pydantic import BaseModel, Field
 
from core.models import AgentTurn, CandidateValue, RetrievalCallMeta, StageCall
 
 
class EntityAgentResult(BaseModel):
    entity_name: str
    candidates: Dict[str, List[CandidateValue]] = Field(default_factory=dict)
    turns: List[AgentTurn] = Field(default_factory=list)
    stage_calls: List[StageCall] = Field(default_factory=list)
    retrieval_calls: List[RetrievalCallMeta] = Field(default_factory=list)
    stop_reason: Optional[str] = None
    error: Optional[str] = None
 
    # Computed, not stored -- these are already fully derivable from
    # stage_calls, so storing them separately would just be another
    # value that can drift out of sync with its source of truth. Field
    # names match EntityRecord's (P2) so scripts/run_pN.py can log them
    # identically regardless of which pipeline produced the result.
    @property
    def llm_input_tokens(self) -> int:
        return sum(c.llm_input_tokens for c in self.stage_calls)
 
    @property
    def llm_cached_input_tokens(self) -> int:
        return sum(c.llm_cached_input_tokens for c in self.stage_calls)

    @property
    def llm_cache_write_tokens(self) -> int:
        return sum(c.llm_cache_write_tokens for c in self.stage_calls)

    @property
    def llm_output_tokens(self) -> int:
        return sum(c.llm_output_tokens for c in self.stage_calls)
 
    @property
    def llm_cost_usd(self) -> float:
        return sum(c.llm_cost_usd for c in self.stage_calls)
