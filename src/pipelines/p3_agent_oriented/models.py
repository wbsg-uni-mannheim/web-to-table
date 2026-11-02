"""
Data model of P3 Agent-Oriented.
"""

from __future__ import annotations

from typing import Dict, List, Optional

from pydantic import BaseModel, Field

from core.models import AgentTurn, CandidateValue, RetrievalCallMeta, StageCall


class EntityAgentResult(BaseModel):
    """Everything P3 produced for one entity.

    candidates holds the non-null candidates collected over all turns.
    turns, stage_calls and retrieval_calls hold one record per turn (or
    per model call). stop_reason is "sufficient_evidence",
    "budget_exhausted" or "all_prefilled". error is set if the loop raised,
    in which case the results up to the failure are kept. Token counts and
    cost are summed from stage_calls.
    """
    entity_name: str
    candidates: Dict[str, List[CandidateValue]] = Field(default_factory=dict)
    turns: List[AgentTurn] = Field(default_factory=list)
    stage_calls: List[StageCall] = Field(default_factory=list)
    retrieval_calls: List[RetrievalCallMeta] = Field(default_factory=list)
    stop_reason: Optional[str] = None
    error: Optional[str] = None

    # Computed from stage_calls, with the same names as P1's CellRecord
    # and P2's EntityRecord.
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