"""
models.py

Pydantic models for Pipeline 1 (Value-Oriented, cell-level) — a two-stage
pipeline per (entity, attribute) cell:

    1. extraction.py — one LLM call per cell that BOTH checks each
       retrieved source against the target entity AND extracts +
       normalises the attribute's value, in a single pass. (P2-V2 splits
       these into entity_match.py + extraction.py, two calls per entity
       covering all attributes; at cell granularity there's only one
       attribute at stake, so splitting would double the call count for
       no extra coverage — see extraction.py's docstring.)

    2. fusion.py — deterministic fusion of the surviving candidates into
       a single value. Delegates to pipelines.p2_v2.fusion.FusionRunner
       called with a singleton attribute list: the resolver logic
       (median / voting / most_recent / ...) is identical at cell
       granularity, so there's no reason to fork it.

CandidateValue, FusedCell and MatchStatus are reused as-is from
pipelines.p2_v2.models: the shape of "one normalised value from one
source" and "one resolved cell" does not change between entity-level and
cell-level pipelines — only how many of them get produced per LLM call.
"""

from __future__ import annotations

from typing import Dict, List, Optional

from pydantic import BaseModel, Field

from ..p2_record_oriented.models import CandidateValue, FusedCell, MatchStatus

__all__ = [
    "CandidateValue",
    "FusedCell",
    "MatchStatus",
    "CellExtractionResult",
    "CellRecord",
    "EntityRecord",
]


# ---------------------------------------------------------------------------
# Extraction Models
# ---------------------------------------------------------------------------

class CellExtractionResult(BaseModel):
    """
    Output of extraction.py for ONE (entity, attribute) cell.

    Unlike P2-V2's ExtractionResult (one call -> candidates for ALL target
    attributes of an entity, keyed by attr_key), this call covers exactly
    one attribute, so there is no Dict[attr_key, ...] wrapper — just a
    flat candidate list. Candidates whose source was classified "conflict"
    (wrong entity) are still included here for provenance/debugging; it is
    fusion.py / runner.py's job to drop them before resolving a value.
    """
    candidates:         List[CandidateValue] = Field(default_factory=list)
    prompt:             Optional[str] = None
    llm_input_tokens:   int   = 0
    llm_output_tokens:  int   = 0
    llm_cost_usd:       float = 0.0
    error:              Optional[str] = None


# ---------------------------------------------------------------------------
# Per-cell record
# ---------------------------------------------------------------------------

class CellRecord(BaseModel):
    """
    Complete P1 output for one (entity, attribute) cell.
    Carries full stage provenance so failures can be traced to a specific step.
    """
    entity_name:         str
    attr_key:            str
    fused_cell:          Optional[FusedCell] = None

    # Stage provenance
    extraction:          Optional[CellExtractionResult] = None

    # Retrieval provenance (mirrors P2-V2's EntityRecord fields)
    retrieval_query:      str   = ""
    retrieval_cached:     bool  = False
    retrieval_time_ms:    float = 0.0

    # Aggregate token / cost stats (== extraction's, since P1 has one stage)
    llm_input_tokens:    int   = 0
    llm_output_tokens:   int   = 0
    llm_cost_usd:        float = 0.0

    # Debug
    prompt:               Optional[str] = None
    retrieval_context:    Optional[str] = None
    error:                Optional[str] = None


# ---------------------------------------------------------------------------
# Per-entity record (Output Layer compatibility)
# ---------------------------------------------------------------------------

class EntityRecord(BaseModel):
    """
    Aggregates one entity's CellRecords into the same shape as
    pipelines.p2_v2.models.EntityRecord — entity_name + fused_cells:
    Dict[attr_key, FusedCell] — so output_layer.assemble()/write_all() can
    consume P1 output exactly the way it already consumes P2 output,
    without a pipeline-specific branch.

    `cells` carries the full per-cell provenance (useful for Tier 2
    step-wise evaluation); `fused_cells` is the flattened view the Output
    Layer actually expects.
    """
    entity_name:         str
    cells:                Dict[str, CellRecord] = Field(default_factory=dict)   # attr_key -> CellRecord
    fused_cells:          Dict[str, FusedCell]  = Field(default_factory=dict)   # attr_key -> FusedCell

    llm_input_tokens:    int   = 0
    llm_output_tokens:   int   = 0
    llm_cost_usd:         float = 0.0
    error:                Optional[str] = None

    @property
    def total_llm_cost_usd(self) -> float:
        # Kept for interface parity with P2-V2's EntityRecord.total_llm_cost_usd
        # (which sums per-stage costs); P1 has a single stage, so this is just
        # the aggregate already tracked on llm_cost_usd.
        return self.llm_cost_usd
