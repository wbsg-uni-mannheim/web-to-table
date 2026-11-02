"""
P1 Value-Oriented: a static pipeline that fills one cell at a time.

For every open (entity, attribute) cell, P1 runs one cell query, one
query-aware entity-matching call and one extraction call with the
cell-oriented template. Facts may be combined across sources within that
one attribute's evidence. P1 ends with candidate values, and fusion
happens in the Output Layer.

Usage:
    records = run_pipeline1_value_oriented(spec, retriever, llm_provider="openai", model=...)
    table   = assemble(spec, candidates_by_entity(records), pipeline="p1_value_oriented")
    trace   = build_run_trace(run_info=..., spec=spec, assembled_table=table,
                              calls=build_stage_calls(records),
                              retrieval=build_retrieval_meta(records))
"""

from .runner import (
    run_pipeline1_value_oriented,
    candidates_by_entity,
    build_stage_calls,
    build_retrieval_meta,
)
from core.entity_match import DEFAULT_MATCH_THRESHOLD, EntityMatchChain
from core.extraction import ExtractionChain, CELL_ORIENTED_TEMPLATE
from .models import CellRecord
from .few_shots import get_few_shot_cell

# Shared types, re-exported for convenience.
from core.models import (
    CandidateValue,
    MatchStatus,
    SourceMatch,
    StageCall,
    RunInfo,
    RetrievalCallMeta,
    EntityMatchResult,
    ExtractionResult,
)

__all__ = [
    # Entry point
    "run_pipeline1_value_oriented",
    "candidates_by_entity",
    "build_stage_calls",
    "build_retrieval_meta",
    # Chains
    "EntityMatchChain",
    "ExtractionChain",
    # Config constants / templates
    "DEFAULT_MATCH_THRESHOLD",
    "CELL_ORIENTED_TEMPLATE",
    # Few-shots (also used by P3's cell turns)
    "get_few_shot_cell",
    # Models
    "CandidateValue",
    "MatchStatus",
    "StageCall",
    "EntityMatchResult",
    "ExtractionResult",
    "SourceMatch",
    "CellRecord",
    "RunInfo",
    "RetrievalCallMeta",
]