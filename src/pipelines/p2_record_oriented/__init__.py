"""
P2 Record-Oriented: a static pipeline that fills all open cells of an
entity at once.

For every entity with open cells, P2 runs one entity query, one
entity-matching call and one extraction call with the record-oriented
template. Each candidate is grounded in a single source. P2 ends with
candidate values, and fusion happens in the Output Layer.

Usage:
    records = run_pipeline2_record_oriented(spec, retriever, llm_provider="openai", model=...)
    table   = assemble(spec, candidates_by_entity(records), pipeline="p2_record_oriented")
    trace   = build_run_trace(run_info=..., spec=spec, assembled_table=table,
                              calls=build_stage_calls(records),
                              retrieval=build_retrieval_meta(records))
"""

from .runner import run_pipeline2_record_oriented, candidates_by_entity, build_stage_calls, build_retrieval_meta
from core.entity_match import DEFAULT_MATCH_THRESHOLD, EntityMatchChain
from core.extraction import ExtractionChain
from .models import (
    EntityMatchResult,
    EntityRecord,
    ExtractionResult,
)
from .few_shots import get_few_shot_entity

# Shared types, re-exported for convenience.
from core.models import CandidateValue, MatchStatus, SourceMatch, StageCall, RunInfo, RetrievalCallMeta

__all__ = [
    # Entry point
    "run_pipeline2_record_oriented",
    "candidates_by_entity",
    "build_stage_calls",
    "build_retrieval_meta",
    # Chains
    "EntityMatchChain",
    "ExtractionChain",
    # Config constants
    "DEFAULT_MATCH_THRESHOLD",
    # Few-shots (also used by P3's entity turns)
    "get_few_shot_entity",
    # Models
    "CandidateValue",
    "MatchStatus",
    "StageCall",
    "EntityMatchResult",
    "EntityRecord",
    "ExtractionResult",
    "SourceMatch",
    "RunInfo",
    "RetrievalCallMeta"
]