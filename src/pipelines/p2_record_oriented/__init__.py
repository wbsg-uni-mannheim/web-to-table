"""
p2_record_oriented — Pipeline 2: Record-Oriented, Staged (Steiner-style)

Two stages per entity (fusion has moved to the Output Layer, shared
across P1/P2/P3 — see output_layer.fusion):
    1. entity_match.py — LLM: filter sources to those describing the target entity
    2. extraction.py   — LLM: extract + semantically normalise candidates from all sources

Public entry point:
    from pipelines.p2_record_oriented import run_pipeline2_record_oriented
    records = run_pipeline2_record_oriented(spec, retriever, llm_provider="openrouter")

To hand results to the Output Layer for fusion + assembly:
    from pipelines.p2_record_oriented import candidates_by_entity
    from output_layer.assembler import assemble
    table = assemble(spec, candidates_by_entity(records), pipeline="p2_record_oriented")

To hand results to the Output Layer for the full run trace (candidates,
prompts, tokens, cost, per-cell provenance — see output_layer.run_trace):
    from pipelines.p2_record_oriented import build_stage_calls
    from output_layer import build_run_trace, write_run_trace
    calls = build_stage_calls(records)
    trace = build_run_trace(run_info=..., spec=spec, assembled_table=table,
                             calls=calls, retrieval=my_retrieval_dump)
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

# CandidateValue/MatchStatus/SourceMatch/StageCall are shared types (see
# core/), re-exported here for convenience so `from
# pipelines.p2_record_oriented import CandidateValue` still works without
# callers needing to know it lives in core.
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
    # Few-shots (re-exported by pipelines/p3/few_shots.py)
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