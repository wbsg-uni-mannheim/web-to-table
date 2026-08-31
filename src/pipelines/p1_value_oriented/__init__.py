"""
pipelines/p1_value_oriented — Pipeline 1: Value-Oriented, Cell-by-Cell
(Claim Verification)

Two stages per (entity, attribute) cell (fusion has moved to the Output
Layer, shared across P1/P2/P3 — see output_layer.fusion):
    1. entity_match.py — LLM: filter sources to those describing the target entity
    2. extraction.py   — LLM: extract + normalise a single candidate value,
                          with cross-source reasoning permitted within this
                          attribute's evidence (CELL_ORIENTED_TEMPLATE)

Public entry point:
    from pipelines.p1_value_oriented import run_pipeline1_value_oriented
    records = run_pipeline1_value_oriented(spec, retriever, llm_provider="openrouter")

To hand results to the Output Layer for fusion + assembly:
    from pipelines.p1_value_oriented import candidates_by_entity
    from output_layer.assembler import assemble
    table = assemble(spec, candidates_by_entity(records), pipeline="p1_value_oriented")

To hand results to the Output Layer for the full run trace:
    from pipelines.p1_value_oriented import build_stage_calls, build_retrieval_meta
    from output_layer import build_run_trace, write_run_trace
    calls     = build_stage_calls(records)
    retrieval = build_retrieval_meta(records)
    trace = build_run_trace(run_info=..., spec=spec, assembled_table=table,
                             calls=calls, retrieval=retrieval)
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

# Shared types re-exported for convenience — see p2_record_oriented/__init__.py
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
    # Few-shots (re-exported by pipelines/p3/few_shots.py)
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