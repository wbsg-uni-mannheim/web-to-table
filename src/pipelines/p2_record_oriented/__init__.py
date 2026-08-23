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
"""

from .runner import run_pipeline2_record_oriented, candidates_by_entity
from ...core.entity_match import DEFAULT_MATCH_THRESHOLD, EntityMatchChain
from ...core.extraction import ExtractionChain
from .models import (
    EntityMatchResult,
    EntityRecord,
    ExtractionResult,
    SourceMatch,
)

# CandidateValue/MatchStatus are shared types (see shared/), re-exported
# here for convenience so `from pipelines.p2_record_oriented import
# CandidateValue` still works without callers needing to know it moved.
from core.models import CandidateValue, MatchStatus

__all__ = [
    # Entry point
    "run_pipeline2_record_oriented",
    "candidates_by_entity",
    # Chains
    "EntityMatchChain",
    "ExtractionChain",
    # Config constants
    "DEFAULT_MATCH_THRESHOLD",
    # Models
    "CandidateValue",
    "MatchStatus",
    "EntityMatchResult",
    "EntityRecord",
    "ExtractionResult",
    "SourceMatch",
]