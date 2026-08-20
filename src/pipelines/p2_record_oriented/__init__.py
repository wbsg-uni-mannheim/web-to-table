"""
p2_v2 — Pipeline 2 V2: Record-Oriented, Staged (Steiner-style)

Three stages per entity:
    1. entity_match.py — LLM: filter sources to those describing the target entity
    2. extraction.py   — LLM: extract + semantically normalise candidates from all sources
    3. fusion.py        — deterministic: resolve candidates into one value per attribute

Public entry point (mirrors P2-V1):
    from pipeline.p2_v2 import run_pipeline2_v2
    records = run_pipeline2_v2(spec, retriever, llm_provider="openrouter")
"""

from .runner import run_pipeline2_v2, DEFAULT_CONFIDENCE_THRESHOLD
from .entity_match import DEFAULT_MATCH_THRESHOLD
from .fusion import (
    FusionRunner,
    NULL_REASON_NOT_IN_SOURCES,
    NULL_REASON_LOW_CONFIDENCE,
    NULL_REASON_NO_CONSENSUS,
)
from .helpers import resolver_name_for
from .models import (
    CandidateValue,
    EntityMatchResult,
    EntityRecord,
    ExtractionResult,
    FusedCell,
    SourceMatch,
)

__all__ = [
    # Entry point
    "run_pipeline2_v2",
    # Config constants
    "DEFAULT_CONFIDENCE_THRESHOLD",
    "DEFAULT_MATCH_THRESHOLD",
    # Fusion
    "FusionRunner",
    "resolver_name_for",
    "NULL_REASON_NOT_IN_SOURCES",
    "NULL_REASON_LOW_CONFIDENCE",
    "NULL_REASON_NO_CONSENSUS",
    # Models
    "CandidateValue",
    "EntityMatchResult",
    "EntityRecord",
    "ExtractionResult",
    "FusedCell",
    "SourceMatch",
]