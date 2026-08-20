"""
Pipeline 1 (Value-Oriented / Claim-Verification) package.

Mirrors the pipelines.p2_v2 package's staged design (retrieval ->
extraction -> fusion), but operates at CELL granularity: one LLM call per
(entity, attribute) pair instead of one call per entity covering all of
that entity's attributes at once.

Design deltas vs. P2-V2 (see models.py / extraction.py for details):
  - No separate entity_match.py stage. With only one attribute's worth of
    sources at stake, a dedicated matching call would double LLM cost for
    no extra coverage, so the entity-relevance check is folded into the
    single extraction call per cell.
  - fusion.py is a thin cell-level wrapper around
    pipelines.p2_v2.fusion.FusionRunner (same resolver logic, called with
    a singleton attribute list).
  - CandidateValue / FusedCell / MatchStatus are reused as-is from
    pipelines.p2_v2.models — the shape of "one value from one source" and
    "one resolved cell" doesn't change with granularity.

Public entry point: run_pipeline1() in runner.py.
"""

from .runner import run_pipeline1

__all__ = ["run_pipeline1"]
