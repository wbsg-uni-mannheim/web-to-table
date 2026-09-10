"""
pipelines/p3_agent_oriented — Pipeline 3: Agent-Oriented, Adaptive
Retrieval (Bounded Agentic Control Loop)

Per entity, a LangGraph-driven loop (graph.py) alternates between a
deterministic Evaluation step (evaluation.py) and one of two turn types:
    - entity_turn — P2-style entity-level retrieval + extraction
      (RECORD_ORIENTED_TEMPLATE, no cross-source reasoning)
    - cell_turn   — agent-generated free-form query (core.query_gen) +
                    P1-style cell-level retrieval + extraction
                    (CELL_ORIENTED_TEMPLATE, cross-source reasoning
                    permitted for that one attribute)
Per-entity working memory (memory.py) tracks candidates, queries issued,
and seen URLs; Evaluation deterministically decides when evidence is
sufficient or budget is exhausted (see evaluation.py / memory.py for the
exact thresholds and budget constants). The agent controls WHAT to search
next; Evaluation controls WHEN to stop — fusion, as with P1/P2, happens
entirely in the Output Layer, never inside this pipeline.

Public entry point:
    from pipelines.p3_agent_oriented import run_pipeline3_agent_oriented
    results = run_pipeline3_agent_oriented(spec, retriever, llm_provider="openrouter")

To hand results to the Output Layer for fusion + assembly:
    from pipelines.p3_agent_oriented import candidates_by_entity
    from output_layer.assembler import assemble
    table = assemble(spec, candidates_by_entity(results), pipeline="p3_agent_oriented")

To hand results to the Output Layer for the full run trace (includes
agent_turns, unique to P3 — empty for P1/P2):
    from pipelines.p3_agent_oriented import build_stage_calls, build_retrieval_meta, build_agent_turns
    from output_layer import build_run_trace, write_run_trace
    calls       = build_stage_calls(results)
    retrieval   = build_retrieval_meta(results)
    agent_turns = build_agent_turns(results)
    trace = build_run_trace(run_info=..., spec=spec, assembled_table=table,
                             calls=calls, retrieval=retrieval, agent_turns=agent_turns)
"""

from .runner import (
    run_pipeline3_agent_oriented,
    candidates_by_entity,
    build_stage_calls,
    build_retrieval_meta,
    build_agent_turns,
)
from .graph import build_p3_graph, run_entity_via_graph
from .models import EntityAgentResult
from .memory import (
    EntityMemory,
    AttributeMemory,
    GOOD_REPUTATION_THRESHOLD,
    FRESH_YEARS,
    MAX_ENTITY_QUERIES_PER_ATTR,
    MAX_CELL_QUERIES_PER_ATTR,
    MAX_QUERIES_PER_ENTITY,
)
from .evaluation import evaluate, decide_next_action, stop_reason, NextAction
from .few_shots import get_few_shot_cell, get_few_shot_entity

from core.entity_match import DEFAULT_MATCH_THRESHOLD, EntityMatchChain
from core.extraction import ExtractionChain, RECORD_ORIENTED_TEMPLATE, CELL_ORIENTED_TEMPLATE
from core.query_gen import QueryGenerationChain

# Shared types re-exported for convenience — see p1/p2's __init__.py for
# the same rationale.
from core.models import (
    CandidateValue,
    MatchStatus,
    SourceMatch,
    StageCall,
    AgentTurn,
    AttrTag,
    RunInfo,
    RetrievalCallMeta,
    EntityMatchResult,
    ExtractionResult,
    QueryGenerationResult,
)

__all__ = [
    # Entry point
    "run_pipeline3_agent_oriented",
    "candidates_by_entity",
    "build_stage_calls",
    "build_retrieval_meta",
    "build_agent_turns",
    # Graph
    "build_p3_graph",
    "run_entity_via_graph",
    # Models
    "EntityAgentResult",
    "EntityMemory",
    "AttributeMemory",
    # Evaluation
    "evaluate",
    "decide_next_action",
    "stop_reason",
    "NextAction",
    # Few-shots
    "get_few_shot_cell",
    "get_few_shot_entity",
    # Config constants
    "DEFAULT_MATCH_THRESHOLD",
    "GOOD_REPUTATION_THRESHOLD",
    "FRESH_YEARS",
    "MAX_ENTITY_QUERIES_PER_ATTR",
    "MAX_CELL_QUERIES_PER_ATTR",
    "MAX_QUERIES_PER_ENTITY",
    # Templates
    "RECORD_ORIENTED_TEMPLATE",
    "CELL_ORIENTED_TEMPLATE",
    # Chains
    "EntityMatchChain",
    "ExtractionChain",
    "QueryGenerationChain",
    # Shared core types
    "CandidateValue",
    "MatchStatus",
    "SourceMatch",
    "StageCall",
    "AgentTurn",
    "AttrTag",
    "RunInfo",
    "RetrievalCallMeta",
    "EntityMatchResult",
    "ExtractionResult",
    "QueryGenerationResult",
    "RunInfo",
    "RetrievalCallMeta",
]