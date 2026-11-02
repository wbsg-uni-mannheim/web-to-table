"""
P3 Agent-Oriented: a bounded agentic loop per entity.

Before every turn, a deterministic evaluation step tags each open attribute
(sufficient, entity_level, cell_level or exhausted) and chooses the next
action. The two turn types reuse the static pipelines:

- entity turn: one iteration of P2 for all attributes tagged
  entity_level (template entity query, matching without query, record
  template, P2 few-shot),
- cell turn: one iteration of P1 for one attribute tagged cell_level, on
  a query written by the language model (query-aware matching, cell
  template, P1 few-shot).

Per-attribute exclusion of domains that already supplied a value pushes
each search towards new sources. The model decides only what to search in
cell turns. When to stop is decided by rules (memory.py, evaluation.py).
Each entity costs at most 6 searches. P3 ends with candidate values, and
fusion happens in the Output Layer.

Usage:
    results = run_pipeline3_agent_oriented(spec, retriever, llm_provider="openai", model=...)
    table   = assemble(spec, candidates_by_entity(results), pipeline="p3_agent_oriented")
    trace   = build_run_trace(run_info=..., spec=spec, assembled_table=table,
                              calls=build_stage_calls(results),
                              retrieval=build_retrieval_meta(results),
                              agent_turns=build_agent_turns(results))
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

# Shared types, re-exported for convenience.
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