"""
core — contracts and infrastructure used across input_layer, every
pipeline (P1/P2/P3), and the Output Layer.

Kept deliberately small: only things that would otherwise force one layer
to import from another (a producer importing from a downstream consumer,
or two independent pipelines duplicating identical logic) belong here.
Strict DAG: core -> {input_layer, pipelines/*, output_layer} — nothing in
core imports from a pipeline or from output_layer. See each submodule's
docstring for the specific rationale.

models.py          — CandidateValue, MatchStatus, SourceMatch,
                      EntityMatchResult, ExtractionResult, and the
                      run/trace contracts (RunInfo, RetrievalCallMeta,
                      StageCall, AgentTurn, QueryGenerationResult) shared
                      between pipelines and Output Layer's trace.py.
llm.py             — provider factory, retry/backoff, token counting,
                      cost estimation, structured-output-with-fallback.
                      Identical across every pipeline's LLM calls.
source_context.py  — parsing/indexing over Web Retrieval Module output:
                      canonical per-source metadata (url, published_date,
                      reputation_score) and [Source N]-block splitting/
                      filtering, needed by any entity-matching stage.
prompt_helpers.py  — build_schema_block, build_prefilled_block: prompt
                      fragments shared by every pipeline's entity-match/
                      extraction prompts.
entity_match.py    — EntityMatchChain: scores sources against a target
                      entity. Pipeline-agnostic as-is — reused unmodified
                      by P1/P2/P3.
extraction.py      — ExtractionChain: extraction + semantic normalisation
                      for one entity. Pipeline-agnostic; prompt_template
                      and few_shot are supplied by the caller (P1 supplies
                      CELL_ORIENTED_TEMPLATE, P2 supplies
                      RECORD_ORIENTED_TEMPLATE, both defined here).
query_gen.py       — QueryGenerationChain: P3-only free-form query
                      planner for cell-level turns. Not reused by P1/P2
                      (they use query_builder's deterministic templates),
                      but lives in core since it shares entity_match.py /
                      extraction.py's exact call/retry/stamping shape.
"""

from .models import (
    CandidateValue,
    MatchStatus,
    KNOWN_RESOLVERS,
    SourceMatch,
    EntityMatchResult,
    ExtractionResult,
    SourceMeta,
    RunInfo,
    RetrievalCallMeta,
    StageCall,
    AgentTurn,
    AttrTag,
    QueryGenerationResult,
    source_meta_from_result,
    sources_from_results,
)
from .llm import (
    build_llm,
    default_model_for,
    estimate_cost,
    invoke_structured_with_fallback,
    invoke_with_retry,
    TokenCountHandler,
    DEFAULT_OPENAI_MODEL,
    DEFAULT_OPENROUTER_MODEL,
    MAX_TOKENS,
)
from .source_context import (
    build_source_index,
    filter_context,
    split_sources,
)
from .prompt_helpers import (
    build_schema_block,
    build_prefilled_block,
)
from .entity_match import (
    EntityMatchChain,
    DEFAULT_MATCH_THRESHOLD,
)
from .extraction import (
    ExtractionChain,
    RECORD_ORIENTED_TEMPLATE,
    CELL_ORIENTED_TEMPLATE,
)
from .query_gen import (
    QueryGenerationChain,
)

__all__ = [
    # models.py
    "CandidateValue",
    "MatchStatus",
    "SourceMatch",
    "KNOWN_RESOLVERS",
    "EntityMatchResult",
    "ExtractionResult",
    "SourceMeta",
    "RunInfo",
    "RetrievalCallMeta",
    "StageCall",
    "AgentTurn",
    "AttrTag",
    "QueryGenerationResult",
    "source_meta_from_result",
    "sources_from_results",
    # llm.py
    "build_llm",
    "default_model_for",
    "estimate_cost",
    "invoke_structured_with_fallback",
    "invoke_with_retry",
    "TokenCountHandler",
    "DEFAULT_OPENAI_MODEL",
    "DEFAULT_OPENROUTER_MODEL",
    "MAX_TOKENS",
    # source_context.py
    "build_source_index",
    "filter_context",
    "split_sources",
    # prompt_helpers.py
    "build_schema_block",
    "build_prefilled_block",
    # entity_match.py
    "EntityMatchChain",
    "DEFAULT_MATCH_THRESHOLD",
    # extraction.py
    "ExtractionChain",
    "RECORD_ORIENTED_TEMPLATE",
    "CELL_ORIENTED_TEMPLATE",
    # query_gen.py
    "QueryGenerationChain",
]