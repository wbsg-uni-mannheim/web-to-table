"""
Core module: contracts and language-model stages shared by all pipelines.

All logic that more than one pipeline needs lives here, so that a prompt,
retry rule or parsing fallback cannot drift between pipelines. Core imports
only input_layer models, never a pipeline or the Output Layer.

    models.py          shared data contracts: CandidateValue, SourceMatch,
                       EntityMatchResult, ExtractionResult and the trace
                       models (RunInfo, RetrievalCallMeta, StageCall,
                       AgentTurn, QueryGenerationResult), plus
                       KNOWN_RESOLVERS
    llm.py             model factory, pricing and cost estimate, token
                       counting, retry and structured-output fallback
    source_context.py  per-source metadata index and [Source N] block
                       splitting and filtering
    prompt_helpers.py  shared prompt prefix and prompt fragments
    entity_match.py    EntityMatchChain (P1, P2, P3)
    extraction.py      ExtractionChain with the cell-oriented (P1, P3 cell
                       turns) and record-oriented (P2, P3 entity turns)
                       templates
    query_gen.py       QueryGenerationChain (P3 cell turns only)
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