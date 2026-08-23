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
                      EntityMatchResult, ExtractionResult: the shared
                      contracts between any pipeline's matching/extraction
                      stages and Output Layer's fusion.
resolver.py        — resolver_name_for, TYPE_DEFAULT_RESOLVER: schema ->
                      fusion-resolver lookup, needed by fusion.py but
                      depends only on input_layer.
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
"""

from .models import (
    CandidateValue,
    MatchStatus,
    SourceMatch,
    EntityMatchResult,
    ExtractionResult,
)
from .resolver import resolver_name_for, TYPE_DEFAULT_RESOLVER
from .llm import (
    build_llm,
    estimate_cost,
    invoke_structured_with_fallback,
    invoke_with_retry,
    TokenCountHandler,
    DEFAULT_OPENAI_MODEL,
    DEFAULT_OPENROUTER_MODEL,
    MAX_TOKENS,
)
from .source_context import (
    SourceMeta,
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

__all__ = [
    # models.py
    "CandidateValue",
    "MatchStatus",
    "SourceMatch",
    "EntityMatchResult",
    "ExtractionResult",
    # resolver.py
    "resolver_name_for",
    "TYPE_DEFAULT_RESOLVER",
    # llm.py
    "build_llm",
    "estimate_cost",
    "invoke_structured_with_fallback",
    "invoke_with_retry",
    "TokenCountHandler",
    "DEFAULT_OPENAI_MODEL",
    "DEFAULT_OPENROUTER_MODEL",
    "MAX_TOKENS",
    # source_context.py
    "SourceMeta",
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
]