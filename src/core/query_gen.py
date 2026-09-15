"""
core/query_gen.py

Pipeline-agnostic: generates a single free-form web search query for one
attribute on one entity, given what's been tried already and why it
wasn't enough.

Why this exists instead of reusing web_retrieval.query_builder's
build_cell_query: that's a deterministic template, fine for P1's static
single-hop retrieval. P3's whole premise is that the *agent* decides what
to search next once templated retrieval has already failed -- reusing the
template would make P3 functionally identical to P1 with better attribute
ordering, not an agentic query planner. So this is a genuine LLM call,
built the same way as EntityMatchChain / ExtractionChain: ChatPromptTemplate
+ TokenCountHandler + invoke_structured_with_fallback, same retry/stamping
plumbing, same logging shape.
"""

from __future__ import annotations

import logging
from typing import Optional

from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel
from dotenv import load_dotenv

from input_layer.models import AttributeSchema, Entity
from core.llm import (
    default_model_for,
    TokenCountHandler,
    build_llm,
    estimate_cost,
    invoke_structured_with_fallback,
    MAX_TOKENS,
)
from core.models import QueryGenerationResult
from core.prompt_helpers import build_prefilled_block, build_schema_block

load_dotenv()
logger = logging.getLogger(__name__)


_PROMPT_TEMPLATE = """\
## Task
You are the query-planning step of a research agent. Perceive the current search state for the attribute below, reason about what's still missing, and plan one improved query.

1. PERCEIVE: review the candidates found so far and the search status below, including why it remains insufficient.

2. REASON & PLAN: determine if this attribute needs multi-hop reasoning, or direct lookup.
   - Multi-hop: identify every sub-fact needed. E.g. "athlete's coach from the same country as the athlete" decomposes into: "look up the athlete's nationality, the coach's name, and the coach's nationality".
   - Direct lookup: identify the best unexplored angle instead (rephrasing, a narrower sub-question, a named source type).

3. QUERY: write ONE new query enacting the plan, as a single natural-language question or sentence. If multi-hop, name every sub-fact so one search can surface them together, phrased as one coherent question. Do not repeat or trivially reword a prior query. Do not embed your own knowledge of facts (names, countries, dates, results) into the query, only use your reasoning to decide what sub-facts are needed. Do not target the excluded source domains listed below. Do not name or target a specific publication, website, or source in the query — phrase it so any independent web source could answer it.

Return ONLY JSON (no markdown fences, no commentary):
{{
  "reasoning": "<one compact clause: sub-facts identified, or the angle chosen>",
  "query": "<str>"
}}

---

## Entity
Name: {entity_name}
Type: {entity_type}

## Known values
{prefilled_block}

## Target attribute
{schema_block}

## Candidates found so far
{memory_snippet}

## Excluded sources
{excluded_domains_block}

## Search status
{search_status_block}
"""


class _QueryGenOut(BaseModel):
    reasoning: str = ""
    query: str


class QueryGenerationChain:
    """
    Generates a single free-form query for one attribute on one entity.
    Constructor/run shape mirrors EntityMatchChain / ExtractionChain so
    P3's runner wires all three up identically.
    """

    def __init__(
        self,
        *,
        provider: str = "openrouter",
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        max_tokens: int = MAX_TOKENS,
        prompt_cache_key: Optional[str] = None,
    ) -> None:
        provider      = provider.strip().lower()
        self._llm     = build_llm(provider, api_key, model, max_tokens, prompt_cache_key=prompt_cache_key)
        self._prompt  = ChatPromptTemplate.from_template(_PROMPT_TEMPLATE)
        self.provider = provider
        self.model = model or default_model_for(provider)
        logger.info("QueryGenerationChain ready | provider=%s | model=%s", self.provider, self.model)

    def run(
        self,
        *,
        entity: Entity,
        entity_type: str,
        attr: AttributeSchema,
        search_status_block: str,
        memory_snippet: str = "",
        excluded_domains_block: str = "",
    ) -> QueryGenerationResult:
        prompt_vars = {
            "entity_name":         entity.name,
            "entity_type":         entity_type or "unknown",
            "prefilled_block":     build_prefilled_block(entity, {attr.key: attr}),
            "schema_block":        build_schema_block([attr]),
            "memory_snippet":      memory_snippet or "(no candidate)",
            "excluded_domains_block": excluded_domains_block or "(none)",
            "search_status_block": search_status_block,
        }
        prompt_value = self._prompt.invoke(prompt_vars)
        handler      = TokenCountHandler()

        if self.provider == "openai":
            structured_llm = self._llm.with_structured_output(_QueryGenOut, method="json_mode") #function_calling
        else:
            structured_llm = self._llm.with_structured_output(_QueryGenOut)

        error: Optional[str] = None
        llm_out: Optional[_QueryGenOut] = None
        try:
            llm_out = invoke_structured_with_fallback(
                llm=self._llm,
                structured_llm=structured_llm,
                prompt_value=prompt_value,
                output_model=_QueryGenOut,
                entity_name=entity.name,
                stage="QueryGenerationChain",
                handler=handler,
            )
        except Exception as exc:
            error = str(exc)

        in_tok     = handler.input_tokens
        out_tok    = handler.output_tokens
        cached_tok = handler.cached_input_tokens
        cost       = estimate_cost(self.model, in_tok, out_tok, cached_tok)

        logger.info(
            "QueryGenerationChain %r/%r | in=%d (cached=%d) out=%d tokens | cost=$%.6f",
            entity.name, attr.key, in_tok, cached_tok, out_tok, cost,
        )

        if error or llm_out is None:
            return QueryGenerationResult(
                query="",
                reasoning="",
                prompt=prompt_value.to_messages()[0].content,
                llm_input_tokens=in_tok,
                llm_cached_input_tokens=cached_tok,
                llm_output_tokens=out_tok,
                llm_cost_usd=cost,
                error=error or "LLM returned no output",
            )

        return QueryGenerationResult(
            query=llm_out.query.strip(),
            reasoning=llm_out.reasoning.strip(),
            prompt=prompt_value.to_messages()[0].content,
            llm_input_tokens=in_tok,
            llm_cached_input_tokens=cached_tok,
            llm_output_tokens=out_tok,
            llm_cost_usd=cost,
        )