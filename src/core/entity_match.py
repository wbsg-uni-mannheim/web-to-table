"""
Entity matching: removes retrieved sources about a different entity
before extraction.

A search engine returns pages that are relevant to a query, not
necessarily about the intended entity (e.g. Berlin, New Hampshire, for
Berlin, Germany). Each source is labelled against the target entity:

- "match": refers to the target, also partially or by alias,
- "conflict": positively identifies a different entity,
- "no_signal": does not mention the target.

Only a conflict removes a source, since keeping a page that does not
mention the entity is cheap, while discarding a relevant page is
expensive. A conflict below the confidence threshold is downgraded to
no_signal. In query-aware mode (cell searches: P1 and P3 cell turns), a
source also counts as a match if it is needed to answer the query. Entity
searches (P2 and P3 entity turns) use entity-only mode, without the query.
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional

from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field
from dotenv import load_dotenv

from input_layer.models import AttributeSchema, Entity
from core.llm import (
    TokenCountHandler,
    build_llm,
    default_model_for,
    estimate_cost,
    invoke_structured_with_fallback,
    MAX_TOKENS,
    supports_explicit_cache,
)
from core.source_context import filter_context, split_sources
from core.models import EntityMatchResult, SourceMatch, SourceMeta
from core.prompt_helpers import build_prefilled_block, SHARED_PREFIX_TEMPLATE, build_cached_messages

load_dotenv()
logger = logging.getLogger(__name__)

# A conflict below this confidence is downgraded to no_signal, so the
# source is kept.
DEFAULT_MATCH_THRESHOLD = 0.6

# Task suffix. The prompt is SHARED_PREFIX_TEMPLATE (entity, known values,
# sources) followed by this suffix. Matching writes the prefix to the input
# cache, and extraction reads it only if it receives the byte-identical
# context string, i.e. when matching removed no source.
_PROMPT_TEMPLATE = """\

{query_context_block}
---

## Task
You are an entity-matching expert. Classify each source's relationship to the target entity{query_line} above.

- "conflict": source POSITIVELY identifies a DIFFERENT entity (different model/SKU, disambiguating qualifier, explicit ID of another entity){query_conflict_clause}. Ambiguity or missing detail alone is never "conflict".
- "match": source references the target (fully, partially, by alias, or abbreviation), with nothing pointing to a different entity{query_match_clause}.
- "no_signal": source does not mention the target entity{query_no_signal_clause}.

Also record confidence (0.0-1.0) and, only for "conflict", a compact conflict_reason (else "").

Return ONLY JSON (no markdown fences, no commentary):
{{
  "source_matches": [
    {{
      "source_index": <int>,
      "match_status": "match"|"conflict"|"no_signal",
      "confidence": <float>,
      "conflict_reason": "<str>"
    }}
  ]
}}
"""


# Model output schemas. They carry no docstrings on purpose: a docstring
# becomes the schema description sent to the model with structured output.
class _MatchOut(BaseModel):
    source_index:    int
    match_status:    str  # "match" | "conflict" | "no_signal"
    confidence:      float
    conflict_reason: str = ""


class _EntityMatchOut(BaseModel):
    source_matches: List[_MatchOut] = Field(default_factory=list)


class EntityMatchChain:
    """Labels each retrieved source against the target entity in one call.

    Args:
        provider: "openai" or "openrouter".
        api_key: Provider API key (falls back to the environment).
        model: Model name (falls back to the provider default).
        max_tokens: Maximum output tokens.
        match_threshold: A conflict below this confidence is downgraded to
            no_signal.
        prompt_cache_key: OpenAI prompt-cache routing key.

    The shared prefix always carries a cache breakpoint when the model
    supports explicit caching, so that extraction can read it.
    """

    def __init__(
        self,
        *,
        provider: str = "openrouter",
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        max_tokens: int = MAX_TOKENS,
        match_threshold: float = DEFAULT_MATCH_THRESHOLD,
        prompt_cache_key: Optional[str] = None,
    ) -> None:
        provider        = provider.strip().lower()
        self._llm       = build_llm(provider, api_key, model, max_tokens, prompt_cache_key=prompt_cache_key)
        self._suffix    = _PROMPT_TEMPLATE
        self.provider   = provider
        self.model      = model or default_model_for(provider)
        self._use_breakpoint = supports_explicit_cache(provider, self.model)
        self._threshold = match_threshold
        logger.info(
            "EntityMatchChain ready | provider=%s | model=%s | threshold=%.2f",
            self.provider, self.model, self._threshold,
        )

    def run(
        self,
        *,
        entity: Entity,
        entity_type: str,
        context: str,
        all_attrs: List[AttributeSchema],
        source_index: Dict[int, SourceMeta],
        query: Optional[str] = None,
    ) -> EntityMatchResult:
        """Label every source in context as match, conflict or no_signal.

        Args:
            entity: The target entity.
            entity_type: Entity type shown in the prompt ("unknown" if empty).
            context: Formatted [Source N] blocks.
            all_attrs: All schema attributes, used to label known values.
            source_index: {source_number: SourceMeta} for the same context,
                from build_source_index(). Supplies source_url.
            query: The search query, for query-aware mode (cell searches).
                None for entity searches.

        Returns:
            One SourceMatch per entry of source_index, sorted by number.
            Confidence is clamped to [0, 1]. An invalid status or a conflict
            below the threshold becomes no_signal. Indices the model
            invented or repeated are dropped (first kept). Sources the model
            omitted are added as no_signal with confidence 0.0. On failure,
            returns a result with error set and no decisions. Never raises.
        """
        attr_key_map  = {a.key: a for a in all_attrs}
        prefilled_block = build_prefilled_block(entity, attr_key_map)

        query_context_block = (
            f"## Query\n{query}\n"
            if query else ""
        )

        if query:
            query_line = " and the query"
            query_conflict_clause = ", and that entity is not needed to answer the query"
            query_match_clause = ", OR the source is needed to answer the query even without naming the target entity"
            query_no_signal_clause = " nor information needed to answer the query"
        else:
            query_line = ""
            query_conflict_clause = "" 
            query_match_clause = ""
            query_no_signal_clause = ""

        prompt_vars = {
            "entity_name":     entity.name,
            "entity_type":     entity_type or "unknown",
            "prefilled_block": prefilled_block,
            "context":         context,
            "query_context_block":    query_context_block,
            "query_line":             query_line,
            "query_conflict_clause":  query_conflict_clause,
            "query_match_clause":     query_match_clause,
            "query_no_signal_clause": query_no_signal_clause,
        }
        prefix       = SHARED_PREFIX_TEMPLATE.format(**prompt_vars)
        suffix       = self._suffix.format(**prompt_vars)
        prompt_value = build_cached_messages(prefix, suffix, breakpoint=self._use_breakpoint)
        prompt_text  = prefix + suffix
        handler        = TokenCountHandler()
        if self.provider == "openai":
            structured_llm = self._llm.with_structured_output(_EntityMatchOut, method="json_mode")
        else:
            structured_llm = self._llm.with_structured_output(_EntityMatchOut)

        error: Optional[str] = None
        llm_out: Optional[_EntityMatchOut] = None
        try:
            llm_out = invoke_structured_with_fallback(
                llm=self._llm,
                structured_llm=structured_llm,
                prompt_value=prompt_value,
                output_model=_EntityMatchOut,
                entity_name=entity.name,
                stage="EntityMatchChain",
                handler=handler,
            )
        except Exception as exc:
            error = str(exc)

        in_tok     = handler.input_tokens
        out_tok    = handler.output_tokens
        cached_tok = handler.cached_input_tokens
        write_tok  = handler.cache_write_tokens
        cost       = estimate_cost(self.model, in_tok, out_tok, cached_tok, write_tok)

        logger.info(
            "EntityMatchChain %r | in=%d (cached=%d) out=%d tokens | cost=$%.6f",
            entity.name, in_tok, cached_tok, out_tok, cost,
        )

        if error or llm_out is None:
            return EntityMatchResult(
                prompt=prompt_text,
                llm_input_tokens=in_tok,
                llm_cached_input_tokens=cached_tok,
                llm_cache_write_tokens=write_tok,
                llm_output_tokens=out_tok,
                llm_cost_usd=cost,
                error=error or "LLM returned no output",
            )

        source_matches: List[SourceMatch] = []
        for m in llm_out.source_matches:
            match_status    = m.match_status
            conflict_reason = m.conflict_reason
            confidence      = max(0.0, min(1.0, m.confidence))

            if match_status not in ("match", "conflict", "no_signal"):
                logger.warning(
                    "EntityMatch %r | source %d — invalid match_status %r, downgrading to no_signal",
                    entity.name, m.source_index, match_status,
                )
                match_status    = "no_signal"
                conflict_reason = ""

            if match_status == "conflict" and confidence < self._threshold:
                logger.info(
                    "EntityMatch %r | source %d — low-confidence conflict (%.2f < %.2f), downgrading to no_signal",
                    entity.name, m.source_index, confidence, self._threshold,
                )
                match_status    = "no_signal"
                conflict_reason = ""

            source_matches.append(
                SourceMatch(
                    source_index=m.source_index,
                    source_url=(source_index.get(m.source_index).url if m.source_index in source_index else None),
                    match_status=match_status,
                    confidence=confidence,
                    conflict_reason=conflict_reason,
                )
            )

        # Keep only real indices (first occurrence), fill omitted ones as no_signal.
        seen: set[int] = set()
        cleaned: List[SourceMatch] = []
        for sm in source_matches:
            if sm.source_index in source_index and sm.source_index not in seen:
                seen.add(sm.source_index)
                cleaned.append(sm)
        for idx in sorted(source_index):
            if idx not in seen:
                cleaned.append(SourceMatch(
                    source_index=idx, source_url=source_index[idx].url,
                    match_status="no_signal", confidence=0.0,
                ))
        source_matches = sorted(cleaned, key=lambda s: s.source_index)

        n_match = sum(1 for m in source_matches if m.is_match)
        logger.info(
            "EntityMatch %r | %d/%d sources kept (match+no_signal)",
            entity.name, n_match, len(source_matches),
        )

        return EntityMatchResult(
            source_matches=source_matches,
            prompt=prompt_text,
            llm_input_tokens=in_tok,
            llm_cached_input_tokens=cached_tok,
            llm_cache_write_tokens=write_tok,
            llm_output_tokens=out_tok,
            llm_cost_usd=cost,
        )