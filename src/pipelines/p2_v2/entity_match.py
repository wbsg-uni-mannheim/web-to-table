"""
entity_match.py

Stage 1 of P2-V2: entity matching.
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional, Set

from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field
from dotenv import load_dotenv

from input_layer.models import AttributeSchema, Entity
from .models import EntityMatchResult, SourceMatch
from .helpers import (
    TokenCountHandler,
    build_llm,
    build_prefilled_block,
    estimate_cost,
    invoke_structured_with_fallback,
    _DEFAULT_MODELS,
    MAX_TOKENS,
)

load_dotenv()
logger = logging.getLogger(__name__)

DEFAULT_MATCH_THRESHOLD = 0.5   # conservative: uncertain conflicts are dropped

_PROMPT_TEMPLATE = """\
You are an entity-disambiguation expert.

## Target entity
Name: {entity_name}
Type: {entity_type}
Known context (for disambiguation):
{prefill_block}

## Sources to evaluate
{context}

## Task
For each source, decide whether it references the target entity above.

Classify each source as:
- "conflict": the source POSITIVELY indicates a DIFFERENT entity (e.g.
  different SKU/model, disambiguating qualifier, or explicit identification
  of another entity). Ambiguity or missing details alone are never
  "conflict".
- "match": the source references the target, fully or partially (e.g.
  last name, model family without submodel, an abbreviated form), and nothing
  in the source pointing to a different entity of a different type.
- "no_signal": the source does not mention the target entity at all,
  in any form.

For each source also record:
- confidence: 0.0-1.0, reflecting how certain you are in the classification.
- match_reason: a compact (one sentence) explaining the decision, referencing the
  specific text that drove it.
- found_identifier: the exact identifier found in the source that drove
  your decision, null if there's nothing specific to point to.

Return ONLY JSON (no markdown fences, no commentary):
{{
  "source_matches": [
    {{
      "source_index": <int>,
      "source_url": "<str>",
      "match_status": "match"|"conflict"|"no_signal",
      "confidence": <float>,
      "match_reason": "<str>",
      "found_identifier": <str|null>
    }}
  ]
}}
"""


def _split_sources(context: str) -> Dict[int, str]:
    """Parse a flat context string into {source_index: full_block_text}.
    Shared block-splitting logic used both here and by filter_context() —
    keeps source numbering consistent across stages."""
    blocks: Dict[int, List[str]] = {}
    current_lines: List[str] = []
    current_index: Optional[int] = None

    def _flush():
        if current_lines and current_index is not None:
            blocks[current_index] = current_lines[:]

    for line in context.splitlines():
        stripped = line.strip()
        if stripped.startswith("[Source "):
            _flush()
            try:
                current_index = int(stripped.split("]")[0].replace("[Source ", ""))
            except ValueError:
                current_index = None
            current_lines = [line]
        else:
            current_lines.append(line)
    _flush()

    return {idx: "\n".join(lines) for idx, lines in blocks.items()}


def filter_context(context: str, matching_indices: Set[int]) -> str:
    """Return only the sources whose index is in matching_indices, preserving
    numbering so extraction prompts stay consistent with entity_match provenance."""
    if not matching_indices:
        return ""
    blocks = _split_sources(context)
    return "\n\n".join(blocks[idx] for idx in sorted(blocks) if idx in matching_indices)


class _MatchOut(BaseModel):
    source_index:     int
    source_url:       str
    match_status:     str  # "match" | "conflict" | "no_signal"
    confidence:       float
    match_reason:     str = ""
    found_identifier: Optional[str] = None


class _EntityMatchOut(BaseModel):
    source_matches: List[_MatchOut] = Field(default_factory=list)


class EntityMatchChain:
    """
    Scores each retrieved source document against the target entity, using
    the FULL source text so identifying markers anywhere in the page can be
    found. Sources classified "conflict" are dropped; "match" and "no_signal"
    both pass through to extraction.
    """

    def __init__(
        self,
        *,
        provider: str = "openrouter",
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        max_tokens: int = MAX_TOKENS,
        match_threshold: float = DEFAULT_MATCH_THRESHOLD,
    ) -> None:
        provider        = provider.strip().lower()
        self._llm       = build_llm(provider, api_key, model, max_tokens)
        self._prompt    = ChatPromptTemplate.from_template(_PROMPT_TEMPLATE)
        self.provider   = provider
        self.model      = model or _DEFAULT_MODELS[provider]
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
    ) -> EntityMatchResult:
        """
        Label each source in context as match / conflict / no_signal against
        the target entity.
        """
        attr_key_map  = {a.key: a for a in all_attrs}
        prefill_block = build_prefilled_block(entity, attr_key_map)

        prompt_vars = {
            "entity_name":   entity.name,
            "entity_type":   entity_type or "unknown",
            "prefill_block": prefill_block,
            "context":       context,
        }
        prompt_value   = self._prompt.invoke(prompt_vars)
        handler        = TokenCountHandler()
        if self.provider == "openai":
            structured_llm = self._llm.with_structured_output(_EntityMatchOut, method="function_calling")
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

        in_tok  = handler.input_tokens
        out_tok = handler.output_tokens
        cost    = estimate_cost(self.model, in_tok, out_tok)

        logger.info(
            "EntityMatchChain %r | in=%d out=%d tokens | cost=$%.6f",
            entity.name, in_tok, out_tok, cost,
        )

        if error or llm_out is None:
            return EntityMatchResult(
                prompt=prompt_value.to_messages()[0].content,
                llm_input_tokens=in_tok,
                llm_output_tokens=out_tok,
                llm_cost_usd=cost,
                error=error or "LLM returned no output",
            )

        source_matches = [
            SourceMatch(
                source_index=m.source_index,
                source_url=m.source_url,
                match_status=m.match_status,
                confidence=m.confidence,
                match_reason=m.match_reason,
                found_identifier=m.found_identifier,
            )
            for m in llm_out.source_matches
        ]

        n_match = sum(1 for m in source_matches if m.is_match)
        logger.info(
            "EntityMatch %r | %d/%d sources kept (match+no_signal)",
            entity.name, n_match, len(source_matches),
        )

        return EntityMatchResult(
            source_matches=source_matches,
            prompt=prompt_value.to_messages()[0].content,
            llm_input_tokens=in_tok,
            llm_output_tokens=out_tok,
            llm_cost_usd=cost,
        )