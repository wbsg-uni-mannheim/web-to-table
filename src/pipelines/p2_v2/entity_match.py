"""
entity_match.py

Stage 1 of P2-V2: entity matching.

"""

from __future__ import annotations

import logging
import os
import re
from typing import Dict, List, Optional, Set

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field
from dotenv import load_dotenv

from input_layer.models import Entity
from .models import EntityMatchResult, SourceMatch
from .extraction import (
    _build_llm,
    _invoke_with_retry,
    _TokenCountHandler,
    estimate_cost,
    _DEFAULT_MODELS,
    MAX_TOKENS,
)

load_dotenv()
logger = logging.getLogger(__name__)

DEFAULT_MATCH_THRESHOLD = 0.5   # conservative: uncertain sources are dropped


# ---------------------------------------------------------------------------
# Prompt
#
# Receives the FULL source context (same text extraction will later see) —
# identifying markers (SKU, full name, etc.) can appear anywhere in a page,
# not just near the top, so no truncation is applied here.
# Prefilled categorical/temporal cells are passed as disambiguation context.

# city name can be Milan Tennessee so if it is Milan in Europe context it is conflict. athlete name can show up with just last name or a very generic name (e.g., John Smith but with type: athlete) should still be counted. smartphone name can show up with matched general name (e.g., Samsung Galaxy S22 Ultra 5G without the specific model) should still be counted.
# definition of each option should be more clear: match (e.g., something like an identifier in the source confirms the source mentions the target entity, or some other better writing style)...
# the source can be very general, like US Winter Olympics Athlete Team preparation, but the last name of one athlete showed up with the sport he is competing in. This source should be kept of course.

# ---------------------------------------------------------------------------

_PROMPT_TEMPLATE = """\
You are an entity-disambiguation expert.

## Target entity
Name: {entity_name}
Type: {entity_type}
Known context (use for disambiguation):
{prefill_block}

## Sources to evaluate
{context}

## Task
For each source, decide whether it references the target entity above.

Classify each source as:
- "conflict": the source POSITIVELY indicates a DIFFERENT entity (e.g. 
  different SKU/model, disambiguating qualifier, or explicit identification 
  of another person or product). Ambiguity or missing details alone are never
  "conflict".
- "match": the source references the target, fully or partially (e.g.
  last name, model family without submodel, an abbreviated form), and nothing 
  in the source pointing to a different entity of different type.
- "no_signal": the source does not mention the target entity at all,
  in any form.

For each source also record:
- found_identifier: the exact identifier found in the source that
  drove your decision, null if there's nothing specific to point to.
- confidence: 0.0-1.0, reflecting how certain you are in the
  classification, not just the presence of a match.
- match_reason: one sentence explaining the decision, referencing the
  specific text that drove it.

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


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _build_prefill_block(prefilled_values: Dict[str, str]) -> str:
    """
    Format categorical/temporal prefilled cells as disambiguation context.
    Numerical values are excluded — a population count doesn't help identify
    which Berlin we mean (it might appear in both).
    """
    if not prefilled_values:
        return ""
    lines = []
    for k, v in prefilled_values.items():
        lines.append(f"  {k}: {v}")
    return "\n".join(lines)


def _split_sources(context: str) -> Dict[int, str]:
    """
    Parse a flat context string into {source_index: full_block_text}.
    Shared block-splitting logic used by both this module (to build the
    prompt) and filter_context() (to build the extraction-stage context) —
    keeps source numbering consistent across stages.
    """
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
    """
    Return a new context string containing only the sources whose index is in
    matching_indices. Source numbering is preserved so extraction prompts stay
    consistent with entity_match provenance.

    If matching_indices is empty (all sources dropped), returns an empty string
    so the extraction stage can short-circuit cleanly.
    """
    if not matching_indices:
        return ""
    blocks = _split_sources(context)
    return "\n\n".join(
        blocks[idx] for idx in sorted(blocks) if idx in matching_indices
    )


# ---------------------------------------------------------------------------
# LLM output schema
# ---------------------------------------------------------------------------

class _MatchOut(BaseModel):
    source_index:     int
    source_url:       str
    match_status:      str  # "match" | "conflict" | "no_signal"
    confidence:       float
    match_reason:     str = ""
    found_identifier: Optional[str] = None


class _EntityMatchOut(BaseModel):
    source_matches: List[_MatchOut] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# EntityMatchChain
# ---------------------------------------------------------------------------

class EntityMatchChain:
    """
    Scores each retrieved source document against the target entity, using
    the FULL source text (not a truncated summary) so identifying markers
    anywhere in the page can be found.

    Sources with match_status == "conflict" and confidence >= threshold are
    dropped. "match" and "no_signal" sources both pass through to extraction —
    see SourceMatch.match_status for downstream fusion weighting.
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
        provider = provider.strip().lower()
        self._llm       = _build_llm(provider, api_key, model, max_tokens)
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
        prefilled_values: Optional[Dict[str, str]] = None,
    ) -> EntityMatchResult:
        """
        Label each source in the context as match / conflict / no_signal
        against the target entity. Returns EntityMatchResult; build the
        set of indices to keep (match + no_signal) and pass to filter_context()
        to get the cleaned context for the extraction stage.
        """
        prefill_block = _build_prefill_block(prefilled_values or {})

        prompt_vars = {
            "entity_name": entity.name,
            "entity_type": entity_type or "unknown",
            "prefill_block": prefill_block,
            "context": context,
        }

        prompt_value   = self._prompt.invoke(prompt_vars)
        handler        = _TokenCountHandler()
        structured_llm = self._llm.with_structured_output(_EntityMatchOut)

        llm_out: Optional[_EntityMatchOut] = None
        error: Optional[str] = None

        try:
            llm_out = _invoke_with_retry(
                lambda: structured_llm.invoke(
                    prompt_value,
                    config={"callbacks": [handler]},
                ),
                entity_name=entity.name,
                stage="EntityMatchChain structured",
            )
        except Exception as exc:
            logger.warning(
                "EntityMatch structured output failed for %r — retrying raw. Error: %s",
                entity.name, exc,
            )
            try:
                raw_msg = _invoke_with_retry(
                    lambda: self._llm.invoke(prompt_value, config={"callbacks": [handler]}),
                    entity_name=entity.name,
                    stage="EntityMatchChain raw",
                )
                raw_text = raw_msg.content if hasattr(raw_msg, "content") else str(raw_msg)

                clean = re.sub(r"```(?:json)?|```", "", raw_text)
                start, end = clean.find("{"), clean.rfind("}")
                if start == -1 or end == -1:
                    error = f"No JSON found in entity match response: {raw_text[:200]}"
                else:
                    json_str = clean[start:end + 1]
                    json_str = re.sub(r"[\x00-\x1f]", " ", json_str)
                    try:
                        llm_out = _EntityMatchOut.model_validate_json(json_str)
                    except Exception:
                        import json as _json
                        llm_out = _EntityMatchOut.model_validate(_json.loads(json_str))
            except Exception as exc2:
                error = f"Entity match raw fallback failed: {exc2}"

        in_tok  = handler.input_tokens
        out_tok = handler.output_tokens
        cost    = estimate_cost(self.model, in_tok, out_tok)

        logger.info(
            "EntityMatchChain %r | in=%d out=%d tokens | cost=$%.6f",
            entity.name, in_tok, out_tok, cost,
        )

        if error or llm_out is None:
            return EntityMatchResult(
                entity_name=entity.name,
                prompt=prompt_value.to_messages()[0].content,
                llm_input_tokens=in_tok,
                llm_output_tokens=out_tok,
                llm_cost_usd=cost,
                error=error or "LLM returned no output",
            )

        source_matches: List[SourceMatch] = []
        for m in llm_out.source_matches:
            is_conflict = m.match_status == "conflict" and m.confidence >= self._threshold
            include = not is_conflict   # "match" and "no_signal" both pass through
            source_matches.append(SourceMatch(
                source_index=m.source_index,
                source_url=m.source_url,
                is_match=include,
                match_status=m.match_status,
                confidence=m.confidence,
                match_reason=m.match_reason,
                found_identifier=m.found_identifier,
            ))

        n_match = sum(1 for m in source_matches if m.is_match)
        logger.info(
            "EntityMatch %r | %d/%d sources kept (match+no_signal)",
            entity.name, n_match, len(source_matches),
        )

        return EntityMatchResult(
            entity_name=entity.name,
            source_matches=source_matches,
            prompt=prompt_value.to_messages()[0].content,
            llm_input_tokens=in_tok,
            llm_output_tokens=out_tok,
            llm_cost_usd=cost,
        )