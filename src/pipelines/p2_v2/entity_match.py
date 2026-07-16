"""
entity_match.py

Stage 1 of P2-V2: entity matching.

Runs BEFORE extraction. Determines which of the retrieved source documents
actually describe the target entity, then returns a filtered context string
containing only the matching sources for the extraction stage.

This ordering means:
  - ExtractionChain only ever sees sources about the right entity — no wasted
    tokens on wrong-entity pages, no need to tell the LLM "ignore irrelevant sources".
  - Entity matching and attribute coverage are cleanly separated concerns:
      entity_match.py answers "is this source about the right entity?"
      extraction.py answers "what attribute values are in these sources?"

Adapts the Steiner et al. (2026) entity-matching approach: the LLM labels each
source as match / non-match with a confidence score. Sources below the confidence
threshold are treated as non-match even if is_match=True (conservative default).

Provider/model setup mirrors extraction.py (and P2-V1's chain.py) exactly.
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

DEFAULT_MATCH_THRESHOLD = 0.6   # conservative: uncertain sources are dropped


# ---------------------------------------------------------------------------
# Prompt
#
# Receives short per-source summaries (not full document content) — the LLM
# only needs enough text to judge entity identity, not attribute values.
# Prefilled categorical/temporal cells are passed as disambiguation context.
# ---------------------------------------------------------------------------

_PROMPT_TEMPLATE = """\
You are an entity-disambiguation expert.

## Target entity
Name : {entity_name}
Type : {entity_type}
{prefill_block}

## Sources to evaluate
{source_summaries}

## Instructions
For each source:
1. Look for an explicit identifying marker for the entity (model number/SKU,
   full official name, unique code, etc.) — not general attribute values.
2. Classify:
   - "match": an identifier or unambiguous name confirms this IS the target entity.
   - "conflict": an identifier or unambiguous name confirms this is a DIFFERENT entity/variant (e.g. a different SKU, a different city with the same name, a different person).
   - "no_signal": no identifying marker is present to confirm or rule out the target entity. Do NOT guess based on overlapping attribute values alone.

Be conservative: only use "conflict" when you found positive evidence of a
different identity, not merely an incomplete or ambiguous page.

Return ONLY JSON (no markdown fences):
{{
  "source_matches": [
    {{
      "source_index": <int>,
      "source_url": "<str>",
      "match_status": "match"|"conflict"|"no_signal",
      "confidence": <float>,
      "match_reason": "<str>",
      "entity_variant": <str|null>,
      "found_identifier": <str|null>
    }}
  ]
}}
"""


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _build_source_summaries(context: str, max_chars_per_source: int = 400) -> str:
    """
    Re-formats the flat context string into short per-source headers.
    The LLM only needs enough text to judge entity identity, not full content.
    """
    blocks: List[str] = []
    current_lines: List[str] = []
    current_index: Optional[int] = None

    for line in context.splitlines():
        stripped = line.strip()
        if stripped.startswith("[Source "):
            if current_lines and current_index is not None:
                text = " ".join(current_lines)[:max_chars_per_source]
                blocks.append(f"[Source {current_index}] {text}…")
            try:
                current_index = int(stripped.split("]")[0].replace("[Source ", ""))
            except ValueError:
                current_index = len(blocks) + 1
            current_lines = [stripped]
        else:
            current_lines.append(stripped)

    if current_lines and current_index is not None:
        text = " ".join(current_lines)[:max_chars_per_source]
        blocks.append(f"[Source {current_index}] {text}…")

    return "\n\n".join(blocks) if blocks else context[:1000]


def _build_prefill_block(prefilled_values: Dict[str, str]) -> str:
    """
    Format categorical/temporal prefilled cells as disambiguation context.
    Numerical values are excluded — a population count doesn't help identify
    which Berlin we mean (it might appear in both).
    """
    if not prefilled_values:
        return ""
    lines = ["Known context (use for disambiguation):"]
    for k, v in prefilled_values.items():
        lines.append(f"  {k}: {v}")
    return "\n".join(lines)


def filter_context(context: str, matching_indices: Set[int]) -> str:
    """
    Return a new context string containing only the sources whose index is in
    matching_indices. The source numbering is preserved ([Source N] stays as-is)
    so extraction prompts remain consistent with entity_match provenance.

    If matching_indices is empty (all sources dropped), returns an empty string
    so the extraction stage can short-circuit cleanly.
    """
    if not matching_indices:
        return ""

    blocks: List[str] = []
    current_lines: List[str] = []
    current_index: Optional[int] = None

    for line in context.splitlines():
        stripped = line.strip()
        if stripped.startswith("[Source "):
            # Flush previous block if it was a match
            if current_lines and current_index is not None:
                if current_index in matching_indices:
                    blocks.append("\n".join(current_lines))
            try:
                current_index = int(stripped.split("]")[0].replace("[Source ", ""))
            except ValueError:
                current_index = None
            current_lines = [line]  # preserve original formatting
        else:
            current_lines.append(line)

    # Flush last block
    if current_lines and current_index is not None:
        if current_index in matching_indices:
            blocks.append("\n".join(current_lines))

    return "\n\n".join(blocks)


# ---------------------------------------------------------------------------
# LLM output schema
# ---------------------------------------------------------------------------

class _MatchOut(BaseModel):
    source_index:   int
    source_url:     str
    match_status:   str  # "match" | "conflict" | "no_signal"
    confidence:     float
    match_reason:   str = ""
    entity_variant: Optional[str] = None


class _EntityMatchOut(BaseModel):
    source_matches: List[_MatchOut] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# EntityMatchChain
# ---------------------------------------------------------------------------

class EntityMatchChain:
    """
    Scores each retrieved source document against the target entity.
    Sources with confidence < match_threshold are treated as non-match.

    Call run() first, then use the returned EntityMatchResult.matching_indices
    with filter_context() to build the cleaned context for ExtractionChain.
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
        Label each source in the context as matching or not matching the target entity.
        Returns EntityMatchResult; use .matching_indices with filter_context() to get
        the cleaned context for the extraction stage.
        """
        source_summaries = _build_source_summaries(context)
        prefill_block    = _build_prefill_block(prefilled_values or {})

        prompt_vars = {
            "entity_name":      entity.name,
            "entity_type":      entity_type or "unknown",
            "prefill_block":    prefill_block,
            "source_summaries": source_summaries,
        }

        prompt_value   = self._prompt.invoke(prompt_vars)
        handler        = _TokenCountHandler()
        structured_llm = self._llm.with_structured_output(_EntityMatchOut)

        llm_out: Optional[_EntityMatchOut] = None
        error: Optional[str] = None

        try:
            # Structured output with retry — handles 429 / 5xx transparently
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
                # Raw fallback with retry — for models that ignore structured output
                raw_msg = _invoke_with_retry(
                    lambda: self._llm.invoke(prompt_value, config={"callbacks": [handler]}),
                    entity_name=entity.name,
                    stage="EntityMatchChain raw",
                )
                raw_text = raw_msg.content if hasattr(raw_msg, "content") else str(raw_msg)

                # Strip markdown fences
                clean = re.sub(r"```(?:json)?|```", "", raw_text)

                # Extract outermost JSON object
                start, end = clean.find("{"), clean.rfind("}")
                if start == -1 or end == -1:
                    error = f"No JSON found in entity match response: {raw_text[:200]}"
                else:
                    json_str = clean[start:end + 1]
                    # Strip control characters that break JSON parsers
                    # (free models occasionally embed \u0000-\u001F inside strings)
                    json_str = re.sub(r"[\x00-\x1f]", " ", json_str)
                    try:
                        llm_out = _EntityMatchOut.model_validate_json(json_str)
                    except Exception:
                        # Last resort: json.loads (more lenient) then validate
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
            include = not is_conflict          # match + no_signal both pass through
            source_matches.append(SourceMatch(
                source_index=m.source_index,
                source_url=m.source_url,
                is_match=include,               # keep field name for compatibility
                match_status=m.match_status,    # new: preserve for downstream weighting
                confidence=m.confidence,
                match_reason=m.match_reason,
                entity_variant=m.entity_variant,
                found_identifier=m.found_identifier,
            ))

        n_match = sum(1 for m in source_matches if m.is_match)
        logger.info(
            "EntityMatch %r | %d/%d sources matched",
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