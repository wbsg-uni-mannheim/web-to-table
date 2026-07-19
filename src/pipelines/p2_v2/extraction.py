"""
extraction.py

Stage 2 of P2-V2: combined extraction + semantic normalisation.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field
from dotenv import load_dotenv

from input_layer.models import AttributeSchema, Entity
from .models import CandidateValue, ExtractionResult, SourceMatch
from .few_shots import get_few_shot
from .helpers import (
    TokenCountHandler,
    build_llm,
    build_prefilled_block,
    build_schema_block,
    estimate_cost,
    invoke_structured_with_fallback,
    _DEFAULT_MODELS,
    MAX_TOKENS,
)

load_dotenv()
logger = logging.getLogger(__name__)

# Note: no confidence-threshold constant here — P2-V2 fusion is deterministic
# (fusion.py), not LLM-gated like P2-V1's chain.py. Confidence thresholding
# belongs in fusion.py, not this stage.

_PROMPT_TEMPLATE = """\
You are a structured data extraction assistant.

Your task is to extract and normalise candidate values for the attributes listed below from
the provided web sources.

## Entity
Name: {entity_name}
Type: {entity_type}

## Already-known values (do NOT re-extract these)
{prefilled_block}

## Attributes to extract
{schema_block}

## Retrieved sources
{context}

## Instructions

1. EXTRACTION: Scan ALL sources for every attribute.
   For each value found, record:
     - source_index : the [Source N] number
     - source_url   : URL of that source
     - value        : value AFTER semantic normalisation
     - unit         : the normalised unit, null if not applicable
     - timestamp    : year or date qualifier if mentioned, null if absent
     - rationale    : a compact (one sentence) explanation of how you arrived at the value
     - excerpt      : exact snippet (≤ 30 words) supporting the value, null if not applicable

2. SEMANTIC NORMALISATION (perform inside value, not separately):
   Convert to the target unit/scale/format from the attribute description.
   If a source context is non-English, translate to English before normalising.

3. NULL HANDLING: If a source does not mention an attribute, omit it from that
   source's candidates. Do not invent values.

4. DETERMINISTIC DERIVATIONS: Some attributes may require computing a value
   rather than extracting one explicit value. You may derive a value only when:
     - every fact the derivation depends on is explicitly stated in that source,
     - the computation is deterministic and requires no assumptions 
     (arithmetic, counting, unit conversion, normalization, or direct comparison),
     - all supporting facts are captured in the excerpt.
   Do not derive values by combining facts across multiple sources.

5. EVIDENCE PRIORITY: Every value or derivation must be traceable to facts
   stated in the sources above. Do NOT use prior/world knowledge to fill
   gaps, estimate missing figures, or guess. If the sources do not contain
   the information, return null instead.

Return ONLY a JSON object (no markdown fences, no preamble):
{{
  "attributes": {{
    "<attr_key>": [
      {{
        "source_index": <int>,
        "source_url": "<str>",
        "value": <any>,
        "unit": <str|null>,
        "timestamp": <str|null>,
        "rationale": "<str>",
        "excerpt": "<str|null>"
      }}
    ]
  }}
}}

Include every attribute key even if its candidate list is empty ([]).

## Example
{few_shot}

Now extract values for entity: {entity_name!r}
"""


class _CandidateOut(BaseModel):
    source_index: int
    source_url:   str
    value:        Any
    unit:         Optional[str] = None
    timestamp:    Optional[str] = None
    rationale:    str
    excerpt:      Optional[str] = None


class _ExtractionOut(BaseModel):
    attributes: Dict[str, List[_CandidateOut]] = Field(default_factory=dict)


class ExtractionChain:
    """
    One LLM call that extracts AND semantically normalises all candidate
    values for one entity from entity-matched (pre-filtered) web sources.

    Expects context to already be filtered via entity_match.filter_context().
    source_matches (from the same EntityMatchResult) is required to stamp
    match_status onto each resulting CandidateValue for downstream fusion.
    """

    def __init__(
        self,
        *,
        provider: str = "openrouter",
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        max_tokens: int = MAX_TOKENS,
    ) -> None:
        provider = provider.strip().lower()
        self._llm     = build_llm(provider, api_key, model, max_tokens)
        self._prompt  = ChatPromptTemplate.from_template(_PROMPT_TEMPLATE)
        self.provider = provider
        self.model    = model or _DEFAULT_MODELS[provider]
        logger.info("ExtractionChain ready | provider=%s | model=%s", self.provider, self.model)

    def run(
        self,
        *,
        entity: Entity,
        target_attrs: List[AttributeSchema],
        all_attrs: List[AttributeSchema],
        context: str,
        entity_type: str,
        source_matches: List[SourceMatch],
    ) -> ExtractionResult:
        """
        Extract and normalise candidates for all target attributes. Empty
        candidates mean the sources didn't mention that attribute (a
        retrieval gap), not an entity mismatch.
        """
        if not context.strip():
            logger.info("Extraction %r | no matched sources — returning empty candidates", entity.name)
            return ExtractionResult(
                attributes={attr.key: [] for attr in target_attrs},
            )

        attr_key_map = {a.key: a for a in all_attrs}
        prompt_vars  = {
            "entity_name":     entity.name,
            "entity_type":     entity_type or "unknown",
            "prefilled_block": build_prefilled_block(entity, attr_key_map),
            "schema_block":    build_schema_block(target_attrs),
            "context":         context,
            "few_shot":        get_few_shot(entity_type),
        }

        prompt_value = self._prompt.invoke(prompt_vars)
        handler      = TokenCountHandler()

        if self.provider == "openai":
            structured_llm = self._llm.with_structured_output(_ExtractionOut, method="function_calling")
        else:
            structured_llm = self._llm.with_structured_output(_ExtractionOut)

        error: Optional[str] = None
        llm_out: Optional[_ExtractionOut] = None
        try:
            llm_out = invoke_structured_with_fallback(
                llm=self._llm,
                structured_llm=structured_llm,
                prompt_value=prompt_value,
                output_model=_ExtractionOut,
                entity_name=entity.name,
                stage="ExtractionChain",
                handler=handler,
            )
        except Exception as exc:
            error = str(exc)

        in_tok  = handler.input_tokens
        out_tok = handler.output_tokens
        cost    = estimate_cost(self.model, in_tok, out_tok)

        logger.info(
            "ExtractionChain %r | in=%d out=%d tokens | cost=$%.6f",
            entity.name, in_tok, out_tok, cost,
        )

        if error or llm_out is None:
            return ExtractionResult(
                prompt=prompt_value.to_messages()[0].content,
                llm_input_tokens=in_tok,
                llm_output_tokens=out_tok,
                llm_cost_usd=cost,
                error=error or "LLM returned no output",
            )

        status_by_idx = {m.source_index: m.match_status for m in source_matches}
        attributes: Dict[str, List[CandidateValue]] = {}
        for attr_key, cands in llm_out.attributes.items():
            attributes[attr_key] = [
                CandidateValue(
                    source_index=c.source_index,
                    source_url=c.source_url,
                    value=c.value,
                    unit=c.unit,
                    timestamp=c.timestamp,
                    rationale=c.rationale,
                    excerpt=c.excerpt,
                    match_status=status_by_idx.get(c.source_index),
                )
                for c in cands
            ]

        for attr in target_attrs:
            attributes.setdefault(attr.key, [])

        empty = [k for k, v in attributes.items() if not v]
        if empty:
            logger.info("Extraction %r | no candidates found for: %s (retrieval gap)", entity.name, ", ".join(empty))

        n_total = sum(len(v) for v in attributes.values())
        logger.info("Extraction %r | %d candidates across %d attributes", entity.name, n_total, len(attributes))

        return ExtractionResult(
            attributes=attributes,
            prompt=prompt_value.to_messages()[0].content,
            llm_input_tokens=in_tok,
            llm_output_tokens=out_tok,
            llm_cost_usd=cost,
        )