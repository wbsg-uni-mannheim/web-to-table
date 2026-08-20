"""
extraction.py

The single stage of P1: combined entity-check + extraction + semantic
normalisation, for ONE (entity, attribute) cell.

Why this is one call instead of P2-V2's two (entity_match.py +
extraction.py): P2-V2 matches sources against an entity ONCE and reuses
that verdict across every attribute extracted for that entity, so the
match call's cost is amortised over ~8 attributes. P1 retrieves and
processes sources per cell (one attribute at a time — see
web_retrieval.web_retrieval.retrieve_for_cells), so there is no multi
-attribute call to amortise a separate match call over: splitting entity
-check out here would simply double the LLM cost per cell for identical
coverage. Folding the check into the extraction call keeps P1's per-cell
cost roughly on par with a single P2-V2 extraction call, consistent with
the project's "Top 5 results / cell-level for cost efficiency" framing.
"""

from __future__ import annotations

import logging
from typing import Any, List, Optional

from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field
from dotenv import load_dotenv

from input_layer.models import AttributeSchema, Entity
from .models import CandidateValue, CellExtractionResult
from .few_shots import get_few_shot
from .helpers import (
    TokenCountHandler,
    build_attribute_block,
    build_llm,
    build_prefilled_block,
    estimate_cost,
    invoke_structured_with_fallback,
    _DEFAULT_MODELS,
    MAX_TOKENS,
)

load_dotenv()
logger = logging.getLogger(__name__)

_PROMPT_TEMPLATE = """\
You are a structured data extraction assistant.

Your task is to find and extract the value of ONE attribute for a target entity from the
provided web sources, and to normalise it into the target format.

## Target entity
Name: {entity_name}
Type: {entity_type}
Known context (for disambiguation):
{prefill_block}

## Attribute to extract
{attribute_block}

## Retrieved sources
{context}

## Instructions

1. ENTITY CHECK: For each source, first decide whether it is actually about the target
   entity above (not a different entity with a similar or overlapping name). Classify as:
     - "conflict": the source POSITIVELY indicates a DIFFERENT entity (e.g. a different
       SKU/model, a disambiguating qualifier such as a different state/country, or an
       explicit identification of another entity). Ambiguity or missing detail alone is
       never "conflict".
     - "match": the source references the target entity, fully or partially (e.g. last
       name, model family without submodel, an abbreviated form), and nothing in the
       source points to a different entity.
     - "no_signal": the source does not mention the target entity at all, in any form.
   Do not let a "conflict" source's value influence your answer.

2. EXTRACTION: For every source classified "match", extract the value of the attribute
   above if it is present. For each value found, record:
     - source_index : the [Source N] number
     - source_url   : URL of that source
     - value        : value AFTER semantic normalisation
     - unit         : the normalised unit, null if not applicable
     - timestamp    : year or date qualifier if mentioned, null if absent
     - rationale    : a compact explanation of how you arrived at the value
   Also report every "conflict" source with its value (if any), so it can be excluded
   downstream — but never let it affect the extraction of "match" sources.

3. SEMANTIC NORMALISATION (perform inside value, not separately):
   Convert to the target unit/scale/format from the attribute description.
   If a source context is non-English, translate to English before normalising.

4. NULL HANDLING: If a "match" or "no_signal" source does not mention the attribute at
   all, omit it from the output entirely. Do not invent values.

5. DETERMINISTIC DERIVATIONS: You may derive a value only when every fact the derivation
   depends on is explicitly stated in that SAME source, and the computation is
   deterministic and requires no assumptions (arithmetic, counting, unit conversion,
   normalization, or direct comparison). Do not derive values by combining facts across
   multiple sources.

6. EVIDENCE PRIORITY: Every value or derivation must be traceable to facts stated in the
   sources above. Do NOT use prior/world knowledge to fill gaps, estimate missing figures,
   or guess. If no source contains the information, return an empty candidate list.

Return ONLY a JSON object (no markdown fences, no preamble):
{{
  "candidates": [
    {{
      "source_index": <int>,
      "source_url": "<str>",
      "entity_match": "match"|"conflict"|"no_signal",
      "value": <any|null>,
      "unit": <str|null>,
      "timestamp": <str|null>,
      "rationale": "<str>"
    }}
  ]
}}

Include an entry only for sources that are "conflict" (with their value, so it can be
excluded) or that yielded an extracted value. Omit "no_signal" sources with nothing
extractable entirely.

## Example
{few_shot}

Now extract the value of {attribute_name!r} for entity: {entity_name!r}
"""


class _CandidateOut(BaseModel):
    source_index:  int
    source_url:    str
    entity_match:  str            # "match" | "conflict" | "no_signal"
    value:         Optional[Any] = None
    unit:          Optional[str] = None
    timestamp:     Optional[str] = None
    rationale:     str = ""


class _CellExtractionOut(BaseModel):
    candidates: List[_CandidateOut] = Field(default_factory=list)


class CellExtractionChain:
    """
    One LLM call that both checks source-entity relevance AND extracts +
    normalises the value of ONE attribute for ONE entity, from that
    entity-attribute cell's retrieved web sources.

    Expects `context` to be the FULL (unfiltered) retrieved context for
    this cell — unlike P2-V2's ExtractionChain, there is no upstream
    entity_match stage here to pre-filter sources, so this call must see
    every source and do its own relevance check (see module docstring).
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
        logger.info("CellExtractionChain ready | provider=%s | model=%s", self.provider, self.model)

    def run(
        self,
        *,
        entity: Entity,
        attr: AttributeSchema,
        all_attrs: List[AttributeSchema],
        context: str,
        entity_type: str,
    ) -> CellExtractionResult:
        """
        Extract (and entity-check) candidates for exactly one attribute.
        An empty candidate list means either no source mentioned the
        entity/attribute, or every source that did was a "conflict" — the
        caller (runner.py) is responsible for distinguishing those cases
        via each CandidateValue's match_status when building the
        fusion_reason for a null cell.
        """
        if not context.strip():
            logger.info("Extraction %r/%s | empty context — returning no candidates", entity.name, attr.key)
            return CellExtractionResult(candidates=[])

        attr_key_map = {a.key: a for a in all_attrs}
        prompt_vars = {
            "entity_name":      entity.name,
            "entity_type":      entity_type or "unknown",
            "prefill_block":    build_prefilled_block(entity, attr_key_map),
            "attribute_block":  build_attribute_block(attr),
            "context":          context,
            "few_shot":         get_few_shot(entity_type),
            "attribute_name":   attr.name,
        }

        prompt_value = self._prompt.invoke(prompt_vars)
        handler      = TokenCountHandler()

        if self.provider == "openai":
            structured_llm = self._llm.with_structured_output(_CellExtractionOut, method="function_calling")
        else:
            structured_llm = self._llm.with_structured_output(_CellExtractionOut)

        error: Optional[str] = None
        llm_out: Optional[_CellExtractionOut] = None
        try:
            llm_out = invoke_structured_with_fallback(
                llm=self._llm,
                structured_llm=structured_llm,
                prompt_value=prompt_value,
                output_model=_CellExtractionOut,
                entity_name=f"{entity.name}/{attr.key}",
                stage="CellExtractionChain",
                handler=handler,
            )
        except Exception as exc:
            error = str(exc)

        in_tok  = handler.input_tokens
        out_tok = handler.output_tokens
        cost    = estimate_cost(self.model, in_tok, out_tok)

        logger.info(
            "CellExtractionChain %r/%s | in=%d out=%d tokens | cost=$%.6f",
            entity.name, attr.key, in_tok, out_tok, cost,
        )

        if error or llm_out is None:
            return CellExtractionResult(
                prompt=prompt_value.to_messages()[0].content,
                llm_input_tokens=in_tok,
                llm_output_tokens=out_tok,
                llm_cost_usd=cost,
                error=error or "LLM returned no output",
            )

        candidates = [
            CandidateValue(
                source_index=c.source_index,
                source_url=c.source_url,
                value=c.value,
                unit=c.unit,
                timestamp=c.timestamp,
                rationale=c.rationale,
                match_status=c.entity_match,
            )
            for c in llm_out.candidates
            if c.value is not None or c.entity_match == "conflict"
            # Keep conflict entries even without a value (still useful
            # provenance for why a source was excluded); drop anything
            # else with no value (nothing to extract, nothing to exclude).
        ]

        n_conflict = sum(1 for c in candidates if c.match_status == "conflict")
        n_usable   = len(candidates) - n_conflict
        logger.info(
            "Extraction %r/%s | %d usable candidate(s), %d dropped as conflict",
            entity.name, attr.key, n_usable, n_conflict,
        )

        return CellExtractionResult(
            candidates=candidates,
            prompt=prompt_value.to_messages()[0].content,
            llm_input_tokens=in_tok,
            llm_output_tokens=out_tok,
            llm_cost_usd=cost,
        )
