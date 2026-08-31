"""
core/extraction.py

Pipeline-agnostic combined extraction + semantic normalisation. Shared as
a single implementation by P1 (per-cell, cross-source reasoning allowed)
and P2 (per-record, no cross-source reasoning per record's design), and
reusable by P3 for both its entity-level and cell-level turns — call/retry/
stamping logic is identical across all of them; only prompt_template and
few_shot differ, and both are supplied by the caller rather than
hardcoded here. Pipeline ends here — fusion happens in the Output Layer.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field
from dotenv import load_dotenv

from input_layer.models import AttributeSchema, Entity
from core.models import CandidateValue, ExtractionResult, SourceMatch
from core.llm import (
    TokenCountHandler,
    build_llm,
    default_model_for,
    estimate_cost,
    invoke_structured_with_fallback,
    _DEFAULT_MODELS,
    MAX_TOKENS,
)
from core.source_context import SourceMeta
from core.prompt_helpers import build_prefilled_block, build_schema_block

load_dotenv()
logger = logging.getLogger(__name__)

# Note: no confidence-threshold constant here — fusion (Output Layer) is
# deterministic and not LLM-gated. Confidence thresholding belongs there,
# not this stage.

# Shared prefix (entity + prefilled values + sources) is placed first,
# with wording identical to entity_match.py's template, so OpenAI's
# prefix-based prompt caching can hit across the entity_match ->
# extraction handoff for the same entity, instead of only within repeated
# calls to this chain. Role-specific instructions/schema/few-shot go
# after the divergence point.
#
# CAVEAT: this only caches if `context` here is byte-identical to what
# EntityMatchChain.run() received for the same entity — see that file's
# note on filter_context().
#
# P2: extract all target_attrs from full record context, no cross-source
# reasoning — each attribute is grounded in a single source at a time.
RECORD_ORIENTED_TEMPLATE = """\
## Entity
Name: {entity_name}
Type: {entity_type}

## Known values
{prefilled_block}

## Retrieved sources
{context}

---

## Task
You are a structured data extraction assistant. Extract and normalise
candidate values for the attributes listed below from the sources above.

## Instructions

1. EXTRACTION: Scan ALL sources for every attribute.
   For each value found, record:
     - source_index : the [Source N] number
     - value        : value AFTER semantic normalisation
     - unit         : the normalised unit, null if not applicable
     - timestamp    : year or date qualifier if mentioned, null if absent
     - rationale    : a compact explanation of how you arrived at the value (e.g., "Explicitly stated", "Derived from X and Y", etc.)

2. SEMANTIC NORMALISATION (perform inside value, not separately):
   Convert to the target unit/scale/format from the attribute description.
   If a source context is non-English, translate to English before normalising.

3. NULL HANDLING: If a source does not mention an attribute, omit it from that
   source's candidates. Do not invent values.

4. DETERMINISTIC DERIVATIONS: Some attributes may require computing a value
   rather than extracting one explicit value. You may derive a value only when:
     - every fact the derivation depends on is explicitly stated in that source,
     - the computation is deterministic and requires no assumptions
     (arithmetic, counting, unit conversion, normalization, or direct comparison).
   Do not derive values by combining facts across multiple sources.

5. EVIDENCE PRIORITY: Every value or derivation must be traceable to facts
   stated in the sources provided. Do NOT use prior/world knowledge to fill
   gaps, estimate missing figures, or guess. If the sources do not contain
   the information, return null instead.

Return ONLY a JSON object (no markdown fences, no preamble):
{{
  "attributes": {{
    "<attr_key>": [
      {{
        "source_index": <int>,
        "value": <any>,
        "unit": <str|null>,
        "timestamp": <str|null>,
        "rationale": "<str>"
      }}
    ]
  }}
}}

Include every attribute key even if its candidate list is empty ([]).

## Example
{few_shot}

## Attributes to extract
{schema_block}

Now extract values for entity: {entity_name!r}
"""

# P1: extract one attribute, cross-source reasoning across all provided
# sources allowed — a value may be resolved by comparing/reconciling
# multiple sources for that single attribute. Keeps the same shared
# prefix as RECORD_ORIENTED_TEMPLATE (## Entity / ## Known/prefilled
# values / ## Retrieved sources, byte-identical wording) so
# entity_match -> extraction caching still hits for P1.
CELL_ORIENTED_TEMPLATE = """\
## Entity
Name: {entity_name}
Type: {entity_type}

## Known values
{prefilled_block}

## Retrieved sources
{context}

---

## Task
You are a structured data extraction assistant. Extract and normalise a
single candidate value for the ONE attribute listed below, from the
sources above.

## Instructions

1. EXTRACTION: Scan ALL sources for the target attribute. Unlike a
   record-level extraction, you MAY and SHOULD reason across sources: if
   two or more sources disagree, or one source is more specific/recent
   than another, resolve this explicitly and record your reasoning in
   `rationale`. If sources agree, a single candidate reflecting that
   agreement is sufficient — do not emit one redundant candidate per
   agreeing source.
   For each candidate you emit, record:
     - source_index : the [Source N] number of the PRIMARY source this
       candidate is grounded in (if reconciled across sources, cite the
       source you judged most reliable)
     - value        : value AFTER semantic normalisation
     - unit         : the normalised unit, null if not applicable
     - timestamp    : year or date qualifier if mentioned, null if absent
     - rationale    : a compact explanation of how you arrived at the
       value, INCLUDING how any cross-source disagreement was resolved
       (e.g., "Source 1 and Source 3 agree", "Source 2 is more recent
       (2026) than Source 1 (2023), preferred", "Derived from Source 1
       and Source 4")

2. SEMANTIC NORMALISATION (perform inside value, not separately):
   Convert to the target unit/scale/format from the attribute description.
   If a source context is non-English, translate to English before normalising.

3. NULL HANDLING: If no source mentions the attribute, return an empty
   candidate list. Do not invent values.

4. DETERMINISTIC DERIVATIONS: You may derive a value only when every fact
   the derivation depends on is explicitly stated in the sources, and the
   computation is deterministic and requires no assumptions (arithmetic,
   counting, unit conversion, normalization, or direct comparison). A
   derivation may combine facts from multiple sources for this attribute,
   provided each fact used is explicitly stated (this differs from
   record-level extraction, where derivations are restricted to a single
   source).

5. EVIDENCE PRIORITY: Every value or derivation must be traceable to facts
   stated in the sources provided. Do NOT use prior/world knowledge to fill
   gaps, estimate missing figures, or guess. If the sources do not contain
   the information, return an empty candidate list instead.

6. MULTIPLE CANDIDATES: If sources genuinely conflict and cannot be
   reconciled (e.g., two authoritative sources report different values
   with no basis to prefer one), you may emit more than one candidate,
   one per source, rather than guessing which is correct. Only do this
   when reconciliation is genuinely impossible — prefer a single resolved
   candidate whenever the sources support one.

Return ONLY a JSON object (no markdown fences, no preamble):
{{
  "attributes": {{
    "<attr_key>": [
      {{
        "source_index": <int>,
        "value": <any>,
        "unit": <str|null>,
        "timestamp": <str|null>,
        "rationale": "<str>"
      }}
    ]
  }}
}}

The "attributes" object must contain exactly one key: the target
attribute below. Include it even if its candidate list is empty ([]).

## Example
{few_shot}

## Attribute to extract
{schema_block}

Now extract the value for entity: {entity_name!r}
"""


class _CandidateOut(BaseModel):
    source_index: int
    value:        Any
    unit:         Optional[str] = None
    timestamp:    Optional[str] = None
    rationale:    str


class _ExtractionOut(BaseModel):
    attributes: Dict[str, List[_CandidateOut]] = Field(default_factory=dict)


class ExtractionChain:
    """
    One LLM call that extracts AND semantically normalises all candidate
    values for one entity from entity-matched (pre-filtered) web sources.

    Expects context to already be filtered via core.source_context.filter_context().
    source_matches (from the same EntityMatchResult) is required to stamp
    match_status onto each resulting CandidateValue for downstream fusion.
    source_index supplies source_url and reputation_score post-hoc — the
    LLM is never asked to reproduce either.

    prompt_template selects the instruction text (RECORD_ORIENTED_TEMPLATE
    by default, or CELL_ORIENTED_TEMPLATE / a caller-supplied template for
    P1/P3); run()'s call/retry/stamping logic is identical regardless.
    """

    def __init__(
        self,
        *,
        provider: str = "openrouter",
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        max_tokens: int = MAX_TOKENS,
        prompt_cache_key: Optional[str] = None,
        prompt_template: Optional[str] = None,
    ) -> None:
        provider = provider.strip().lower()
        self._llm     = build_llm(provider, api_key, model, max_tokens, prompt_cache_key=prompt_cache_key)
        self._prompt  = ChatPromptTemplate.from_template(prompt_template or RECORD_ORIENTED_TEMPLATE)
        self.provider = provider
        self.model    = model or default_model_for(provider)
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
        source_index: Dict[int, SourceMeta],
        few_shot: str,
    ) -> ExtractionResult:
        """
        Extract and normalise candidates for all target attributes. Empty
        candidates mean the sources didn't mention that attribute (a
        retrieval gap), not an entity mismatch.

        few_shot is supplied by the caller (P1's few_shots.get_few_shot()
        is per-attribute-type; P2's is per-entity-type) — this stage never
        selects its own examples, so it stays reusable across pipelines
        with different few-shot granularities.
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
            "few_shot":        few_shot,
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

        in_tok     = handler.input_tokens
        out_tok    = handler.output_tokens
        cached_tok = handler.cached_input_tokens
        cost       = estimate_cost(self.model, in_tok, out_tok, cached_tok)

        logger.info(
            "ExtractionChain %r | in=%d (cached=%d) out=%d tokens | cost=$%.6f",
            entity.name, in_tok, cached_tok, out_tok, cost,
        )

        if error or llm_out is None:
            return ExtractionResult(
                prompt=prompt_value.to_messages()[0].content,
                llm_input_tokens=in_tok,
                llm_cached_input_tokens=cached_tok,
                llm_output_tokens=out_tok,
                llm_cost_usd=cost,
                error=error or "LLM returned no output",
            )

        status_by_idx = {m.source_index: m.match_status for m in source_matches}
        target_keys = {a.key for a in target_attrs}
        attributes: Dict[str, List[CandidateValue]] = {}

        unknown_keys = set(llm_out.attributes) - target_keys
        if unknown_keys:
            logger.warning(
                "Extraction %r | LLM returned unrequested attribute key(s), dropping: %s",
                entity.name, sorted(unknown_keys),
            )

        for attr_key, cands in llm_out.attributes.items():
            if attr_key not in target_keys:
                continue
            attributes[attr_key] = [
                CandidateValue(
                    source_index=c.source_index,
                    source_url=(source_index.get(c.source_index).url if c.source_index in source_index else None),
                    value=c.value,
                    unit=c.unit,
                    timestamp=c.timestamp,
                    rationale=c.rationale,
                    match_status=status_by_idx.get(c.source_index),
                    reputation_score=(
                        source_index.get(c.source_index).reputation_score
                        if c.source_index in source_index else None
                    ),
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
            llm_cached_input_tokens=cached_tok,
            llm_output_tokens=out_tok,
            llm_cost_usd=cost,
        )