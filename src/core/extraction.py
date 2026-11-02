"""
Extraction: one call that extracts and normalises candidate values from
the matched sources of one entity.

Each candidate records source number, value (normalised to the target
unit and format), unit, timestamp and rationale. Values must be evidenced
by the sources, and derivation is allowed only when it is deterministic.
Two templates share the same rules and differ in scope and derivation:

- CELL_ORIENTED_TEMPLATE (P1, P3 cell turns): one attribute. Facts may be
  combined across sources on the same basis.
- RECORD_ORIENTED_TEMPLATE (P2, P3 entity turns): all open attributes.
  Derivation only within one source.

The caller supplies the template and the few-shot example. The pipelines
end with these candidates, and fusion happens in the Output Layer.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field, field_validator
from dotenv import load_dotenv

from input_layer.models import AttributeSchema, Entity
from core.models import CandidateValue, ExtractionResult, SourceMatch, SourceMeta
from core.llm import (
    TokenCountHandler,
    build_llm,
    default_model_for,
    estimate_cost,
    invoke_structured_with_fallback,
    MAX_TOKENS,
    supports_explicit_cache,
)
from core.prompt_helpers import build_prefilled_block, build_schema_block, SHARED_PREFIX_TEMPLATE, build_cached_messages

load_dotenv()
logger = logging.getLogger(__name__)

# Both templates are task suffixes that follow SHARED_PREFIX_TEMPLATE
# (entity, known values, sources). The prefix is read from the input cache
# only if the context is byte-identical to the one entity matching
# received, i.e. when matching removed no source.
#
# Record-oriented (P2, P3 entity turns): all target attributes, each
# candidate grounded in a single source.
RECORD_ORIENTED_TEMPLATE = """\

---

## Task
You are a structured data extraction assistant. Extract and normalise candidate values for the attributes listed below from the sources above.

## Instructions

1. EXTRACTION: Scan ALL sources for every attribute.
   For each source, extract the value(s) that best answer the attribute's definition, not all related information. For each value found, record:
     - source_index : the [Source N] number
     - value        : value AFTER semantic normalisation
     - unit         : the normalised unit, null if not applicable
     - timestamp    : As-of date of the claim, or source publication date if unavailable. Null if neither. Never the value itself.
     - rationale    : return "" if the value is a direct explicit statement in the source. Otherwise, a compact note on how it was derived (e.g. "Derived: X > Y", "Converted date format/unit X to Y").

2. SEMANTIC NORMALISATION (perform inside value, not separately):
   Convert to the target unit/scale/format from the attribute description. If a source context is non-English, translate to English before normalising.

3. EVIDENCE-ONLY: If a source does not mention an attribute, omit it from that source's candidates. Never invent values, use prior/world knowledge, or estimate to fill gaps.

4. DETERMINISTIC DERIVATIONS: Some attributes require computing a value rather than extracting one. Derive only when every needed fact is explicitly stated and the computation is deterministic (arithmetic, counting, unit conversion, normalization, direct comparison), with no assumptions. Do not derive values by combining facts across multiple sources.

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
"""

# Cell-oriented (P1, P3 cell turns): one attribute. A derivation may
# combine facts from several sources on the same basis, citing the highest
# source number and listing the others in the rationale.
CELL_ORIENTED_TEMPLATE = """\

---

## Task
You are a structured data extraction assistant. Extract and normalise candidate values for the ONE attribute listed below, from the sources above.

## Instructions

1. EXTRACTION: Scan ALL sources for the target attribute.
   For each source, extract the value(s) that best answer the attribute's definition, not all related information. For each value found, record:
     - source_index : the [Source N] number
     - value        : value AFTER semantic normalisation
     - unit         : the normalised unit, null if not applicable
     - timestamp    : As-of date of the claim, or source publication date if unavailable. Null if neither. Never the value itself.
     - rationale    : return "" if the value is a direct explicit statement in the source. Otherwise, a compact note on how it was derived (e.g. "Derived: X > Y", "Converted date format/unit X to Y").

2. SEMANTIC NORMALISATION (perform inside value, not separately):
   Convert to the target unit/scale/format from the attribute description. If a source context is non-English, translate to English before normalising.

3. EVIDENCE-ONLY: If a source does not mention an attribute, omit it from that source's candidates. Never invent values, use prior/world knowledge, or estimate to fill gaps.

4. DETERMINISTIC DERIVATIONS: Some attributes require computing a value rather than extracting one. Derive only when every needed fact is explicitly stated and the computation is deterministic (arithmetic, counting, unit conversion, normalization, direct comparison), with no assumptions. Facts may come from multiple sources if they are on the same basis (same definition/scope, comparable time). If bases differ, do not derive. When combining sources, set source_index to the highest source number used, and list the other source numbers briefly in rationale (e.g. "Derived: X > Y (Source 1, 2)"). If multiple sources conflict and cannot be resolved, return all candidates.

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

The "attributes" object must contain exactly one key: the target attribute below. Include it even if its candidate list is empty ([]).

## Example
{few_shot}

## Attribute to extract
{schema_block}
"""


# Model output schemas. They carry no docstrings on purpose: a docstring
# becomes the schema description sent to the model with structured output.
# _CandidateOut coerces unit and timestamp to str and a null rationale to "".
class _CandidateOut(BaseModel):
    source_index: int
    value:        Any
    unit:         Optional[str] = None
    timestamp:    Optional[str] = None
    rationale:    str = ""

    @field_validator("unit", "timestamp", mode="before")
    @classmethod
    def _to_str(cls, v):
        return None if v is None else str(v)

    @field_validator("rationale", mode="before")
    @classmethod
    def _rationale(cls, v):
        return "" if v is None else str(v)


class _ExtractionOut(BaseModel):
    attributes: Dict[str, List[_CandidateOut]] = Field(default_factory=dict)


class ExtractionChain:
    """Extracts and normalises candidate values for one entity in one call.

    Args:
        provider: "openai" or "openrouter".
        api_key: Provider API key (falls back to the environment).
        model: Model name (falls back to the provider default).
        max_tokens: Maximum output tokens.
        prompt_cache_key: OpenAI prompt-cache routing key.
        prompt_template: Task suffix. RECORD_ORIENTED_TEMPLATE by default,
            CELL_ORIENTED_TEMPLATE for cell calls.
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
        self._suffix  = prompt_template or RECORD_ORIENTED_TEMPLATE
        self.provider = provider
        self.model    = model or default_model_for(provider)
        self._use_breakpoint = supports_explicit_cache(provider, self.model)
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
        call_id: str,
        reuse_cached_prefix: bool = False,
    ) -> ExtractionResult:
        """Extract candidates for the target attributes from context.

        Args:
            entity: The target entity.
            target_attrs: The attributes to extract.
            all_attrs: All schema attributes, used to label known values.
            context: Matched [Source N] blocks. Pass the original string
                when matching removed no source, to keep the cached prefix.
            entity_type: Entity type shown in the prompt ("unknown" if empty).
            source_matches: Entity-matching decisions for the same sources.
                Supply match_status and identify conflict sources.
            source_index: {source_number: SourceMeta}. Supplies source_url
                and reputation_score.
            few_shot: Example chosen by the caller (by attribute type for
                cell calls, by entity type for record calls).
            call_id: Stamped on every candidate as source_call_id.
            reuse_cached_prefix: If True and the model supports explicit
                caching, the prefix carries a cache breakpoint to read the
                prefix written by entity matching.

        Returns:
            {attr_key: candidates} with every target key present. Empty
            context gives empty lists with no model call. Unrequested keys,
            candidates citing an unknown source number and candidates
            citing a conflict source are dropped. On failure, returns a
            result with error set and no candidates. Never raises.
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

        prefix       = SHARED_PREFIX_TEMPLATE.format(**prompt_vars)
        suffix       = self._suffix.format(**prompt_vars)
        prompt_value = build_cached_messages(
            prefix, suffix, breakpoint=self._use_breakpoint and reuse_cached_prefix)
        prompt_text  = prefix + suffix
        handler      = TokenCountHandler()

        if self.provider == "openai":
            structured_llm = self._llm.with_structured_output(_ExtractionOut, method="json_mode")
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
        write_tok  = handler.cache_write_tokens
        cost       = estimate_cost(self.model, in_tok, out_tok, cached_tok, write_tok)

        logger.info(
            "ExtractionChain %r | in=%d (cached=%d) out=%d tokens | cost=$%.6f",
            entity.name, in_tok, cached_tok, out_tok, cost,
        )

        if error or llm_out is None:
            return ExtractionResult(
                prompt=prompt_text,
                llm_input_tokens=in_tok,
                llm_cached_input_tokens=cached_tok,
                llm_cache_write_tokens=write_tok,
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
                    source_call_id=call_id,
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
                if c.source_index in source_index
                and status_by_idx.get(c.source_index) != "conflict"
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
            prompt=prompt_text,
            llm_input_tokens=in_tok,
            llm_cached_input_tokens=cached_tok,
            llm_cache_write_tokens=write_tok,
            llm_output_tokens=out_tok,
            llm_cost_usd=cost,
        )