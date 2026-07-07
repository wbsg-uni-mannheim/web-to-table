"""
chain.py

LangChain-based single-attribute extraction chain for Pipeline 1.

Pipeline 1 is value-oriented: one Tavily retrieval + one LLM call per
(entity, attribute) cell. The chain is intentionally simpler than P2 —
the LLM extracts and fuses ONE attribute rather than a full row.

Differences from p2_record_oriented/chain.py:
  - _LLMResponse is _LLMAttribute directly (no wrapping Dict).
  - Prompt is scoped to a single attribute.
  - _map_to_fused_cell() returns a single FusedCell (not a dict).
  - Everything else (_build_llm, estimate_cost, _TokenCountHandler,
    fusion_method) is structurally identical — updated independently
    here to keep P1 self-contained.

"""

from __future__ import annotations

import logging
import os
from typing import Any, Dict, List, Literal, Optional
import re

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field
from dotenv import load_dotenv

from input_layer.models import AttributeSchema, AttributeType, Entity

from .few_shots import get_few_shot
from .models import CandidateValue, FusedCell, ChainResult

load_dotenv()

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Defaults  (keep in sync with p2_record_oriented/chain.py)
# ---------------------------------------------------------------------------

DEFAULT_OPENROUTER_MODEL     = "openai/gpt-oss-120b:free"
DEFAULT_OPENAI_MODEL         = "gpt-5-nano-2025-08-07"
DEFAULT_ANTHROPIC_MODEL      = "claude-haiku-4-5-20251001"
MAX_TOKENS                   = 4096
DEFAULT_CONFIDENCE_THRESHOLD = 0.5

# ---------------------------------------------------------------------------
# Pricing table — USD per 1M tokens, verified June 2026.
# ---------------------------------------------------------------------------

_PRICE_PER_M: dict[str, tuple[float, float]] = {
    "gpt-5-nano-2025-08-07":     (0.05,  0.40),
    "gpt-5.4-nano":              (0.20,  1.25),
    "gpt-5.4":                   (2.50, 15.00),
    "claude-haiku-4-5-20251001": (1.00,  5.00),
    "claude-sonnet-4-6":         (3.00, 15.00),
    # Free models — cost is always $0.00
    "openai/gpt-oss-120b:free":  (0.00,  0.00),
}


def estimate_cost(model: str, input_tokens: int, output_tokens: int) -> float:
    prices = _PRICE_PER_M.get(model)
    if prices is None:
        logger.warning(
            "No pricing entry for model %r — cost reported as $0.00. "
            "Add it to _PRICE_PER_M in chain.py.",
            model,
        )
        return 0.0
    return (input_tokens / 1_000_000) * prices[0] + (output_tokens / 1_000_000) * prices[1]


# ---------------------------------------------------------------------------
# Fusion method selector
# ---------------------------------------------------------------------------

MAJORITY_VOTE     = "majority_vote"
RECENCY_PRECISION = "recency_precision"
RECENCY           = "recency"


def fusion_method(attr_type: AttributeType) -> str:
    return {
        AttributeType.CATEGORICAL: MAJORITY_VOTE,
        AttributeType.NUMERICAL:   RECENCY_PRECISION,
        AttributeType.TEMPORAL:    RECENCY,
    }.get(attr_type, MAJORITY_VOTE)


# ---------------------------------------------------------------------------
# LLM output schema
#
# P1 key difference: _LLMResponse IS _LLMAttribute — no wrapping dict.
# The LLM returns a single attribute object, not a keyed dict of attributes.
# ---------------------------------------------------------------------------

class _LLMCandidate(BaseModel):
    source_index: int
    source_url: str
    raw_value: Any
    unit: Optional[str] = None
    timestamp: Optional[str] = None


class _LLMResponse(BaseModel):
    """
    Top-level schema the LLM must conform to via with_structured_output.

    Flat single-attribute schema — simpler than P2, which wraps everything
    in attributes: Dict[str, _LLMAttribute]. Smaller schema = more reliable
    structured output with weaker/free models.
    """
    candidates: List[_LLMCandidate] = Field(default_factory=list)
    fused_value: Any = None
    confidence: float = Field(ge=0.0, le=1.0)
    fusion_method: Literal["majority_vote", "recency_precision", "recency"]
    rationale: str
    winning_source_url: Optional[str] = None
    null_reason: Optional[str] = None


# ---------------------------------------------------------------------------
# Token count callback  (identical to P2)
# ---------------------------------------------------------------------------

class _TokenCountHandler(BaseCallbackHandler):
    def __init__(self) -> None:
        super().__init__()
        self.input_tokens:  int = 0
        self.output_tokens: int = 0

    def on_llm_end(self, response, **kwargs) -> None:
        llm_output = response.llm_output or {}

        usage = (
            llm_output.get("usage")
            or llm_output.get("token_usage")
            or {}
        )

        self.input_tokens = int(
            usage.get("input_tokens")
            or usage.get("prompt_tokens")
            or 0
        )

        self.output_tokens = int(
            usage.get("output_tokens")
            or usage.get("completion_tokens")
            or 0
        )


# ---------------------------------------------------------------------------
# Prompt template
# ---------------------------------------------------------------------------

_PROMPT_TEMPLATE = """\
You are a precise data extraction assistant.

Your task is to extract the value of ONE attribute for the given entity
from the retrieved web sources below, then resolve candidates into a
single fused value.

## Entity
Name: {entity_name}
Type: {entity_type}

## Already-known context (for disambiguation only — do NOT re-extract these)
{prefilled_block}

## Attribute to extract
{attribute_block}

## Retrieved sources
{context}

## Instructions

1. EXTRACTION: Scan ALL sources and extract every mention of {attribute_name}.
   Record each candidate with: source_index, source_url, raw_value,
   unit (if applicable), timestamp (if applicable, e.g. "2026").

2. FUSION: Resolve candidates into a single fused_value using the
   fusion method specified:
   - majority_vote: pick the value agreed on by the most sources; break
     ties by preferring the more authoritative source.
   - recency_precision: prefer the most recent value; among equally
     recent values, prefer the more precise one.
   - recency: prefer the most recent value regardless of precision.

3. SEMANTIC NORMALISATION: Convert to match the attribute description
   (e.g. convert 3,685,000 to 3.685 if unit is "millions").
   Perform this inside fused_value.

4. CONFIDENCE: Assign a confidence score (0.0-1.0):
   - >= 0.8   strong evidence, multiple sources agree.
   - 0.5-0.79 single source or minor discrepancy.
   - < {confidence_threshold}  return null — do not guess.

5. NULL POLICY — set fused_value to null when:
   - No source mentions the attribute.
   - Sources conflict irreconcilably.
   - Confidence would be < {confidence_threshold}.
   Populate null_reason briefly in all null cases.

6. EVIDENCE PRIORITY: Base your answer STRICTLY on the retrieved sources.
   Do NOT use prior knowledge. If sources do not contain the information,
   return null rather than guessing.

7. RATIONALE: Write a compact (one sentence) rationale explaining how
   you arrived at the fused value, or why it is null.

## Example
{few_shot}

Now extract {attribute_name!r} for entity: {entity_name!r}
"""


def _build_attribute_block(attr: AttributeSchema) -> str:
    """Format the single target attribute for the prompt."""
    header = (
        f"- {attr.name} "
        f"(key: {attr.key}, type: {attr.attr_type.value}"
    )
    if attr.unit:
        header += f", unit: {attr.unit}"
    header += f", fusion: {fusion_method(attr.attr_type)})"
    lines = [header]
    if attr.description:
        lines.append(f"  {attr.description}")
    return "\n".join(lines)


def _build_prefilled_block(
    entity: Entity,
    attr_key_map: Dict[str, AttributeSchema],
    target_key: str,
) -> str:
    """
    Format sibling prefilled values for entity disambiguation.
    Excludes the target attribute itself.
    """
    lines: List[str] = []
    for key, cell in entity.prefilled_values.items():
        if key == target_key or cell.is_missing():
            continue
        label = attr_key_map[key].name if key in attr_key_map else key
        lines.append(f"  {label}: {cell.value}")
    return "\n".join(lines) if lines else "  (none)"


def build_prompt_variables(
    entity: Entity,
    attr: AttributeSchema,
    all_attrs: List[AttributeSchema],
    context: str,
    entity_type: str,
    confidence_threshold: float,
) -> Dict[str, str]:
    """
    Assemble all template variables for one (entity, attribute) invocation.
    Separated from run() for testability.
    """
    attr_key_map = {a.key: a for a in all_attrs}
    no_ctx_note  = "(no sources retrieved — return null)"

    return {
        "entity_name":          entity.name,
        "entity_type":          entity_type or "unknown",
        "prefilled_block":      _build_prefilled_block(entity, attr_key_map, attr.key),
        "attribute_block":      _build_attribute_block(attr),
        "attribute_name":       attr.name,
        "context":              context if context else no_ctx_note,
        "confidence_threshold": str(confidence_threshold),
        "few_shot":             get_few_shot(entity_type),
    }


# ---------------------------------------------------------------------------
# Response mapper — returns a single FusedCell
# ---------------------------------------------------------------------------

def _map_to_fused_cell(
    llm_response: _LLMResponse,
    attr: AttributeSchema,
    source_url_map: Dict[int, str],
    confidence_threshold: float,
) -> FusedCell:
    """Map the validated LLM output to a single FusedCell."""
    fused_value = llm_response.fused_value
    null_reason = llm_response.null_reason
    confidence  = llm_response.confidence

    # Confidence gate
    if fused_value is not None and confidence < confidence_threshold:
        logger.debug(
            "Confidence gate: %r confidence=%.2f < %.2f — nulling.",
            attr.key, confidence, confidence_threshold,
        )
        fused_value = None
        null_reason = (
            null_reason
            or f"Confidence {confidence:.2f} below threshold {confidence_threshold}"
        )

    candidates = [
        CandidateValue(
            source_index=c.source_index,
            source_url=c.source_url or source_url_map.get(c.source_index, ""),
            raw_value=c.raw_value,
            unit=c.unit,
            timestamp=c.timestamp,
        )
        for c in llm_response.candidates
    ]

    if fused_value is None:
        return FusedCell.null(
            attr_key=attr.key,
            fusion_method=fusion_method(attr.attr_type),
            reason=null_reason or "No value returned by LLM",
        )

    return FusedCell(
        attr_key=attr.key,
        value=fused_value,
        confidence=confidence,
        fusion_method=llm_response.fusion_method,
        rationale=llm_response.rationale,
        winning_source_url=llm_response.winning_source_url,
        candidates=candidates,
        null_reason=null_reason,
    )


# ---------------------------------------------------------------------------
# LLM factory  (identical to P2 — kept here to keep P1 self-contained)
# ---------------------------------------------------------------------------

_ENV_KEYS = {
    "openrouter": "OPENROUTER_API_KEY",
    "anthropic":  "ANTHROPIC_API_KEY",
    "openai":     "OPENAI_API_KEY",
}
_DEFAULT_MODELS = {
    "openrouter": DEFAULT_OPENROUTER_MODEL,
    "anthropic":  DEFAULT_ANTHROPIC_MODEL,
    "openai":     DEFAULT_OPENAI_MODEL,
}


def _build_llm(
    provider: str,
    api_key: Optional[str],
    model: Optional[str],
    max_tokens: int,
):
    resolved_key   = api_key or os.environ.get(_ENV_KEYS[provider], "")
    resolved_model = model or _DEFAULT_MODELS[provider]

    if not resolved_key:
        raise ValueError(
            f"{provider.capitalize()} API key not provided. "
            f"Pass api_key= or set {_ENV_KEYS[provider]}."
        )

    if provider in {"openai", "openrouter"}:
        try:
            from langchain_openai import ChatOpenAI
        except ImportError as e:
            raise ImportError(
                "langchain-openai is required. "
                "Install with: pip install langchain-openai"
            ) from e
        kwargs: Dict[str, Any] = {
            "model":      resolved_model,
            "api_key":    resolved_key,
            "max_tokens": max_tokens,
        }
        if provider == "openrouter":
            kwargs["base_url"] = "https://openrouter.ai/api/v1"
        return ChatOpenAI(**kwargs)

    if provider == "anthropic":
        try:
            from langchain_anthropic import ChatAnthropic
        except ImportError as e:
            raise ImportError(
                "langchain-anthropic is required. "
                "Install with: pip install langchain-anthropic"
            ) from e
        return ChatAnthropic(
            model=resolved_model,
            api_key=resolved_key,
            max_tokens=max_tokens,
        )

    raise ValueError(
        f"Unknown provider '{provider}'. Supported: {sorted(_ENV_KEYS)}"
    )


# ---------------------------------------------------------------------------
# Public chain entry point
# ---------------------------------------------------------------------------

class P1Chain:
    """
    Assembled LangChain chain for Pipeline 1.

    Invoked once per (entity, attribute) cell by runner.py.
    Returns a single FusedCell rather than P2's Dict[str, FusedCell].

    Usage
    -----
    chain = P1Chain(provider="openrouter")
    result = chain.run(
        entity=entity,
        attr=attr,
        all_attrs=spec.attributes,
        context=context,
        entity_type=spec.entity_type,
        source_url_map=source_url_map,
        confidence_threshold=0.5,
    )
    fused_cell   = result.fused_cells[attr.key]
    input_tokens = result.input_tokens
    """

    def __init__(
        self,
        *,
        provider: str | None = None,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        max_tokens: int = MAX_TOKENS,
    ) -> None:
        provider      = (provider or "openrouter").strip().lower()
        self._llm     = _build_llm(provider, api_key, model, max_tokens)
        self._prompt  = ChatPromptTemplate.from_template(_PROMPT_TEMPLATE)
        self.provider = provider
        self.model    = model or _DEFAULT_MODELS[provider]

        logger.info(
            "P1Chain ready | provider=%s | model=%s | max_tokens=%d",
            provider, self.model, max_tokens,
        )

    def run(
        self,
        *,
        entity: Entity,
        attr: AttributeSchema,
        all_attrs: List[AttributeSchema],
        context: str,
        entity_type: str,
        source_url_map: Dict[int, str],
        confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
    ) -> ChainResult:
        """
        Run the chain for a single (entity, attribute) cell.

        Returns
        -------
        ChainResult with fused_cells={attr.key: FusedCell}, token counts, cost.

        Raises
        ------
        LangChain / provider API exceptions on failure.
        runner.py is responsible for catching per-cell.
        """
        prompt_vars  = build_prompt_variables(
            entity=entity,
            attr=attr,
            all_attrs=all_attrs,
            context=context,
            entity_type=entity_type,
            confidence_threshold=confidence_threshold,
        )
        prompt_value = self._prompt.invoke(prompt_vars)

        handler        = _TokenCountHandler()
        structured_llm = self._llm.with_structured_output(_LLMResponse)
        try:
            llm_response: _LLMResponse = structured_llm.invoke(
                prompt_value,
                config={"callbacks": [handler]},
            )
        except Exception:
            logger.warning(
                "Structured output failed for (%r, %r) — retrying with raw invoke.",
                entity.name, attr.key,
            )
            raw_msg = self._llm.invoke(prompt_value, config={"callbacks": [handler]})
            raw_text = raw_msg.content if hasattr(raw_msg, "content") else str(raw_msg)

            clean = re.sub(r"```(?:json)?|```", "", raw_text)
            clean = re.sub(r"\\begin\{[^}]*\}|\\end\{[^}]*\}|\\texttt\{?", "", clean)

            start, end = clean.find("{"), clean.rfind("}")
            if start == -1 or end == -1:
                logger.error("No JSON found in raw response for (%r, %r):\n%s", entity.name, attr.key, raw_text)
                raise

            llm_response = _LLMResponse.model_validate_json(clean[start:end+1])

        in_tokens  = handler.input_tokens
        out_tokens = handler.output_tokens
        logger.info(
            "LLM call for (%r, %r) | provider=%s | in=%d out=%d tokens",
            entity.name, attr.key, self.provider, in_tokens, out_tokens,
        )

        fused_cell = _map_to_fused_cell(
            llm_response=llm_response,
            attr=attr,
            source_url_map=source_url_map,
            confidence_threshold=confidence_threshold,
        )

        cost = estimate_cost(self.model, in_tokens, out_tokens)
        status = "filled" if not fused_cell.is_null else "null"
        logger.info(
            "Cell (%r, %r): %s | confidence=%.2f | cost=$%.6f",
            entity.name, attr.key, status, fused_cell.confidence, cost,
        )

        return ChainResult(
            fused_cells={attr.key: fused_cell},
            input_tokens=in_tokens,
            output_tokens=out_tokens,
            cost_usd=cost,
            prompt=prompt_value.to_messages()[0].content,
        )
