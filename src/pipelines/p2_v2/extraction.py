"""
extraction.py

Stage 2 of P2-V2: combined extraction + semantic normalisation.

Runs AFTER entity matching. Receives a filtered context string containing only
sources that were confirmed to describe the target entity, so:
  - No instruction needed to "ignore irrelevant sources" — they are already gone.
  - No wasted tokens processing wrong-entity pages.
  - Extraction focus is purely attribute coverage, not entity disambiguation.

Combines extraction and semantic normalisation into one LLM call. This is valid
because the LLM already has the full attribute schema (units, types, descriptions)
so it can normalise as it extracts — a raw extraction followed by a separate
normalisation call would cost an extra LLM call per entity without adding information.

What this stage does NOT do:
  - Judge whether a source describes the right entity (entity_match.py, Stage 1)
  - Resolve conflicts between candidates (fusion.py, Stage 3)

Provider/model setup mirrors P2-V1's chain.py exactly.
"""

from __future__ import annotations

import logging
import os
import re
from typing import Any, Dict, List, Optional

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field
import math
import time

from dotenv import load_dotenv

from input_layer.models import AttributeSchema, AttributeType, Entity
from .models import CandidateValue, ExtractionResult, VALID_FUSION_METHODS
from .few_shots import get_few_shot

load_dotenv()
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Defaults — mirrors chain.py from P2-V1
# ---------------------------------------------------------------------------

DEFAULT_OPENROUTER_MODEL     = "openai/gpt-oss-120b:free"
DEFAULT_OPENAI_MODEL         = "gpt-5-nano-2025-08-07"
DEFAULT_ANTHROPIC_MODEL      = "claude-haiku-4-5-20251001"
MAX_TOKENS                   = 4096
DEFAULT_CONFIDENCE_THRESHOLD = 0.5

_PRICE_PER_M: dict[str, tuple[float, float]] = {
    "openai/gpt-oss-120b:free":  (0,     0),
    "gpt-5-nano-2025-08-07":     (0.05,  0.40),
    "gpt-5.4-nano":              (0.20,  1.25),
    "gpt-5.4":                   (2.50, 15.00),
    "claude-haiku-4-5-20251001": (1.00,  5.00),
    "claude-sonnet-4-6":         (3.00, 15.00),
}


def estimate_cost(model: str, input_tokens: int, output_tokens: int) -> float:
    prices = _PRICE_PER_M.get(model)
    if prices is None:
        logger.warning("No pricing entry for model %r — cost reported as $0.00.", model)
        return 0.0
    return (input_tokens / 1_000_000) * prices[0] + (output_tokens / 1_000_000) * prices[1]


# ---------------------------------------------------------------------------
# Token count callback (identical to P2-V1)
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
        self.input_tokens  = int(usage.get("input_tokens")  or usage.get("prompt_tokens")     or 0)
        self.output_tokens = int(usage.get("output_tokens") or usage.get("completion_tokens")  or 0)


# ---------------------------------------------------------------------------
# Retry helper
#
# Wraps an LLM invocation callable with exponential backoff for transient
# errors (429 rate limit, 5xx server errors). Validation/schema errors and
# auth errors are re-raised immediately — retrying won't help those.
#
# Used by both ExtractionChain and EntityMatchChain (which imports from here).
# ---------------------------------------------------------------------------

def _is_retryable(exc: Exception) -> bool:
    """Return True for transient provider errors worth retrying."""
    msg = str(exc)
    # 429 rate limit or 5xx server errors
    if "429" in msg or "500" in msg or "502" in msg or "503" in msg or "504" in msg:
        return True
    # LangChain wraps these in various exception types; check common substrings
    if "rate_limit" in msg.lower() or "rate limit" in msg.lower():
        return True
    if "temporarily" in msg.lower() or "overloaded" in msg.lower():
        return True
    return False


def _invoke_with_retry(
    fn,
    *,
    entity_name: str,
    stage: str,
    max_attempts: int = 5,
    base_delay: float = 5.0,
    max_delay: float = 60.0,
):
    """
    Call fn() with exponential backoff retry on transient errors.

    Parameters
    ----------
    fn : callable
        Zero-argument callable that performs the LLM invocation.
    entity_name : str
        Used in log messages only.
    stage : str
        "structured" or "raw" — used in log messages.
    max_attempts : int
        Total attempts including the first (default 5).
    base_delay : float
        Initial wait in seconds before the first retry (default 5.0).
        Doubles each attempt, capped at max_delay.
    max_delay : float
        Maximum wait between retries in seconds (default 60.0).

    Returns
    -------
    The return value of fn() on success.

    Raises
    ------
    The last exception if all attempts are exhausted, or immediately for
    non-retryable errors (auth failures, validation errors, etc.).
    """
    last_exc: Exception | None = None
    for attempt in range(1, max_attempts + 1):
        try:
            return fn()
        except Exception as exc:
            if not _is_retryable(exc):
                # Non-transient — propagate immediately (validation, auth, etc.)
                raise
            last_exc = exc
            if attempt == max_attempts:
                break
            delay = min(base_delay * (2 ** (attempt - 1)), max_delay)
            logger.warning(
                "%s %r — transient error (attempt %d/%d), retrying in %.1fs. Error: %s",
                stage, entity_name, attempt, max_attempts, delay, exc,
            )
            time.sleep(delay)

    logger.error(
        "%s %r — all %d attempts exhausted. Last error: %s",
        stage, entity_name, max_attempts, last_exc,
    )
    raise last_exc


# ---------------------------------------------------------------------------
# Prompt
#
# The context passed here is already filtered to entity-matched sources only
# (by entity_match.py + filter_context()), so there is no need to instruct
# the LLM to judge entity relevance. Focus is purely on finding attribute values.
# ---------------------------------------------------------------------------

_PROMPT_TEMPLATE = """\
You are a structured data extraction assistant.

Your task is to extract candidate values for the attributes listed below from
the provided web sources. These sources have passed entity-matching: none of
them are confirmed to describe a DIFFERENT entity. Some sources may not
explicitly confirm the target entity's identity (no contradicting identifier
was found) — extract cautiously from these and rely on the excerpt to justify
the value; do not assume general attribute overlap confirms identity.

For each candidate value, perform SEMANTIC NORMALISATION on the spot:
convert the value to match the attribute's unit and scale as described
(e.g. if unit is "millions" and the source says "3,685,000", output 3.685).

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
     - raw_value    : value AFTER semantic normalisation (converted to target unit/scale)
     - unit         : the normalised unit (e.g. "millions", "km²"), null if not applicable
     - timestamp    : year or date qualifier if mentioned (e.g. "2026"), null if absent
     - excerpt      : shortest verbatim snippet (≤ 30 words) from which you extracted the value

2. SEMANTIC NORMALISATION (perform inside raw_value, not separately):
   - Numerical: convert to the target unit/scale from the attribute description.
     e.g. population in "millions" → 3,685,000 becomes 3.685
   - Categorical: use the canonical form where obvious (e.g. "Kai Wegner" not "K. Wegner").
   - Temporal: keep the value as-is; capture the year in timestamp.

3. NULL HANDLING: If a source does not mention an attribute, omit it from that
   source's candidates — do not invent values.

Return ONLY a JSON object (no markdown fences, no preamble):
{{
  "attributes": {{
    "<attr_key>": [
      {{
        "source_index": <int>,
        "source_url": "<str>",
        "raw_value": <any>,
        "unit": <str|null>,
        "timestamp": <str|null>,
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


# ---------------------------------------------------------------------------
# LLM output schema
# ---------------------------------------------------------------------------

class _CandidateOut(BaseModel):
    source_index: int
    source_url:   str
    raw_value:    Any
    unit:         Optional[str] = None
    timestamp:    Optional[str] = None
    excerpt:      Optional[str] = None


class _ExtractionOut(BaseModel):
    attributes: Dict[str, List[_CandidateOut]] = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# Schema block builder (mirrors P2-V1 _build_schema_block)
# ---------------------------------------------------------------------------

def _fusion_method(attr_type: AttributeType) -> str:
    return {
        AttributeType.CATEGORICAL: "majority_vote",
        AttributeType.NUMERICAL:   "recency_precision",
        AttributeType.TEMPORAL:    "recency",
    }.get(attr_type, "majority_vote")


def _build_schema_block(attributes: List[AttributeSchema]) -> str:
    lines: List[str] = []
    for attr in attributes:
        header = (
            f"- {attr.name} "
            f"(key: {attr.key}, type: {attr.attr_type.value}"
        )
        if attr.unit:
            header += f", unit: {attr.unit}"
        header += f", fusion: {_fusion_method(attr.attr_type)})"
        lines.append(header)
        if attr.description:
            lines.append(f"  {attr.description}")
    return "\n".join(lines)


def _build_prefilled_block(entity: Entity, attr_key_map: Dict[str, AttributeSchema]) -> str:
    lines: List[str] = []
    for key, cell in entity.prefilled_values.items():
        if cell.is_missing():
            continue
        label = attr_key_map[key].name if key in attr_key_map else key
        lines.append(f"  {label}: {cell.value}")
    return "\n".join(lines) if lines else "  (none)"


# ---------------------------------------------------------------------------
# LLM factory (identical to P2-V1 _build_llm)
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


def _build_llm(provider: str, api_key: Optional[str], model: Optional[str], max_tokens: int):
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
            raise ImportError("pip install langchain-openai") from e
        kwargs: dict = {"model": resolved_model, "api_key": resolved_key, "max_tokens": max_tokens}
        if provider == "openrouter":
            kwargs["base_url"] = "https://openrouter.ai/api/v1"
        return ChatOpenAI(**kwargs)

    if provider == "anthropic":
        try:
            from langchain_anthropic import ChatAnthropic
        except ImportError as e:
            raise ImportError("pip install langchain-anthropic") from e
        return ChatAnthropic(model=resolved_model, api_key=resolved_key, max_tokens=max_tokens)

    raise ValueError(f"Unknown provider '{provider}'. Supported: {sorted(_ENV_KEYS)}")


# ---------------------------------------------------------------------------
# ExtractionChain
# ---------------------------------------------------------------------------

class ExtractionChain:
    """
    One LLM call that extracts AND semantically normalises all candidate values
    for one entity from entity-matched (pre-filtered) web sources.

    Expects the context passed to run() to already be filtered — call
    entity_match.filter_context() before invoking this chain.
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
        self._llm     = _build_llm(provider, api_key, model, max_tokens)
        self._prompt  = ChatPromptTemplate.from_template(_PROMPT_TEMPLATE)
        self.provider = provider
        self.model    = model or _DEFAULT_MODELS[provider]
        logger.info(
            "ExtractionChain ready | provider=%s | model=%s",
            self.provider, self.model,
        )

    def run(
        self,
        *,
        entity: Entity,
        target_attrs: List[AttributeSchema],
        all_attrs: List[AttributeSchema],
        context: str,           # pre-filtered by entity_match.filter_context()
        entity_type: str,
    ) -> ExtractionResult:
        """
        Extract and normalise candidates for all target attributes.
        context must contain only entity-matched sources.
        Returns ExtractionResult; empty candidates mean the sources did not
        mention that attribute (retrieval gap), not an entity mismatch.
        """
        if not context.strip():
            # All sources were filtered out by entity matching — short-circuit
            logger.info(
                "Extraction %r | no matched sources — returning empty candidates",
                entity.name,
            )
            return ExtractionResult(
                entity_name=entity.name,
                attributes={attr.key: [] for attr in target_attrs},
                llm_input_tokens=0,
                llm_output_tokens=0,
                llm_cost_usd=0.0,
            )

        attr_key_map = {a.key: a for a in all_attrs}
        prompt_vars  = {
            "entity_name":     entity.name,
            "entity_type":     entity_type or "unknown",
            "prefilled_block": _build_prefilled_block(entity, attr_key_map),
            "schema_block":    _build_schema_block(target_attrs),
            "context":         context,
            "few_shot":        get_few_shot(entity_type),
        }

        prompt_value   = self._prompt.invoke(prompt_vars)
        handler        = _TokenCountHandler()
        structured_llm = self._llm.with_structured_output(_ExtractionOut)

        llm_out: Optional[_ExtractionOut] = None
        error: Optional[str] = None

        try:
            # Structured output with retry — handles 429 / 5xx transparently
            llm_out = _invoke_with_retry(
                lambda: structured_llm.invoke(
                    prompt_value,
                    config={"callbacks": [handler]},
                ),
                entity_name=entity.name,
                stage="ExtractionChain structured",
            )
        except Exception as exc:
            logger.warning(
                "Structured output failed for %r — retrying raw. Error: %s",
                entity.name, exc,
            )
            try:
                # Raw fallback with retry — for models that ignore structured output
                raw_msg = _invoke_with_retry(
                    lambda: self._llm.invoke(prompt_value, config={"callbacks": [handler]}),
                    entity_name=entity.name,
                    stage="ExtractionChain raw",
                )
                raw_text = raw_msg.content if hasattr(raw_msg, "content") else str(raw_msg)

                # Strip markdown fences and LaTeX wrappers
                clean = re.sub(r"```(?:json)?|```", "", raw_text)
                clean = re.sub(r"\\begin\{[^}]*\}|\\end\{[^}]*\}|\\texttt\{?", "", clean)

                # Extract outermost JSON object
                start, end = clean.find("{"), clean.rfind("}")
                if start == -1 or end == -1:
                    error = f"No JSON found in raw response: {raw_text[:200]}"
                else:
                    json_str = clean[start:end + 1]
                    # Strip control characters that break JSON parsers
                    # (free models occasionally embed \u0000-\u001F inside strings)
                    json_str = re.sub(r"[\x00-\x1f]", " ", json_str)
                    try:
                        llm_out = _ExtractionOut.model_validate_json(json_str)
                    except Exception:
                        # Last resort: json.loads (more lenient) then validate
                        import json as _json
                        llm_out = _ExtractionOut.model_validate(_json.loads(json_str))
            except Exception as exc2:
                error = f"Raw fallback also failed: {exc2}"

        in_tok  = handler.input_tokens
        out_tok = handler.output_tokens
        cost    = estimate_cost(self.model, in_tok, out_tok)

        logger.info(
            "ExtractionChain %r | in=%d out=%d tokens | cost=$%.6f",
            entity.name, in_tok, out_tok, cost,
        )

        if error or llm_out is None:
            return ExtractionResult(
                entity_name=entity.name,
                prompt=prompt_value.to_messages()[0].content,
                llm_input_tokens=in_tok,
                llm_output_tokens=out_tok,
                llm_cost_usd=cost,
                error=error or "LLM returned no output",
            )

        attributes: Dict[str, List[CandidateValue]] = {}
        for attr_key, cands in llm_out.attributes.items():
            attributes[attr_key] = [
                CandidateValue(
                    source_index=c.source_index,
                    source_url=c.source_url,
                    raw_value=c.raw_value,
                    unit=c.unit,
                    timestamp=c.timestamp,
                    excerpt=c.excerpt,
                )
                for c in cands
            ]

        # Ensure every target attribute key is present (empty list = not found in sources)
        for attr in target_attrs:
            attributes.setdefault(attr.key, [])

        # Log coverage gaps — empty here means retrieval gap, not entity mismatch
        empty = [k for k, v in attributes.items() if not v]
        if empty:
            logger.info(
                "Extraction %r | no candidates found for: %s (retrieval gap)",
                entity.name, ", ".join(empty),
            )

        n_total = sum(len(v) for v in attributes.values())
        logger.info(
            "Extraction %r | %d candidates across %d attributes",
            entity.name, n_total, len(attributes),
        )

        return ExtractionResult(
            entity_name=entity.name,
            attributes=attributes,
            prompt=prompt_value.to_messages()[0].content,
            llm_input_tokens=in_tok,
            llm_output_tokens=out_tok,
            llm_cost_usd=cost,
        )