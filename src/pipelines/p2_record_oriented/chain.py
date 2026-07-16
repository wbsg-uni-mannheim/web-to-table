"""
chain.py

LangChain-based IE + DI chain for Pipeline 2.

Responsibilities:
  - Define the fusion method selector.
  - Build the ChatPromptTemplate.
  - Configure the LLM with structured output.
  - Map the validated LLM response to FusedCell objects.
  - Expose P2Chain.run() as the single entry point for runner.py.

How LLM invocation works for each entity.
runner.py calls chain.run() once per entity and receives: ChainResult

Adding a new provider: add a branch in _build_llm().
"""

from __future__ import annotations

import logging
import os
import re
import time
from typing import Any, Dict, List, Literal, Optional, Tuple

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import AIMessage
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field
from dotenv import load_dotenv

from input_layer.models import AttributeSchema, AttributeType, Entity

from .few_shots import get_few_shot
from .models import CandidateValue, FusedCell, ChainResult, VALID_FUSION_METHODS

load_dotenv()

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------

DEFAULT_OPENROUTER_MODEL     = "openai/gpt-oss-120b:free"
DEFAULT_OPENAI_MODEL         = "gpt-5-nano-2025-08-07"
DEFAULT_ANTHROPIC_MODEL      = "claude-haiku-4-5-20251001"
MAX_TOKENS                   = 16000 # 4096
DEFAULT_CONFIDENCE_THRESHOLD = 0.5

# ---------------------------------------------------------------------------
# Pricing table — USD per 1M tokens, verified June 2026.
# Sources: https://developers.openai.com/api/docs/pricing, 
# https://platform.claude.com/docs/en/about-claude/pricing
# ---------------------------------------------------------------------------

_PRICE_PER_M: dict[str, tuple[float, float]] = {
    # model_id: (input_usd_per_1m, output_usd_per_1m)

    # OpenRouter free models
    "openai/gpt-oss-120b:free":  (0,  0),

    # OpenAI — cheapest to most capable
    "gpt-5-nano-2025-08-07":     (0.05,  0.40),   # cheapest; use for smoke tests
    "gpt-5.4-nano":              (0.20,  1.25),
    "gpt-5.4":                   (2.50, 15.00),

    # Anthropic
    "claude-haiku-4-5-20251001": (1.00,  5.00),   # cheapest
    "claude-sonnet-4-6":         (3.00, 15.00),
}


def estimate_cost(model: str, input_tokens: int, output_tokens: int) -> float:
    """
    Return estimated USD cost for one LLM call.
    Returns 0.0 with a warning for unknown models — add them to _PRICE_PER_M.
    """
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
# Retry helper
#
# Wraps an LLM invocation callable with exponential backoff for transient
# errors (429 rate limit, 5xx server errors). Validation/schema errors and
# auth errors are re-raised immediately — retrying won't help those, so they
# fall straight through to the raw-output fallback (or, if already in the
# raw fallback, straight to the caller).
# ---------------------------------------------------------------------------

def _is_retryable(exc: Exception) -> bool:
    """Return True for transient provider errors worth retrying."""
    msg = str(exc)
    if "429" in msg or "500" in msg or "502" in msg or "503" in msg or "504" in msg:
        return True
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
    max_attempts: int = 3,
    base_delay: float = 10.0,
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
# Fusion method selector
# ---------------------------------------------------------------------------

MAJORITY_VOTE     = "majority_vote"
RECENCY_PRECISION = "recency_precision"
RECENCY           = "recency"


def fusion_method(attr_type: AttributeType) -> str:
    """
    Return the fusion strategy name for a given AttributeType.

    Categorical  -> majority_vote
    Numerical    -> recency_precision
    Temporal     -> recency
    Text/Unknown -> majority_vote  (safe default)
    """
    return {
        AttributeType.CATEGORICAL: MAJORITY_VOTE,
        AttributeType.NUMERICAL:   RECENCY_PRECISION,
        AttributeType.TEMPORAL:    RECENCY,
    }.get(attr_type, MAJORITY_VOTE)


# ---------------------------------------------------------------------------
# LLM output schema
#
# Used ONLY for structured output binding — separate from the internal
# FusedCell/CandidateValue models in models.py, which carry methods,
# validators, and properties the LLM schema should not have.
# ---------------------------------------------------------------------------

class _LLMCandidate(BaseModel):
    source_index: int
    source_url: str
    raw_value: str | float | int | bool | None
    unit: Optional[str] = None
    timestamp: Optional[str] = None


class _LLMAttribute(BaseModel):
    candidates: List[_LLMCandidate] = Field(default_factory=list)
    fused_value: str | float | int | bool | None = None
    confidence: float = Field(ge=0.0, le=1.0)
    fusion_method: Literal["majority_vote", "recency_precision", "recency"]
    rationale: str
    winning_source_url: Optional[str] = None
    null_reason: Optional[str] = None


class _LLMResponse(BaseModel):
    """Top-level schema the LLM must conform to via with_structured_output."""
    attributes: Dict[str, _LLMAttribute]


# ---------------------------------------------------------------------------
# Token count callback
#
# with_structured_output returns the parsed Pydantic object directly and
# does not expose usage_metadata on the return value. A callback handler
# is the clean way to capture token counts without calling the LLM twice.
# ---------------------------------------------------------------------------

class _TokenCountHandler(BaseCallbackHandler):
    """Captures input/output token counts from the LLM response."""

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
You are a structured data extraction and integration assistant.

Your task is to populate missing attribute values for a single entity by extracting
information from the retrieved web sources below, then fusing candidate values into
one final resolved value per attribute.

## Entity
Name: {entity_name}
Type: {entity_type}

## Already-known values (do NOT re-extract these)
{prefilled_block}

## Attributes to fill
{schema_block}

## Retrieved sources
{context}

## Instructions

1. EXTRACTION: For each attribute, scan ALL sources and extract every value you find.
   Record each candidate with: source_index, source_url, raw_value, unit (if applicable),
   timestamp (if applicable, e.g. "2026").

2. FUSION: Resolve candidates into a single fused_value per attribute using the
   fusion method specified in the schema:
   - majority_vote: pick the value agreed on by the most sources; break ties by
     preferring the more authoritative source.
   - recency_precision: prefer the most recent value; among equally recent values,
     prefer the more precise and specific one.
   - recency: prefer the most recent value regardless of precision.

3. SEMANTIC NORMALISATION: Convert units and scales to match the attribute description
   (e.g. convert a raw population figure of 3,685,000 to 3.685 if unit is "millions").
   Perform this inside fused_value.

4. CONFIDENCE: Assign a confidence score (0.0-1.0):
   - >= 0.8   strong evidence, multiple sources agree.
   - 0.5-0.79 single source or minor discrepancy between sources.
   - < {confidence_threshold}  return null — do not guess.

5. NULL POLICY — set fused_value to null when:
   - No source mentions the attribute.
   - Sources conflict irreconcilably.
   - Confidence would be < {confidence_threshold}.
   Populate null_reason briefly in all null cases.

6. EVIDENCE PRIORITY: Base your answer STRICTLY on the retrieved sources above.
   Do NOT use prior knowledge. If the sources do not contain the information,
   return null rather than guessing.

7. RATIONALE: Write a compact (one sentence) rationale explaining how you arrived
   at the fused value, or why it is null.

Return one entry for every attribute key, even when the value is null.

## Example
{few_shot}

Now extract and fuse values for entity: {entity_name!r}
"""


def _build_schema_block(attributes: List[AttributeSchema]) -> str:
    lines: List[str] = []
    for attr in attributes:
        header = (
            f"- {attr.name} "
            f"(key: {attr.key}, type: {attr.attr_type.value}"
        )
        if attr.unit:
            header += f", unit: {attr.unit}"
        header += f", fusion: {fusion_method(attr.attr_type)})"
        lines.append(header)
        if attr.description:
            lines.append(f"  {attr.description}")
    return "\n".join(lines)


def _build_prefilled_block(
    entity: Entity,
    attr_key_map: Dict[str, AttributeSchema],
) -> str:
    lines: List[str] = []
    for key, cell in entity.prefilled_values.items():
        if cell.is_missing():
            continue
        label = attr_key_map[key].name if key in attr_key_map else key
        lines.append(f"  {label}: {cell.value}")
    return "\n".join(lines) if lines else "  (none)"


def build_prompt_variables(
    entity: Entity,
    target_attrs: List[AttributeSchema],
    all_attrs: List[AttributeSchema],
    context: str,
    entity_type: str,
    confidence_threshold: float,
) -> Dict[str, str]:
    """
    Assemble all template variables for one entity invocation.
    Separated from run() for testability — call this to inspect the
    exact prompt that would be sent without making an LLM call.
    """
    attr_key_map = {a.key: a for a in all_attrs}
    # keys_list    = ", ".join(f'"{a.key}"' for a in target_attrs)
    no_ctx_note  = "(no sources retrieved — return null for all attributes)"

    return {
        "entity_name":          entity.name,
        "entity_type":          entity_type or "unknown",
        "prefilled_block":      _build_prefilled_block(entity, attr_key_map),
        "schema_block":         _build_schema_block(target_attrs),
        "context":              context if context else no_ctx_note,
        "confidence_threshold": str(confidence_threshold),
        # "keys_list":            keys_list,
        "few_shot":             get_few_shot(entity_type),
    }


# ---------------------------------------------------------------------------
# Response mapper
#
# No JSON parsing needed — with_structured_output guarantees a valid
# _LLMResponse object. This function only applies the confidence gate
# and maps to internal FusedCell models.
# ---------------------------------------------------------------------------

# def _null_cell(attr: AttributeSchema, reason: str) -> FusedCell:
#     return FusedCell(
#         attr_key=attr.key,
#         value=None,
#         confidence=0.0,
#         fusion_method=fusion_method(attr.attr_type),
#         rationale=reason,
#         winning_source_url=None,
#         null_reason=reason,
#     )


def _map_to_fused_cells(
    llm_response: _LLMResponse,
    attributes: List[AttributeSchema],
    source_url_map: Dict[int, str],
    confidence_threshold: float,
) -> Dict[str, FusedCell]:
    """
    Map the validated LLM output schema to internal FusedCell models.

    Applies the confidence gate and source_url_map fallback for candidates
    where the LLM omitted the URL.
    """
    fused: Dict[str, FusedCell] = {}

    for attr in attributes:
        key      = attr.key
        llm_attr = llm_response.attributes.get(key)

        if llm_attr is None:
            logger.warning("Attribute %r missing from LLM response — nulling.", key)
            fused[key] = FusedCell.null(
                            attr_key=attr.key,
                            fusion_method=fusion_method(attr.attr_type),
                            reason="Missing from LLM response",
                        )
            continue

        fused_value = llm_attr.fused_value
        null_reason = llm_attr.null_reason
        confidence  = llm_attr.confidence

        # Confidence gate
        if fused_value is not None and confidence < confidence_threshold:
            logger.debug(
                "Confidence gate: %r confidence=%.2f < %.2f — nulling.",
                key, confidence, confidence_threshold,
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
            for c in llm_attr.candidates
        ]

        fused[key] = FusedCell(
            attr_key=key,
            value=fused_value,
            confidence=confidence,
            fusion_method=llm_attr.fusion_method,
            rationale=llm_attr.rationale,
            winning_source_url=llm_attr.winning_source_url,
            candidates=candidates,
            null_reason=null_reason,
        )

    return fused


# ---------------------------------------------------------------------------
# LLM factory
# ---------------------------------------------------------------------------

_ENV_KEYS = {
    "openrouter": "OPENROUTER_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
    "openai":    "OPENAI_API_KEY",
}
_DEFAULT_MODELS = {
    "openrouter": DEFAULT_OPENROUTER_MODEL,
    "anthropic": DEFAULT_ANTHROPIC_MODEL,
    "openai":    DEFAULT_OPENAI_MODEL,
}

def _build_llm(
    provider: str,
    api_key: Optional[str],
    model: Optional[str],
    max_tokens: int,
):
    """
    Instantiate the appropriate LangChain chat model.
    Lazy imports keep the module importable without both SDKs installed.
    """
    resolved_key   = api_key or os.environ.get(_ENV_KEYS[provider], "")
    resolved_model = model or _DEFAULT_MODELS[provider]

    if not resolved_key:
        raise ValueError(
            f"{provider.capitalize()} API key not provided. "
            f"Pass api_key= or set {_ENV_KEYS[provider]}."
        )

    if provider in {"openai", "openrouter"}:
        try:
            from langchain_openai import ChatOpenAI  # type: ignore
        except ImportError as e:
            raise ImportError(
                "langchain-openai is required. "
                "Install with: pip install langchain-openai"
            ) from e
        kwargs = {
            "model": resolved_model,
            "api_key": resolved_key,
            "max_tokens": max_tokens,
        }

        if provider == "openrouter":
            kwargs["base_url"] = "https://openrouter.ai/api/v1"

        return ChatOpenAI(**kwargs)

    if provider == "anthropic":
        try:
            from langchain_anthropic import ChatAnthropic  # type: ignore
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

class P2Chain:
    """
    Assembled LangChain chain for Pipeline 2.

    Uses with_structured_output to bind the LLM to _LLMResponse, eliminating
    JSON parsing failures. Token counts are captured via _TokenCountHandler
    without requiring a second LLM call.

    Both the structured-output call and the raw-output fallback are wrapped
    with exponential-backoff retry for transient provider errors (429 rate
    limits, 5xx server errors) via _invoke_with_retry. Non-transient errors
    (validation failures, auth errors) propagate immediately without
    consuming retry attempts.

    Usage
    -----
    chain = P2Chain(provider="openai")
    result = chain.run(
        entity=entity,
        target_attrs=target_attrs,
        all_attrs=spec.attributes,
        context=context,
        entity_type=spec.entity_type,
        source_url_map=source_url_map,
        confidence_threshold=0.5,
    )
    """

    def __init__(
        self,
        *,
        provider: str | None = None,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        max_tokens: int = MAX_TOKENS,
    ) -> None:
        provider = (provider or "openrouter").strip().lower()
        self._llm     = _build_llm(provider, api_key, model, max_tokens)
        self._prompt  = ChatPromptTemplate.from_template(_PROMPT_TEMPLATE)
        self.provider = provider
        self.model    = model or _DEFAULT_MODELS[provider]

        logger.info(
            "P2Chain ready | provider=%s | model=%s | max_tokens=%d",
            provider, self.model, max_tokens,
        )

    def run(
        self,
        *,
        entity: Entity,
        target_attrs: List[AttributeSchema],
        all_attrs: List[AttributeSchema],
        context: str,
        entity_type: str,
        source_url_map: Dict[int, str],
        confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
    ) -> ChainResult:
        """
        Run the chain for a single entity.

        Returns
        -------
        ChainResult

        Raises
        ------
        LangChain / provider API exceptions if both the structured output
        path and the raw fallback path exhaust their retries.
        runner.py is responsible for catching.
        """
        prompt_vars  = build_prompt_variables(
            entity=entity,
            target_attrs=target_attrs,
            all_attrs=all_attrs,
            context=context,
            entity_type=entity_type,
            confidence_threshold=confidence_threshold,
        )
        prompt_value = self._prompt.invoke(prompt_vars)

        # Bind structured output and attach token count callback.
        # with_structured_output guarantees a valid _LLMResponse object —
        # no JSON parsing or fence stripping needed downstream.
        # handler        = _TokenCountHandler()
        # structured_llm = self._llm.with_structured_output(_LLMResponse)
        handler = _TokenCountHandler()

        if self.provider in {"openai"}:
            structured_llm = self._llm.with_structured_output(_LLMResponse, method="function_calling")
        else:
            structured_llm = self._llm.with_structured_output(_LLMResponse)

        llm_response: Optional[_LLMResponse] = None

        def _attempt_invoke() -> _LLMResponse:
            """
            One full attempt: try structured output first, fall back to raw if the
            model ignores the schema. Non-retryable errors (parse failures, no JSON
            found) raise immediately. Transient errors (429, 5xx) are raised so the
            outer _invoke_with_retry loop can catch and retry the whole attempt.
            """
            try:
                return structured_llm.invoke(
                    prompt_value,
                    config={"callbacks": [handler]},
                )
            except Exception as exc:
                if _is_retryable(exc):
                    # Propagate so the outer retry loop handles it
                    raise
                # Non-retryable (model ignored schema, validation error, etc.)
                # — fall through to raw fallback
                logger.warning(
                    "Structured output failed for %r — falling back to raw invoke. Error: %s",
                    entity.name, exc,
                )

            # Raw fallback — model returned text instead of honouring the schema
            raw_msg  = self._llm.invoke(prompt_value, config={"callbacks": [handler]})
            raw_text = raw_msg.content if hasattr(raw_msg, "content") else str(raw_msg)

            # Strip markdown fences and LaTeX wrappers before extracting JSON
            clean = re.sub(r"```(?:json)?|```", "", raw_text)
            clean = re.sub(r"\\begin\{[^}]*\}|\\end\{[^}]*\}|\\texttt\{?", "", clean)

            start, end = clean.find("{"), clean.rfind("}")
            if start == -1 or end == -1:
                logger.error("No JSON found in raw response for %r:\n%s", entity.name, raw_text)
                raise RuntimeError(
                    f"No JSON object found in raw LLM response for {entity.name!r}. "
                    f"Response started with: {raw_text[:200]!r}"
                )

            json_str = clean[start:end + 1]
            # Strip control characters that break JSON parsers
            # (free models occasionally embed \u0000-\u001F inside strings)
            json_str = re.sub(r"[\x00-\x1f]", " ", json_str)

            try:
                return _LLMResponse.model_validate_json(json_str)
            except Exception as parse_exc:
                # Last resort: json.loads (more lenient) then validate
                try:
                    import json as _json
                    return _LLMResponse.model_validate(_json.loads(json_str))
                except Exception as final_exc:
                    logger.error(
                        "All parsing attempts failed for %r. "
                        "model_validate_json error: %s | json.loads/model_validate error: %s\n"
                        "Raw response (first 500 chars): %s",
                        entity.name, parse_exc, final_exc, raw_text[:500],
                    )
                    raise RuntimeError(
                        f"Failed to parse LLM response for {entity.name!r} as valid "
                        f"_LLMResponse after all fallback attempts. "
                        f"Final parse error: {final_exc}"
                    ) from final_exc

        # Outer retry loop: retries the ENTIRE attempt (structured → raw fallback)
        # on transient provider errors. This ensures a 429 that hits both the
        # structured call and the raw fallback call still gets retried end-to-end,
        # rather than exhausting two separate retry pools and then giving up.
        llm_response = _invoke_with_retry(
            _attempt_invoke,
            entity_name=entity.name,
            stage="P2Chain",
        )

        in_tokens  = handler.input_tokens
        out_tokens = handler.output_tokens
        logger.info(
            "LLM call for %r | provider=%s | in=%d out=%d tokens",
            entity.name, self.provider, in_tokens, out_tokens,
        )

        fused_cells = _map_to_fused_cells(
            llm_response=llm_response,
            attributes=target_attrs,
            source_url_map=source_url_map,
            confidence_threshold=confidence_threshold,
        )

        n_filled = sum(1 for c in fused_cells.values() if not c.is_null)
        n_null   = len(fused_cells) - n_filled
        cost     = estimate_cost(self.model, in_tokens, out_tokens)
        logger.info(
            "Entity %r: %d filled, %d null | cost=$%.6f",
            entity.name, n_filled, n_null, cost,
        )

        return ChainResult(
                    fused_cells=fused_cells,
                    input_tokens=in_tokens,
                    output_tokens=out_tokens,
                    cost_usd=cost,
                    prompt=prompt_value.to_messages()[0].content,
                )