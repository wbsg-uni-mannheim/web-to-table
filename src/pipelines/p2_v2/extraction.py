"""
extraction.py

Stage 2 of P2-V2: combined extraction + semantic normalisation.
...
"""

from __future__ import annotations

import logging
import os
import re
import time
from typing import Any, Dict, List, Optional

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field

from dotenv import load_dotenv

from input_layer.models import AttributeSchema, AttributeType, Entity
from .models import CandidateValue, ExtractionResult, VALID_FUSION_METHODS, SourceMatch
from .few_shots import get_few_shot

load_dotenv()
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Defaults — mirrors chain.py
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
# Token count callback
# ---------------------------------------------------------------------------

class _TokenCountHandler(BaseCallbackHandler):
    def __init__(self) -> None:
        super().__init__()
        self.input_tokens:  int = 0
        self.output_tokens: int = 0

    def on_llm_end(self, response, **kwargs) -> None:
        llm_output = response.llm_output or {}
        usage = llm_output.get("usage") or llm_output.get("token_usage") or {}
        self.input_tokens  = int(usage.get("input_tokens")  or usage.get("prompt_tokens")     or 0)
        self.output_tokens = int(usage.get("output_tokens") or usage.get("completion_tokens")  or 0)


# ---------------------------------------------------------------------------
# Retry helper — retries a whole attempt (structured -> raw fallback) on
# transient errors only. Also used by EntityMatchChain (imported from here);
# EntityMatchChain still uses the older two-pool retry style for now — worth
# aligning it to this single-attempt pattern in a later pass.
# ---------------------------------------------------------------------------

def _is_retryable(exc: Exception) -> bool:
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
    fn() should internally handle its own non-retryable fallback (e.g.
    structured -> raw) and only let transient errors propagate here.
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
# Prompt
# ---------------------------------------------------------------------------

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

3. NULL HANDLING: If a source does not mention an attribute, omit it from that
   source's candidates. Do not invent values.

4. DERIVED VALUES: Some attributes may require combining facts within the same source
   rather than extracting one explicit value. You may derive a value only when:
     - every fact the derivation depends on is explicitly stated in that source,
     - the derivation is deterministic and requires no assumptions,
     - all supporting facts are captured in the excerpt.
   Do not derive values by combining facts from different sources.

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


# ---------------------------------------------------------------------------
# LLM output schema
# ---------------------------------------------------------------------------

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


# ---------------------------------------------------------------------------
# Schema block builder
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
        header = f"- {attr.name} (key: {attr.key}, type: {attr.attr_type.value}"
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
# LLM factory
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
    entity_match.filter_context() before invoking this chain. source_matches
    (from the same EntityMatchResult) is required to stamp match_status onto
    each resulting CandidateValue for downstream fusion weighting.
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
        Extract and normalise candidates for all target attributes.
        context must contain only entity-matched sources (match + no_signal).
        Empty candidates mean the sources did not mention that attribute
        (retrieval gap), not an entity mismatch.
        """
        if not context.strip():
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

        prompt_value = self._prompt.invoke(prompt_vars)
        handler      = _TokenCountHandler()

        if self.provider == "openai":
            structured_llm = self._llm.with_structured_output(_ExtractionOut, method="function_calling")
        else:
            structured_llm = self._llm.with_structured_output(_ExtractionOut)

        def _attempt_invoke() -> _ExtractionOut:
            """
            One full attempt: try structured output, fall back to raw parsing
            if the model ignores the schema. Transient errors (429/5xx) are
            re-raised so the outer retry loop retries the WHOLE attempt.
            Non-retryable structured failures fall through to raw invoke
            within this same attempt, rather than opening a second retry pool.
            """
            try:
                return structured_llm.invoke(prompt_value, config={"callbacks": [handler]})
            except Exception as exc:
                if _is_retryable(exc):
                    raise
                logger.warning(
                    "Structured output failed for %r — falling back to raw invoke. Error: %s",
                    entity.name, exc,
                )

            raw_msg  = self._llm.invoke(prompt_value, config={"callbacks": [handler]})
            raw_text = raw_msg.content if hasattr(raw_msg, "content") else str(raw_msg)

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
            json_str = re.sub(r"[\x00-\x1f]", " ", json_str)

            try:
                return _ExtractionOut.model_validate_json(json_str)
            except Exception as parse_exc:
                try:
                    import json as _json
                    return _ExtractionOut.model_validate(_json.loads(json_str))
                except Exception as final_exc:
                    logger.error(
                        "All parsing attempts failed for %r. "
                        "model_validate_json error: %s | fallback error: %s\n"
                        "Raw response (first 500 chars): %s",
                        entity.name, parse_exc, final_exc, raw_text[:500],
                    )
                    raise RuntimeError(
                        f"Failed to parse LLM response for {entity.name!r} as valid "
                        f"_ExtractionOut after all fallback attempts. "
                        f"Final parse error: {final_exc}"
                    ) from final_exc

        error: Optional[str] = None
        llm_out: Optional[_ExtractionOut] = None
        try:
            llm_out = _invoke_with_retry(
                _attempt_invoke,
                entity_name=entity.name,
                stage="ExtractionChain",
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
                entity_name=entity.name,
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