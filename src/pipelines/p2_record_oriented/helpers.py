"""
helpers.py

Shared infrastructure for P2-V2 stages (entity_match.py, extraction.py):
LLM factory, retry/backoff, token counting, cost estimation, structured-output
+ raw-JSON fallback, and prompt-building helpers common to both stages.

"""

from __future__ import annotations

import logging
import os
import re
import time
from typing import Callable, Dict, List, Optional, TypeVar

from langchain_core.callbacks import BaseCallbackHandler
from pydantic import BaseModel

from input_layer.models import AttributeSchema, AttributeType, Entity

logger = logging.getLogger(__name__)
T = TypeVar("T", bound=BaseModel)

# ---------------------------------------------------------------------------
# Defaults / provider config
# ---------------------------------------------------------------------------

DEFAULT_OPENROUTER_MODEL = "nvidia/nemotron-3-ultra-550b-a55b:free"
DEFAULT_OPENAI_MODEL     = "gpt-5-nano-2025-08-07"
DEFAULT_ANTHROPIC_MODEL  = "claude-haiku-4-5-20251001"
MAX_TOKENS               = 16000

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

# ---------------------------------------------------------------------------
# Pricing — USD per 1M tokens, verified June 2026.
# ---------------------------------------------------------------------------

_PRICE_PER_M: Dict[str, tuple[float, float]] = {
    "nvidia/nemotron-3-ultra-550b-a55b:free":   (0,     0),
    "gpt-5-nano-2025-08-07":                    (0.05,  0.40),
    "gpt-5.4-nano":                             (0.20,  1.25),
    "gpt-5.4":                                  (2.50, 15.00),
    "claude-haiku-4-5-20251001":                (1.00,  5.00),
    "claude-sonnet-4-6":                        (3.00, 15.00),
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

class TokenCountHandler(BaseCallbackHandler):
    def __init__(self) -> None:
        super().__init__()
        self.input_tokens:  int = 0
        self.output_tokens: int = 0

    def on_llm_end(self, response, **kwargs) -> None:
        llm_output = response.llm_output or {}
        usage = llm_output.get("usage") or llm_output.get("token_usage") or {}
        self.input_tokens  = int(usage.get("input_tokens")  or usage.get("prompt_tokens")    or 0)
        self.output_tokens = int(usage.get("output_tokens") or usage.get("completion_tokens") or 0)


# ---------------------------------------------------------------------------
# Retry helper
# ---------------------------------------------------------------------------

def _is_retryable(exc: Exception) -> bool:
    msg = str(exc).lower()
    if any(code in msg for code in ("429", "500", "502", "503", "504")):
        return True
    if "rate_limit" in msg or "rate limit" in msg:
        return True
    if "temporarily" in msg or "overloaded" in msg:
        return True
    return False


def invoke_with_retry(
    fn: Callable[[], T],
    *,
    entity_name: str,
    stage: str,
    max_attempts: int = 3,
    base_delay: float = 10.0,
    max_delay: float = 60.0,
) -> T:
    """Retries fn() on transient errors only. fn() must handle its own
    non-retryable fallback internally (e.g. structured -> raw)."""
    last_exc: Optional[Exception] = None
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

    logger.error("%s %r — all %d attempts exhausted. Last error: %s", stage, entity_name, max_attempts, last_exc)
    raise last_exc


# ---------------------------------------------------------------------------
# LLM factory
# ---------------------------------------------------------------------------

def build_llm(provider: str, api_key: Optional[str], model: Optional[str], max_tokens: int):
    resolved_key   = api_key or os.environ.get(_ENV_KEYS[provider], "")
    resolved_model = model or _DEFAULT_MODELS[provider]

    if not resolved_key:
        raise ValueError(f"{provider.capitalize()} API key not provided. Pass api_key= or set {_ENV_KEYS[provider]}.")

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
# Structured-output invocation with raw-JSON fallback
# ---------------------------------------------------------------------------

def _clean_json_text(raw_text: str) -> Optional[str]:
    clean = re.sub(r"```(?:json)?|```", "", raw_text)
    clean = re.sub(r"\\begin\{[^}]*\}|\\end\{[^}]*\}|\\texttt\{?", "", clean)
    start, end = clean.find("{"), clean.rfind("}")
    if start == -1 or end == -1:
        return None
    json_str = clean[start:end + 1]
    return re.sub(r"[\x00-\x1f]", " ", json_str)  # strip control chars


def invoke_structured_with_fallback(
    *,
    llm,
    structured_llm,
    prompt_value,
    output_model: type[T],
    entity_name: str,
    stage: str,
    handler: TokenCountHandler,
) -> T:
    """
    Try structured_llm first; on non-retryable failure (model ignored the
    schema), fall back to a raw call on llm and hand-parse the JSON. The
    whole attempt is retried end-to-end on transient errors via
    invoke_with_retry, so a 429 hitting either call still gets retried.
    """

    def _attempt_invoke() -> T:
        try:
            return structured_llm.invoke(prompt_value, config={"callbacks": [handler]})
        except Exception as exc:
            if _is_retryable(exc):
                raise
            logger.warning(
                "%s: structured output failed for %r — falling back to raw invoke. Error: %s",
                stage, entity_name, exc,
            )

        raw_msg  = llm.invoke(prompt_value, config={"callbacks": [handler]})
        raw_text = raw_msg.content if hasattr(raw_msg, "content") else str(raw_msg)

        json_str = _clean_json_text(raw_text)
        if json_str is None:
            logger.error("%s: no JSON found in raw response for %r:\n%s", stage, entity_name, raw_text)
            raise RuntimeError(
                f"No JSON object found in raw LLM response for {entity_name!r}. "
                f"Response started with: {raw_text[:200]!r}"
            )

        try:
            return output_model.model_validate_json(json_str)
        except Exception as parse_exc:
            try:
                import json as _json
                return output_model.model_validate(_json.loads(json_str))
            except Exception as final_exc:
                logger.error(
                    "%s: all parsing attempts failed for %r. "
                    "model_validate_json error: %s | fallback error: %s\nRaw response (first 500 chars): %s",
                    stage, entity_name, parse_exc, final_exc, raw_text[:500],
                )
                raise RuntimeError(
                    f"Failed to parse LLM response for {entity_name!r} as valid "
                    f"{output_model.__name__} after all fallback attempts. Final parse error: {final_exc}"
                ) from final_exc

    return invoke_with_retry(_attempt_invoke, entity_name=entity_name, stage=stage)


# ---------------------------------------------------------------------------
# Fusion method lookup
# ---------------------------------------------------------------------------

TYPE_DEFAULT_RESOLVER: Dict[str, str] = {
    "categorical": "voting",
    "numerical":   "median",
    "temporal":    "most_recent",
}


def resolver_name_for(schema: AttributeSchema) -> str:
    """
    Resolve the fusion resolver name for one attribute: explicit
    schema.fusion_resolver wins if set, else fall back to the type default.
    fusion.py's _resolve_resolver_name should call this too, rather than
    keeping its own copy, so the two stages never drift apart again.
    """
    explicit = getattr(schema, "fusion_resolver", None)
    if explicit:
        return explicit.strip().lower()
    return TYPE_DEFAULT_RESOLVER.get(schema.attr_type.value, "voting")


# ---------------------------------------------------------------------------
# Shared prompt-building
# ---------------------------------------------------------------------------

def build_schema_block(attributes: List[AttributeSchema]) -> str:
    lines: List[str] = []
    for attr in attributes:
        header = f"- {attr.name} (key: {attr.key}, type: {attr.attr_type.value}"
        if attr.unit:
            header += f", unit: {attr.unit}"
        header += ")"
        lines.append(header)
        if attr.description:
            lines.append(f"  {attr.description}")
    return "\n".join(lines)


def build_prefilled_block(entity: Entity, attr_key_map: Dict[str, AttributeSchema]) -> str:
    lines: List[str] = []
    for key, cell in entity.prefilled_values.items():
        if cell.is_missing():
            continue
        label = attr_key_map[key].name if key in attr_key_map else key
        lines.append(f"  {label}: {cell.value}")
    return "\n".join(lines) if lines else "  (none)"