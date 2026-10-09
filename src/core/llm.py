"""
core/llm.py

Shared LLM infrastructure used by any pipeline stage (P1 per-cell, P2
entity_match/extraction, P3 agentic loop): provider factory, retry/backoff,
token counting, cost estimation, and structured-output-with-raw-fallback.

Lives in core/, not a pipeline module, since P1/P3 need the identical
provider selection and retry semantics — duplicating this per pipeline
risks the retry logic and pricing table drifting out of sync.
"""

from __future__ import annotations

import logging
import os
import re
import time
from typing import Callable, Dict, Optional, TypeVar

from langchain_core.callbacks import BaseCallbackHandler
from pydantic import BaseModel

logger = logging.getLogger(__name__)
T = TypeVar("T", bound=BaseModel)

# ---------------------------------------------------------------------------
# Defaults / provider config
#
# Only "openai" and "openrouter" are supported providers (direct Anthropic
# provider support was dropped); gpt-5 is the official default, OpenRouter
# kept only for free-model test runs.
# ---------------------------------------------------------------------------

DEFAULT_OPENROUTER_MODEL = "nvidia/nemotron-3-ultra-550b-a55b:free"
DEFAULT_OPENAI_MODEL     = "gpt-5"
MAX_TOKENS               = 16000

_ENV_KEYS = {
    "openrouter": "OPENROUTER_API_KEY",
    "openai":     "OPENAI_API_KEY",
}
_DEFAULT_MODELS = {
    "openrouter": DEFAULT_OPENROUTER_MODEL,
    "openai":     DEFAULT_OPENAI_MODEL,
}

def default_model_for(provider: str) -> str:
    return _DEFAULT_MODELS[provider]


# ---------------------------------------------------------------------------
# Pricing — USD per 1M tokens.
# ---------------------------------------------------------------------------

# (input_rate, cached_input_rate, cache_write_rate, output_rate) — USD per 1M tokens.
_PRICE_PER_M: Dict[str, tuple[float, float, float, float]] = {
    "nvidia/nemotron-3-ultra-550b-a55b:free": (0,   0,   0,   0),
    "gpt-5":                                  (1.25, 0.125,  0, 10.00),
    "gpt-6.1-sol":                            (2, 0.1,  2.5, 10.00),
    "gpt-5-mini":                             (0.25, 0.025,  0, 2.00),
    "z-ai/glm-5.3-flash":                     (0.045, 0,  0, 0.14),
}


_EXPLICIT_CACHE_MODELS = {"gpt-6.1-sol"}   # older models reject the cache fields

def supports_explicit_cache(provider: str, model: Optional[str]) -> bool:
    return provider == "openai" and (model or _DEFAULT_MODELS[provider]) in _EXPLICIT_CACHE_MODELS


def estimate_cost(
    model: str,
    input_tokens: int,
    output_tokens: int,
    cached_input_tokens: int = 0,
    cache_write_tokens: int = 0,
) -> float:
    """cached_input_tokens and cache_write_tokens are subsets of input_tokens."""
    prices = _PRICE_PER_M.get(model)
    if prices is None:
        logger.warning("No pricing entry for model %r — cost reported as $0.00.", model)
        return 0.0
    in_rate, cached_rate, write_rate, out_rate = prices
    uncached_input = max(input_tokens - cached_input_tokens - cache_write_tokens, 0)
    return (
        uncached_input * in_rate
        + cached_input_tokens * cached_rate
        + cache_write_tokens * write_rate
        + output_tokens * out_rate
    ) / 1_000_000


# ---------------------------------------------------------------------------
# Token count callback
# ---------------------------------------------------------------------------

class TokenCountHandler(BaseCallbackHandler):
    """
    Accumulates (not overwrites) across every on_llm_end firing. A single
    handler instance is commonly reused across more than one real API
    call — e.g. invoke_structured_with_fallback's structured attempt
    followed by its raw fallback, or multiple retries in
    invoke_with_retry — and every one of those calls incurs real token
    cost that must be counted, not just the last call to complete.
    """
    def __init__(self) -> None:
        super().__init__()
        self.input_tokens:        int = 0
        self.output_tokens:       int = 0
        self.cached_input_tokens: int = 0  # subset of input_tokens billed at OpenAI's cached rate
        self.cache_write_tokens: int = 0

    def on_llm_end(self, response, **kwargs) -> None:
        llm_output = response.llm_output or {}
        usage = llm_output.get("usage") or llm_output.get("token_usage") or {}
        # logger.info("RAW USAGE DEBUG: llm_output=%r", llm_output) ## delete later
        self.input_tokens  += int(usage.get("input_tokens")  or usage.get("prompt_tokens")    or 0)
        self.output_tokens += int(usage.get("output_tokens") or usage.get("completion_tokens") or 0)
        details = usage.get("prompt_tokens_details") or usage.get("input_tokens_details") or {}
        self.cached_input_tokens += int(details.get("cached_tokens") or 0)
        self.cache_write_tokens += int(
            details.get("cache_write_tokens") or details.get("cache_creation_tokens") or 0
        )


# ---------------------------------------------------------------------------
# Retry helper
# ---------------------------------------------------------------------------

def _is_retryable(exc: Exception) -> bool:
    status = getattr(exc, "status_code", None) or getattr(getattr(exc, "response", None), "status_code", None)
    if status in (429, 500, 502, 503, 504):
        return True
    msg = str(exc).lower()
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

def build_llm(
    provider: str,
    api_key: Optional[str],
    model: Optional[str],
    max_tokens: int,
    *,
    prompt_cache_key: Optional[str] = None,
    explicit_cache: bool = True,
):
    """
    prompt_cache_key only applies to OpenAI's automatic prompt caching.
    Gated here (not left to callers) since OpenRouter backends vary per
    free model and won't honor it consistently.
    """
    resolved_key   = api_key or os.environ.get(_ENV_KEYS[provider], "")
    resolved_model = model or _DEFAULT_MODELS[provider]

    if resolved_model not in _PRICE_PER_M:
        raise ValueError(
            f"No pricing entry for model {resolved_model!r} in _PRICE_PER_M — "
            f"add one before running, or cost tracking will silently report $0.00."
        )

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
        if provider == "openai":
            extra: dict = {}
            if prompt_cache_key:
                extra["prompt_cache_key"] = prompt_cache_key
            if explicit_cache and resolved_model in _EXPLICIT_CACHE_MODELS:
                extra["prompt_cache_options"] = {"mode": "explicit"}
            if extra:
                kwargs["extra_body"] = extra
        return ChatOpenAI(**kwargs)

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
    handler accumulates tokens across both the structured attempt and the
    raw fallback (see TokenCountHandler) so a failed-but-billed structured
    call is never dropped from cost tracking.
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