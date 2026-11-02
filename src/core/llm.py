"""
Language-model infrastructure shared by all stages: model factory, pricing
and cost estimate, token counting, retry and structured-output fallback.

Two providers are supported, both through LangChain's ChatOpenAI: "openai"
and "openrouter". A model must have an entry in _PRICE_PER_M, otherwise
build_llm() refuses it, so that cost tracking never silently reports $0.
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
# Note: DEFAULT_OPENAI_MODEL ("gpt-6.1-sol") has no entry in _PRICE_PER_M, so with
# the openai provider a model must be given explicitly.
# ---------------------------------------------------------------------------

DEFAULT_OPENROUTER_MODEL = "nvidia/nemotron-3-ultra-550b-a55b:free"
DEFAULT_OPENAI_MODEL     = "gpt-6.1-sol"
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
    """Return the default model of a provider."""
    return _DEFAULT_MODELS[provider]


# ---------------------------------------------------------------------------
# Pricing — USD per 1M tokens.
# ---------------------------------------------------------------------------

# (input_rate, cached_input_rate, cache_write_rate, output_rate) — USD per 1M tokens.
_PRICE_PER_M: Dict[str, tuple[float, float, float, float]] = {
    "nvidia/nemotron-3-ultra-550b-a55b:free": (0,   0,   0,   0),
    "gpt-5.5":                                (5, 0.5,  0, 30.00),
    "gpt-6.1-sol":                            (2, 0.1,  2.5, 10.00),
    "gpt-5-mini":                             (0.25, 0.025,  0, 2.00),
}


# Models that accept explicit cache breakpoints. Older models reject the
# cache fields.
_EXPLICIT_CACHE_MODELS = {"gpt-6.1-sol"}

def supports_explicit_cache(provider: str, model: Optional[str]) -> bool:
    """True if the provider is "openai" and the model (or the provider's
    default) accepts explicit cache breakpoints."""
    return provider == "openai" and (model or _DEFAULT_MODELS[provider]) in _EXPLICIT_CACHE_MODELS


def estimate_cost(
    model: str,
    input_tokens: int,
    output_tokens: int,
    cached_input_tokens: int = 0,
    cache_write_tokens: int = 0,
) -> float:
    """Estimate the cost of a call in USD.

    cached_input_tokens and cache_write_tokens are subsets of input_tokens.
    The remaining input is billed at the input rate, each subset at its own
    rate. Returns 0.0 with a warning for a model without a price entry.
    """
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
    """Count input, output, cached-input and cache-write tokens.

    Counts accumulate over every call the handler sees, so a failed
    structured attempt, its raw fallback and any retries are all billed.
    """
    def __init__(self) -> None:
        super().__init__()
        self.input_tokens:        int = 0
        self.output_tokens:       int = 0
        self.cached_input_tokens: int = 0  # subset of input_tokens billed at OpenAI's cached rate
        self.cache_write_tokens: int = 0

    def on_llm_end(self, response, **kwargs) -> None:
        """Add the usage of one finished call, read from the provider's
        usage fields."""
        llm_output = response.llm_output or {}
        usage = llm_output.get("usage") or llm_output.get("token_usage") or {}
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
    """True for transient errors: HTTP 429/500/502/503/504, or a message
    mentioning a rate limit, a temporary failure or overload."""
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
    """Call fn(), retrying transient errors with exponential backoff.

    Waits base_delay, then doubles, up to max_delay, for at most
    max_attempts attempts. Non-transient errors are raised at once. After
    the last attempt the last error is raised.
    """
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
    """Build a ChatOpenAI client for "openai" or "openrouter".

    Args:
        provider: "openai" or "openrouter".
        api_key: Falls back to OPENAI_API_KEY or OPENROUTER_API_KEY.
        model: Falls back to the provider's default model.
        max_tokens: Maximum output tokens.
        prompt_cache_key: OpenAI only. Routes requests with a shared prefix
            to the same cache.
        explicit_cache: OpenAI only. If True and the model supports it,
            enables explicit cache breakpoints.

    Raises:
        ValueError: If the model has no price entry, no API key is found,
            or the provider is unknown.
        ImportError: If langchain-openai is not installed.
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
    """Extract the outermost JSON object from a raw response, removing code
    fences, LaTeX wrappers and control characters. None if there is none."""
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
    """Call a stage and parse its output into output_model.

    Tries structured_llm first. If it fails with a non-transient error
    (e.g. the model ignored the schema), calls llm directly and parses the
    JSON from the raw text. The whole attempt is retried on transient
    errors via invoke_with_retry(), which is the only retry layer. handler
    counts the tokens of every call made.

    Raises:
        RuntimeError: If no valid JSON can be parsed from the raw response.
        Exception: The last transient error once all retries are used.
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