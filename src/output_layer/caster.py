"""
caster.py

Structural type casting for the Output Layer.

Responsibility: convert raw LLM-returned values to the correct Python type
based on AttributeSchema.attr_type. Semantic normalization (unit conversion,
scale harmonization) is already handled inside the pipeline prompts — this
module only does structural casting.

Rules:
  NUMERICAL   -> float (int if value has no fractional part and schema implies integer)
  CATEGORICAL -> str
  TEMPORAL    -> str  (preserve as-is; temporal parsing is evaluation-framework's job)
  TEXT        -> str
  UNKNOWN     -> returned as-is with a warning

All casts are null-safe: None passes through unchanged.
Failed casts set cast_error on the AssembledCell and fall back to the raw value.
"""

from __future__ import annotations

import logging
from typing import Any, Optional

from input_layer.models import AttributeType

logger = logging.getLogger(__name__)

# Numeric tolerance: if a float is within this epsilon of an integer,
# keep as float (don't silently truncate precision).
_NUMERIC_EPSILON = 1e-9


def _cast_numerical(value: Any, attr_key: str) -> tuple[Any, Optional[str]]:
    """
    Cast to float. Returns (cast_value, cast_error).
    cast_error is None on success.
    """
    if value is None:
        return None, None
    try:
        # Strip commas from e.g. "3,685,000"
        if isinstance(value, str):
            value = value.replace(",", "").strip()
        return float(value), None
    except (ValueError, TypeError) as e:
        return value, f"Cannot cast {value!r} to float: {e}"


def _cast_categorical(value: Any, attr_key: str) -> tuple[Any, Optional[str]]:
    if value is None:
        return None, None
    try:
        return str(value).strip(), None
    except Exception as e:
        return value, f"Cannot cast {value!r} to str: {e}"


def _cast_temporal(value: Any, attr_key: str) -> tuple[Any, Optional[str]]:
    """
    Keep temporal values as strings — preserves "2026", "Q1 2026", "January 2026"
    without loss. The evaluation framework handles temporal comparison.
    """
    if value is None:
        return None, None
    try:
        return str(value).strip(), None
    except Exception as e:
        return value, f"Cannot cast temporal {value!r} to str: {e}"


def _cast_text(value: Any, attr_key: str) -> tuple[Any, Optional[str]]:
    if value is None:
        return None, None
    try:
        return str(value).strip(), None
    except Exception as e:
        return value, f"Cannot cast {value!r} to str: {e}"


# Dispatch table
_CASTERS = {
    AttributeType.NUMERICAL:   _cast_numerical,
    AttributeType.CATEGORICAL: _cast_categorical,
    AttributeType.TEMPORAL:    _cast_temporal,
    AttributeType.TEXT:        _cast_text,
}


def cast_value(
    value: Any,
    attr_type: AttributeType,
    attr_key: str,
) -> tuple[Any, Optional[str]]:
    """
    Cast a single value to the target type.

    Returns
    -------
    (cast_value, cast_error)
    cast_error is None on success, a string description on failure.
    On failure, cast_value equals the original raw value (no data loss).
    """
    if value is None:
        return None, None

    caster = _CASTERS.get(attr_type)
    if caster is None:
        # AttributeType.UNKNOWN — warn and pass through
        logger.warning(
            "Unknown attr_type for %r — value passed through as-is: %r",
            attr_key, value,
        )
        return value, None

    cast_val, error = caster(value, attr_key)
    if error:
        logger.warning("Cast error for %r: %s", attr_key, error)
    return cast_val, error
