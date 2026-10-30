"""
caster.py

Structural type casting for the Output Layer.

Responsibility: convert raw LLM-returned or prefilled-input values to the
correct Python type based on AttributeSchema.attr_type. Semantic
normalization (unit conversion, scale harmonization) is already handled
inside the pipeline prompts -- this module only does structural casting,
i.e. turning "1,234" into 1234.0, not turning "1234 mAh" into a
canonicalized unit.

Rules:
  NUMERICAL   -> float
  CATEGORICAL -> str
  TEMPORAL    -> str  (preserve as-is; temporal parsing is the
                        evaluation framework's job, not this module's)
  BOOLEAN     -> bool
  UNKNOWN     -> returned as-is with a warning

All casts are null-safe: None passes through unchanged, for both prefilled
input (a confirmed-absent value) and pipeline output (an unresolved cell).

Failed casts never raise. They set cast_error on the returned tuple (and,
downstream, on the AssembledCell) and fall back to the original raw value
-- a failed cast must never silently drop data, since the raw value is
still useful for error analysis even if it couldn't be coerced to the
expected type.
"""

from __future__ import annotations

import logging
from typing import Any, Optional
import numpy as np

from input_layer.models import AttributeType

logger = logging.getLogger(__name__)

_TRUE_STRINGS  = {"true", "yes", "y", "1"}
_FALSE_STRINGS = {"false", "no", "n", "0"}


def _cast_numerical(value: Any, attr_key: str) -> tuple[Any, Optional[str]]:
    """Cast to float. Strips thousands-separator commas from strings first
    (e.g. "1,234" -> 1234.0). Returns the original value with a cast_error
    string if it isn't numeric at all."""
    if value is None:
        return None, None
    try:
        if isinstance(value, str):
            value = value.replace(",", "").strip()
        return float(value), None
    except (ValueError, TypeError) as e:
        return value, f"Cannot cast {value!r} to float: {e}"


def _cast_categorical(value: Any, attr_key: str) -> tuple[Any, Optional[str]]:
    """Cast to a trimmed string. Categorical matching/normalization
    (case, synonyms, hierarchy) is an evaluation-time concern, not this
    module's -- it only guarantees the value is a plain str."""
    if value is None:
        return None, None
    try:
        return str(value).strip(), None
    except Exception as e:
        return value, f"Cannot cast {value!r} to str: {e}"


def _cast_temporal(value: Any, attr_key: str) -> tuple[Any, Optional[str]]:
    """Cast to a trimmed string, preserving whatever granularity the
    source gave ("2026", "Q1 2026", "January 2026", full ISO dates)
    without loss. The evaluation framework, not this module, is
    responsible for parsing/comparing temporal values."""
    if value is None:
        return None, None
    try:
        return str(value).strip(), None
    except Exception as e:
        return value, f"Cannot cast temporal {value!r} to str: {e}"


def _cast_boolean(value: Any, attr_key: str) -> tuple[Any, Optional[str]]:
    """Cast to bool. Accepts native bool, numeric 0/1, and common
    string variants ("true"/"false", "yes"/"no", "y"/"n") case-
    insensitively. Anything else is a cast_error."""
    if value is None:
        return None, None
    if isinstance(value, bool):
        return value, None
    if isinstance(value, (int, float)) and value in (0, 1):
        return bool(value), None
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in _TRUE_STRINGS:
            return True, None
        if normalized in _FALSE_STRINGS:
            return False, None
    return value, f"Cannot cast {value!r} to bool"


# Dispatch table -- one caster per AttributeType, checked against the
# schema's declared attr_type rather than inferred from the value itself,
# since inference would silently accept e.g. a numeric-looking string for
# a categorical attribute.
_CASTERS = {
    AttributeType.NUMERICAL:   _cast_numerical,
    AttributeType.CATEGORICAL: _cast_categorical,
    AttributeType.TEMPORAL:    _cast_temporal,
    AttributeType.BOOLEAN:     _cast_boolean,
}


def cast_value(
    value: Any,
    attr_type: AttributeType,
    attr_key: str,
) -> tuple[Any, Optional[str]]:
    """
    Cast a single value to the type its schema declares.

    Parameters
    ----------
    value
        The raw value to cast (from prefilled input or pipeline output).
    attr_type
        The attribute's declared AttributeType, used to select the caster.
    attr_key
        The attribute's key, used only for logging/error messages.

    Returns
    -------
    (cast_value, cast_error)
        cast_error is None on success, a description of the failure
        otherwise. On failure, cast_value equals the original raw value
        -- callers must not treat a cast_error as data loss.
    """
    if isinstance(value, np.generic):   # np.bool_, np.float64, np.int64, ...
        value = value.item()
    caster = _CASTERS.get(attr_type)
    if caster is None:
        if value is not None:
            logger.warning(
                "Unknown attr_type for %r -- value passed through as-is: %r",
                attr_key, value,
            )
        return value, None

    cast_val, error = caster(value, attr_key)
    if error:
        logger.warning("Cast error for %r: %s", attr_key, error)
    return cast_val, error