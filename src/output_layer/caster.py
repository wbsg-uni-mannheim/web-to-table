"""
Structural type casting of cell values.

Units, scales and formats are already normalised at extraction, so this
module only converts the Python type:

    NUMERICAL   -> float
    CATEGORICAL -> str (trimmed)
    TEMPORAL    -> str (trimmed, kept as given)
    BOOLEAN     -> bool
    UNKNOWN     -> unchanged, with a warning

None passes through. A failed cast never raises: the raw value is kept
and cast_error is set, which Schema Validity counts in the evaluation.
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
    """Cast to float, removing commas from strings first ("1,234" ->
    1234.0)."""
    if value is None:
        return None, None
    try:
        if isinstance(value, str):
            value = value.replace(",", "").strip()
        return float(value), None
    except (ValueError, TypeError) as e:
        return value, f"Cannot cast {value!r} to float: {e}"


def _cast_categorical(value: Any, attr_key: str) -> tuple[Any, Optional[str]]:
    """Cast to a trimmed string. Matching (case, synonyms) is left to the
    evaluation."""
    if value is None:
        return None, None
    try:
        return str(value).strip(), None
    except Exception as e:
        return value, f"Cannot cast {value!r} to str: {e}"


def _cast_temporal(value: Any, attr_key: str) -> tuple[Any, Optional[str]]:
    """Cast to a trimmed string, keeping the given form and granularity.
    Comparison is left to the evaluation."""
    if value is None:
        return None, None
    try:
        return str(value).strip(), None
    except Exception as e:
        return value, f"Cannot cast temporal {value!r} to str: {e}"


def _cast_boolean(value: Any, attr_key: str) -> tuple[Any, Optional[str]]:
    """Cast to bool. Accepts bool, the numbers 0 and 1, and the strings
    true/false, yes/no, y/n and 1/0 (case-insensitive)."""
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


# One caster per declared attribute type. The type comes from the schema,
# not from the value.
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
    """Cast one value to its attribute type.

    NumPy scalars are converted to Python values first. An UNKNOWN type
    passes the value through with a warning.

    Args:
        value: The raw value (prefilled or fused).
        attr_type: The attribute's declared type.
        attr_key: The attribute key, for log messages.

    Returns:
        (value, cast_error). cast_error is None on success. On failure,
        the raw value is returned unchanged with the error message.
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