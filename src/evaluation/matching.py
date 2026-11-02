"""
Value matching: whether a predicted value matches the reference.

A reference may list accepted alternatives (as a JSON list, or a string
with "|"), which covers hierarchical granularity, multiple truths and
wording variants (e.g. "Scotland" and "United Kingdom" for Dundee).

- boolean: true/false/yes/no/y/n/1/0 coerced on both sides.
- numerical: exact at the reference's authored precision. The prediction
  is first rounded half-up to the reference's decimal places, so a
  conversion artefact such as 6.751968 matches 6.75. A time-sensitive
  attribute (resolver most_recent) instead allows a relative error of 5%.
- temporal: strict string equality. A year where DD/MM/YYYY is required
  is wrong.
- categorical and other: equality after trimming and case-folding.

Reference values should keep their intended precision (store "6.50" as a
string if the trailing zero matters), since precision is read from the
value as written.
"""

from __future__ import annotations

import re
import math
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from typing import Any, Optional


_DATE_DDMMYYYY = re.compile(r"^\d{2}/\d{2}/\d{4}$")

@dataclass
class MatchConfig:
    """Matching settings. A tolerance <= 0 means exact match at the
    reference's precision."""
    numerical_tolerance: float = 0.0  # exact match (at GT precision) for ordinary numerical attrs
    time_sensitive_tolerance: float = 0.05  # relative error for most_recent attributes
    categorical_casefold: bool = True


_TRUE_STRINGS = {"true", "yes", "y", "1"}
_FALSE_STRINGS = {"false", "no", "n", "0"}


def _to_float(value: Any) -> Optional[float]:
    """Coerce to float (commas removed). None for bool or non-numbers."""
    if value is None:
        return None
    if isinstance(value, bool):  # bool is an int subclass -- exclude explicitly
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value.replace(",", "").strip())
        except ValueError:
            return None
    return None


def _to_bool(value: Any) -> Optional[bool]:
    """Coerce bool, numbers and true/false/yes/no/y/n/1/0 to bool. None
    otherwise."""
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        s = value.strip().lower()
        if s in _TRUE_STRINGS:
            return True
        if s in _FALSE_STRINGS:
            return False
    return None


def _norm_str(value: Any) -> str:
    return str(value).strip().lower()


def _decimal_places(value: Any) -> Optional[int]:
    """Decimal places as authored in the GT (6.75 -> 2, 4500 -> 0)."""
    s = str(value).replace(",", "").strip()
    try:
        exp = Decimal(s).as_tuple().exponent
    except InvalidOperation:
        return None
    return max(-exp, 0) if isinstance(exp, int) else None


def _round_to(value: float, places: int) -> float:
    """Half-up rounding (Python's round() is banker's: 6.745 -> 6.74)."""
    q = Decimal(1).scaleb(-places)
    return float(Decimal(repr(value)).quantize(q, rounding=ROUND_HALF_UP))


def values_match(
    pred_value: Any,
    gt_value: Any,
    *,
    attr_type: str,
    attr_key: str,
    fusion_resolver: Optional[str] = None,
    config: Optional[MatchConfig] = None,
) -> bool:
    """True if pred_value matches gt_value, or any accepted alternative of
    it, under the rule for attr_type.

    gt_value may be a list of alternatives, or a string with "|"
    separating them (e.g. "Europe|Asia"). A null reference matches only a
    null prediction. fusion_resolver is the attribute's resolver: a
    numerical attribute with "most_recent" uses
    config.time_sensitive_tolerance. attr_key is not used in the
    comparison.
    """
    config = config or MatchConfig()
    if isinstance(gt_value, str) and "|" in gt_value:
        accepted = [v.strip() for v in gt_value.split("|")]
    elif isinstance(gt_value, list):
        accepted = gt_value
    else:
        accepted = [gt_value]
    return any(
        _single_match(pred_value, acc, attr_type=attr_type, fusion_resolver=fusion_resolver, config=config)
        for acc in accepted
    )


def _single_match(pred: Any, gt: Any, *, attr_type: str, fusion_resolver: Optional[str], config: MatchConfig) -> bool:
    """Compare a prediction with one accepted reference value."""
    if gt is None:
        return pred is None

    attr_type = (attr_type or "").strip().lower()

    if attr_type == "boolean":
        pb, gb = _to_bool(pred), _to_bool(gt)
        return pb is not None and gb is not None and pb == gb

    if attr_type == "numerical":
        pf, gf = _to_float(pred), _to_float(gt)
        if pf is None or gf is None:
            return False
        is_time_sensitive = (fusion_resolver or "").strip().lower() == "most_recent"
        tol = config.time_sensitive_tolerance if is_time_sensitive else config.numerical_tolerance
        if tol <= 0:
            # Round pred to the GT's authored precision: unit conversions
            # add spurious digits, not information. Coarser preds (6.8 vs
            # 6.75) are unaffected and still fail.
            places = _decimal_places(gt)
            if places is not None:
                pf = _round_to(pf, places)
            return math.isclose(pf, gf, rel_tol=1e-9, abs_tol=1e-9)
        return abs(pf - gf) / max(abs(gf), 1e-9) <= tol

    if attr_type == "temporal":
        # Strict on purpose: year-only where DD/MM/YYYY is required is wrong.
        return pred is not None and str(pred).strip() == str(gt).strip()

    # categorical / unknown / anything else -> normalized string equality
    if pred is None:
        return False
    if config.categorical_casefold:
        return _norm_str(pred) == _norm_str(gt)
    return str(pred).strip() == str(gt).strip()

def format_valid(value: Any, *, attr_type: str, description: str = "") -> bool:
    """True if a value has the form its type requires: a number, a boolean,
    a non-empty string, or DD/MM/YYYY for a temporal attribute whose
    description asks for it. None is valid. Used by Schema Validity."""
    if value is None:
        return True
    attr_type = (attr_type or "").strip().lower()
    if attr_type == "numerical":
        return _to_float(value) is not None
    if attr_type == "boolean":
        return _to_bool(value) is not None
    if attr_type == "temporal":
        s = str(value).strip()
        return bool(_DATE_DDMMYYYY.match(s)) if "dd/mm/yyyy" in (description or "").lower() else bool(s)
    if attr_type == "categorical":
        return bool(str(value).strip())
    return True