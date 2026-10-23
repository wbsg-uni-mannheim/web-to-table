"""
Cell-level value matching for correctness metrics (section 6.1 & 6.2).

Mirrors the matching rules from the Evaluation Metrics table:
- Categorical: exact match against a curated accepted-alternatives set
  (a ground-truth value may be a single value or a list of accepted
  alternatives -- the latter covers hierarchical granularity / multiple
  truths, e.g. Dundee's country being both "Scotland" and "UK").
- Numerical: exact match for static/derived-difference attributes, applied
  at the ground truth's authored precision (the prediction is rounded to the
  GT's decimal places first, so unit-conversion artifacts such as
  17.15 cm / 2.54 = 6.751968... match a GT of 6.75); relative-error
  tolerance for time-sensitive attributes (population, population density).
  Time-sensitivity is not read from schema.json's attr_type (both kinds are
  just "numerical" there); it's inferred from fusion_resolver == "most_recent"
  on the attribute's schema, which doubles as the time-sensitivity signal
  with no separate manual attr list.
- Boolean: tolerant true/false/yes/no/1/0 coercion on both sides.
- Temporal: strict string equality (a year-only value where DD/MM/YYYY
  is required is a mismatch, by design -- no partial credit).

The 3-5% tolerance mentioned in the doc is TBD; default is 0.05, override
via MatchConfig.time_sensitive_tolerance once a value is settled.

Note: GT numerical values should keep their authored precision (store as
strings if trailing zeros matter, e.g. "6.50"), since precision is read
from the GT's textual form.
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
    numerical_tolerance: float = 0.0  # exact match (at GT precision) for ordinary numerical attrs
    time_sensitive_tolerance: float = 0.05  # TBD
    categorical_casefold: bool = True


_TRUE_STRINGS = {"true", "yes", "y", "1"}
_FALSE_STRINGS = {"false", "no", "n", "0"}


def _to_float(value: Any) -> Optional[float]:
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
    """True iff pred_value matches gt_value (or, if gt_value is a list, at
    least one accepted alternative in it), per attr_type's comparison rule.
    A gt_value string containing "|" (e.g. "Europe|Asia") is also treated as
    a list of accepted alternatives -- a lighter-weight authoring format
    than a JSON list for the common case.

    fusion_resolver: pass the attribute's schema.fusion_resolver. Numerical
    attributes with fusion_resolver=="most_recent" use
    config.time_sensitive_tolerance instead of exact match -- "most_recent"
    is specifically for values that legitimately drift over time, so it
    doubles as the time-sensitivity signal (no separate manual attr list)."""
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