"""
Cell-level value matching for correctness metrics (section 6.2).

Mirrors the matching rules from the Evaluation Metrics table:
- Categorical: exact match against a curated accepted-alternatives set
  (a ground-truth value may be a single value or a list of accepted
  alternatives -- the latter covers hierarchical granularity / multiple
  truths, e.g. Dundee's country being both "Scotland" and "UK").
- Numerical: exact match for static/derived-difference attributes;
  relative-error tolerance for time-sensitive attributes (population,
  population density). Time-sensitivity is not read from schema.json's
  attr_type (both kinds are just "numerical" there); it's inferred from
  fusion_resolver == "most_recent" on the attribute's schema, which
  doubles as the time-sensitivity signal with no separate manual attr list.
- Boolean: tolerant true/false/yes/no/1/0 coercion on both sides.
- Temporal: strict string equality (a year-only value where DD/MM/YYYY
  is required is a mismatch, by design -- no partial credit).

The 3-5% tolerance mentioned in the doc is TBD; default is 0.05, override
via MatchConfig.time_sensitive_tolerance once a value is settled.
"""

from __future__ import annotations

import re
import math
from dataclasses import dataclass
from typing import Any, Optional


_DATE_DDMMYYYY = re.compile(r"^\d{2}/\d{2}/\d{4}$")

@dataclass
class MatchConfig:
    numerical_tolerance: float = 0.0  # exact match for ordinary numerical attrs
    time_sensitive_tolerance: float = 0.05  # TBD in doc (3-5%); override once settled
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

def format_valid(value: Any, *, attr_type: str) -> bool:
    """Structural check independent of correctness: does `value` have the
    right shape for attr_type, regardless of whether it matches GT.
    None is never a format error (absence, not malformed).
    """
    if value is None:
        return True
    attr_type = (attr_type or "").strip().lower()
    if attr_type == "numerical":
        return _to_float(value) is not None
    if attr_type == "boolean":
        return _to_bool(value) is not None
    if attr_type == "temporal":
        return bool(_DATE_DDMMYYYY.match(str(value).strip()))
    if attr_type == "categorical":
        return bool(str(value).strip())
    return True  # unknown -> no rule, don't penalize