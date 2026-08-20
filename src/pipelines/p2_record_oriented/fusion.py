"""
fusion.py

Stage 3 of P2-V2: fusion.

Two resolution paths:
  1. "most_recent" attributes — resolved directly in Python (see
     _resolve_most_recent). PyDI's built-in most_recent() sorts `values`
     itself as dates (confirmed via inspect: "Select the most recent date
     value", **kwargs explicitly ignored) — it has no mechanism to pick a
     VALUE based on a SEPARATE timestamp column. Since CandidateValue
     already carries `timestamp` per candidate, resolving recency ourselves
     is simpler and correctness-verified, rather than forcing a
     value-vs-date mismatch through PyDI's engine.
  2. All other resolvers (median, voting, average, longest_string,
     most_complete, weighted_voting, prefer_higher_trust) — these operate
     on the candidate VALUES directly (or a trust column), which matches
     what PyDI's DataFusionEngine expects, so those still go through PyDI.
"""

from __future__ import annotations

import logging
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from PyDI.fusion import (
    DataFusionStrategy,
    DataFusionEngine,
    median,
    voting,
    weighted_voting,
    prefer_higher_trust,
    longest_string,
    most_complete,
    average,
)

from input_layer.models import AttributeSchema
from .models import CandidateValue, FusedCell
from .helpers import resolver_name_for, TYPE_DEFAULT_RESOLVER

logger = logging.getLogger(__name__)

# NOTE: most_recent intentionally excluded — handled locally, never sent to PyDI.
_RESOLVER_MAP = {
    "majority_vote":        voting,
    "voting":               voting,
    "median":               median,
    "weighted_voting":      weighted_voting,
    "prefer_higher_trust":  prefer_higher_trust,
    "longest_string":       longest_string,
    "most_complete":        most_complete,
    "average":              average,
}

_TRUST_BASED_RESOLVERS = {"prefer_higher_trust", "weighted_voting"}

NULL_REASON_NOT_IN_SOURCES = "not_in_sources"
NULL_REASON_LOW_CONFIDENCE = "low_confidence"
NULL_REASON_NO_CONSENSUS   = "no_consensus"


def _trust_score(match_status: Optional[str]) -> float:
    return {"match": 1.0, "no_signal": 0.5}.get(match_status or "", 0.5)


def _resolver_fn_name(schema: AttributeSchema) -> str:
    """
    Resolve schema.fusion_resolver to a usable name. "most_recent" is a
    valid return value here even though it's absent from _RESOLVER_MAP —
    callers must check for it BEFORE looking it up in _RESOLVER_MAP (see
    FusionRunner.run's bucketing).
    """
    name = resolver_name_for(schema)
    if name == "most_recent" or name in _RESOLVER_MAP:
        return name
    logger.warning(
        "Unknown fusion_resolver %r for attribute %r — falling back to type default.",
        name, schema.key,
    )
    return TYPE_DEFAULT_RESOLVER.get(schema.attr_type.value, "voting")


# ---------------------------------------------------------------------------
# Timestamp parsing — for the local most_recent path
# ---------------------------------------------------------------------------

def _parse_timestamp(ts: Optional[str]) -> Optional[datetime]:
    """
    Parse a candidate's timestamp string into a comparable datetime.
    Handles bare years ("2024"), year-month, and ISO-like full dates
    ("2025-12-31"). Returns None if unparseable so the candidate is
    excluded from recency comparison rather than crashing or sorting
    ambiguously.
    """
    if not ts:
        return None
    ts = ts.strip()
    for fmt in ("%Y-%m-%d", "%Y-%m", "%Y"):
        try:
            return datetime.strptime(ts, fmt)
        except ValueError:
            continue
    logger.debug("Unparseable timestamp %r — excluded from recency comparison.", ts)
    return None


def _resolve_most_recent(
    schema: AttributeSchema,
    cands: List[CandidateValue],
) -> FusedCell:
    """
    Pick the candidate value whose OWN timestamp is most recent — resolved
    directly here rather than via PyDI (see module docstring for why).
    """
    dated = [(c, _parse_timestamp(c.timestamp)) for c in cands]
    dated_with_ts = [(c, ts) for c, ts in dated if ts is not None]

    if not dated_with_ts:
        c = cands[0]
        return FusedCell(
            attr_key=schema.key,
            value=c.value,
            confidence=0.3,
            resolver="most_recent",
            fusion_reason="No parseable timestamps among candidates — used first candidate as fallback.",
            winning_source_url=c.source_url,
            candidates=cands,
        )

    best_c, _ = max(dated_with_ts, key=lambda pair: pair[1])
    n_dated  = len(dated_with_ts)
    n_total  = len(cands)
    confidence = 1.0 if n_dated == n_total else 0.7

    return FusedCell(
        attr_key=schema.key,
        value=best_c.value,
        confidence=confidence,
        resolver="most_recent",
        fusion_reason=(
            f"Most recent candidate (timestamp={best_c.timestamp!r}) "
            f"selected among {n_total} candidate(s)."
        ),
        winning_source_url=best_c.source_url,
        candidates=cands,
    )


# ---------------------------------------------------------------------------
# Dataset construction (PyDI path only — most_recent never reaches this)
# ---------------------------------------------------------------------------

def _build_dataframe(
    entity_name: str,
    attrs: List[AttributeSchema],
    candidates: Dict[str, List[CandidateValue]],
) -> pd.DataFrame:
    all_indices = sorted({
        c.source_index
        for schema in attrs
        for c in candidates[schema.key]
    })

    rows = []
    for idx in all_indices:
        row: Dict[str, Any] = {"_id": entity_name, "_source_index": idx}
        for schema in attrs:
            match = next(
                (c for c in candidates[schema.key] if c.source_index == idx),
                None,
            )
            row[schema.key] = match.value if match else None
            row[f"{schema.key}__trust"] = _trust_score(match.match_status) if match else None
        rows.append(row)

    df = pd.DataFrame(rows)
    df.attrs["dataset_name"] = f"entity::{entity_name}"
    return df


def _parse_fused_row(
    fused_row: pd.Series,
    schema: AttributeSchema,
    candidates: Dict[str, List[CandidateValue]],
    threshold: float,
) -> FusedCell:
    metadata     = fused_row.get("_fusion_metadata", {}) or {}
    overall_conf = fused_row.get("_fusion_confidence", None)

    value     = fused_row.get(schema.key)
    attr_meta = metadata.get(schema.key, {}) if isinstance(metadata, dict) else {}
    conf      = attr_meta.get("confidence", overall_conf if overall_conf is not None else 0.0)
    rule      = attr_meta.get("rule", _resolver_fn_name(schema))

    if value is None or (isinstance(value, float) and pd.isna(value)):
        reason = NULL_REASON_NO_CONSENSUS
        conf   = 0.0   # FIX: was `conf or 0.0`, which left conf=1.0 untouched (truthy) on null values
    elif conf is not None and conf < threshold:
        reason = NULL_REASON_LOW_CONFIDENCE
        value  = None
    else:
        reason = None

    fusion_reason = reason or f"PyDI resolver '{rule}' | metadata: {attr_meta}"

    return FusedCell(
        attr_key=schema.key,
        value=value,
        confidence=conf or 0.0,
        resolver=rule,
        fusion_reason=fusion_reason,
        winning_source_url=None,  # TODO: check attr_meta for a source-url key once inspect.signature() is run
        candidates=candidates[schema.key],
    )


class FusionRunner:
    """
    Fuses all candidates for one entity.

    Four buckets per attribute:
      - zero candidates      -> null, no fusion
      - one candidate        -> that value, no fusion needed
      - resolver=most_recent -> resolved locally via _resolve_most_recent
      - everything else      -> sent to PyDI's DataFusionEngine
    """

    def __init__(self, confidence_threshold: float = 0.5):
        self._threshold = confidence_threshold
        self._cache: Dict[frozenset, Tuple[DataFusionStrategy, DataFusionEngine]] = {}

    def _get_strategy_and_engine(
        self, attrs: List[AttributeSchema]
    ) -> Tuple[DataFusionStrategy, DataFusionEngine]:
        cache_key = frozenset((s.key, _resolver_fn_name(s)) for s in attrs)
        cached = self._cache.get(cache_key)
        if cached is not None:
            return cached

        strategy = DataFusionStrategy(f"p2v2_strategy_{len(self._cache)}")
        for schema in attrs:
            resolver_name = _resolver_fn_name(schema)
            resolver_fn   = _RESOLVER_MAP[resolver_name]
            kwargs: Dict[str, Any] = {}
            if resolver_name in _TRUST_BASED_RESOLVERS:
                kwargs["trust_key"] = f"{schema.key}__trust"
            strategy.add_attribute_fuser(schema.key, resolver_fn, **kwargs)

        engine = DataFusionEngine(strategy, debug=False)
        self._cache[cache_key] = (strategy, engine)
        return strategy, engine

    def run(
        self,
        *,
        entity_name: str,
        schemas: List[AttributeSchema],
        candidates: Dict[str, List[CandidateValue]],
    ) -> Dict[str, FusedCell]:
        fused: Dict[str, FusedCell] = {}

        attrs_without = [s for s in schemas if not candidates.get(s.key)]
        attrs_single  = [s for s in schemas if len(candidates.get(s.key, [])) == 1]
        attrs_rest    = [s for s in schemas if len(candidates.get(s.key, [])) > 1]

        # Split attrs_rest by resolver: most_recent goes local, everything
        # else goes to PyDI.
        attrs_most_recent = [s for s in attrs_rest if _resolver_fn_name(s) == "most_recent"]
        attrs_multiple    = [s for s in attrs_rest if _resolver_fn_name(s) != "most_recent"]

        for schema in attrs_without:
            fused[schema.key] = FusedCell(
                attr_key=schema.key,
                value=None,
                confidence=0.0,
                resolver=_resolver_fn_name(schema),
                fusion_reason="No candidates found in any entity-matched source.",
                candidates=[],
            )

        for schema in attrs_single:
            only = candidates[schema.key][0]
            fused[schema.key] = FusedCell(
                attr_key=schema.key,
                value=only.value,
                confidence=1.0,
                resolver=_resolver_fn_name(schema),
                fusion_reason="Only one candidate available — no fusion needed.",
                winning_source_url=only.source_url,
                candidates=[only],
            )

        for schema in attrs_most_recent:
            fused[schema.key] = _resolve_most_recent(schema, candidates[schema.key])

        if not attrs_multiple:
            return fused

        df = _build_dataframe(entity_name, attrs_multiple, candidates)

        correspondences = pd.DataFrame({
            "id1": [entity_name],
            "id2": [entity_name],
            "score": [1.0],
        })

        strategy, engine = self._get_strategy_and_engine(attrs_multiple)
        result_df = engine.run(
            datasets=[df],
            correspondences=correspondences,
            id_column="_id",
            include_singletons=True,
        )

        if result_df.empty:
            for schema in attrs_multiple:
                fused[schema.key] = FusedCell(
                    attr_key=schema.key,
                    value=None,
                    confidence=0.0,
                    resolver=_resolver_fn_name(schema),
                    fusion_reason="PyDI fusion returned no result for this entity.",
                    candidates=candidates[schema.key],
                )
            return fused

        fused_row = result_df.iloc[0]
        for schema in attrs_multiple:
            fused[schema.key] = _parse_fused_row(fused_row, schema, candidates, self._threshold)

        return fused