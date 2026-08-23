"""
fusion.py

Output Layer fusion — shared by P1, P2, and P3. Resolves each attribute's
list of CandidateValues into a single FusedCell.

Resolution paths, in order:
  1. Zero candidates      -> null, no fusion.
  2. One candidate        -> that value, no fusion needed.
  3. resolver="most_recent" -> resolved locally by parsed timestamp (see
     _resolve_most_recent's docstring for why this bypasses PyDI).
  4. Everything else (median, voting, average, longest_string,
     most_complete, weighted_voting, prefer_higher_trust,
     prefer_higher_reputation) -> sent to PyDI's DataFusionEngine.

Reputation is folded in two ways:
  - As a trust signal: prefer_higher_trust/weighted_voting use a combined
    match-status + reputation trust score; prefer_higher_reputation uses
    domain reputation alone as the trust_key.
  - As a tiebreak: if PyDI (or the local most_recent path) can't produce a
    consensus value despite having candidates — e.g. a 2-way tie under
    voting, or no parseable timestamps — fall back to the candidate with
    the best combination of source reputation and recency, rather than
    nulling a cell that has usable evidence.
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
from core.models import CandidateValue
from core.resolver import resolver_name_for, TYPE_DEFAULT_RESOLVER
from .models import FusedCell

logger = logging.getLogger(__name__)

# most_recent intentionally excluded — handled locally, never sent to PyDI.
# prefer_higher_reputation reuses PyDI's prefer_higher_trust engine with a
# reputation-based trust column instead of a match-status one.
_RESOLVER_MAP = {
    "majority_vote":            voting,
    "voting":                   voting,
    "median":                   median,
    "weighted_voting":          weighted_voting,
    "prefer_higher_trust":      prefer_higher_trust,
    "prefer_higher_reputation": prefer_higher_trust,
    "longest_string":           longest_string,
    "most_complete":            most_complete,
    "average":                  average,
}

_TRUST_BASED_RESOLVERS      = {"prefer_higher_trust", "weighted_voting"}
_REPUTATION_BASED_RESOLVERS = {"prefer_higher_reputation"}

NULL_REASON_NOT_IN_SOURCES = "not_in_sources"
NULL_REASON_LOW_CONFIDENCE = "low_confidence"
NULL_REASON_NO_CONSENSUS   = "no_consensus"

DEFAULT_CONFIDENCE_THRESHOLD = 0.5

# Weight given to reputation vs. match-status when building the combined
# trust score for prefer_higher_trust/weighted_voting. Kept low since
# match_status (entity-matched vs. not) is a stronger relevance signal
# than domain reputation.
_REPUTATION_TRUST_WEIGHT = 0.3


def _match_trust_score(match_status: Optional[str]) -> float:
    return {"match": 1.0, "no_signal": 0.5}.get(match_status or "", 0.5)


def _combined_trust_score(match_status: Optional[str], reputation_score: Optional[float]) -> float:
    base = _match_trust_score(match_status)
    if reputation_score is None:
        return base
    return (1 - _REPUTATION_TRUST_WEIGHT) * base + _REPUTATION_TRUST_WEIGHT * reputation_score


def _resolver_fn_name(schema: AttributeSchema) -> str:
    """
    "most_recent" is a valid return even though it's absent from
    _RESOLVER_MAP — callers must check for it BEFORE the map lookup
    (see FusionRunner.run's bucketing).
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
# Timestamp parsing
# ---------------------------------------------------------------------------

def _parse_timestamp(ts: Optional[str]) -> Optional[datetime]:
    """Parse a candidate's timestamp string. Bare years, year-month, and
    ISO-like full dates. None if unparseable."""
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


# ---------------------------------------------------------------------------
# Reputation + recency tiebreak — used whenever a resolver has candidates
# but can't settle on one.
# ---------------------------------------------------------------------------

def _reputation_recency_tiebreak(cands: List[CandidateValue]) -> CandidateValue:
    def sort_key(c: CandidateValue) -> Tuple[float, datetime]:
        rep = c.reputation_score if c.reputation_score is not None else 0.0
        ts  = _parse_timestamp(c.timestamp) or datetime.min
        return (rep, ts)
    return max(cands, key=sort_key)


def _resolve_via_reputation_fallback(
    schema: AttributeSchema,
    cands: List[CandidateValue],
    *,
    base_resolver: str,
    base_reason: str,
) -> FusedCell:
    winner = _reputation_recency_tiebreak(cands)
    return FusedCell(
        attr_key=schema.key,
        value=winner.value,
        confidence=0.5,   # below normal-consensus fill; flags "tiebroken" cells for review
        resolver=f"{base_resolver}+reputation_fallback",
        fusion_reason=(
            f"{base_reason}; tiebroken by source reputation "
            f"({winner.reputation_score!r}) and recency (timestamp={winner.timestamp!r})."
        ),
        winning_source_url=winner.source_url,
        candidates=cands,
    )


# ---------------------------------------------------------------------------
# most_recent path (local, never sent to PyDI)
# ---------------------------------------------------------------------------

def _resolve_most_recent(schema: AttributeSchema, cands: List[CandidateValue]) -> FusedCell:
    dated = [(c, _parse_timestamp(c.timestamp)) for c in cands]
    dated_with_ts = [(c, ts) for c, ts in dated if ts is not None]

    if not dated_with_ts:
        return _resolve_via_reputation_fallback(
            schema, cands,
            base_resolver="most_recent",
            base_reason="No parseable timestamps among candidates",
        )

    best_c, _ = max(dated_with_ts, key=lambda pair: pair[1])
    n_dated, n_total = len(dated_with_ts), len(cands)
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
# Dataset construction (PyDI path)
# ---------------------------------------------------------------------------

def _build_dataframe(
    entity_name: str,
    attrs: List[AttributeSchema],
    candidates: Dict[str, List[CandidateValue]],
) -> pd.DataFrame:
    all_indices = sorted({
        c.source_index for schema in attrs for c in candidates[schema.key]
    })

    rows = []
    for idx in all_indices:
        row: Dict[str, Any] = {"_id": entity_name, "_source_index": idx}
        for schema in attrs:
            match = next((c for c in candidates[schema.key] if c.source_index == idx), None)
            row[schema.key] = match.value if match else None
            row[f"{schema.key}__trust"] = (
                _combined_trust_score(match.match_status, match.reputation_score) if match else None
            )
            row[f"{schema.key}__reputation"] = (
                match.reputation_score if match and match.reputation_score is not None else None
            )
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

    is_missing = value is None or (isinstance(value, float) and pd.isna(value))

    if is_missing:
        # PyDI had candidates but couldn't settle — try reputation+recency
        # before giving up, since real evidence exists.
        cands = candidates[schema.key]
        if cands:
            return _resolve_via_reputation_fallback(
                schema, cands,
                base_resolver=rule,
                base_reason=f"PyDI resolver '{rule}' produced {NULL_REASON_NO_CONSENSUS}",
            )
        return FusedCell(
            attr_key=schema.key, value=None, confidence=0.0, resolver=rule,
            fusion_reason=NULL_REASON_NO_CONSENSUS, candidates=cands,
        )

    if conf is not None and conf < threshold:
        return FusedCell(
            attr_key=schema.key, value=None, confidence=0.0, resolver=rule,
            fusion_reason=NULL_REASON_LOW_CONFIDENCE, candidates=candidates[schema.key],
        )

    winning_url = attr_meta.get("winning_source_url")  # populated if PyDI's metadata carries it
    return FusedCell(
        attr_key=schema.key,
        value=value,
        confidence=conf or 0.0,
        resolver=rule,
        fusion_reason=f"PyDI resolver '{rule}' | metadata: {attr_meta}",
        winning_source_url=winning_url,
        candidates=candidates[schema.key],
    )


class FusionRunner:
    """
    Fuses all candidates for one entity. Buckets per attribute:
      - zero candidates      -> null, no fusion
      - one candidate        -> that value, no fusion needed
      - resolver=most_recent -> resolved locally
      - everything else      -> PyDI's DataFusionEngine, with a
                                 reputation+recency fallback on no-consensus
    """

    def __init__(self, confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD):
        self._threshold = confidence_threshold
        self._cache: Dict[frozenset, Tuple[DataFusionStrategy, DataFusionEngine]] = {}

    def _get_strategy_and_engine(self, attrs: List[AttributeSchema]) -> Tuple[DataFusionStrategy, DataFusionEngine]:
        cache_key = frozenset((s.key, _resolver_fn_name(s)) for s in attrs)
        cached = self._cache.get(cache_key)
        if cached is not None:
            return cached

        strategy = DataFusionStrategy(f"output_layer_strategy_{len(self._cache)}")
        for schema in attrs:
            resolver_name = _resolver_fn_name(schema)
            resolver_fn   = _RESOLVER_MAP[resolver_name]
            kwargs: Dict[str, Any] = {}
            if resolver_name in _REPUTATION_BASED_RESOLVERS:
                kwargs["trust_key"] = f"{schema.key}__reputation"
            elif resolver_name in _TRUST_BASED_RESOLVERS:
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

        attrs_most_recent = [s for s in attrs_rest if _resolver_fn_name(s) == "most_recent"]
        attrs_multiple     = [s for s in attrs_rest if _resolver_fn_name(s) != "most_recent"]

        for schema in attrs_without:
            fused[schema.key] = FusedCell(
                attr_key=schema.key, value=None, confidence=0.0,
                resolver=_resolver_fn_name(schema),
                fusion_reason=NULL_REASON_NOT_IN_SOURCES, candidates=[],
            )

        for schema in attrs_single:
            only = candidates[schema.key][0]
            fused[schema.key] = FusedCell(
                attr_key=schema.key, value=only.value, confidence=1.0,
                resolver=_resolver_fn_name(schema),
                fusion_reason="Only one candidate available — no fusion needed.",
                winning_source_url=only.source_url, candidates=[only],
            )

        for schema in attrs_most_recent:
            fused[schema.key] = _resolve_most_recent(schema, candidates[schema.key])

        if not attrs_multiple:
            return fused

        df = _build_dataframe(entity_name, attrs_multiple, candidates)
        correspondences = pd.DataFrame({"id1": [entity_name], "id2": [entity_name], "score": [1.0]})

        strategy, engine = self._get_strategy_and_engine(attrs_multiple)
        result_df = engine.run(
            datasets=[df], correspondences=correspondences,
            id_column="_id", include_singletons=True,
        )

        if result_df.empty:
            for schema in attrs_multiple:
                cands = candidates[schema.key]
                fused[schema.key] = _resolve_via_reputation_fallback(
                    schema, cands,
                    base_resolver=_resolver_fn_name(schema),
                    base_reason="PyDI fusion returned no result for this entity",
                )
            return fused

        fused_row = result_df.iloc[0]
        for schema in attrs_multiple:
            fused[schema.key] = _parse_fused_row(fused_row, schema, candidates, self._threshold)

        return fused