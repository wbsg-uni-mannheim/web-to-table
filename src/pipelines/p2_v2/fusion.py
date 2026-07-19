"""
fusion.py

Stage 3 of P2-V2: fusion via PyDI's DataFusionEngine/DataFusionStrategy.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from PyDI.fusion import (
    DataFusionStrategy,
    DataFusionEngine,
    median,
    most_recent,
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

_RESOLVER_MAP = {
    "majority_vote":        voting,
    "voting":               voting,
    "median":               median,
    "most_recent":          most_recent,
    "weighted_voting":      weighted_voting,
    "prefer_higher_trust":  prefer_higher_trust,
    "longest_string":       longest_string,
    "most_complete":        most_complete,
    "average":              average,
}

# Resolvers needing a trust_key kwarg — now resolved to a PER-ATTRIBUTE column
# (f"{attr_key}__trust"), not a single shared column. See _build_dataframe.
_TRUST_BASED_RESOLVERS = {"prefer_higher_trust", "weighted_voting"}

NULL_REASON_NOT_IN_SOURCES = "not_in_sources"
NULL_REASON_LOW_CONFIDENCE = "low_confidence"
NULL_REASON_NO_CONSENSUS   = "no_consensus"


def _trust_score(match_status: Optional[str]) -> float:
    """
    Placeholder trust signal — currently match_status only (match=1.0,
    no_signal=0.5). Multi-factor trust (entity-match confidence × source
    reliability × recency × validator confidence) needs SourceMatch data
    threaded into FusionRunner.run(), which it doesn't currently receive.
    TODO: extend FusionRunner.run() to accept EntityMatchResult alongside
    candidates once that design is settled.
    """
    return {"match": 1.0, "no_signal": 0.5}.get(match_status or "", 0.5)


def _resolver_fn_name(schema: AttributeSchema) -> str:
    """Resolve to a name guaranteed to exist in _RESOLVER_MAP."""
    name = resolver_name_for(schema)
    if name in _RESOLVER_MAP:
        return name
    logger.warning(
        "Unknown fusion_resolver %r for attribute %r — falling back to type default.",
        name, schema.key,
    )
    return TYPE_DEFAULT_RESOLVER.get(schema.attr_type.value, "voting")


# ---------------------------------------------------------------------------
# Dataset construction
# ---------------------------------------------------------------------------

def _build_dataframe(
    entity_name: str,
    attrs_with_candidates: List[AttributeSchema],
    candidates: Dict[str, List[CandidateValue]],
) -> pd.DataFrame:
    """One row per unique source_index; one column per attribute (value +
    that attribute's own trust/timestamp columns — no shared trust column)."""
    all_indices = sorted({
        c.source_index
        for schema in attrs_with_candidates
        for c in candidates[schema.key]
    })

    rows = []
    for idx in all_indices:
        row: Dict[str, Any] = {"_id": entity_name, "_source_index": idx}
        for schema in attrs_with_candidates:
            match = next(
                (c for c in candidates[schema.key] if c.source_index == idx),
                None,
            )
            row[schema.key] = match.value if match else None
            row[f"{schema.key}__trust"] = _trust_score(match.match_status) if match else None
            row[f"{schema.key}__timestamp"] = match.timestamp if match else None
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
        conf   = conf or 0.0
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
    Fuses all candidates for one entity via PyDI's DataFusionEngine.

    Strategy/Engine are cached per distinct (attr_key, resolver) combination
    — since schemas are the same across every entity in a TableSpec (this
    runner is instantiated once and reused across the entity loop in
    runner.py), rebuilding them per entity was pure waste. DataFrame + engine.run()
    still happen per entity, since candidate data is genuinely per-entity.
    """

    def __init__(self, confidence_threshold: float = 0.5):
        self._threshold = confidence_threshold
        self._cache: Dict[frozenset, Tuple[DataFusionStrategy, DataFusionEngine]] = {}

    def _get_strategy_and_engine(
        self, attrs_with_candidates: List[AttributeSchema]
    ) -> Tuple[DataFusionStrategy, DataFusionEngine]:
        cache_key = frozenset((s.key, _resolver_fn_name(s)) for s in attrs_with_candidates)
        cached = self._cache.get(cache_key)
        if cached is not None:
            return cached

        strategy = DataFusionStrategy(f"p2v2_strategy_{len(self._cache)}")
        for schema in attrs_with_candidates:
            resolver_name = _resolver_fn_name(schema)
            resolver_fn   = _RESOLVER_MAP[resolver_name]
            kwargs: Dict[str, Any] = {}
            if resolver_name in _TRUST_BASED_RESOLVERS:
                kwargs["trust_key"] = f"{schema.key}__trust"  # per-attribute, not shared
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

        attrs_without  = [s for s in schemas if not candidates.get(s.key)]
        attrs_single   = [s for s in schemas if len(candidates.get(s.key, [])) == 1]
        attrs_multiple = [s for s in schemas if len(candidates.get(s.key, [])) > 1]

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

        if not attrs_multiple:
            return fused

        df = _build_dataframe(entity_name, attrs_multiple, candidates)

        # Trivial self-correspondence — every row already confirmed as one
        # entity by Stage 1. NOTE: unverified whether PyDI's engine.run()
        # requires this arg for single-dataset self-fusion, or whether it
        # can be omitted — check inspect.signature(DataFusionEngine.run)
        # before assuming this is required.
        correspondences = pd.DataFrame({
            "id1": [entity_name],
            "id2": [entity_name],
            "score": [1.0],   # trivial self-correspondence — always maximally confident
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