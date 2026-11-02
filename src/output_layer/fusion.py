"""
Fusion: resolves the candidates of each cell into one FusedCell.

Fusion is rule-based. Each attribute follows one path, after candidates
with a null or blank value are dropped:

1. No candidate: null, with fusion_reason "not_in_sources".
2. One candidate: passed through unchanged.
3. most_recent: resolved locally. The candidate with the latest parsed
   timestamp wins. Ties at that timestamp, or no parseable timestamp at
   all, go to the tiebreak.
4. voting, median, average, maximum, minimum: run in PyDI's
   DataFusionEngine on one row per source. A source stating a value twice
   counts once. A voting tie, which PyDI would break by row order, is
   detected beforehand and goes to the tiebreak. If the engine returns no
   value or fails, the tiebreak decides.

Tiebreak: the candidate with the highest reputation and, among equals,
the latest timestamp. An unscored source counts as 0 and a missing
timestamp as the earliest date. If candidates are still equal, the first
in extraction order wins, so the tiebreak always returns a candidate.

Agreement decides first. Reputation only breaks ties, since it reflects
how well a domain is linked, not whether a value is correct, and it tends
to be lower for rare entities. Recency is the primary criterion only under
most_recent. Matching confidence is not used. PyDI's weighted voting and
favoured-source resolvers are not offered, since they need hand-set
weights or trusted sources.
"""

from __future__ import annotations

import logging
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple
from collections import Counter

import pandas as pd

from PyDI.fusion import (
    DataFusionStrategy,
    DataFusionEngine,
    median,
    average,
    maximum,
    minimum,
    voting,
)

from input_layer.models import AttributeSchema, AttributeType
from core.models import CandidateValue, KNOWN_RESOLVERS
from .models import FusedCell
from .caster import cast_value

logger = logging.getLogger(__name__)

NULL_REASON_NOT_IN_SOURCES = "not_in_sources"
NULL_REASON_NO_CONSENSUS   = "no_consensus"


# ---------------------------------------------------------------------------
# Resolver lookup 
# ---------------------------------------------------------------------------

# Resolvers executed by PyDI. most_recent is resolved locally, since
# taking the value of the candidate with the latest timestamp needs
# cross-column logic that PyDI's attribute-wise fusers do not provide.


_RESOLVER_MAP = {
    "voting":  voting,
    "median":  median,
    "average": average,
    "maximum": maximum,
    "minimum": minimum,
}


def resolver_name_for(schema: AttributeSchema) -> str:
    """Return the attribute's resolver, stripped and lowercased. Its
    validity is checked by input_layer.validators.validate_schema()."""
    return schema.fusion_resolver.strip().lower()


# ---------------------------------------------------------------------------
# Reputation + recency tiebreak 
# Used whenever a resolver has candidates but can't settle on one.
# ---------------------------------------------------------------------------

def _reputation_recency_tiebreak(cands: List[CandidateValue]) -> CandidateValue:
    """Return the candidate with the highest (reputation, timestamp).

    An unscored source counts as 0 and a missing timestamp as the earliest
    date. Equal candidates keep their order, so the first wins. Always
    returns a candidate for a non-empty list.
    """
    def sort_key(c: CandidateValue) -> Tuple[float, datetime]:
        rep = c.reputation_score if c.reputation_score is not None else 0.0
        ts  = c.parsed_timestamp or datetime.min
        return (rep, ts)
    return max(cands, key=sort_key)


def _resolve_via_reputation_fallback(
    schema: AttributeSchema,
    cands: List[CandidateValue],
    *,
    base_resolver: str,
    base_reason: str,
) -> FusedCell:
    """Resolve a cell by the tiebreak. The resolver is recorded as
    "<base_resolver>+reputation_fallback", with base_reason in the
    fusion reason."""
    winner = _reputation_recency_tiebreak(cands)
    return FusedCell(
        attr_key=schema.key,
        value=winner.value,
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
    """Resolve by the latest parsed timestamp.

    Candidates sharing the latest timestamp go to the tiebreak. If no
    candidate has a parseable timestamp, the tiebreak decides among all.
    """
    dated = [(c, c.parsed_timestamp) for c in cands]
    dated_with_ts = [(c, ts) for c, ts in dated if ts is not None]

    if not dated_with_ts:
        return _resolve_via_reputation_fallback(
            schema, cands,
            base_resolver="most_recent",
            base_reason="No parseable timestamps among candidates",
        )

    latest = max(ts for _, ts in dated_with_ts)
    best_c = _reputation_recency_tiebreak([c for c, ts in dated_with_ts if ts == latest])
    n_total = len(cands)

    return FusedCell(
        attr_key=schema.key,
        value=best_c.value,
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

def _src_key(c: CandidateValue) -> str:
    """Identify a source by its extraction call and source number, since
    source numbers restart at 1 for every search (e.g. in each P3 turn)."""
    return f"{c.source_call_id or 'na'}#{c.source_index}"


def _build_dataframe(entity_name, attrs, candidates):
    """Build PyDI's input for one entity: one row per source, and a
    correspondence set that links every row to the first.

    Per attribute, a source repeating the same value counts once. A source
    with several different values gets several rows. Numerical and boolean
    values are cast beforehand, and values that cannot be cast become None.
    """
    per_attr = {}
    for s in attrs:
        by_src = {}
        for c in candidates[s.key]:
            bucket = by_src.setdefault(_src_key(c), [])
            if all(c.value != b.value for b in bucket):  # same source repeating a value = not an extra vote
                bucket.append(c)
        per_attr[s.key] = by_src

    all_keys = sorted({k for by_src in per_attr.values() for k in by_src})
    rows = []
    for n, key in enumerate(all_keys):
        depth = max(len(by_src.get(key, [])) for by_src in per_attr.values())
        for j in range(depth):
            row = {"_id": f"{entity_name}::src{n}::{j}", "_source_index": key}
            for s in attrs:
                bucket = per_attr[s.key].get(key, [])
                val = bucket[j].value if j < len(bucket) else None
                if s.attr_type in (AttributeType.NUMERICAL, AttributeType.BOOLEAN) and val is not None:
                    num, err = cast_value(val, s.attr_type, s.key)
                    val = num if err is None else None
                row[s.key] = val
            rows.append(row)

    df = pd.DataFrame(rows)
    for s in attrs:
        if s.attr_type != AttributeType.NUMERICAL:
            df[s.key] = df[s.key].astype(object)
    df.attrs["dataset_name"] = f"entity::{entity_name}"

    ids = df["_id"].tolist()
    if len(ids) == 1:
        corr = pd.DataFrame({"id1": ids, "id2": ids, "score": [1.0]})
    else:
        corr = pd.DataFrame({"id1": [ids[0]] * (len(ids) - 1),
                             "id2": ids[1:],
                             "score": [1.0] * (len(ids) - 1)})
    return df, corr


def _norm_value(c: CandidateValue, schema: AttributeSchema) -> Any:
    """Cast numerical and boolean values as _build_dataframe does (raw
    value if the cast fails), so that values compare as PyDI saw them."""
    if schema.attr_type in (AttributeType.NUMERICAL, AttributeType.BOOLEAN):
        v, err = cast_value(c.value, schema.attr_type, schema.key)
        return v if err is None else c.value
    return c.value


def _parse_fused_row(fused_row, schema, candidates):
    """Turn PyDI's fused row into a FusedCell for one attribute.

    A voting tie goes to the tiebreak. An empty PyDI result goes to the
    tiebreak if candidates exist. Otherwise the PyDI value is kept, and
    its URL is taken from the best candidate with that value (none for a
    computed median or average).
    """
    metadata = fused_row.get("_fusion_metadata")
    metadata = metadata if isinstance(metadata, dict) else {}
    key   = schema.key
    rule  = metadata.get(f"{key}_rule") or resolver_name_for(schema)  # PyDI metadata is flat
    n_in  = len(metadata.get(f"{key}_inputs") or [])
    value = fused_row.get(key)
    cands = candidates[key]

    # PyDI voting breaks ties by row order -> route ties to the reputation+recency tiebreak.
    if resolver_name_for(schema) == "voting" and cands:
        counts = Counter(v for _, v in {(_src_key(c), repr(_norm_value(c, schema))) for c in cands})
        top = max(counts.values())
        tied = {v for v, n in counts.items() if n == top}
        if len(tied) > 1:
            return _resolve_via_reputation_fallback(
                schema, [c for c in cands if repr(_norm_value(c, schema)) in tied],
                base_resolver="voting", base_reason=f"Voting tie between {len(tied)} values",
            )

    if value is None or (isinstance(value, float) and pd.isna(value)):
        if cands:
            return _resolve_via_reputation_fallback(
                schema, cands, base_resolver=rule,
                base_reason=f"PyDI resolver '{rule}' produced {NULL_REASON_NO_CONSENSUS}",
            )
        return FusedCell(attr_key=key, value=None, resolver=rule,
                         fusion_reason=NULL_REASON_NO_CONSENSUS, candidates=cands)

    # PyDI never sees URLs: recover provenance from candidates equal to the fused value
    # (none for median/average, which produce a computed value). Best reputation wins.
    matches = [c for c in cands if _norm_value(c, schema) == value]
    winning_url = _reputation_recency_tiebreak(matches).source_url if matches else None
    return FusedCell(
        attr_key=key, value=value, resolver=rule,
        fusion_reason=f"PyDI resolver '{rule}' over {n_in} input row(s).",
        winning_source_url=winning_url, candidates=cands,
    )


class FusionRunner:
    """Fuses the candidates of one entity, attribute by attribute.

    Caches the PyDI strategy and engine per set of (attribute, resolver)
    pairs, so one runner can be reused across entities.
    """

    def __init__(self):
        self._cache: Dict[frozenset, Tuple[DataFusionStrategy, DataFusionEngine]] = {}

    def _get_strategy_and_engine(self, attrs: List[AttributeSchema]) -> Tuple[DataFusionStrategy, DataFusionEngine]:
        """Build (or reuse) the PyDI strategy/engine pair for a given
        set of attributes + resolver choices, cached by that combination
        since building a DataFusionStrategy is not free."""
        cache_key = frozenset((s.key, resolver_name_for(s)) for s in attrs)
        cached = self._cache.get(cache_key)
        if cached is not None:
            return cached

        strategy = DataFusionStrategy(f"output_layer_strategy_{len(self._cache)}")
        for schema in attrs:
            resolver_fn = _RESOLVER_MAP[resolver_name_for(schema)]
            strategy.add_attribute_fuser(schema.key, resolver_fn)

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
        """Fuse the candidates of the given attributes of one entity.

        Returns exactly one FusedCell per schema (see module docstring for
        the paths). A null cell carries its reason in fusion_reason.
        """
        candidates = {
            k: [c for c in v if c.value is not None and not (isinstance(c.value, str) and not c.value.strip())]
            for k, v in candidates.items()
        }

        fused: Dict[str, FusedCell] = {}

        attrs_without = [s for s in schemas if not candidates.get(s.key)]
        attrs_single  = [s for s in schemas if len(candidates.get(s.key, [])) == 1]
        attrs_rest    = [s for s in schemas if len(candidates.get(s.key, [])) > 1]

        attrs_most_recent = [s for s in attrs_rest if resolver_name_for(s) == "most_recent"]
        attrs_multiple     = [s for s in attrs_rest if resolver_name_for(s) != "most_recent"]

        for schema in attrs_without:
            fused[schema.key] = FusedCell(
                attr_key=schema.key, value=None,
                resolver=resolver_name_for(schema),
                fusion_reason=NULL_REASON_NOT_IN_SOURCES, candidates=[],
            )

        for schema in attrs_single:
            only = candidates[schema.key][0]
            fused[schema.key] = FusedCell(
                attr_key=schema.key, value=only.value,
                resolver=resolver_name_for(schema),
                fusion_reason="Only one candidate available -- no fusion needed.",
                winning_source_url=only.source_url, candidates=[only],
            )

        for schema in attrs_most_recent:
            fused[schema.key] = _resolve_most_recent(schema, candidates[schema.key])

        if not attrs_multiple:
            return fused

        df, correspondences = _build_dataframe(entity_name, attrs_multiple, candidates)

        strategy, engine = self._get_strategy_and_engine(attrs_multiple)
        try:
            result_df = engine.run(
                datasets=[df], correspondences=correspondences,
                id_column="_id", include_singletons=True,
            )
        except Exception as exc:
            logger.warning("PyDI fusion failed for %r: %s -- using reputation fallback.", entity_name, exc)
            result_df = pd.DataFrame()

        if result_df.empty:
            for schema in attrs_multiple:
                cands = candidates[schema.key]
                fused[schema.key] = _resolve_via_reputation_fallback(
                    schema, cands,
                    base_resolver=resolver_name_for(schema),
                    base_reason="PyDI fusion returned no result for this entity",
                )
            return fused

        fused_row = result_df.iloc[0]
        for schema in attrs_multiple:
            fused[schema.key] = _parse_fused_row(fused_row, schema, candidates)

        return fused