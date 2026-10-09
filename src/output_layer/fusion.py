"""
fusion.py

Output Layer fusion -- shared by P1, P2, and P3. Resolves each attribute's
list of CandidateValues into a single FusedCell.

Resolution paths, in order:
  1. Zero candidates       -> null, no fusion.
  2. One candidate         -> that value, no fusion needed.
  3. resolver="most_recent" 
     -> resolved locally by parsed timestamp (bypasses PyDI).
  4. Everything else (median, average, maximum, minimum, voting)
     -> sent to PyDI's DataFusionEngine.

Design note -- why reputation/entity-match never drive resolver choice:
Source reputation (domain-level PageRank proxy) and entity-match status
are NOT offered as selectable fusion_resolver values (see KNOWN_RESOLVERS
below). Entity-match confidence only certifies that a source is about the
right entity, not that it carries the right attribute value; reputation
only certifies link-graph authority, not attribute correctness -- and
both signals are systematically weaker for tail entities, whose only
available sources tend to be small and poorly linked by construction.
Using either as a *primary* resolver would bias fusion against exactly
the sources tail entities depend on, and would quietly confound the
head/mid/tail stratified evaluation (which treats source coverage/
reputation as an independent variable to measure, not an input to the
fusion mechanism itself). For the same reason, weighted_voting and
favour_source are excluded too: both require a hand-tuned weight or
trusted-source list we can't set responsibly without knowing which
sources will actually be retrieved for a given entity.

Instead, both signals are folded in as a single last-resort TIEBREAK:
if a consensus resolver (voting, median, ...) has candidates but can't
settle on one -- e.g. a 2-way tie, or no parseable timestamps for
most_recent -- we fall back to the candidate with the best combination
of source reputation and recency, rather than nulling a cell that has
usable evidence. Consensus-first, metadata-tiebreak-second means
convergent independent agreement (the strongest, least confounded
evidence available) always outranks single-source authority signals.

No further fallback beyond the tiebreak is implemented. The tiebreak is
a plain max() over the candidate list and cannot fail to produce a
winner as long as at least one candidate exists (worst case: every
candidate has reputation=None and an unparseable timestamp, and the
first one is returned deterministically). The zero-candidate case is
handled separately as NOT_IN_SOURCES -> null, since fabricating a value
from nothing would violate that invariant. A PyDI random_value fallback
was considered but is unreachable dead code under this structure.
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

# Resolvers this module knows how to execute.
#
# "most_recent" is resolved locally (see _resolve_most_recent) rather than
# via PyDI, since it needs cross-column logic (pick the value from
# whichever candidate has the max timestamp) that PyDI's per-attribute
# fusers, which resolve each attribute's value column independently,
# don't support. See the module docstring for what's deliberately
# excluded (weighted_voting, favour_source, prefer_higher_trust /
# prefer_higher_reputation) and why.


_RESOLVER_MAP = {
    "voting":  voting,
    "median":  median,
    "average": average,
    "maximum": maximum,
    "minimum": minimum,
}


def resolver_name_for(schema: AttributeSchema) -> str:
    """Return schema.fusion_resolver. Validity (non-empty, in KNOWN_RESOLVERS)
    is already guaranteed by input_layer.validators.validate_schema at
    load time -- this is a lookup, not a validation point."""
    return schema.fusion_resolver.strip().lower()


# # ---------------------------------------------------------------------------
# # Timestamp parsing
# # ---------------------------------------------------------------------------

# def _parse_timestamp(ts: Optional[str]) -> Optional[datetime]:
#     """Parse a candidate's timestamp string.

#     Accepts bare years, year-month, and ISO-like full dates. Returns None
#     if unparseable, which excludes the candidate from recency comparison
#     (it is not treated as "oldest" -- see _reputation_recency_tiebreak).
#     """
#     if not ts:
#         return None
#     ts = ts.strip()
#     for fmt in ("%Y-%m-%d", "%Y-%m", "%Y"):
#         try:
#             return datetime.strptime(ts, fmt)
#         except ValueError:
#             continue
#     logger.debug("Unparseable timestamp %r -- excluded from recency comparison.", ts)
#     return None


# ---------------------------------------------------------------------------
# Reputation + recency tiebreak 
# Used whenever a resolver has candidates but can't settle on one.
# ---------------------------------------------------------------------------

def _reputation_recency_tiebreak(cands: List[CandidateValue]) -> CandidateValue:
    """Pick the candidate with the best (reputation, recency) pair.

    Unscored reputation (None) and unparseable timestamps sort as the
    lowest possible value rather than being excluded, so this always
    returns a candidate given a non-empty list -- see module docstring.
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
    """Build a FusedCell from the reputation/recency tiebreak winner.
    """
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
    """Resolve by picking the candidate with the latest parseable timestamp.

    Not delegated to PyDI: this needs cross-column logic (select the row
    whose *timestamp* is max, then take *that row's value*), which PyDI's
    per-attribute fusers -- which resolve each attribute's value column
    independently -- don't support without faking it via a wrapper.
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
    """P3 restarts source_index at 1 every turn, so the same index can be
    different pages. Key on the producing call as well."""
    return f"{c.source_call_id or 'na'}#{c.source_index}"


def _build_dataframe(entity_name, attrs, candidates):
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
    """Match _build_dataframe's numerical pre-cast so comparisons line up with PyDI's view."""
    if schema.attr_type in (AttributeType.NUMERICAL, AttributeType.BOOLEAN):
        v, err = cast_value(c.value, schema.attr_type, schema.key)
        return v if err is None else c.value
    return c.value


def _parse_fused_row(fused_row, schema, candidates):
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
    """Fuses all candidates for one entity.

    Buckets each attribute into exactly one path:
      - zero candidates       -> null, no fusion
      - one candidate         -> that value, no fusion needed
      - resolver=most_recent  -> resolved locally
      - everything else       -> PyDI's DataFusionEngine, with a
                                  reputation+recency fallback on no-consensus

    FusedCell carries no confidence field (see module docstring). Every
    attribute resolves to either a value or an explicit null tagged with
    a NULL_REASON_* explaining why no value was available.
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