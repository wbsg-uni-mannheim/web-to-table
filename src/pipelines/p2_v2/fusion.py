"""
fusion.py

Stage 3 of P2-V2: deterministic per-attribute fusion.

No LLM call here — all fusion logic is rule-based Python, making it:
  - Fast and cheap
  - Fully inspectable (every decision has a traceable rule)
  - Compatible with PyDI's fusion module (integration points marked)

Per-attribute fusion method is determined by AttributeType (same mapping as P2-V1):
  CATEGORICAL -> majority_vote
  NUMERICAL   -> recency_precision
  TEMPORAL    -> recency
  TEXT/UNKNOWN-> majority_vote (safe default)

Steiner et al. (2026) §VI note:
    "LLM generates a RAG-based fusion validation set … used to SELECT the best
    conflict resolution heuristic per attribute."
    This is supported via the standalone fusion_method_selector() helper at the
    bottom — run it once per dataset to pick the best method per attribute, then
    store the result in AttributeSchema.fusion_method (if you extend that model).
    During the thesis evaluation phase this is one concrete thing to compare
    against always using the type-based default.
"""

from __future__ import annotations

import logging
import re
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple

from input_layer.models import AttributeSchema, AttributeType
from .models import CandidateValue, FusedCell, VALID_FUSION_METHODS

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Fusion method selector (type-based default — mirrors P2-V1 chain.py)
# ---------------------------------------------------------------------------

def fusion_method(attr_type: AttributeType) -> str:
    return {
        AttributeType.CATEGORICAL: "majority_vote",
        AttributeType.NUMERICAL:   "recency_precision",
        AttributeType.TEMPORAL:    "recency",
    }.get(attr_type, "majority_vote")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _parse_year(ts: Optional[str]) -> Optional[int]:
    if not ts:
        return None
    m = re.search(r"(19|20)\d{2}", str(ts))
    return int(m.group()) if m else None


def _to_float(v: Any) -> Optional[float]:
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _decimal_precision(v: Any) -> int:
    """Count decimal places in the string representation of a number."""
    s = str(v)
    return len(s.split(".")[-1]) if "." in s else 0


# ---------------------------------------------------------------------------
# Fusion strategies
# ---------------------------------------------------------------------------

def _fuse_majority_vote(
    candidates: List[CandidateValue],
    threshold: float,
) -> Tuple[Any, float, str, Optional[str]]:
    """Categorical: pick the value agreed on by the most sources."""
    counter: Counter = Counter()
    url_by_value: Dict[str, str] = {}

    for c in candidates:
        key = str(c.raw_value).strip().lower() if c.raw_value is not None else "__null__"
        counter[key] += 1
        url_by_value[key] = c.source_url

    most_common_key, count = counter.most_common(1)[0]
    original = next(
        (c.raw_value for c in candidates
         if str(c.raw_value).strip().lower() == most_common_key),
        most_common_key,
    )

    total     = len(candidates)
    conf      = count / total
    rationale = f"Majority vote: {count}/{total} sources agree on '{original}'."

    if conf < threshold:
        return None, conf, rationale + f" Confidence {conf:.2f} below threshold {threshold}.", None

    return original, conf, rationale, url_by_value.get(most_common_key)


def _fuse_recency_precision(
    candidates: List[CandidateValue],
    threshold: float,
    numeric_tolerance: float = 0.05,
) -> Tuple[Any, float, str, Optional[str]]:
    """
    Numerical: prefer most recent, then most precise.
    Confidence boosted when other candidates fall within numeric_tolerance.
    """
    numeric = [c for c in candidates if _to_float(c.raw_value) is not None]
    if not numeric:
        return None, 0.0, "No parseable numeric candidates.", None

    def sort_key(c: CandidateValue):
        return (_parse_year(c.timestamp) or 0, _decimal_precision(c.raw_value))

    winner    = max(numeric, key=sort_key)
    win_val   = _to_float(winner.raw_value)
    year      = _parse_year(winner.timestamp)

    agreeing = [
        c for c in numeric
        if abs((_to_float(c.raw_value) or 0.0) - win_val) / max(abs(win_val), 1e-9)
        <= numeric_tolerance
    ]
    conf      = min(len(agreeing) / len(numeric) + 0.1, 1.0)
    rationale = (
        f"Recency+precision: {win_val}"
        + (f" ({year})" if year else "")
        + f", {len(agreeing)}/{len(numeric)} sources within {numeric_tolerance*100:.0f}% tolerance."
    )

    if conf < threshold:
        return None, conf, rationale + f" Confidence {conf:.2f} below threshold {threshold}.", None

    return win_val, conf, rationale, winner.source_url


def _fuse_recency(
    candidates: List[CandidateValue],
    threshold: float,
) -> Tuple[Any, float, str, Optional[str]]:
    """Temporal: prefer the most recently timestamped value."""
    dated   = [(c, _parse_year(c.timestamp)) for c in candidates if _parse_year(c.timestamp)]
    undated = [c for c in candidates if not _parse_year(c.timestamp)]

    if dated:
        winner_c, year = max(dated, key=lambda x: x[1])
        conf      = 0.8 if len(dated) > 1 else 0.6
        rationale = f"Most recent value (year={year})."
    elif undated:
        winner_c  = undated[0]
        conf      = 0.4
        rationale = "No timestamp found; using first available candidate."
    else:
        return None, 0.0, "No candidates.", None

    if conf < threshold:
        return None, conf, rationale + f" Confidence {conf:.2f} below threshold {threshold}.", None

    return winner_c.raw_value, conf, rationale, winner_c.source_url


# ---------------------------------------------------------------------------
# Null reason constants
#
# Using string constants rather than an Enum keeps them serialisable to JSON
# without a custom encoder, and makes them grep-able in output files.
# ---------------------------------------------------------------------------

NULL_REASON_NOT_IN_SOURCES = "not_in_sources"   # entity-matched sources did not mention this attribute
NULL_REASON_LOW_CONFIDENCE = "low_confidence"   # fusion confidence < threshold
NULL_REASON_NO_CONSENSUS   = "no_consensus"     # sources conflict irreconcilably


# ---------------------------------------------------------------------------
# Per-attribute dispatcher
# ---------------------------------------------------------------------------

def fuse_attribute(
    *,
    attr_key: str,
    schema: AttributeSchema,
    kept:    List[CandidateValue],
    confidence_threshold: float = 0.5,
) -> FusedCell:
    """
    Apply the correct fusion strategy for one (entity, attribute) cell.

    The null_reason distinguishes two root causes so the output JSON is
    useful for qualitative error analysis without re-reading logs:
      - not_in_sources : the LLM found nothing in any entity-matched source
                         (retrieval gap — those pages did not mention the attribute)
      - low_confidence : candidates exist but fusion confidence < threshold

    PyDI integration point: replace the strategy calls below with
    PyDI's DataFusion.fuse() to use its full suite of conflict resolvers,
    especially when running cross-pipeline fusion in the Output Layer.
    """
    method = fusion_method(schema.attr_type)

    if not kept:
        # Nothing extracted — entity-matched sources did not mention this attribute
        return FusedCell(
            attr_key=attr_key,
            value=None,
            confidence=0.0,
            fusion_method=method,
            rationale="No candidates found in any entity-matched source.",
            candidates=[],
            null_reason=NULL_REASON_NOT_IN_SOURCES,
        )

    if method == "majority_vote":
        value, conf, rationale, url = _fuse_majority_vote(kept, confidence_threshold)
    elif method == "recency":
        value, conf, rationale, url = _fuse_recency(kept, confidence_threshold)
    else:  # recency_precision (default for NUMERICAL)
        value, conf, rationale, url = _fuse_recency_precision(kept, confidence_threshold)

    if value is None:
        null_reason = (
            NULL_REASON_LOW_CONFIDENCE
            if "below threshold" in rationale
            else NULL_REASON_NO_CONSENSUS
        )
    else:
        null_reason = None

    return FusedCell(
        attr_key=attr_key,
        value=value,
        confidence=conf,
        fusion_method=method,
        rationale=rationale,
        winning_source_url=url,
        candidates=kept,
        null_reason=null_reason,
    )


# ---------------------------------------------------------------------------
# FusionRunner — applies fusion across all attributes for one entity
# ---------------------------------------------------------------------------

class FusionRunner:
    """
    Applies per-attribute fusion to all normalised, entity-matched candidates.

    Parameters
    ----------
    confidence_threshold : float
        Cells with fusion confidence below this are set to null (default 0.5,
        matching P2-V1's DEFAULT_CONFIDENCE_THRESHOLD).
    """

    def __init__(self, confidence_threshold: float = 0.5):
        self._threshold = confidence_threshold

    def run(
        self,
        *,
        schemas:    List[AttributeSchema],
        candidates: Dict[str, List[CandidateValue]],
    ) -> Dict[str, FusedCell]:
        """
        Returns dict of attr_key → FusedCell, one per schema attribute.
        candidates contains only entity-matched source values (pre-filtered by Stage 1).
        """
        fused: Dict[str, FusedCell] = {}
        for schema in schemas:
            fused[schema.key] = fuse_attribute(
                attr_key=schema.key,
                schema=schema,
                kept=candidates.get(schema.key, []),
                confidence_threshold=self._threshold,
            )
        return fused


# ---------------------------------------------------------------------------
# Steiner-style fusion method selector
# Run once per dataset on a small validation set to pick the best method
# per attribute, rather than always using the type-based default.
# ---------------------------------------------------------------------------

def fusion_method_selector(
    attr_key: str,
    schema: AttributeSchema,
    validation_samples: List[Dict],
    confidence_threshold: float = 0.5,
) -> str:
    """
    Evaluate each fusion method on a small ground-truth validation set and
    return the name of the method with the highest exact-match (or
    within-tolerance for numerical) accuracy.

    validation_samples : list of dicts with keys:
        "ground_truth" : the known correct value
        "kept"         : List[CandidateValue] (entity-matched candidates)

    Aligns with Steiner §VI: "validation data for selecting conflict resolution
    heuristics in data fusion."

    Example usage (run once per dataset, store results in your config):
        best = fusion_method_selector("population", schema, validation_set)
        print(best)  # "recency_precision"
    """
    methods = ["majority_vote", "recency_precision", "recency"]
    best_method, best_score = "majority_vote", -1.0

    for method in methods:
        # Temporarily override schema's attr_type to force this method
        dummy = schema.model_copy()

        # Map method name back to an AttributeType to reuse fuse_attribute dispatch
        type_map = {
            "majority_vote":     AttributeType.CATEGORICAL,
            "recency_precision": AttributeType.NUMERICAL,
            "recency":           AttributeType.TEMPORAL,
        }
        dummy.attr_type = type_map[method]

        correct = 0
        for sample in validation_samples:
            gt   = sample["ground_truth"]
            kept = sample.get("kept", [])
            cell = fuse_attribute(
                attr_key=attr_key,
                schema=dummy,
                kept=kept,
                confidence_threshold=confidence_threshold,
            )

            if schema.attr_type == AttributeType.NUMERICAL:
                try:
                    gt_f, pred_f = float(gt), float(cell.value or 0)
                    if abs(gt_f - pred_f) / max(abs(gt_f), 1e-9) < 0.05:
                        correct += 1
                except (TypeError, ValueError):
                    if str(cell.value) == str(gt):
                        correct += 1
            else:
                if str(cell.value).strip().lower() == str(gt).strip().lower():
                    correct += 1

        score = correct / len(validation_samples) if validation_samples else 0.0
        logger.debug("fusion_method_selector | method=%s score=%.3f", method, score)
        if score > best_score:
            best_score, best_method = score, method

    logger.info(
        "fusion_method_selector | attr=%s best=%s (%.3f)",
        attr_key, best_method, best_score,
    )
    return best_method
