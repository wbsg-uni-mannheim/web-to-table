"""
Exports for the manual failure-cause and case analysis.

- export_cell_comparisons(): one row per GT-covered non-prefilled cell,
  with its correctness, failure kind and checkpoint.
- export_candidates(): one row per candidate, kept apart since a cell can
  have any number of candidates.
- mark_case_flags(): flags cells where pipelines disagree or are all
  wrong, for the case analysis.
- assign_review_order(): orders failing cells per checkpoint pool for the
  manual review, spread across dataset, difficulty, attribute type and
  coverage.

source_quality uses the mean reputation of the entity's sources. It
reflects how well the domains are linked, not whether a claim is correct.
"""

from __future__ import annotations

import random
from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple

from output_layer.trace import CellReport

from .dataset import DatasetGroundTruth, DatasetSchema
from .matching import MatchConfig, values_match
from .metrics import attr_type_for, fusion_resolver_for, gt_value_for
from .reader import RunArtifact, non_prefilled_cells
from .stage_attribution import attribute_failure

# Mean reputation from which an entity's sources count as "good", the same
# value as P3's sufficiency threshold.
GOOD_REPUTATION_THRESHOLD = 0.5


def _cell_verdict(
    cell: CellReport, gt_value: Any, *, attr_type: str, fusion_resolver: Optional[str], match_config: MatchConfig
) -> Tuple[bool, Optional[str]]:
    """Return (is_correct, failure_kind). failure_kind is None if correct,
    else "hallucination", "missing" or "incorrect_fill"."""
    if gt_value is None:
        return (cell.is_null, None if cell.is_null else "hallucination")
    if cell.is_null:
        return (False, "missing")
    is_correct = values_match(
        cell.value, gt_value, attr_type=attr_type, attr_key=cell.attr_key,
        fusion_resolver=fusion_resolver, config=match_config,
    )
    return (is_correct, None if is_correct else "incorrect_fill")


# --------------------------------------------------------------------------- #
# Row filters
# --------------------------------------------------------------------------- #

def rows_to_review(rows: List[dict]) -> List[dict]:
    """Wrong filled cells where no candidate matches the reference either,
    read first since they may reveal a missing wording variant."""
    return [r for r in rows if not r["is_correct"] and not r["is_null"] and not r["any_candidate_matches_gt"]]


def failing_rows(rows: List[dict]) -> List[dict]:
    """Failing rows only."""
    return [r for r in rows if not r["is_correct"]]


def _entity_mean_reputation(run: RunArtifact, entity_name: str) -> Optional[float]:
    """Mean reputation of all scored sources retrieved for an entity, or
    None."""
    retrieval = run.retrieval()
    if retrieval is None:
        return None
    scores = [
        s.reputation_score
        for call in retrieval.get(entity_name, [])
        for s in call.sources
        if s.reputation_score is not None
    ]
    return (sum(scores) / len(scores)) if scores else None


def export_candidates(run: RunArtifact) -> List[dict]:
    """One row per candidate of every non-prefilled cell, with its value,
    unit, timestamp, source, match status, reputation and rationale, next
    to the cell's final value."""
    rows = []
    for cell in non_prefilled_cells(run).values():
        for i, c in enumerate(cell.candidates):
            rows.append({
                "dataset": run.dataset, "pipeline": run.pipeline,
                "entity_name": cell.entity_name, "attr_key": cell.attr_key,
                "candidate_index": i, "candidate_value": c.value,
                "unit": c.unit, "timestamp": c.timestamp,
                "source_index": c.source_index, "source_call_id": c.source_call_id,
                "source_url": c.source_url, "match_status": c.match_status,
                "reputation_score": c.reputation_score, "rationale": c.rationale,
                "cell_pred_value": cell.value, "cell_is_null": cell.is_null,
            })
    return rows


# --------------------------------------------------------------------------- #
# Per-cell table and cross-pipeline flags
# --------------------------------------------------------------------------- #
def export_cell_comparisons(
    run: RunArtifact,
    schema: DatasetSchema,
    gt: DatasetGroundTruth,
    *,
    match_config: Optional[MatchConfig] = None,
    good_reputation_threshold: float = GOOD_REPUTATION_THRESHOLD,
) -> List[dict]:
    """One row per GT-covered non-prefilled cell of a run.

    Each row holds the cell's slice context (difficulty, type, coverage),
    source_quality ("good" or "poor" by the entity's mean reputation, or
    "unknown"), predicted and reference value, correctness, failure kind,
    checkpoint (for failing cells), whether any candidate matches the
    reference, the candidate values and the fusion details.
    """
    match_config = match_config or MatchConfig()
    rows = []
    for cell in non_prefilled_cells(run).values():
        gt_value, has_gt = gt_value_for(gt, cell.entity_name, cell.attr_key)
        if not has_gt:
            continue
        attr = schema.attr_key_map.get(cell.attr_key)
        attr_type = attr_type_for(schema, cell.attr_key)
        fusion_resolver = fusion_resolver_for(schema, cell.attr_key)
        is_correct, failure_kind = _cell_verdict(
            cell, gt_value, attr_type=attr_type, fusion_resolver=fusion_resolver, match_config=match_config
        )

        any_candidate_matches_gt = (
            gt_value is not None
            and any(
                values_match(c.value, gt_value, attr_type=attr_type, attr_key=cell.attr_key,
                              fusion_resolver=fusion_resolver, config=match_config)
                for c in cell.candidates if c.value is not None
            )
        )

        entity = gt.entities.get(cell.entity_name)
        candidate_values = sorted({str(c.value) for c in cell.candidates if c.value is not None})

        mean_rep = _entity_mean_reputation(run, cell.entity_name)
        source_quality = "unknown" if mean_rep is None else ("good" if mean_rep >= good_reputation_threshold else "poor")

        rows.append({
            "dataset": run.dataset,
            "pipeline": run.pipeline,
            "input_mode": str(run.trace.run_info.input_mode),
            "entity_name": cell.entity_name,
            "attr_key": cell.attr_key,
            "attr_type": attr_type,
            "difficulty": attr.difficulty if attr else None,
            "coverage": entity.meta.get("coverage") if entity else None,
            "source_quality": source_quality,
            "pred_value": cell.value,
            "is_null": cell.is_null,
            "gt_value": gt_value,
            "is_correct": is_correct,
            "failure_kind": failure_kind,
            "stage": attribute_failure(run, cell, gt_value=gt_value, has_gt=True, attr_type=attr_type,
                             fusion_resolver=fusion_resolver, match_config=match_config) if not is_correct else None,
            "any_candidate_matches_gt": any_candidate_matches_gt,
            "n_candidates": len(cell.candidates),
            "candidate_values": " | ".join(candidate_values),
            "resolver": cell.resolver,
            "fusion_reason": cell.fusion_reason,
            "winning_source_url": cell.winning_source_url,
            "null_reason": cell.null_reason,
        })
    return rows


def mark_case_flags(rows: List[dict]) -> List[dict]:
    """Flag cells compared across pipelines, in place.

    Rows are grouped by (dataset, input mode, entity, attribute). In groups
    with at least two pipelines, case_all_wrong is set if every pipeline is
    wrong and case_disagreement if they differ in correctness.
    """
    groups: Dict[tuple, Dict[str, dict]] = defaultdict(dict)
    for r in rows:
        r.update(case_all_wrong=False, case_disagreement=False)
        groups[(r["dataset"], r["input_mode"], r["entity_name"], r["attr_key"])].setdefault(r["pipeline"], r)
    for by_pipeline in groups.values():
        if len(by_pipeline) < 2:
            continue
        flags = [r["is_correct"] for r in by_pipeline.values()]
        all_wrong, disagree = not any(flags), len(set(flags)) > 1
        for r in by_pipeline.values():
            r.update(case_all_wrong=all_wrong, case_disagreement=disagree)
    return rows

# --------------------------------------------------------------------------- #
# Review order for the manual failure-cause analysis
# --------------------------------------------------------------------------- #
REVIEW_SEED = 42
REVIEW_STRATA = ("dataset", "difficulty", "attr_type", "coverage")


def _review_pool(r: dict) -> Optional[str]:
    """Return the review pool of a failing row: its checkpoint, with
    extraction split into "extraction_empty" and "extraction_value". None
    for a correct row."""
    stage = r.get("stage")
    if r["is_correct"] or not stage:
        return None
    pool = stage.replace("_failure", "")
    if pool == "extraction":
        pool = "extraction_empty" if r["is_null"] else "extraction_value"
    return pool


def assign_review_order(rows: List[dict], *, seed: int = REVIEW_SEED) -> List[dict]:
    """Set review_pool and review_order on the rows, in place.

    Per pool, failing rows are grouped into unique cells (dataset, entity,
    attribute) and stratified by dataset, difficulty, attribute type and
    coverage. Cells are ordered round-robin: one random cell per stratum
    in round 1, a second in round 2, and so on, larger strata first. One
    failing run per cell gets the review_order, chosen to keep unfilled and 
    partially filled runs balanced. Cells are reviewed in this order until 
    no new cause appears. The seed makes the order reproducible.
    """
    rng = random.Random(seed)
    cells: Dict[str, Dict[tuple, List[dict]]] = defaultdict(lambda: defaultdict(list))
    for r in rows:
        r.update(review_pool=_review_pool(r), review_order=None)
        if r["review_pool"]:
            cells[r["review_pool"]][(r["dataset"], r["entity_name"], r["attr_key"])].append(r)

    for pool in sorted(cells):
        strata: Dict[tuple, List[tuple]] = defaultdict(list)
        for key, cell_rows in cells[pool].items():
            strata[tuple(str(cell_rows[0].get(d)) for d in REVIEW_STRATA)].append(key)
        for s in sorted(strata):  # sorted -> result independent of run load order
            strata[s].sort()
            rng.shuffle(strata[s])
        stratum_order = sorted(strata, key=lambda s: (-len(strata[s]), s))
        ordered = [strata[s][i] for i in range(max(map(len, strata.values())))
                   for s in stratum_order if i < len(strata[s])]

        mode_count: Dict[str, int] = defaultdict(int)
        for n, key in enumerate(ordered, start=1):
            options = sorted(cells[pool][key], key=lambda r: (r["input_mode"], r["pipeline"], r["run_stem"]))
            least = min(mode_count[r["input_mode"]] for r in options)
            pick = rng.choice([r for r in options if mode_count[r["input_mode"]] == least])
            pick["review_order"] = n
            mode_count[pick["input_mode"]] += 1
    return rows