"""
Failure Pattern Analysis (Web-to-Table, section 6.3.2) -- the automatable slice.

Builds on stage_attribution.py's per-cell root-cause label and adds:
- FailingCell: one failing cell with attribute/entity context (difficulty,
  attr_type, coverage tier) for stratification.
- stratified_failure_distribution(): failure rate by difficulty / attr_type /
  coverage, with a stage-attribution breakdown per slice. This is the
  fully-automated output of 6.3.2 -- run this directly.
- difficulty_reliability_crosstab(): the "Object Difficulty vs Source
  Reliability" lens the doc names explicitly. Source quality here is a
  mean OpenPageRank score, which measures link authority, not whether the
  source's content about THIS entity/attribute was correct -- treat this
  as a triage tool to prioritize which slices to sample for manual case
  review, not as a standalone claim about failure cause.

Deliberately NOT built here, per the doc's own "tentative, need
restructure" framing: hallucination-cause classification (faithfulness vs.
knowledge conflict vs. missing info), irrelevant-context contamination,
cross-attribute internal-consistency checks. These require reading source
content/LLM rationale to judge WHY something went wrong -- no trace field
encodes that, only WHICH stage. This is a permanent boundary, not a gap to
close later: taxonomy work is manual, done via case_review.py's sampling
tool, on a subset (or all cells, if failures are few).
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence

from output_layer.trace import CellReport

from .dataset import DatasetGroundTruth, DatasetSchema
from .matching import MatchConfig, values_match
from .metrics import attr_type_for, fusion_resolver_for, gt_value_for
from .reader import RunArtifact, non_prefilled_cells
from .stage_attribution import attribute_failure

GOOD_REPUTATION_THRESHOLD = 0.5


@dataclass
class FailingCell:
    entity_name: str
    attr_key: str
    attr_type: str
    difficulty: Optional[str]
    coverage: Optional[str]
    failure_kind: str  # "incorrect_fill" | "missing" | "hallucination"
    stage: str          # retrieval_failure / matching_failure / extraction_failure / fusion_failure / unattributed
    pred_value: Any
    gt_value: Any


def _coverage_for(gt: DatasetGroundTruth, entity_name: str) -> Optional[str]:
    entity = gt.entities.get(entity_name)
    return entity.meta.get("coverage") if entity else None


def failing_cells(
    run: RunArtifact,
    schema: DatasetSchema,
    gt: DatasetGroundTruth,
    *,
    match_config: Optional[MatchConfig] = None,
) -> List[FailingCell]:
    match_config = match_config or MatchConfig()
    results: List[FailingCell] = []
    for cell in non_prefilled_cells(run).values():
        gt_value, has_gt = gt_value_for(gt, cell.entity_name, cell.attr_key)
        if not has_gt:
            continue
        attr_type = attr_type_for(schema, cell.attr_key)
        attr = schema.attr_key_map.get(cell.attr_key)
        difficulty = attr.difficulty if attr else None
        coverage = _coverage_for(gt, cell.entity_name)

        if gt_value is None:
            if cell.is_null:
                continue  # correct null -- not a failure
            kind = "hallucination"
        elif cell.is_null:
            kind = "missing"
        elif not values_match(
            cell.value, gt_value, attr_type=attr_type, attr_key=cell.attr_key,
            fusion_resolver=fusion_resolver_for(schema, cell.attr_key), config=match_config,
        ):
            kind = "incorrect_fill"
        else:
            continue  # correct fill -- not a failure

        results.append(
            FailingCell(
                entity_name=cell.entity_name,
                attr_key=cell.attr_key,
                attr_type=attr_type,
                difficulty=difficulty,
                coverage=coverage,
                failure_kind=kind,
                stage=attribute_failure(run, cell, schema),
                pred_value=cell.value,
                gt_value=gt_value,
            )
        )
    return results


def stratified_failure_distribution(
    run: RunArtifact,
    schema: DatasetSchema,
    gt: DatasetGroundTruth,
    *,
    dimensions: Sequence[str] = ("difficulty", "attr_type", "coverage"),
    match_config: Optional[MatchConfig] = None,
) -> List[dict]:
    """One row per (dimension, value): failure rate + stage breakdown,
    e.g. {"dimension": "difficulty", "value": "hard", "n_total": 20,
    "n_failures": 9, "failure_rate": 0.45, "stage_fusion_failure": 4, ...}."""
    match_config = match_config or MatchConfig()

    totals: Dict[str, Dict[Optional[str], int]] = {d: defaultdict(int) for d in dimensions}
    for cell in non_prefilled_cells(run).values():
        gt_value, has_gt = gt_value_for(gt, cell.entity_name, cell.attr_key)
        if not has_gt:
            continue
        attr = schema.attr_key_map.get(cell.attr_key)
        ctx = {
            "difficulty": attr.difficulty if attr else None,
            "attr_type": attr_type_for(schema, cell.attr_key),
            "coverage": _coverage_for(gt, cell.entity_name),
        }
        for dim in dimensions:
            totals[dim][ctx[dim]] += 1

    fail_counts: Dict[str, Dict[Optional[str], int]] = {d: defaultdict(int) for d in dimensions}
    stage_counts: Dict[str, Dict[Optional[str], Dict[str, int]]] = {d: defaultdict(lambda: defaultdict(int)) for d in dimensions}
    for fc in failing_cells(run, schema, gt, match_config=match_config):
        ctx = {"difficulty": fc.difficulty, "attr_type": fc.attr_type, "coverage": fc.coverage}
        for dim in dimensions:
            v = ctx[dim]
            fail_counts[dim][v] += 1
            stage_counts[dim][v][fc.stage] += 1

    rows = []
    for dim in dimensions:
        for value, total in totals[dim].items():
            n_fail = fail_counts[dim].get(value, 0)
            row = {
                "dataset": run.dataset,
                "pipeline": run.pipeline,
                "dimension": dim,
                "value": value,
                "n_total": total,
                "n_failures": n_fail,
                "failure_rate": (n_fail / total) if total else None,
            }
            for stage, count in stage_counts[dim].get(value, {}).items():
                row[f"stage_{stage}"] = count
            rows.append(row)
    return rows


def _entity_mean_reputation(run: RunArtifact, entity_name: str) -> Optional[float]:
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


def difficulty_reliability_crosstab(
    run: RunArtifact,
    schema: DatasetSchema,
    gt: DatasetGroundTruth,
    *,
    match_config: Optional[MatchConfig] = None,
    good_reputation_threshold: float = GOOD_REPUTATION_THRESHOLD,
) -> List[dict]:
    """One row per (coverage tier, source-quality bucket): stage-attribution
    counts among failing cells. source_quality is a mean OpenPageRank proxy
    ("unknown" if unavailable) -- use this to prioritize manual case review
    of specific slices, not as a conclusion about why a failure occurred."""
    counts: Dict[tuple, Dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for fc in failing_cells(run, schema, gt, match_config=match_config):
        mean_rep = _entity_mean_reputation(run, fc.entity_name)
        if mean_rep is None:
            quality = "unknown"
        else:
            quality = "good" if mean_rep >= good_reputation_threshold else "poor"
        counts[(fc.coverage, quality)][fc.stage] += 1

    rows = []
    for (coverage, quality), stage_counts in counts.items():
        row = {
            "dataset": run.dataset,
            "pipeline": run.pipeline,
            "coverage": coverage,
            "source_quality": quality,
            "total_failures": sum(stage_counts.values()),
        }
        row.update({f"stage_{s}": c for s, c in stage_counts.items()})
        rows.append(row)
    return rows