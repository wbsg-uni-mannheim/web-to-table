"""
Failure Pattern Analysis (Web-to-Table, section 6.3.2) -- the automatable slice.

Builds on stage_attribution.py's per-cell root-cause label and adds:
- FailingCell: one failing cell with attribute/entity context (difficulty,
  attr_type, coverage tier) for stratification.
- stratified_failure_distribution(): failure rate by difficulty / attr_type /
  coverage, with a stage-attribution breakdown per slice.
- difficulty_reliability_crosstab(): the "Object Difficulty vs Source
  Reliability" lens the doc names explicitly (tail+good-sources should read
  as retrieval/disambiguation failure; head+poor-sources as fusion failure).
- is_grounded()/groundedness_rate(): a reference-free faithfulness proxy --
  does the assembled value actually trace back to one of its own extracted
  candidates? Doesn't need ground truth at all.
- RAGAS_DIMENSION: a presentation-only relabeling of the four stage
  categories onto RAGAS's dimensions; no new computation.

Deliberately NOT built here, per the doc's own "tentative, need
restructure" framing: hallucination-cause classification (faithfulness vs.
knowledge conflict vs. missing info), irrelevant-context contamination,
cross-attribute internal-consistency checks. Those need a human reading
source content/rationale, not a trace-field rule -- see case_review.py for
the sampling tool that supports that manual work instead of faking it.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence

from .dataset import DatasetGroundTruth, DatasetSchema
from .matching import MatchConfig, values_match
from .metrics import attr_type_for, fusion_resolver_for, gt_value_for, non_prefilled_cells
from .reader import RunArtifact
from .schemas import CellReport
from .stage_attribution import attribute_failure

# Reused from pipelines/p3/memory.py's GOOD_REPUTATION_THRESHOLD, for
# consistency with the rest of the report -- not imported from pipelines/*
# (evaluation stays decoupled from it, see reader.py), just the same value.
GOOD_REPUTATION_THRESHOLD = 0.5

RAGAS_DIMENSION = {
    "retrieval_failure": "Context relevance / Noise robustness",
    "matching_failure": "Answer relevance",
    "extraction_failure": "Information integration / Counterfactual robustness",
    "fusion_failure": "Faithfulness / Negative rejection",
    "unattributed": "Unattributed",
}


def add_ragas_column(rows: List[dict], *, stage_key: str = "stage") -> List[dict]:
    """Presentation-only: copies each row, adding ragas_dimension derived
    from row[stage_key]. No new computation."""
    return [dict(row, ragas_dimension=RAGAS_DIMENSION.get(row.get(stage_key), None)) for row in rows]


def is_grounded(cell: CellReport, *, attr_type: str, match_config: Optional[MatchConfig] = None) -> Optional[bool]:
    """True iff the assembled value matches at least one of the cell's own
    candidates. False if filled with zero candidates backing it (a value
    with no traceable evidence at all). None if the cell is null (n/a)."""
    if cell.is_null:
        return None
    if not cell.candidates:
        return False
    config = match_config or MatchConfig()
    return any(
        values_match(cell.value, c.value, attr_type=attr_type, attr_key=cell.attr_key, config=config)
        for c in cell.candidates
    )


def groundedness_rate(run: RunArtifact, schema: DatasetSchema, *, match_config: Optional[MatchConfig] = None) -> float:
    """Fraction of filled, non-prefilled cells whose value traces back to
    one of its own candidates. Reference-free -- no ground truth needed."""
    filled = [c for c in non_prefilled_cells(run).values() if not c.is_null]
    if not filled:
        return float("nan")
    flags = [is_grounded(c, attr_type=attr_type_for(schema, c.attr_key), match_config=match_config) for c in filled]
    flags = [f for f in flags if f is not None]
    return (sum(flags) / len(flags)) if flags else float("nan")


@dataclass
class FailingCell:
    entity_name: str
    attr_key: str
    attr_type: str
    difficulty: Optional[str]
    coverage: Optional[str]
    failure_kind: str  # "incorrect_fill" | "missing" | "hallucination"
    stage: str          # retrieval_failure / matching_failure / extraction_failure / fusion_failure / unattributed
    grounded: Optional[bool]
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
                grounded=is_grounded(cell, attr_type=attr_type, match_config=match_config),
                pred_value=cell.value,
                gt_value=gt_value,
            )
        )
    return results


def _slice_values(fc_or_cell_ctx: dict) -> dict:
    return {
        "difficulty": fc_or_cell_ctx["difficulty"],
        "attr_type": fc_or_cell_ctx["attr_type"],
        "coverage": fc_or_cell_ctx["coverage"],
    }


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
    counts among failing cells. source_quality is "unknown" when
    retrieval.json isn't available or no source carried a reputation score --
    reported as its own bucket rather than silently dropped or guessed."""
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
