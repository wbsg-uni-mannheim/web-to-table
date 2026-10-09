"""
Case-level exports for manual review (Web-to-Table, sections 6.3.2-6.3.3).

Both sections need the same per-cell verdict (is it correct? if not, what
kind of failure, and at which checkpoint?) -- computed once in
_cell_verdict() so 6.3.2's row-level table and 6.3.3's cross-pipeline cases
can never disagree on a cell's correctness.

- export_cell_comparisons() (6.3.2): one row per non-prefilled, GT-covered
  cell -- the population 6.3.2's stratified sampling and the wording-gap
  review draw from.
- sample_disagreement_cases() (6.3.3): one case per (entity, attr_key)
  where pipelines disagree or all are wrong, each pipeline's verdict plus
  full candidate detail (value, source_url, rationale) side by side --
  the raw material for the doc's write-up (expected -> observed -> root
  cause, using 6.3.1/6.3.2's stage/failure_kind labels -> consequence ->
  mitigation).
- difficulty_reliability_crosstab(): the Object Difficulty vs Source
  Reliability triage lens. Source quality is a mean OpenPageRank score --
  link authority, not per-claim correctness -- so this prioritizes which
  slices to sample, it doesn't conclude why a failure occurred.
- export_candidates(): one row per candidate, kept separate from the main
  table because a cell can have any number of candidates and each carries
  fields (source_url, rationale) that don't fit one flat column.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple

from output_layer.trace import CellReport

from .dataset import DatasetGroundTruth, DatasetSchema
from .matching import MatchConfig, values_match
from .metrics import attr_type_for, fusion_resolver_for, gt_value_for
from .reader import RunArtifact, non_prefilled_cells
from .stage_attribution import attribute_failure

GOOD_REPUTATION_THRESHOLD = 0.5


def _cell_verdict(
    cell: CellReport, gt_value: Any, *, attr_type: str, fusion_resolver: Optional[str], match_config: MatchConfig
) -> Tuple[bool, Optional[str]]:
    """(is_correct, failure_kind). failure_kind is None when is_correct,
    else "hallucination" / "missing" / "incorrect_fill" -- the single
    source of truth both 6.3.2 and 6.3.3 verdicts are built from."""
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
# 6.3.2 -- per-cell table
# --------------------------------------------------------------------------- #

def rows_to_review(rows: List[dict]) -> List[dict]:
    """Wording-variant candidates worth a human's time: incorrect, non-null
    fills where no candidate matched GT either."""
    return [r for r in rows if not r["is_correct"] and not r["is_null"] and not r["any_candidate_matches_gt"]]


def failing_rows(rows: List[dict]) -> List[dict]:
    """Failing cells only -- the population 6.3.2's stratified sampling
    draws from."""
    return [r for r in rows if not r["is_correct"]]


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


def export_candidates(run: RunArtifact) -> List[dict]:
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
# 6.3.3 -- cross-pipeline cases
# --------------------------------------------------------------------------- #
def export_cell_comparisons(
    run: RunArtifact,
    schema: DatasetSchema,
    gt: DatasetGroundTruth,
    *,
    match_config: Optional[MatchConfig] = None,
    good_reputation_threshold: float = GOOD_REPUTATION_THRESHOLD,
) -> List[dict]:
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
    groups: Dict[tuple, Dict[str, dict]] = defaultdict(dict)
    for r in rows:
        r.update(case_all_wrong=False, case_disagreement=False, case_sample_6_3_3=False)
        groups[(r["dataset"], r["input_mode"], r["entity_name"], r["attr_key"])].setdefault(r["pipeline"], r)
    for by_pipeline in groups.values():
        if len(by_pipeline) < 2:
            continue
        flags = [r["is_correct"] for r in by_pipeline.values()]
        all_wrong, disagree = not any(flags), len(set(flags)) > 1
        for r in by_pipeline.values():
            r.update(case_all_wrong=all_wrong, case_disagreement=disagree,
                     case_sample_6_3_3=all_wrong or disagree)
    return rows