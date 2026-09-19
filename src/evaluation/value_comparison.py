"""
Value comparison export.

One row per non-prefilled, GT-covered cell: predicted value next to ground
truth value and the current match verdict. Purpose: let a human scan
`is_correct=False` rows to catch cases where the pipeline's answer is
actually fine but worded differently (e.g. "snowboard" vs "snowboarding"),
and add that as an accepted alternative in ground_truth.json (as a
"a|b"-style string or a JSON list -- both are supported by matching.py).
This does not decide anything -- it's the raw material for that manual pass.

any_candidate_matches_gt distinguishes two very different wrong-cell
stories for that manual pass: if False, no extracted candidate ever had
the right value (a genuine retrieval/extraction miss, or a real wording
gap worth adding to ground_truth.json); if True, the right value WAS
extracted but the assembled cell still doesn't match it -- almost always
a fusion/resolver issue rather than a wording issue, so it's not worth
spending review time hunting for an alternative-value fix.
"""

from __future__ import annotations

from typing import List, Optional

from .dataset import DatasetGroundTruth, DatasetSchema
from .matching import MatchConfig, values_match
from .metrics import attr_type_for, fusion_resolver_for, gt_value_for
from .reader import RunArtifact, non_prefilled_cells
from .stage_attribution import attribute_failure


def export_value_comparison(
    run: RunArtifact,
    schema: DatasetSchema,
    gt: DatasetGroundTruth,
    *,
    match_config: Optional[MatchConfig] = None,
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

        if cell.is_null:
            is_correct = gt_value is None
        elif gt_value is None:
            is_correct = False
        else:
            is_correct = values_match(
                cell.value, gt_value, attr_type=attr_type, attr_key=cell.attr_key,
                fusion_resolver=fusion_resolver, config=match_config,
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
        rows.append(
            {
                "dataset": run.dataset,
                "pipeline": run.pipeline,
                "entity_name": cell.entity_name,
                "attr_key": cell.attr_key,
                "attr_type": attr_type,
                "difficulty": attr.difficulty if attr else None,
                "coverage": entity.meta.get("coverage") if entity else None,
                "pred_value": cell.value,
                "is_null": cell.is_null,
                "gt_value": gt_value,
                "is_correct": is_correct,
                "any_candidate_matches_gt": any_candidate_matches_gt,
                "n_candidates": len(cell.candidates),
                "candidate_values": " | ".join(candidate_values),  # scan this for wording variants worth adding to GT
                "resolver": cell.resolver,
                "fusion_reason": cell.fusion_reason,
                "winning_source_url": cell.winning_source_url,
                "null_reason": cell.null_reason,
                "stage": attribute_failure(run, cell, schema) if not is_correct else None,
            }
        )
    return rows


def rows_to_review(rows: List[dict]) -> List[dict]:
    """Filters export_value_comparison() output down to what's actually
    worth a human's time for the wording-variant pass: incorrect, non-null
    fills where no candidate matched GT either (a real potential wording
    gap, not just a fusion pick from otherwise-correct evidence)."""
    return [
        r for r in rows
        if not r["is_correct"] and not r["is_null"] and not r["any_candidate_matches_gt"]
    ]


def export_candidates(run: RunArtifact) -> List[dict]:
    """One row per candidate across every non-prefilled cell -- join back to
    export_value_comparison()'s rows on (dataset, pipeline, entity_name,
    attr_key). Kept as its own table because a cell can have any number of
    candidates; cramming that into one column of the main table either loses
    fields or needs a JSON blob, neither of which is easy to filter/scan."""
    rows = []
    for cell in non_prefilled_cells(run).values():
        for i, c in enumerate(cell.candidates):
            rows.append(
                {
                    "dataset": run.dataset,
                    "pipeline": run.pipeline,
                    "entity_name": cell.entity_name,
                    "attr_key": cell.attr_key,
                    "candidate_index": i,
                    "candidate_value": c.value,
                    "unit": c.unit,
                    "timestamp": c.timestamp,
                    "source_index": c.source_index,
                    "source_call_id": c.source_call_id,
                    "source_url": c.source_url,
                    "match_status": c.match_status,
                    "reputation_score": c.reputation_score,
                    "rationale": c.rationale,
                    "cell_pred_value": cell.value,  # for reference without a join
                    "cell_is_null": cell.is_null,
                }
            )
    return rows