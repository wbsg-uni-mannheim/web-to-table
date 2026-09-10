"""
Value comparison export.

One row per non-prefilled, GT-covered cell: predicted value next to ground
truth value and the current match verdict. Purpose: let a human scan
`is_correct=False` rows to catch cases where the pipeline's answer is
actually fine but worded differently (e.g. "snowboard" vs "snowboarding"),
and add that as an accepted alternative in ground_truth.json (as a
"a|b"-style string or a JSON list -- both are supported by matching.py).
This does not decide anything -- it's the raw material for that manual pass.
"""

from __future__ import annotations

from typing import Any, List, Optional

from .dataset import DatasetGroundTruth, DatasetSchema
from .matching import MatchConfig, values_match
from .metrics import attr_type_for, fusion_resolver_for, gt_value_for, non_prefilled_cells
from .reader import RunArtifact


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
        is_correct: Any
        if cell.is_null:
            is_correct = gt_value is None
        elif gt_value is None:
            is_correct = False
        else:
            is_correct = values_match(
                cell.value, gt_value, attr_type=attr_type, attr_key=cell.attr_key,
                fusion_resolver=fusion_resolver_for(schema, cell.attr_key), config=match_config,
            )
        rows.append(
            {
                "dataset": run.dataset,
                "pipeline": run.pipeline,
                "entity_name": cell.entity_name,
                "attr_key": cell.attr_key,
                "attr_type": attr_type,
                "difficulty": attr.difficulty if attr else None,
                "pred_value": cell.value,
                "is_null": cell.is_null,
                "gt_value": gt_value,
                "is_correct": is_correct,
            }
        )
    return rows
