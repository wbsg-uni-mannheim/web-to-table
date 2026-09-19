"""
Representative Case Analysis (Web-to-Table, section 6.3.3).

Samples cells where pipelines disagree, or where every pipeline is wrong,
with each pipeline's predicted value, correctness, and evidence (candidate
values + rationale + winning source) side by side. This assembles the raw
material for the doc's own manual workflow -- "Analyze the compact
'rationale' provided by the LLM ... Expected behavior -> observed behavior
-> root cause -> consequence -> possible mitigation" -- it does not write
that analysis. Sampling/filtering is mechanical; judging why a case went
wrong is a human task, same as section 6.3.2's untouched taxonomy.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from .dataset import DatasetGroundTruth, DatasetSchema
from .matching import MatchConfig, values_match
from .metrics import attr_type_for, fusion_resolver_for, gt_value_for 
from .reader import RunArtifact, non_prefilled_cells
from output_layer.trace import CellReport


def _cell_preview(
    cell: CellReport, *, attr_type: str, fusion_resolver: Optional[str], gt_value: Any, match_config: MatchConfig
) -> Dict[str, Any]:
    if cell.is_null:
        is_correct = gt_value is None  # correctly left null counts as correct
    elif gt_value is None:
        is_correct = False  # hallucination
    else:
        is_correct = values_match(
            cell.value, gt_value, attr_type=attr_type, attr_key=cell.attr_key,
            fusion_resolver=fusion_resolver, config=match_config,
        )
    return {
        "value": cell.value,
        "is_null": cell.is_null,
        "is_correct": is_correct,
        "winning_source_url": cell.winning_source_url,
        "fusion_reason": cell.fusion_reason,
        "candidates": [
            {"value": c.value, "source_url": c.source_url, "rationale": c.rationale} for c in cell.candidates
        ],
    }


def sample_disagreement_cases(
    runs_by_pipeline: Dict[str, RunArtifact],
    schema: DatasetSchema,
    gt: DatasetGroundTruth,
    *,
    match_config: Optional[MatchConfig] = None,
    all_wrong_only: bool = False,
) -> List[dict]:
    """runs_by_pipeline: {pipeline_name: RunArtifact}, all against the same
    dataset/entities (e.g. {"p1_value_oriented": run1, "p2_record_oriented":
    run2, "p3_agent_oriented": run3}).

    Returns one case per (entity, attr_key) where the pipelines present
    disagree on correctness, or -- if all_wrong_only=True -- only where
    every pipeline present got it wrong. A pipeline missing a cell entirely
    (e.g. it wasn't run on this entity) is simply absent from that case's
    "pipelines" dict rather than assumed correct or incorrect.
    """
    match_config = match_config or MatchConfig()

    index: Dict[Tuple[str, str], Dict[str, Tuple[RunArtifact, CellReport]]] = {}
    for pipeline, run in runs_by_pipeline.items():
        for cell in non_prefilled_cells(run).values():
            index.setdefault((cell.entity_name, cell.attr_key), {})[pipeline] = (run, cell)

    cases = []
    for (entity_name, attr_key), by_pipeline in index.items():
        gt_value, has_gt = gt_value_for(gt, entity_name, attr_key)
        if not has_gt:
            continue
        attr_type = attr_type_for(schema, attr_key)
        fusion_resolver = fusion_resolver_for(schema, attr_key)

        previews, flags = {}, []
        for pipeline, (_run, cell) in by_pipeline.items():
            preview = _cell_preview(
                cell, attr_type=attr_type, fusion_resolver=fusion_resolver, gt_value=gt_value, match_config=match_config
            )
            previews[pipeline] = preview
            flags.append(preview["is_correct"])

        all_wrong = bool(flags) and all(flag is False for flag in flags)
        disagree = len(set(flags)) > 1
        if not (all_wrong if all_wrong_only else (all_wrong or disagree)):
            continue

        attr = schema.attr_key_map.get(attr_key)
        cases.append(
            {
                "entity_name": entity_name,
                "attr_key": attr_key,
                "attr_type": attr_type,
                "difficulty": attr.difficulty if attr else None,
                "coverage": gt.entities[entity_name].meta.get("coverage") if entity_name in gt.entities else None,
                "gt_value": gt_value,
                "all_wrong": all_wrong,
                "pipelines": previews,
            }
        )
    return cases
