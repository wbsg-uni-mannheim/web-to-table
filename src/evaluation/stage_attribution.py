"""
Stage attribution: the last checkpoint each failing cell passed before its
evidence ran out.

A failing cell is a GT-covered, non-prefilled cell that is an incorrect
fill, an incorrect null or a hallucination. Decision order (first match
wins):

1. Null reason "fusion_contract_violation": fusion_failure.
2. The cell has candidates, which prove that retrieval and matching
   passed:
   - gold-null reference (hallucination): extraction_failure,
   - a candidate matches the reference: fusion_failure (a correct value
     reached fusion but was not chosen),
   - otherwise: extraction_failure.
3. No candidates:
   - retrieval.json missing: unattributed,
   - no relevant search returned a source: retrieval_failure,
   - calls.json missing or no matching call for the attribute:
     unattributed,
   - matching dropped every source: matching_failure (an errored matching
     call counts as passed),
   - otherwise: extraction_failure.

This is a map of checkpoints, not of causes, since a checkpoint can inherit
a corrupted input. The causes are read by hand.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

from .dataset import DatasetGroundTruth, DatasetSchema
from .matching import MatchConfig, values_match
from .metrics import attr_type_for, fusion_resolver_for, gt_value_for
from .reader import RunArtifact, non_prefilled_cells
from core.models import RetrievalCallMeta
from output_layer.trace import CellReport

# Failure checkpoints, in pipeline order.
STAGES = ("retrieval_failure", "matching_failure", "extraction_failure", "fusion_failure", "unattributed")


def _has_sources(calls: List[RetrievalCallMeta]) -> bool:
    """True iff at least one retrieval call in `calls` returned a source."""
    return any((c.n_results and c.n_results > 0) or c.sources for c in calls)


def _retrieval_had_evidence(run: RunArtifact, cell: CellReport) -> Optional[bool]:
    """Whether any relevant search returned a source for the cell. None if
    retrieval.json is missing.

    Relevant are the cell searches for this attribute (P1, P3 cell turns)
    and the entity searches (attr_key None: P2, P3 entity turns). An
    entity without any search counts as no source.
    """
    retrieval = run.retrieval()
    if retrieval is None:
        return None
    entity_calls = retrieval.get(cell.entity_name, [])
    if not entity_calls:
        return False
    relevant = [c for c in entity_calls if c.attr_key in (cell.attr_key, None)]
    return _has_sources(relevant)


def _entity_matched(run: RunArtifact, cell: CellReport) -> Optional[bool]:
    """Whether any entity-matching call covering the attribute kept a
    source. A call that errored counts as passed, since the pipeline then
    uses the full context. None if calls.json is missing or no matching
    call covers the attribute."""
    calls = run.calls()
    if calls is None:
        return None
    em = [c for c in calls.values()
          if c.stage == "entity_match" and c.entity_name == cell.entity_name and cell.attr_key in c.attr_keys]
    if not em:
        return None
    # A match-call error means the pipeline fell back to full context, so it counts as passed.
    return any(c.error or any(sm.match_status in ("match", "no_signal") for sm in c.source_matches) for c in em)


def attribute_failure(
    run: RunArtifact,
    cell: CellReport,
    *,
    gt_value=None,
    has_gt: bool = False,
    attr_type: str = "unknown",
    fusion_resolver: Optional[str] = None,
    match_config: Optional[MatchConfig] = None,
) -> str:
    """Return the checkpoint of a failing cell (one of STAGES). See the
    module docstring for the decision order."""
    if cell.null_reason and "fusion_contract_violation" in cell.null_reason:
        return "fusion_failure"
    if cell.candidates:  # candidates prove retrieval + matching passed
        if not has_gt or gt_value is None:  # hallucination: a value was extracted that shouldn't exist
            return "extraction_failure"
        cfg = match_config or MatchConfig()
        correct_present = any(
            values_match(c.value, gt_value, attr_type=attr_type, attr_key=cell.attr_key,
                         fusion_resolver=fusion_resolver, config=cfg)
            for c in cell.candidates if c.value is not None
        )
        # correct value reached fusion but wasn't chosen -> fusion; never extracted -> extraction
        return "fusion_failure" if correct_present else "extraction_failure"

    had_evidence = _retrieval_had_evidence(run, cell)
    if had_evidence is None:
        return "unattributed"
    if not had_evidence:
        return "retrieval_failure"
    matched = _entity_matched(run, cell)
    if matched is None:
        return "unattributed"
    if not matched:
        return "matching_failure"
    return "extraction_failure"


def _is_failing_cell(
    cell: CellReport, gt_value, has_gt: bool, attr_type: str, fusion_resolver, match_config: MatchConfig
) -> bool:
    """True for an incorrect fill, an incorrect null or a hallucination.
    Cells without a reference are never failing."""
    if not has_gt:
        return False
    if gt_value is None:
        return not cell.is_null  # hallucination
    if cell.is_null:
        return True  # missing value
    return not values_match(
        cell.value, gt_value, attr_type=attr_type, attr_key=cell.attr_key,
        fusion_resolver=fusion_resolver, config=match_config,
    )


@dataclass
class StageAttributionResult:
    """Failing cells of one run, counted by checkpoint."""

    dataset: str
    pipeline: str
    counts: Dict[str, int]
    total_failures: int

    def to_row(self) -> dict:
        """Flat row: count and share of total_failures per checkpoint."""
        row = {"dataset": self.dataset, "pipeline": self.pipeline, "total_failures": self.total_failures}
        for stage in STAGES:
            n = self.counts.get(stage, 0)
            row[stage] = n
            row[f"{stage}_pct"] = (n / self.total_failures) if self.total_failures else None
        return row


def compute_stage_attribution(
    run: RunArtifact,
    schema: DatasetSchema,
    gt: DatasetGroundTruth,
    *,
    match_config: Optional[MatchConfig] = None,
) -> StageAttributionResult:
    """Assign every failing non-prefilled cell of a run to a checkpoint and
    count them."""
    match_config = match_config or MatchConfig()
    counts: Counter = Counter()
    total = 0
    for cell in non_prefilled_cells(run).values():
        gt_value, has_gt = gt_value_for(gt, cell.entity_name, cell.attr_key)
        attr_type = attr_type_for(schema, cell.attr_key)
        fusion_resolver = fusion_resolver_for(schema, cell.attr_key)
        if not _is_failing_cell(cell, gt_value, has_gt, attr_type, fusion_resolver, match_config):
            continue
        total += 1
        counts[attribute_failure(run, cell, gt_value=gt_value, has_gt=has_gt, attr_type=attr_type,
                           fusion_resolver=fusion_resolver, match_config=match_config)] += 1
    info = run.trace.run_info
    return StageAttributionResult(dataset=info.dataset, pipeline=info.pipeline, counts=dict(counts), total_failures=total)


def stage_attribution_table(
    runs: List[RunArtifact],
    schemas: Dict[str, DatasetSchema],
    ground_truths: Dict[str, DatasetGroundTruth],
    *,
    match_config: Optional[MatchConfig] = None,
) -> List[dict]:
    """One stage-attribution row per run. schemas and ground_truths are
    keyed by dataset. A run without both is skipped."""
    rows = []
    for run in runs:
        schema = schemas.get(run.dataset)
        gt = ground_truths.get(run.dataset)
        if schema is None or gt is None:
            continue
        result = compute_stage_attribution(run, schema, gt, match_config=match_config)
        rows.append(result.to_row())
    return rows


def stratified_stage_attribution(
    run: RunArtifact,
    schema: DatasetSchema,
    gt: DatasetGroundTruth,
    *,
    dimensions: Sequence[str] = ("difficulty", "attr_type", "coverage"),
    match_config: Optional[MatchConfig] = None,
) -> List[dict]:
    """Failure rate and checkpoint mix per (dimension, value) slice
    (difficulty, attribute type, coverage tier). n_cells counts every
    GT-covered non-prefilled cell of the slice."""
    match_config = match_config or MatchConfig()
    n_total: Dict[str, Dict[Optional[str], int]] = {d: defaultdict(int) for d in dimensions}
    n_failed: Dict[str, Dict[Optional[str], int]] = {d: defaultdict(int) for d in dimensions}
    stage_counts: Dict[str, Dict[Optional[str], Counter]] = {d: defaultdict(Counter) for d in dimensions}

    for cell in non_prefilled_cells(run).values():
        gt_value, has_gt = gt_value_for(gt, cell.entity_name, cell.attr_key)
        if not has_gt:
            continue
        attr = schema.attr_key_map.get(cell.attr_key)
        entity = gt.entities.get(cell.entity_name)
        ctx = {
            "difficulty": attr.difficulty if attr else None,
            "attr_type": attr_type_for(schema, cell.attr_key),
            "coverage": entity.meta.get("coverage") if entity else None,
        }
        fusion_resolver = fusion_resolver_for(schema, cell.attr_key)
        is_failing = _is_failing_cell(cell, gt_value, has_gt, ctx["attr_type"], fusion_resolver, match_config)
        stage = attribute_failure(
            run, cell, gt_value=gt_value, has_gt=has_gt, attr_type=ctx["attr_type"],
            fusion_resolver=fusion_resolver, match_config=match_config,
        ) if is_failing else None
        for dim in dimensions:
            v = ctx[dim]
            n_total[dim][v] += 1
            if is_failing:
                n_failed[dim][v] += 1
                stage_counts[dim][v][stage] += 1

    rows = []
    for dim in dimensions:
        for value, total in n_total[dim].items():
            failed = n_failed[dim].get(value, 0)
            counts = stage_counts[dim].get(value, Counter())
            row = {
                "dataset": run.dataset, "pipeline": run.pipeline,
                "dimension": dim, "value": value,
                "n_cells": total, "n_failures": failed,
                "failure_rate": (failed / total) if total else None,
            }
            for stage in STAGES:
                n = counts.get(stage, 0)
                row[stage] = n
                row[f"{stage}_pct"] = (n / failed) if failed else None
            rows.append(row)
    return rows


def entity_matching_stats(run: RunArtifact, gt: Optional[DatasetGroundTruth] = None) -> List[dict]:
    """Entity-matching statistics over all matching calls, overall and per
    coverage tier and query mode: sources judged, labels, and how often
    sources were dropped as conflicts. Errored calls count only in n_calls
    and n_call_errors. P1 and P2 record no query mode ("none"), so the
    query-mode split separates P3's turn types only. Returns [] if
    calls.json is missing."""
    calls = run.calls()
    if calls is None:
        return []
    stats: Dict[tuple, Counter] = defaultdict(Counter)
    for c in calls.values():
        if c.stage != "entity_match":
            continue
        ent = gt.entities.get(c.entity_name) if gt else None
        n_conf = sum(sm.match_status == "conflict" for sm in c.source_matches)
        for key in (("all", "all"),
                    ("coverage", ent.meta.get("coverage") if ent else None),
                    ("query_mode", c.query_mode or "none")):
            s = stats[key]
            s["n_calls"] += 1
            if c.error:
                s["n_call_errors"] += 1
                continue
            s["n_sources"] += len(c.source_matches)
            s["n_match"] += sum(sm.match_status == "match" for sm in c.source_matches)
            s["n_no_signal"] += sum(sm.match_status == "no_signal" for sm in c.source_matches)
            s["n_conflict"] += n_conf
            s["n_calls_any_dropped"] += int(n_conf > 0)
            s["n_calls_all_dropped"] += int(bool(c.source_matches) and n_conf == len(c.source_matches))
    rows = []
    for (dim, val), s in stats.items():
        ok_calls = s["n_calls"] - s["n_call_errors"]
        rows.append({
            "dataset": run.dataset, "pipeline": run.pipeline,
            "input_mode": str(run.trace.run_info.input_mode),
            "dimension": dim, "value": val,
            **{k: s[k] for k in ("n_calls", "n_call_errors", "n_sources", "n_match", "n_no_signal",
                                 "n_conflict", "n_calls_any_dropped", "n_calls_all_dropped")},
            "source_drop_rate": s["n_conflict"] / s["n_sources"] if s["n_sources"] else None,
            "calls_any_dropped_rate": s["n_calls_any_dropped"] / ok_calls if ok_calls else None,
        })
    return rows