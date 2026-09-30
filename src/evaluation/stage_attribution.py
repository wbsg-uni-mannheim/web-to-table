"""
Stage Attribution (Web-to-Table, section 6.3.1).

For every failing cell (wrong value, missing value that GT says should
exist, or a hallucinated value where GT is null), identify the last
checkpoint at which evidence was known-good: retrieval / entity matching /
extraction / fusion. This is a checkpoint map, not a causal attribution --
a checkpoint can fail on its own, or inherit an already-corrupted input
from the one before it, and telling the two apart requires reading source
content, which is section 6.3.2's manual work, not this module's.

Decision order (first match wins) walks the pipeline forward and stops at
the first point where evidence is missing or never became usable:
  1. cell.null_reason flags a fusion contract violation (assembler.py's own
     bug signal, distinct from ordinary "no consensus") -> fusion_failure.
  2. No retrieval evidence at all for the entity/attribute -> retrieval_failure.
     Expected to be rare -- Exa's top-5 nearly always returns *something*,
     relevant or not -- so this bucket means evidence never entered the
     funnel, not "the right source wasn't among the five."
  3. Sources were retrieved, but none matched the target entity
     -> matching_failure. Evidence entered the funnel and was rejected
     before reaching extraction.
  4. A source matched, but extraction produced zero candidates
     -> extraction_failure. Evidence reached extraction and never became
     a candidate.
  5. At least one candidate existed, but the final assembled cell is still
     wrong/null/hallucinated -> fusion_failure. Deliberate catch-all: a
     candidate surviving to this point could still be wrong for several
     distinct reasons (never had the correct value at all, correct value
     present but not selected, resolver misapplied a correct consensus) --
     6.3.2 decomposes this bucket by reading candidates against GT.
  If a required trace file/field isn't available to decide, the cell is
  "unattributed" -- a trace anomaly, not a finding.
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

STAGES = ("retrieval_failure", "matching_failure", "extraction_failure", "fusion_failure", "unattributed")


def _has_sources(calls: List[RetrievalCallMeta]) -> bool:
    """True iff at least one retrieval call in `calls` returned a source."""
    return any((c.n_results and c.n_results > 0) or c.sources for c in calls)


def _retrieval_had_evidence(run: RunArtifact, cell: CellReport) -> Optional[bool]:
    """True/False if retrieval.json is available and tells us whether any
    source was retrieved for this cell's entity/attribute. None if
    retrieval.json is missing entirely.

    A RetrievalCallMeta with attr_key == cell.attr_key is a per-cell call
    (P1, or P3's cell-level turns). attr_key is None on entity-level calls
    (P2, or P3's entity-level turns), which cover every attribute for that
    entity by definition, so those count as relevant too.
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
    calls = run.calls()
    if calls is None:
        return None
    em = [c for c in calls.values()
          if c.stage == "entity_match" and c.entity_name == cell.entity_name and cell.attr_key in c.attr_keys]
    if not em:
        return None
    # A match-call error means the pipeline fell back to full context, so it counts as passed.
    return any(c.error or any(sm.match_status in ("match", "no_signal") for sm in c.source_matches) for c in em)


def attribute_failure(run: RunArtifact, cell: CellReport) -> str:
    if cell.null_reason and "fusion_contract_violation" in cell.null_reason:
        return "fusion_failure"
    if cell.candidates:  # candidates prove retrieval + matching passed
        return "fusion_failure"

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
    """A cell counts as a failure iff it's neither a correct fill nor a
    correct null. Cells with no GT coverage are excluded -- nothing to
    judge them against."""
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
    """Per-run failure counts by checkpoint, plus the total failing-cell
    count the percentages are computed against."""

    dataset: str
    pipeline: str
    counts: Dict[str, int]
    total_failures: int

    def to_row(self) -> dict:
        """Flat dict: raw count and share of total_failures per checkpoint."""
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
    """Attributes every failing, non-prefilled, GT-covered cell in `run` to
    a checkpoint and returns the aggregate counts."""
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
        counts[attribute_failure(run, cell)] += 1
    info = run.trace.run_info
    return StageAttributionResult(dataset=info.dataset, pipeline=info.pipeline, counts=dict(counts), total_failures=total)


def stage_attribution_table(
    runs: List[RunArtifact],
    schemas: Dict[str, DatasetSchema],
    ground_truths: Dict[str, DatasetGroundTruth],
    *,
    match_config: Optional[MatchConfig] = None,
) -> List[dict]:
    """One row per run, keyed by dataset/pipeline -- the population-level
    checkpoint breakdown per pipeline/dataset. `schemas`/`ground_truths` are
    looked up by run.dataset; a run for a dataset with no matching schema/
    ground_truth is skipped."""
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
    """Checkpoint breakdown per (dimension, value) slice -- the failure-rate
    and stage-mix view sliced by attribute difficulty, attribute type, and
    entity coverage tier that 6.3.1 calls for alongside the population-level
    table."""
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
        for dim in dimensions:
            v = ctx[dim]
            n_total[dim][v] += 1
            if is_failing:
                n_failed[dim][v] += 1
                stage_counts[dim][v][attribute_failure(run, cell)] += 1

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