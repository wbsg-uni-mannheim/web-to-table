"""
Stage Attribution (Web-to-Table, section 6.3.1).

For every failing cell (wrong value, missing value that GT says should
exist, or a hallucinated value where GT is null), attribute the failure to
the stage that caused it: retrieval / matching / extraction / fusion.
Fully automated from trace fields, per the doc.

Decision order (first match wins):
  1. cell.null_reason flags a fusion contract violation (assembler.py's own
     bug signal, distinct from ordinary "no consensus") -> fusion_failure.
  2. No retrieval evidence found for the entity/attribute -> retrieval_failure.
  3. Entity matching found no matching source among retrieved sources
     -> matching_failure.
  4. Matching succeeded but extraction produced zero candidates
     -> extraction_failure.
  5. Candidates existed (retrieval + matching + extraction all produced
     something) but the final cell is still wrong/null/hallucinated
     -> fusion_failure.
  If a required trace file/field isn't available to decide, the cell is
  "unattributed" rather than forced into a bucket.

Known limitation (flagged rather than hidden): RetrievalCallMeta carries no
attr_key, so linking a specific cell to "its" retrieval call is exact for
P2/P3 entity-level retrieval (one call per entity) but only a best-effort
text-match for P1's per-cell retrieval (query_builder embeds the attribute
name in the query, so we search for it as a substring). When no cell-specific
match is found, all of the entity's retrieval calls are aggregated instead --
this can under-detect P1 retrieval_failure at the individual-cell level if a
different attribute's query for the same entity happened to return sources.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Dict, List, Optional

from .dataset import DatasetGroundTruth, DatasetSchema
from .matching import MatchConfig, values_match
from .metrics import attr_type_for, fusion_resolver_for, gt_value_for, non_prefilled_cells
from .reader import RunArtifact
from .schemas import CellReport, RetrievalCallMeta, StageCall

STAGES = ("retrieval_failure", "matching_failure", "extraction_failure", "fusion_failure", "unattributed")


def _has_sources(calls: List[RetrievalCallMeta]) -> bool:
    return any((c.n_results and c.n_results > 0) or c.sources for c in calls)


def _cell_level_calls_for_attr(calls: List[RetrievalCallMeta], attr_name_variants: List[str]) -> List[RetrievalCallMeta]:
    matches = []
    for c in calls:
        if c.query_mode != "cell_level":
            continue
        q = c.query.lower()
        if any(v.lower() in q for v in attr_name_variants if v):
            matches.append(c)
    return matches


def _retrieval_had_evidence(run: RunArtifact, cell: CellReport, schema: Optional[DatasetSchema]) -> Optional[bool]:
    retrieval = run.retrieval()
    if retrieval is None:
        return None
    entity_calls = retrieval.get(cell.entity_name, [])
    if not entity_calls:
        return False

    variants = [cell.attr_key.replace("_", " ")]
    if schema is not None:
        attr = schema.attr_key_map.get(cell.attr_key)
        if attr is not None:
            variants.append(attr.name)

    cell_specific = _cell_level_calls_for_attr(entity_calls, variants)
    relevant = cell_specific if cell_specific else entity_calls  # fallback: entity-level aggregate
    return _has_sources(relevant)


def _entity_matched(run: RunArtifact, cell: CellReport) -> Optional[bool]:
    calls = run.calls()
    if calls is None or not cell.entity_match_call_id:
        return None
    call = calls.get(cell.entity_match_call_id)
    if call is None:
        return None
    return any(sm.get("match_status") == "match" for sm in call.source_matches)


def attribute_failure(run: RunArtifact, cell: CellReport, schema: Optional[DatasetSchema] = None) -> str:
    """Returns one of STAGES for a single failing cell."""
    if cell.null_reason and "fusion_contract_violation" in cell.null_reason:
        return "fusion_failure"

    had_evidence = _retrieval_had_evidence(run, cell, schema)
    if had_evidence is None:
        return "unattributed"
    if not had_evidence:
        return "retrieval_failure"

    matched = _entity_matched(run, cell)
    if matched is None:
        return "unattributed"
    if not matched:
        return "matching_failure"

    if len(cell.candidates) == 0:
        return "extraction_failure"

    return "fusion_failure"


def _is_failing_cell(
    cell: CellReport, gt_value, has_gt: bool, attr_type: str, fusion_resolver, match_config: MatchConfig
) -> bool:
    """A cell counts as a failure iff it's neither a correct fill nor a
    correct null. Cells with no GT coverage are excluded (nothing to judge)."""
    if not has_gt:
        return False
    if gt_value is None:
        return not cell.is_null  # hallucination
    if cell.is_null:
        return True  # missing (retrieval_failure in null-breakdown terms)
    return not values_match(
        cell.value, gt_value, attr_type=attr_type, attr_key=cell.attr_key,
        fusion_resolver=fusion_resolver, config=match_config,
    )


@dataclass
class StageAttributionResult:
    dataset: str
    pipeline: str
    counts: Dict[str, int]
    total_failures: int

    def to_row(self) -> dict:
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
        counts[attribute_failure(run, cell, schema)] += 1
    info = run.trace.run_info
    return StageAttributionResult(dataset=info.dataset, pipeline=info.pipeline, counts=dict(counts), total_failures=total)


def stage_attribution_table(
    runs: List[RunArtifact],
    schemas: Dict[str, DatasetSchema],
    ground_truths: Dict[str, DatasetGroundTruth],
    *,
    match_config: Optional[MatchConfig] = None,
) -> List[dict]:
    """One row per run, keyed by dataset/pipeline -- the "quantitative
    breakdown of failures by stage, per pipeline/dataset table" the doc asks
    for. `schemas`/`ground_truths` are looked up by run.dataset; a run for a
    dataset with no matching schema/ground_truth is skipped."""
    rows = []
    for run in runs:
        schema = schemas.get(run.dataset)
        gt = ground_truths.get(run.dataset)
        if schema is None or gt is None:
            continue
        result = compute_stage_attribution(run, schema, gt, match_config=match_config)
        rows.append(result.to_row())
    return rows
