"""
Run-level metrics, stratified tables and the unfilled vs partially filled comparison.

- Coverage: Output Density, Density Gain (partially filled), Fusion Ratio.
- Consistency: Schema Validity.
- Correctness: Cell Accuracy, Fully Correct Rate, null breakdown.
- Efficiency: tokens, cost (model and Exa) and runtime.

Coverage, consistency and efficiency need no reference. Correctness needs
the ground truth and the schema (for type and resolver).

Scope: all cell-based metrics except Density Gain use the non-prefilled
cells (cell_source != "input"), so that partially filled runs are not credited for
values they were given. Schema Validity counts filled cells that have no
cast error and pass format_valid(), since the caster can only flag
numerical and boolean values.

Two density scopes: Output Density covers the non-prefilled cells only.
Density Gain compares whole-table densities (run_summary["fill_rate"]
against the input), so that the subtraction is valid.
"""

from __future__ import annotations

from dataclasses import dataclass
from collections import defaultdict
from typing import Dict, List, Optional, Sequence

from output_layer.trace import CellReport

from .dataset import DatasetGroundTruth, DatasetSchema
from .matching import MatchConfig, values_match, format_valid
from .reader import RunArtifact, non_prefilled_cells

EXA_PRICE_PER_CALL_USD = 0.007  # Exa list price per call (runs used the free tier, so not in the trace)

def is_partially_filled(run: RunArtifact) -> bool:
    """True for a run on a partially filled table."""
    return run.trace.run_info.input_mode == "partially_filled_table"

# --------------------------------------------------------------------------- #
# Coverage
# --------------------------------------------------------------------------- #

def output_density(run: RunArtifact) -> float:
    """Output Density: share of non-prefilled cells that are filled. NaN if
    there are none."""
    cells = non_prefilled_cells(run)
    if not cells:
        return float("nan")
    filled = sum(1 for c in cells.values() if not c.is_null)
    return filled / len(cells)


def _initial_input_density(input_layer: dict) -> Optional[float]:
    """Share of all cells prefilled with a non-null value, read from the
    stored TableSpec (input_layer). None if its shape is unexpected."""
    entities = input_layer.get("entities")
    attributes = input_layer.get("attributes")
    if not entities or not attributes:
        return None
    total = len(entities) * len(attributes)
    if total == 0:
        return None
    filled = 0
    for ent in entities:
        for cv in (ent.get("prefilled_values") or {}).values():
            if isinstance(cv, dict) and cv.get("value") is not None:
                filled += 1
    return filled / total


def density_gain(run: RunArtifact) -> Optional[float]:
    """Density Gain (partially filled only): run_summary["fill_rate"] minus the
    input's non-null density, both over the whole table. None for unfilled or
    if either is missing."""
    if not is_partially_filled(run): 
        return None
    initial = _initial_input_density(run.trace.input_layer)
    final = run.trace.run_summary.get("fill_rate")
    if initial is None or final is None:
        return None
    return final - initial


def _distinct_source_count(cell: CellReport) -> int:
    """Number of distinct sources among a cell's candidates: by URL, else
    by "<source_call_id>#<source_index>"."""
    return len({c.source_url or f"{c.source_call_id}#{c.source_index}" for c in cell.candidates})


def fusion_ratio(run: RunArtifact) -> float:
    """Fusion Ratio: share of filled non-prefilled cells with candidates
    from at least two distinct sources. NaN if none is filled."""
    filled = [c for c in non_prefilled_cells(run).values() if not c.is_null]
    if not filled:
        return float("nan")
    fused = sum(1 for c in filled if _distinct_source_count(c) >= 2)
    return fused / len(filled)


# --------------------------------------------------------------------------- #
# Consistency
# --------------------------------------------------------------------------- #

def schema_validity(run: RunArtifact, schema: DatasetSchema) -> float:
    """Schema Validity: share of filled non-prefilled cells without a cast
    error that pass format_valid(). NaN if none is filled."""
    filled = [c for c in non_prefilled_cells(run).values() if not c.is_null]
    if not filled:
        return float("nan")
    attr_map = schema.attr_key_map
    valid = sum(
        1 for c in filled
        if not c.cast_error and format_valid(
            c.value, attr_type=attr_type_for(schema, c.attr_key),
            description=(attr_map[c.attr_key].description or "") if c.attr_key in attr_map else "",
        )
    )
    return valid / len(filled)


# --------------------------------------------------------------------------- #
# Efficiency (straight off run_summary, computed identically for every pipeline)
# --------------------------------------------------------------------------- #

@dataclass
class EfficiencyMetrics:
    """Cost, tokens and runtime of a run, read from run_summary. Exa cost
    is estimated from the number of searches at list price."""
    cost_usd: Optional[float]                 # LLM only, from run_summary
    total_tokens: Optional[int]
    n_retrieval_calls: Optional[int]
    runtime_s: Optional[float]
    cost_per_filled_cell: Optional[float]     # LLM only
    runtime_per_filled_cell: Optional[float]
    input_tokens: Optional[int] = None
    cached_input_tokens: Optional[int] = None
    cache_write_tokens: Optional[int] = None
    output_tokens: Optional[int] = None
    cache_hit_rate: Optional[float] = None
    cache_reuse_ratio: Optional[float] = None
    n_filled_cells: int = 0
    exa_cost_usd: Optional[float] = None      # n_retrieval_calls * list price
    total_cost_usd: Optional[float] = None    # LLM + Exa
    total_cost_per_filled_cell: Optional[float] = None

def _count_searches(run: RunArtifact) -> Optional[int]:
    """Searches actually sent: retrieval records with a non-empty query.
    Falls back to run_summary if <stem>.retrieval.json is missing."""
    retrieval = run.retrieval()
    if retrieval is None:
        return run.trace.run_summary.get("n_retrieval_calls")
    return sum(1 for recs in retrieval.values() for r in recs if r.query)

def efficiency_metrics(run: RunArtifact, *, exa_price_per_call: float = EXA_PRICE_PER_CALL_USD) -> EfficiencyMetrics:
    """Compute the efficiency metrics. Per-filled-cell values divide by the
    filled non-prefilled cells. cache_hit_rate = cached / input tokens,
    cache_reuse_ratio = cached / cache-write tokens."""
    s = run.trace.run_summary
    cost = s.get("total_cost_usd")
    inp, out = s.get("total_input_tokens"), s.get("total_output_tokens")
    cached, write = s.get("total_cached_input_tokens"), s.get("total_cache_write_tokens")
    tokens = (inp + out) if inp is not None and out is not None else None
    runtime = s.get("duration_s")
    n_calls = _count_searches(run)
    filled = sum(1 for c in non_prefilled_cells(run).values() if not c.is_null)

    exa_cost = n_calls * exa_price_per_call if n_calls is not None else None
    total_cost = (cost or 0.0) + (exa_cost or 0.0) if (cost is not None or exa_cost is not None) else None

    return EfficiencyMetrics(
        cost_usd=cost,
        total_tokens=tokens,
        n_retrieval_calls=n_calls,
        runtime_s=runtime,
        cost_per_filled_cell=(cost / filled) if cost is not None and filled else None,
        runtime_per_filled_cell=(runtime / filled) if runtime is not None and filled else None,
        input_tokens=inp,
        cached_input_tokens=cached,
        cache_write_tokens=write,
        output_tokens=out,
        cache_hit_rate=(cached / inp) if cached is not None and inp else None,
        cache_reuse_ratio=(cached / write) if cached is not None and write else None,
        n_filled_cells=filled,
        exa_cost_usd=exa_cost,
        total_cost_usd=total_cost,
        total_cost_per_filled_cell=(total_cost / filled) if total_cost is not None and filled else None,
    )


# --------------------------------------------------------------------------- #
# Correctness (GT + schema required)
# --------------------------------------------------------------------------- #

def gt_value_for(gt: DatasetGroundTruth, entity_name: str, attr_key: str):
    """Return (reference value, has_entry). has_entry is False if the cell
    has no reference at all, which excludes it from correctness metrics.
    This differs from a gold-null reference (value None, has_entry
    True)."""
    entity = gt.entities.get(entity_name)
    if entity is None or attr_key not in entity.values:
        return None, False
    return entity.values[attr_key], True


def attr_type_for(schema: DatasetSchema, attr_key: str) -> str:
    """Attribute type as a string, "unknown" for an unknown key."""
    attr = schema.attr_key_map.get(attr_key)
    return attr.attr_type.value if attr is not None else "unknown"


def fusion_resolver_for(schema: DatasetSchema, attr_key: str) -> Optional[str]:
    """Resolver of an attribute, None for an unknown key."""
    attr = schema.attr_key_map.get(attr_key)
    return attr.fusion_resolver if attr is not None else None


@dataclass
class NullBreakdown:
    """Five-way split of the GT-covered non-prefilled cells. Each cell falls
    in exactly one bucket."""

    correct_fill: int = 0       # non-null ground truth
    incorrect_fill: int = 0     # non-null ground truth
    incorrect_null: int = 0     # left empty, ground truth exists
    correct_null: int = 0       # left empty, ground truth is null
    hallucination: int = 0      # filled, ground truth is null

    @property
    def total(self) -> int:
        return (
            self.correct_fill
            + self.incorrect_fill
            + self.incorrect_null
            + self.correct_null
            + self.hallucination
        )

    @property
    def null_precision(self) -> Optional[float]:
        """correct_null / (correct_null + incorrect_null): of the cells left
        empty, the share that are gold-null. None if the denominator is 0."""
        denom = self.correct_null + self.incorrect_null
        return self.correct_null / denom if denom else None

    @property
    def null_recall(self) -> Optional[float]:
        """correct_null / (correct_null + hallucination): of the gold-null
        cells, the share left empty. None if the denominator is 0."""
        denom = self.correct_null + self.hallucination
        return self.correct_null / denom if denom else None


def null_breakdown(
    run: RunArtifact,
    schema: DatasetSchema,
    gt: DatasetGroundTruth,
    *,
    match_config: Optional[MatchConfig] = None,
) -> NullBreakdown:
    """Count the GT-covered non-prefilled cells of a run into the five
    buckets of NullBreakdown."""
    match_config = match_config or MatchConfig()
    bd = NullBreakdown()
    for cell in non_prefilled_cells(run).values():
        gt_value, has_gt = gt_value_for(gt, cell.entity_name, cell.attr_key)
        if not has_gt:
            continue
        gt_is_null = gt_value is None
        if cell.is_null:
            bd.correct_null += 1 if gt_is_null else 0
            bd.incorrect_null += 0 if gt_is_null else 1
        elif gt_is_null:
            bd.hallucination += 1
        else:
            attr_type = attr_type_for(schema, cell.attr_key)
            fusion_resolver = fusion_resolver_for(schema, cell.attr_key)
            ok = values_match(
                cell.value, gt_value, attr_type=attr_type, attr_key=cell.attr_key,
                fusion_resolver=fusion_resolver, config=match_config,
            )
            bd.correct_fill += 1 if ok else 0
            bd.incorrect_fill += 0 if ok else 1
    return bd


def cell_accuracy(
    run: RunArtifact,
    schema: DatasetSchema,
    gt: DatasetGroundTruth,
    *,
    match_config: Optional[MatchConfig] = None,
) -> Optional[float]:
    """Cell Accuracy: the mean of the per-attribute accuracies (macro
    average). Counts non-prefilled cells with a non-null reference. An
    empty cell counts as wrong. Gold-null cells are left to
    null_breakdown(). None if no cell qualifies."""
    match_config = match_config or MatchConfig()
    correct: Dict[str, int] = {}
    total: Dict[str, int] = {}
    for cell in non_prefilled_cells(run).values():
        gt_value, has_gt = gt_value_for(gt, cell.entity_name, cell.attr_key)
        if not has_gt or gt_value is None:
            continue
        total[cell.attr_key] = total.get(cell.attr_key, 0) + 1
        attr_type = attr_type_for(schema, cell.attr_key)
        fusion_resolver = fusion_resolver_for(schema, cell.attr_key)
        is_correct = (not cell.is_null) and values_match(
            cell.value, gt_value, attr_type=attr_type, attr_key=cell.attr_key,
            fusion_resolver=fusion_resolver, config=match_config,
        )
        if is_correct:
            correct[cell.attr_key] = correct.get(cell.attr_key, 0) + 1
    if not total:
        return None
    per_attr_rates = [correct.get(k, 0) / n for k, n in total.items()]
    return sum(per_attr_rates) / len(per_attr_rates)


def fully_correct_rate(
    run: RunArtifact,
    schema: DatasetSchema,
    gt: DatasetGroundTruth,
    *,
    match_config: Optional[MatchConfig] = None,
) -> Optional[float]:
    """Fully Correct Rate: share of entities whose every GT-covered
    non-prefilled cell is correct. A correctly empty gold-null cell counts
    as correct. None if no cell qualifies."""
    match_config = match_config or MatchConfig()
    per_entity: Dict[str, List[bool]] = {}
    for cell in non_prefilled_cells(run).values():
        gt_value, has_gt = gt_value_for(gt, cell.entity_name, cell.attr_key)
        if not has_gt:
            continue
        if gt_value is None:
            ok = cell.is_null
        else:
            attr_type = attr_type_for(schema, cell.attr_key)
            fusion_resolver = fusion_resolver_for(schema, cell.attr_key)
            ok = (not cell.is_null) and values_match(
                cell.value, gt_value, attr_type=attr_type, attr_key=cell.attr_key,
                fusion_resolver=fusion_resolver, config=match_config,
            )
        per_entity.setdefault(cell.entity_name, []).append(ok)
    if not per_entity:
        return None
    correct_entities = sum(1 for flags in per_entity.values() if all(flags))
    return correct_entities / len(per_entity)


# --------------------------------------------------------------------------- #
# Everything together
# --------------------------------------------------------------------------- #

@dataclass
class RunMetrics:
    """All run-level metrics of one run."""
    dataset: str
    pipeline: str
    table_title: str
    input_mode: str
    output_density: float
    density_gain: Optional[float]
    fusion_ratio: float
    schema_validity: float
    efficiency: EfficiencyMetrics
    cell_accuracy: Optional[float] = None
    fully_correct_rate: Optional[float] = None
    null_breakdown: Optional[NullBreakdown] = None

    def to_row(self) -> dict:
        """Flat row for the results table. Of the null breakdown, only
        null precision and recall are included."""
        row = {
            "dataset": self.dataset,
            "pipeline": self.pipeline,
            "table_title": self.table_title,
            "input_mode": self.input_mode,
            "output_density": self.output_density,
            "density_gain": self.density_gain,
            "fusion_ratio": self.fusion_ratio,
            "schema_validity": self.schema_validity,
            "cost_usd": self.efficiency.cost_usd,
            "total_tokens": self.efficiency.total_tokens,
            "n_retrieval_calls": self.efficiency.n_retrieval_calls,
            "runtime_s": self.efficiency.runtime_s,
            "exa_cost_usd": self.efficiency.exa_cost_usd,
            "total_cost_usd": self.efficiency.total_cost_usd,
            "n_filled_cells": self.efficiency.n_filled_cells,
            "total_cost_per_filled_cell": self.efficiency.total_cost_per_filled_cell,
            "cost_per_filled_cell": self.efficiency.cost_per_filled_cell,
            "runtime_per_filled_cell": self.efficiency.runtime_per_filled_cell,
            "input_tokens": self.efficiency.input_tokens,
            "cached_input_tokens": self.efficiency.cached_input_tokens,
            "cache_write_tokens": self.efficiency.cache_write_tokens,
            "output_tokens": self.efficiency.output_tokens,
            "cache_hit_rate": self.efficiency.cache_hit_rate,
            "cache_reuse_ratio": self.efficiency.cache_reuse_ratio,
            "cell_accuracy": self.cell_accuracy,
            "fully_correct_rate": self.fully_correct_rate,
        }
        if self.null_breakdown is not None:
            row["null_precision"] = self.null_breakdown.null_precision
            row["null_recall"] = self.null_breakdown.null_recall
        return row


def compute_metrics(
    run: RunArtifact,
    *,
    schema: Optional[DatasetSchema] = None,
    ground_truth: Optional[DatasetGroundTruth] = None,
    match_config: Optional[MatchConfig] = None,
    exa_price_per_call: float = EXA_PRICE_PER_CALL_USD,
) -> RunMetrics:
    """Compute the run-level metrics.

    Reference-free metrics (coverage, efficiency) are always computed.
    Schema Validity needs the schema (NaN without). Correctness needs both
    schema and ground_truth (None without).
    """
    info = run.trace.run_info
    metrics = RunMetrics(
        dataset=info.dataset,
        pipeline=info.pipeline,
        table_title=info.table_title,
        input_mode=str(info.input_mode),
        output_density=output_density(run),
        density_gain=density_gain(run),
        fusion_ratio=fusion_ratio(run),
        schema_validity=schema_validity(run, schema) if schema is not None else float("nan"),
        efficiency=efficiency_metrics(run, exa_price_per_call=exa_price_per_call),
    )
    if schema is not None and ground_truth is not None:
        metrics.cell_accuracy = cell_accuracy(run, schema, ground_truth, match_config=match_config)
        metrics.fully_correct_rate = fully_correct_rate(run, schema, ground_truth, match_config=match_config)
        metrics.null_breakdown = null_breakdown(run, schema, ground_truth, match_config=match_config)
    return metrics


def _iter_slice_cells(run, schema, gt, dimensions):
    """Yield (cell, reference value, slice context) for every GT-covered
    non-prefilled cell. The context gives difficulty, attr_type, coverage
    and attr_key. The dimensions argument is not used."""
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
            "attr_key": cell.attr_key,
        }
        yield cell, gt_value, ctx


def stratified_metrics(
    run: RunArtifact,
    schema: DatasetSchema,
    gt: DatasetGroundTruth,
    *,
    dimensions: Sequence[str] = ("difficulty", "attr_type", "coverage"),
    match_config: Optional[MatchConfig] = None,
) -> List[dict]:
    """Output density, fusion ratio and cell accuracy per (dimension, value)
    slice.

    n_cells and output_density count every GT-covered non-prefilled cell,
    gold-null cells included. cell_accuracy here is per cell (correct /
    cells with a non-null reference), not the run-level macro average. The
    two coincide only for dimension "attr_key".
    """
    match_config = match_config or MatchConfig()
    n_total = {d: defaultdict(int) for d in dimensions}
    n_gt_covered = {d: defaultdict(int) for d in dimensions}
    n_filled = {d: defaultdict(int) for d in dimensions}
    n_correct = {d: defaultdict(int) for d in dimensions}
    n_fused = {d: defaultdict(int) for d in dimensions}

    for cell, gt_value, ctx in _iter_slice_cells(run, schema, gt, dimensions):
        filled = not cell.is_null
        for dim in dimensions:
            v = ctx[dim]
            n_total[dim][v] += 1
            if filled:
                n_filled[dim][v] += 1
                if _distinct_source_count(cell) >= 2:
                    n_fused[dim][v] += 1
            if gt_value is not None:
                n_gt_covered[dim][v] += 1
                if filled and values_match(
                    cell.value, gt_value, attr_type=ctx["attr_type"], attr_key=cell.attr_key,
                    fusion_resolver=fusion_resolver_for(schema, cell.attr_key), config=match_config,
                ):
                    n_correct[dim][v] += 1

    rows = []
    for dim in dimensions:
        for value, total in n_total[dim].items():
            filled = n_filled[dim].get(value, 0)
            covered = n_gt_covered[dim].get(value, 0)
            correct = n_correct[dim].get(value, 0)
            fused = n_fused[dim].get(value, 0)
            rows.append({
                "dataset": run.dataset, "pipeline": run.pipeline,
                "input_mode": str(run.trace.run_info.input_mode),
                "dimension": dim, "value": value, "n_cells": total,
                "output_density": (filled / total) if total else None,
                "fusion_ratio": (fused / filled) if filled else None,
                "cell_accuracy": (correct / covered) if covered else None,
            })
    return rows


def stratified_null_breakdown(
    run: RunArtifact,
    schema: DatasetSchema,
    gt: DatasetGroundTruth,
    *,
    dimensions: Sequence[str] = ("difficulty", "attr_type", "coverage"),
    match_config: Optional[MatchConfig] = None,
) -> List[dict]:
    """The five-way null breakdown, with null precision and recall, per
    (dimension, value) slice (e.g. hallucinations by coverage tier)."""
    match_config = match_config or MatchConfig()
    breakdowns = {d: defaultdict(NullBreakdown) for d in dimensions}

    for cell, gt_value, ctx in _iter_slice_cells(run, schema, gt, dimensions):
        gt_is_null = gt_value is None
        for dim in dimensions:
            bd = breakdowns[dim][ctx[dim]]
            if cell.is_null:
                bd.correct_null += int(gt_is_null)
                bd.incorrect_null += int(not gt_is_null)
            elif gt_is_null:
                bd.hallucination += 1
            else:
                ok = values_match(
                    cell.value, gt_value, attr_type=ctx["attr_type"], attr_key=cell.attr_key,
                    fusion_resolver=fusion_resolver_for(schema, cell.attr_key), config=match_config,
                )
                bd.correct_fill += int(ok)
                bd.incorrect_fill += int(not ok)

    rows = []
    for dim in dimensions:
        for value, bd in breakdowns[dim].items():
            rows.append({
                "dataset": run.dataset, 
                "pipeline": run.pipeline,
                "input_mode": str(run.trace.run_info.input_mode),
                "dimension": dim, 
                "value": value,
                "correct_fill": bd.correct_fill, 
                "incorrect_fill": bd.incorrect_fill,
                "incorrect_null": bd.incorrect_null, 
                "correct_null": bd.correct_null,
                "hallucination": bd.hallucination,
                "null_precision": bd.null_precision, 
                "null_recall": bd.null_recall,
            })
    return rows


# --------------------------------------------------------------------------- #
# Input type (unfilled vs partially filled)
# --------------------------------------------------------------------------- #

def input_type_comparison(
    run_unfilled: RunArtifact,
    run_partial: RunArtifact,
    schema: DatasetSchema,
    gt: DatasetGroundTruth,
    *,
    dimensions: Sequence[str] = ("overall", "difficulty", "attr_type", "coverage"),
    match_config: Optional[MatchConfig] = None,
) -> List[dict]:
    """Compare an unfilled-table and a partially filled-table run of the same dataset and pipeline

    Paired cells are open in both runs and have a non-null reference, so
    the comparison isolates the effect of the known values. One row per
    (dimension, value) slice ("overall" has the single value "all"), with
    output density, cell accuracy (per cell) and fusion ratio for each
    input type. Fusion ratio serves as a control and should change little.

    Raises:
        ValueError: If the runs differ in dataset or pipeline.
    """
    match_config = match_config or MatchConfig()
    if run_unfilled.dataset != run_partial.dataset or run_unfilled.pipeline != run_partial.pipeline:
        raise ValueError("input_type_comparison requires the same dataset+pipeline for both runs")

    cells1 = non_prefilled_cells(run_unfilled)
    cells2 = non_prefilled_cells(run_partial)
    buckets: Dict[tuple, Dict[str, int]] = defaultdict(lambda: defaultdict(int))

    for key in set(cells1) & set(cells2):
        c1, c2 = cells1[key], cells2[key]
        gt_value, has_gt = gt_value_for(gt, c1.entity_name, c1.attr_key)
        if not has_gt or gt_value is None:
            continue
        attr = schema.attr_key_map.get(c1.attr_key)
        entity = gt.entities.get(c1.entity_name)
        attr_type = attr_type_for(schema, c1.attr_key)
        fusion_resolver = fusion_resolver_for(schema, c1.attr_key)
        ctx = {
            "overall": "all",
            "difficulty": attr.difficulty if attr else None,
            "attr_type": attr_type,
            "coverage": entity.meta.get("coverage") if entity else None,
            "attr_key": c1.attr_key,
        }
        counts = {"n_cells": 1}
        for label, cell in (("unfilled", c1), ("partial", c2)):
            if cell.is_null:
                continue
            counts[f"{label}_filled"] = 1
            counts[f"{label}_correct"] = int(values_match(
                cell.value, gt_value, attr_type=attr_type, attr_key=cell.attr_key,
                fusion_resolver=fusion_resolver, config=match_config,
            ))
            counts[f"{label}_fused"] = int(_distinct_source_count(cell) >= 2)
        for dim in dimensions:
            b = buckets[(dim, ctx[dim])]
            for k, v in counts.items():
                b[k] += v

    rows = []
    for (dim, value), b in buckets.items():
        n = b["n_cells"]
        rows.append({
            "dataset": run_unfilled.dataset, "pipeline": run_unfilled.pipeline,
            "dimension": dim, "value": value, "n_cells": n,
            "unfilled_output_density": b["unfilled_filled"] / n if n else None,
            "partial_output_density":  b["partial_filled"] / n if n else None,
            "unfilled_cell_accuracy":  b["unfilled_correct"] / n if n else None,
            "partial_cell_accuracy":   b["partial_correct"] / n if n else None,
            "unfilled_fusion_ratio": (b["unfilled_fused"] / b["unfilled_filled"]) if b["unfilled_filled"] else None,
            "partial_fusion_ratio":  (b["partial_fused"] / b["partial_filled"]) if b["partial_filled"] else None,
        })
    return rows