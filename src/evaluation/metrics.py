"""
Evaluation Metrics (Web-to-Table, section 6.2), computed per run.

Coverage / Consistency / Efficiency are reference-free (RF): computable
from the run's own trace alone. Correctness needs ground truth (GT) plus
the dataset schema (for attr_type, to pick the right comparison rule).

`is_prefilled` / `non_prefilled_cells` live in reader.py, not here: they
only need a CellReport/RunArtifact (no GT/schema), so section 6.1's
iter_cells() and section 6.2's metrics here share one definition of
"prefilled" instead of drifting into two.

Scope note: "non-prefilled cells" means CellReport.cell_source != "input"
-- cells the pipeline was actually asked to fill. Coverage/Correctness are
scoped to these unless noted. Schema Validity is scoped to ALL filled
cells (prefilled values are cast too), since cast correctness isn't a
"did the pipeline find it" question.

Two distinct "density" scopes, same word -- don't conflate them:
- output_density(): non-prefilled cells only (of what needed filling,
  how much got filled).
- density_gain(): whole-table density before vs. after (both numerator
  and denominator include prefilled cells), because run_summary's
  fill_rate and _initial_input_density() are both computed over the full
  table -- matching denominators is what makes the subtraction valid.

schema_validity() is narrower than the doc's literal "data type, string
pattern, or format" definition: output_layer.caster only ever raises a
cast_error for NUMERICAL (unparseable string) and BOOLEAN (unrecognized
token). CATEGORICAL (str+strip) and TEMPORAL (passthrough, no parsing) can
never produce a cast_error by design, so this metric effectively measures
numeric/boolean type-coercion success, not full format conformance --
e.g. a year-only value where DD/MM/YYYY was required will NOT show up
here; it's only caught downstream by cell_accuracy's strict string match.
"""

from __future__ import annotations

from dataclasses import dataclass
from collections import defaultdict
from typing import Dict, List, Optional, Sequence

from output_layer.trace import CellReport

from .dataset import DatasetGroundTruth, DatasetSchema
from .matching import MatchConfig, values_match, format_valid
from .reader import RunArtifact, is_prefilled, non_prefilled_cells


# --------------------------------------------------------------------------- #
# Coverage
# --------------------------------------------------------------------------- #

def output_density(run: RunArtifact) -> float:
    """Fraction of non-null cells over non-prefilled cells."""
    cells = non_prefilled_cells(run)
    if not cells:
        return float("nan")
    filled = sum(1 for c in cells.values() if not c.is_null)
    return filled / len(cells)


def _initial_input_density(input_layer: dict) -> Optional[float]:
    """Fraction of (entity, attribute) cells that arrived pre-filled with a
    non-null value, read from input_layer (TableSpec.model_dump()). Returns
    None if the expected shape isn't present -- input_layer is read as a
    plain dict here (evaluation doesn't import input_layer.models), so this
    degrades gracefully rather than raising on an unexpected shape."""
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
    """final_density - initial_density, where final_density is read from
    run_summary["fill_rate"] (already computed over the whole table by
    build_run_trace). None for Type I input (no baseline to gain over) or
    if either density can't be determined."""
    if "PARTIAL_TABLE" not in str(run.trace.run_info.input_mode):
        return None
    initial = _initial_input_density(run.trace.input_layer)
    final = run.trace.run_summary.get("fill_rate")
    if initial is None or final is None:
        return None
    return final - initial


def _distinct_source_count(cell: CellReport) -> int:
    indices = {c.source_index for c in cell.candidates if c.source_index is not None}
    return len(indices) if indices else len(cell.candidates)


def fusion_ratio(run: RunArtifact) -> float:
    """Share of pipeline-filled cells (non-prefilled, non-null) assembled
    from >=2 distinct source candidates. Denominator is filled cells only --
    fusion is undefined for a cell that never got a value."""
    filled = [c for c in non_prefilled_cells(run).values() if not c.is_null]
    if not filled:
        return float("nan")
    fused = sum(1 for c in filled if _distinct_source_count(c) >= 2)
    return fused / len(filled)


# --------------------------------------------------------------------------- #
# Consistency
# --------------------------------------------------------------------------- #

def schema_validity(run: RunArtifact, schema: DatasetSchema) -> float:
    """Fraction of ALL filled cells (prefilled included) that are both
    cast-clean (cast_error is None) and structurally well-formed for their
    attr_type (format_valid) -- e.g. a temporal value must match
    DD/MM/YYYY, not just be a parseable string."""
    filled = [c for c in run.trace.cells.values() if not c.is_null]
    if not filled:
        return float("nan")
    valid = sum(
        1 for c in filled
        if not c.cast_error and format_valid(c.value, attr_type=attr_type_for(schema, c.attr_key))
    )
    return valid / len(filled)


# --------------------------------------------------------------------------- #
# Efficiency (straight off run_summary, computed identically for every pipeline)
# --------------------------------------------------------------------------- #

@dataclass
class EfficiencyMetrics:
    cost_usd: Optional[float]
    total_tokens: Optional[int]
    n_retrieval_calls: Optional[int]
    runtime_s: Optional[float]
    cost_per_filled_cell: Optional[float]
    runtime_per_filled_cell: Optional[float]


def efficiency_metrics(run: RunArtifact) -> EfficiencyMetrics:
    s = run.trace.run_summary
    cost = s.get("total_cost_usd")
    inp, out = s.get("total_input_tokens"), s.get("total_output_tokens")
    tokens = (inp + out) if inp is not None and out is not None else None
    n_calls = s.get("n_retrieval_calls")
    runtime = s.get("duration_s")
    filled = s.get("filled_cells")
    cost_per = (cost / filled) if cost is not None and filled else None
    runtime_per = (runtime / filled) if runtime is not None and filled else None
    return EfficiencyMetrics(cost, tokens, n_calls, runtime, cost_per, runtime_per)


# --------------------------------------------------------------------------- #
# Correctness (GT + schema required)
# --------------------------------------------------------------------------- #

def gt_value_for(gt: DatasetGroundTruth, entity_name: str, attr_key: str):
    """Returns (value, has_entry). has_entry=False means this cell has no
    ground-truth coverage at all (distinct from an explicit null GT value)
    and is excluded from correctness metrics rather than guessed at."""
    entity = gt.entities.get(entity_name)
    if entity is None or attr_key not in entity.values:
        return None, False
    return entity.values[attr_key], True


def attr_type_for(schema: DatasetSchema, attr_key: str) -> str:
    attr = schema.attr_key_map.get(attr_key)
    return attr.attr_type if attr is not None else "unknown"


def fusion_resolver_for(schema: DatasetSchema, attr_key: str) -> Optional[str]:
    attr = schema.attr_key_map.get(attr_key)
    return attr.fusion_resolver if attr is not None else None


@dataclass
class NullBreakdown:
    """The 5-row breakdown the doc asks for, plus derived precision/recall."""

    correct_fill: int = 0
    incorrect_fill: int = 0
    retrieval_failure: int = 0  # left empty, ground truth exists
    correct_null: int = 0       # left empty, ground truth is null (good)
    hallucination: int = 0      # filled, ground truth is null

    @property
    def total(self) -> int:
        return (
            self.correct_fill
            + self.incorrect_fill
            + self.retrieval_failure
            + self.correct_null
            + self.hallucination
        )

    @property
    def null_precision(self) -> Optional[float]:
        """Of cells the pipeline left null, how many were truly unanswerable."""
        denom = self.correct_null + self.retrieval_failure
        return self.correct_null / denom if denom else None

    @property
    def null_recall(self) -> Optional[float]:
        """Of gold-null cells, how many were correctly left null."""
        denom = self.correct_null + self.hallucination
        return self.correct_null / denom if denom else None


def null_breakdown(
    run: RunArtifact,
    schema: DatasetSchema,
    gt: DatasetGroundTruth,
    *,
    match_config: Optional[MatchConfig] = None,
) -> NullBreakdown:
    match_config = match_config or MatchConfig()
    bd = NullBreakdown()
    for cell in non_prefilled_cells(run).values():
        gt_value, has_gt = gt_value_for(gt, cell.entity_name, cell.attr_key)
        if not has_gt:
            continue
        gt_is_null = gt_value is None
        if cell.is_null:
            bd.correct_null += 1 if gt_is_null else 0
            bd.retrieval_failure += 0 if gt_is_null else 1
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
    """Unweighted mean of per-attribute accuracy (average the per-attribute
    rates, not the per-cell rate -- so a high-cardinality attribute doesn't
    dominate). Scoped to non-prefilled cells with a non-null ground truth
    value; gold-null cells are null_breakdown's concern, not accuracy's."""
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
    """Fraction of entities correct on every non-prefilled, GT-covered
    attribute -- where "correct" includes a correctly-left-null cell, not
    just a matched value. The strictest measure."""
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
        """Flat dict for building the master results table (section 7) --
        this is a plain reshape, not a new computation."""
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
            "cost_per_filled_cell": self.efficiency.cost_per_filled_cell,
            "runtime_per_filled_cell": self.efficiency.runtime_per_filled_cell,
            "cell_accuracy": self.cell_accuracy,
            "fully_correct_rate": self.fully_correct_rate,
        }
        if self.null_breakdown is not None:
            bd = self.null_breakdown
            row.update(
                {
                    "null_correct_fill": bd.correct_fill,
                    "null_incorrect_fill": bd.incorrect_fill,
                    "null_retrieval_failure": bd.retrieval_failure,
                    "null_correct_null": bd.correct_null,
                    "null_hallucination": bd.hallucination,
                    "null_precision": bd.null_precision,
                    "null_recall": bd.null_recall,
                }
            )
        return row


def compute_metrics(
    run: RunArtifact,
    *,
    schema: Optional[DatasetSchema] = None,
    ground_truth: Optional[DatasetGroundTruth] = None,
    match_config: Optional[MatchConfig] = None,
) -> RunMetrics:
    """RF metrics (Coverage/Consistency/Efficiency) are always computed.
    Correctness fields stay None unless both schema and ground_truth are given."""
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
        efficiency=efficiency_metrics(run),
    )
    if schema is not None and ground_truth is not None:
        metrics.cell_accuracy = cell_accuracy(run, schema, ground_truth, match_config=match_config)
        metrics.fully_correct_rate = fully_correct_rate(run, schema, ground_truth, match_config=match_config)
        metrics.null_breakdown = null_breakdown(run, schema, ground_truth, match_config=match_config)
    return metrics


def stratified_metrics(
    run: RunArtifact,
    schema: DatasetSchema,
    gt: DatasetGroundTruth,
    *,
    dimensions: Sequence[str] = ("difficulty", "attr_type", "coverage"),
    match_config: Optional[MatchConfig] = None,
) -> List[dict]:
    """One row per (dimension, value): output_density / fusion_ratio /
    cell_accuracy computed over cells in that slice only (6.2.1 coverage,
    6.2.2 attr_type/difficulty). Coverage tier comes from ground_truth.json's
    entity.meta; difficulty/attr_type from schema. Requires both schema and
    ground_truth -- coverage slicing has no RF equivalent."""
    match_config = match_config or MatchConfig()

    n_total: Dict[str, Dict[Optional[str], int]] = {d: defaultdict(int) for d in dimensions}
    n_gt_covered: Dict[str, Dict[Optional[str], int]] = {d: defaultdict(int) for d in dimensions}
    n_filled: Dict[str, Dict[Optional[str], int]] = {d: defaultdict(int) for d in dimensions}
    n_correct: Dict[str, Dict[Optional[str], int]] = {d: defaultdict(int) for d in dimensions}
    n_fused: Dict[str, Dict[Optional[str], int]] = {d: defaultdict(int) for d in dimensions}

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
                if filled:
                    ok = values_match(
                        cell.value, gt_value, attr_type=ctx["attr_type"], attr_key=cell.attr_key,
                        fusion_resolver=fusion_resolver_for(schema, cell.attr_key), config=match_config,
                    )
                    if ok:
                        n_correct[dim][v] += 1

    rows = []
    for dim in dimensions:
        for value, total in n_total[dim].items():
            filled = n_filled[dim].get(value, 0)
            covered = n_gt_covered[dim].get(value, 0)
            correct = n_correct[dim].get(value, 0)
            fused = n_fused[dim].get(value, 0)
            rows.append({
                "dataset": run.dataset,
                "pipeline": run.pipeline,
                "dimension": dim,
                "value": value,
                "n_cells": total,
                "output_density": (filled / total) if total else None,
                "fusion_ratio": (fused / filled) if filled else None,
                "cell_accuracy": (correct / covered) if covered else None,
            })
    return rows