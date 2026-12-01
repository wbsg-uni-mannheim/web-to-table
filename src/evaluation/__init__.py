"""
Evaluation framework: turns the run traces into the measurements of the
results chapter.

All metrics are computed by code from the trace files. Why a cell failed
and what a free-form query asks for are read by hand on exported rows.

    reader.py             load runs (<stem>.json plus sibling files)
    dataset.py            load schema.json and ground_truth.json
    matching.py           compare a value with the reference, per type
    metrics.py            coverage, consistency, correctness, efficiency;
                          stratified and unfilled vs partially filled tables
    stage_attribution.py  last checkpoint passed by each failing cell
    case_analysis.py      per-cell and per-candidate exports and the
                          review order for the manual failure analysis
    agent_analysis.py     P3 search statistics, tags, trajectories and
                          free-form query exports

Only LeanRunTrace (schemas.py) is defined here. The other trace types are
imported from core.models and output_layer.trace.
"""

from core.models import (
    AgentTurn,
    AttrTag,
    CandidateValue,
    RetrievalCallMeta,
    RunInfo,
    SourceMeta,
    StageCall,
)
from input_layer.models import normalize_key
from output_layer.trace import CellReport

from .agent_analysis import (
    P3_PIPELINE,
    EntitySearchTrace,
    ExhaustionBreakdown,
    all_trajectories,
    attribute_final_tags,
    attribute_level_discussion,
    entity_level_summary,
    entity_search_trace,
    entity_trajectory,
    exhaustion_breakdown,
    exhaustion_breakdown_by_difficulty,
    exhaustion_vs_correctness,
    export_free_form_queries,
    mark_query_sample,
    query_reformulation_counts,
    reformulation_distribution,
    search_trace_stats,
    search_trace_table,
    stop_reason_distribution,
    trajectory_flow_counts,
)
from .case_analysis import (
    GOOD_REPUTATION_THRESHOLD,
    export_candidates,
    export_cell_comparisons,
    failing_rows,
    mark_case_flags,
    rows_to_review,
)
from .dataset import (
    DatasetGroundTruth,
    DatasetSchema,
    GroundTruthEntity,
    load_dataset_schema,
    load_ground_truth,
)
from .matching import MatchConfig, format_valid, values_match
from .metrics import (
    EfficiencyMetrics,
    NullBreakdown,
    RunMetrics,
    attr_type_for,
    cell_accuracy,
    compute_metrics,
    density_gain,
    efficiency_metrics,
    fully_correct_rate,
    fusion_ratio,
    fusion_resolver_for,
    gt_value_for,
    null_breakdown,
    output_density,
    schema_validity,
    stratified_metrics,
    input_type_comparison,
    stratified_null_breakdown,
)
from .reader import (
    RunArtifact,
    TraceLoadError,
    discover_run_stems,
    is_prefilled,
    iter_cells,
    load_run,
    load_runs,
    non_prefilled_cells,
)
from .schemas import LeanRunTrace
from .stage_attribution import (
    STAGES,
    StageAttributionResult,
    attribute_failure,
    compute_stage_attribution,
    stage_attribution_table,
    stratified_stage_attribution,
    entity_matching_stats,
)

__all__ = [
    # reader
    "RunArtifact",
    "TraceLoadError",
    "discover_run_stems",
    "iter_cells",
    "load_run",
    "load_runs",
    "is_prefilled",
    "non_prefilled_cells",
    # trace types (re-exported from core.models / output_layer.trace)
    "AgentTurn",
    "AttrTag",
    "CandidateValue",
    "CellReport",
    "LeanRunTrace",
    "RetrievalCallMeta",
    "RunInfo",
    "SourceMeta",
    "StageCall",
    # dataset schema / ground truth
    "DatasetGroundTruth",
    "DatasetSchema",
    "GroundTruthEntity",
    "load_dataset_schema",
    "load_ground_truth",
    # value matching
    "MatchConfig",
    "format_valid",
    "values_match",
    # metrics
    "EfficiencyMetrics",
    "NullBreakdown",
    "RunMetrics",
    "attr_type_for",
    "cell_accuracy",
    "compute_metrics",
    "density_gain",
    "efficiency_metrics",
    "fully_correct_rate",
    "fusion_ratio",
    "fusion_resolver_for",
    "gt_value_for",
    "null_breakdown",
    "output_density",
    "schema_validity",
    "stratified_metrics",
    "input_type_comparison",
    "stratified_null_breakdown",
    # stage attribution
    "STAGES",
    "StageAttributionResult",
    "attribute_failure",
    "compute_stage_attribution",
    "stage_attribution_table",
    "stratified_stage_attribution",
    "entity_matching_stats",
    # case exports for the manual failure-cause and case analysis
    "GOOD_REPUTATION_THRESHOLD",
    "export_candidates",
    "export_cell_comparisons",
    "failing_rows",
    "mark_case_flags",
    "rows_to_review",
    # P3 search behaviour
    "P3_PIPELINE",
    "EntitySearchTrace",
    "ExhaustionBreakdown",
    "all_trajectories",
    "attribute_final_tags",
    "attribute_level_discussion",
    "entity_level_summary",
    "entity_search_trace",
    "entity_trajectory",
    "exhaustion_breakdown",
    "exhaustion_breakdown_by_difficulty",
    "exhaustion_vs_correctness",
    "export_free_form_queries",
    "mark_query_sample",
    "query_reformulation_counts",
    "reformulation_distribution",
    "search_trace_stats",
    "search_trace_table",
    "stop_reason_distribution",
    "trajectory_flow_counts",
]