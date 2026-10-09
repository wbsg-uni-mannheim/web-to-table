"""
src/evaluation -- Evaluation Framework (Web-to-Table thesis).

Section 6.1 (Evaluation Methodology) lives in `reader.py` / `schemas.py`:
a decoupled reader for the trace artifacts written by output_layer.io.
Only `LeanRunTrace` is redefined locally (no upstream equivalent, since
<stem>.json is a partial RunTrace); every other trace-shape type
(RunInfo, CandidateValue, CellReport, StageCall, SourceMeta,
RetrievalCallMeta, AgentTurn, AttrTag) is imported directly from
core.models / output_layer.trace rather than mirrored here.

`is_prefilled` / `non_prefilled_cells` also live in reader.py: they only
need a CellReport/RunArtifact, no GT/schema, so 6.1's iter_cells() and
6.2's metrics share one definition instead of two.

Sections 6.3.2 (Failure Pattern Analysis) and 6.3.3 (Representative Case
Analysis) share one module, case_analysis.py: both need the same per-cell
correctness/failure-kind verdict, computed once there so a case surfaced
in 6.3.3 always carries the same stage/failure_kind label 6.3.2's table
gives that same cell.

Later sections (6.2 metrics, 6.3 error analysis, 6.4 P3 search-trace
analysis) build on RunArtifact / iter_cells from reader.py.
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
    # reader (6.1)
    "RunArtifact",
    "TraceLoadError",
    "discover_run_stems",
    "iter_cells",
    "load_run",
    "load_runs",
    "is_prefilled",
    "non_prefilled_cells",
    # trace-shape types (re-exported for convenience; owned by core.models /
    # output_layer.trace, not redefined here -- see module docstring)
    "AgentTurn",
    "AttrTag",
    "CandidateValue",
    "CellReport",
    "LeanRunTrace",
    "RetrievalCallMeta",
    "RunInfo",
    "SourceMeta",
    "StageCall",
    # dataset schema / ground truth (6.2 inputs)
    "DatasetGroundTruth",
    "DatasetSchema",
    "GroundTruthEntity",
    "load_dataset_schema",
    "load_ground_truth",
    # matching (6.2)
    "MatchConfig",
    "format_valid",
    "values_match",
    # metrics (6.2)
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
    # stage attribution (6.3.1)
    "STAGES",
    "StageAttributionResult",
    "attribute_failure",
    "compute_stage_attribution",
    "stage_attribution_table",
    "stratified_stage_attribution",
    "entity_matching_stats",
    # case analysis (6.3.2 failure patterns + 6.3.3 representative cases)
    "GOOD_REPUTATION_THRESHOLD",
    "export_candidates",
    "export_cell_comparisons",
    "failing_rows",
    "mark_case_flags",
    "rows_to_review",
    # agent trace (6.4, P3 only)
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