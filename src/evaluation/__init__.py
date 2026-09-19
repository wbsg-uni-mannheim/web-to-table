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
from output_layer.trace import CellReport

from .agent_trace import (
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
    exhaustion_vs_correctness,
    export_free_form_queries,
    mark_query_sample,
    query_reformulation_counts,
    reformulation_distribution,
    search_trace_stats,
    stop_reason_distribution,
    trajectory_flow_counts,
)
from .case_review import sample_disagreement_cases
from .dataset import (
    DatasetGroundTruth,
    DatasetSchema,
    GroundTruthEntity,
    load_dataset_schema,
    load_ground_truth,
    normalize_key,
)
from .failure_patterns import (
    GOOD_REPUTATION_THRESHOLD,
    FailingCell,
    difficulty_reliability_crosstab,
    failing_cells,
    stratified_failure_distribution,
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
)
from .value_comparison import export_candidates, export_value_comparison, rows_to_review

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
    "normalize_key",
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
    # stage attribution (6.3.1)
    "STAGES",
    "StageAttributionResult",
    "attribute_failure",
    "compute_stage_attribution",
    "stage_attribution_table",
    # failure patterns (6.3.2)
    "GOOD_REPUTATION_THRESHOLD",
    "FailingCell",
    "difficulty_reliability_crosstab",
    "failing_cells",
    "stratified_failure_distribution",
    # case review (6.3.3)
    "sample_disagreement_cases",
    # value comparison (6.3.3)
    "export_candidates",
    "export_value_comparison",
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
    "exhaustion_vs_correctness",
    "export_free_form_queries",
    "mark_query_sample",
    "query_reformulation_counts",
    "reformulation_distribution",
    "search_trace_stats",
    "stop_reason_distribution",
    "trajectory_flow_counts",
]