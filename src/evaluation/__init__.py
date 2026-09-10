"""
src/evaluation -- Evaluation Framework (Web-to-Table thesis).

Section 6.1 (Evaluation Methodology) lives in `reader.py` / `schemas.py`:
a decoupled reader for the trace artifacts written by output_layer.io.
It has no import dependency on core/, input_layer/, output_layer/, or
pipelines/ -- it reads their JSON output as data, on purpose, so this
package can evaluate runs produced by any version of that code without
being coupled to it.

Later sections (6.2 metrics, 6.3 error analysis, 6.4 P3 search-trace
analysis) will live in sibling modules that build on RunArtifact / iter_cells.
"""

from .agent_trace import (
    P3_PIPELINE,
    EntitySearchTrace,
    ExhaustionBreakdown,
    all_trajectories,
    attribute_final_tags,
    entity_level_summary,
    entity_search_trace,
    entity_trajectory,
    exhaustion_breakdown,
    sample_free_form_queries,
    search_trace_stats,
    stop_reason_distribution,
)
from .case_review import sample_disagreement_cases
from .value_comparison import export_value_comparison
from .dataset import (
    AttributeSpec,
    DatasetGroundTruth,
    DatasetSchema,
    GroundTruthEntity,
    load_dataset_schema,
    load_ground_truth,
    normalize_key,
)
from .matching import MatchConfig, values_match
from .failure_patterns import (
    GOOD_REPUTATION_THRESHOLD,
    RAGAS_DIMENSION,
    FailingCell,
    add_ragas_column,
    difficulty_reliability_crosstab,
    failing_cells,
    groundedness_rate,
    is_grounded,
    stratified_failure_distribution,
)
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
    is_prefilled,
    non_prefilled_cells,
    null_breakdown,
    output_density,
    schema_validity,
)
from .stage_attribution import (
    STAGES,
    StageAttributionResult,
    attribute_failure,
    compute_stage_attribution,
    stage_attribution_table,
)
from .reader import (
    RunArtifact,
    TraceLoadError,
    discover_run_stems,
    iter_cells,
    load_run,
    load_runs,
)
from .schemas import (
    AgentTurn,
    AttrTag,
    CandidateValue,
    CellReport,
    LeanRunTrace,
    RetrievalCallMeta,
    RunInfo,
    SourceMeta,
    StageCall,
)

__all__ = [
    # reader (6.1)
    "RunArtifact",
    "TraceLoadError",
    "discover_run_stems",
    "iter_cells",
    "load_run",
    "load_runs",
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
    "AttributeSpec",
    "DatasetGroundTruth",
    "DatasetSchema",
    "GroundTruthEntity",
    "load_dataset_schema",
    "load_ground_truth",
    "normalize_key",
    # matching (6.2)
    "MatchConfig",
    "values_match",
    # metrics (6.2)
    "EfficiencyMetrics",
    "NullBreakdown",
    "RunMetrics",
    "cell_accuracy",
    "compute_metrics",
    "density_gain",
    "efficiency_metrics",
    "fully_correct_rate",
    "fusion_ratio",
    "null_breakdown",
    "output_density",
    "schema_validity",
    "attr_type_for",
    "fusion_resolver_for",
    "gt_value_for",
    "is_prefilled",
    "non_prefilled_cells",
    # stage attribution (6.3.1)
    "STAGES",
    "StageAttributionResult",
    "attribute_failure",
    "compute_stage_attribution",
    "stage_attribution_table",
    # agent trace (6.4, P3 only)
    "P3_PIPELINE",
    "EntitySearchTrace",
    "ExhaustionBreakdown",
    "all_trajectories",
    "attribute_final_tags",
    "entity_level_summary",
    "entity_search_trace",
    "entity_trajectory",
    "exhaustion_breakdown",
    "sample_free_form_queries",
    "search_trace_stats",
    "stop_reason_distribution",
    # failure patterns (6.3.2)
    "GOOD_REPUTATION_THRESHOLD",
    "RAGAS_DIMENSION",
    "FailingCell",
    "add_ragas_column",
    "difficulty_reliability_crosstab",
    "failing_cells",
    "groundedness_rate",
    "is_grounded",
    "stratified_failure_distribution",
    # case review (6.3.3)
    "sample_disagreement_cases",
    # value comparison
    "export_value_comparison",
]
