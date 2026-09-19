"""
output_layer — shared assembly + fusion stage, consumed by P1, P2, and P3.

Each pipeline runs its own retrieval/extraction stages and hands off a
plain Dict[entity_name, Dict[attr_key, List[CandidateValue]]] (see each
pipeline's `candidates_by_entity()` adapter) to assemble(), which runs
fusion internally and produces one AssembledTable ready for a run trace.

    from output_layer import assemble
    from pipelines.p2_record_oriented import run_pipeline2_record_oriented, candidates_by_entity

    records = run_pipeline2_record_oriented(spec, retriever)
    table = assemble(spec, candidates_by_entity(records), pipeline="p2_record_oriented")

    # Quick values-only view (no LLM call provenance required):
    from output_layer import to_dataframe
    to_dataframe(table, use_display_names=True)

    # Full run artifact -- split across output files: `<stem>.json` (lean
    # trace), `<stem>.calls.json` (llm_calls w/ prompts), `<stem>.retrieval.json`
    # (full retrieval, source content kept), `<stem>.turns.json` (P3 only),
    # and `<stem>.csv` (values only). See output_layer/io.py for the split.
    # `calls` comes from the pipeline's own build_stage_calls() adapter (e.g.
    # pipelines.p2_record_oriented.build_stage_calls(records)), built on
    # the shared core.models.StageCall type:
    from output_layer import build_run_trace, write_run_trace
    trace = build_run_trace(run_info=..., spec=spec, assembled_table=table,
                             calls=my_stage_calls, retrieval=my_retrieval_dump)
    write_run_trace(trace, table, output_dir="output/", stem="cities_p2_run1")
"""

from .assembler import assemble, to_value_table, CandidatesByEntity
from .caster import cast_value, canonicalize_candidates
from .fusion import (
    FusionRunner,
    resolver_name_for,
    NULL_REASON_NOT_IN_SOURCES,
    NULL_REASON_NO_CONSENSUS,
)
from .models import (
    AssembledCell,
    AssembledRow,
    AssembledTable,
    CandidateValue,
    FusedCell,
    MatchStatus,
)
from .trace import (
    RunTrace,
    CellReport,
    build_call_index,
    build_cells,
    build_run_trace,
)
from .io import write_run_trace, to_dataframe

# KNOWN_RESOLVERS lives in core.models (single source of truth, shared
# with input_layer.validators.validate_schema) -- re-exported here for
# convenience so `from output_layer import KNOWN_RESOLVERS` still works.
from core.models import KNOWN_RESOLVERS


__all__ = [
    # Assembly
    "assemble",
    "to_value_table",
    "CandidatesByEntity",
    # Casting
    "cast_value",
    "canonicalize_candidates",
    # Fusion
    "FusionRunner",
    "KNOWN_RESOLVERS",
    "resolver_name_for",
    "NULL_REASON_NOT_IN_SOURCES",
    "NULL_REASON_NO_CONSENSUS",
    # Models
    "AssembledCell",
    "AssembledRow",
    "AssembledTable",
    "CandidateValue",
    "FusedCell",
    "MatchStatus",
    # Run trace
    "RunTrace", "CellReport", "build_call_index", "build_cells", "build_run_trace",
    "write_run_trace", "to_dataframe",
]