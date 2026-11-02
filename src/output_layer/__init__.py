"""
Output Layer: fuses the candidates of each cell, casts and assembles the
values, and builds and writes the run trace.

Every pipeline hands over {entity_name: {attr_key: [CandidateValue]}} via
its candidates_by_entity() adapter, so every attribute is resolved by the
same policy regardless of the pipeline. No module here imports pipeline
code.

    table = assemble(spec, candidates_by_entity(records), pipeline="p2_record_oriented")
    trace = build_run_trace(run_info=..., spec=spec, assembled_table=table,
                            calls=build_stage_calls(records),
                            retrieval=build_retrieval_meta(records),
                            candidates_by_entity=candidates_by_entity(records))
    write_run_trace(trace, table, output_dir=..., stem=...)

Modules:
    fusion.py     resolvers, tiebreak and the PyDI fusion engine
    caster.py     structural type casting
    assembler.py  prefilled values + fused values -> AssembledTable
    trace.py      RunTrace and per-cell CellReports (no disk access)
    io.py         writes the trace files and the CSV
"""

from .assembler import assemble, to_value_table, CandidatesByEntity
from .caster import cast_value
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

# Defined in core.models (also used by the Input Layer validators),
# re-exported for convenience.
from core.models import KNOWN_RESOLVERS


__all__ = [
    # Assembly
    "assemble",
    "to_value_table",
    "CandidatesByEntity",
    # Casting
    "cast_value",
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