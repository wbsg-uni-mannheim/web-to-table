"""
output_layer — shared assembly + fusion stage, consumed by P1, P2, and P3.

Each pipeline runs its own retrieval/extraction stages and hands off a
plain Dict[entity_name, Dict[attr_key, List[CandidateValue]]] (see each
pipeline's `candidates_by_entity()` adapter) to assemble(), which runs
fusion internally and produces one AssembledTable ready for serialization.

    from output_layer import assemble
    from pipelines.p2_record_oriented import run_pipeline2_record_oriented, candidates_by_entity

    records = run_pipeline2_record_oriented(spec, retriever)
    table = assemble(spec, candidates_by_entity(records), pipeline="p2_record_oriented")

    from output_layer import to_json, to_csv, to_provenance_json
    to_json(table, "output/cities.json")
"""

from .assembler import assemble, to_value_table, CandidatesByEntity
from .caster import cast_value
from .fusion import (
    FusionRunner,
    DEFAULT_CONFIDENCE_THRESHOLD,
    NULL_REASON_NOT_IN_SOURCES,
    NULL_REASON_LOW_CONFIDENCE,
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
from .serializers import (
    to_csv,
    to_dataframe,
    to_json,
    to_provenance_json,
    to_value_dict,
    write_all,
)

# resolver_name_for/TYPE_DEFAULT_RESOLVER live in shared/ (fusion.py's own
# dependency), re-exported here too since callers configuring fusion
# resolvers per-attribute will look for it alongside FusionRunner.
from core.resolver import resolver_name_for, TYPE_DEFAULT_RESOLVER

__all__ = [
    # Assembly
    "assemble",
    "to_value_table",
    "CandidatesByEntity",
    # Casting
    "cast_value",
    # Fusion
    "FusionRunner",
    "DEFAULT_CONFIDENCE_THRESHOLD",
    "NULL_REASON_NOT_IN_SOURCES",
    "NULL_REASON_LOW_CONFIDENCE",
    "NULL_REASON_NO_CONSENSUS",
    "resolver_name_for",
    "TYPE_DEFAULT_RESOLVER",
    # Models
    "AssembledCell",
    "AssembledRow",
    "AssembledTable",
    "CandidateValue",
    "FusedCell",
    "MatchStatus",
    # Serializers
    "to_csv",
    "to_dataframe",
    "to_json",
    "to_provenance_json",
    "to_value_dict",
    "write_all",
]