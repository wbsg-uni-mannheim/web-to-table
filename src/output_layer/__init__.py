"""
output_layer  —  Assemble, cast, fuse, and serialize pipeline outputs.

Public surface
--------------
assemble(spec, records, pipeline=...)   -> AssembledTable
run_pydi_fusion(pipeline_outputs, spec) -> pd.DataFrame

Serializers:
  to_value_dict(table)                  -> dict
  to_dataframe(table)                   -> pd.DataFrame
  to_json(table, path)                  -> Path
  to_csv(table, path)                   -> Path
  to_provenance_json(table, path)       -> Path
  write_all(table, output_dir, stem)    -> Dict[str, Path]
"""

from .assembler import assemble, records_to_table
from .pydi_fuser import run_pydi_fusion
from .serializers import (
    to_value_dict,
    to_dataframe,
    to_json,
    to_csv,
    to_provenance_json,
    write_all,
)
from .models import AssembledTable, AssembledRow, AssembledCell

__all__ = [
    # Assembly
    "assemble",
    "records_to_table",
    # PyDI fusion
    "run_pydi_fusion",
    # Serializers
    "to_value_dict",
    "to_dataframe",
    "to_json",
    "to_csv",
    "to_provenance_json",
    "write_all",
    # Models
    "AssembledTable",
    "AssembledRow",
    "AssembledCell",
]