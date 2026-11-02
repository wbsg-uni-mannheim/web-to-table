"""
Model of the main trace file <stem>.json.

<stem>.json holds only part of a RunTrace (the model calls, retrieval
records and agent turns are in sibling files), so it gets its own model.
All other trace types are imported from core.models and
output_layer.trace.
"""

from __future__ import annotations

from typing import Any, Dict
from pydantic import BaseModel

from core.models import RunInfo
from output_layer.trace import CellReport

class LeanRunTrace(BaseModel):
    """Content of <stem>.json: run_info, run_summary, input_layer and cells."""
    run_info: RunInfo
    run_summary: Dict[str, Any] = {}
    input_layer: Dict[str, Any] = {}
    cells: Dict[str, CellReport] = {}