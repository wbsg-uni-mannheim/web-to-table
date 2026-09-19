"""
schema.py
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, ConfigDict

from core.models import RunInfo
from output_layer.trace import CellReport

class LeanRunTrace(BaseModel):
    run_info: RunInfo
    run_summary: Dict[str, Any] = {}
    input_layer: Dict[str, Any] = {}
    cells: Dict[str, CellReport] = {}