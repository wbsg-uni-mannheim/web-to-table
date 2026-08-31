"""
output_layer/io.py

The only place in output_layer that touches disk. Writes exactly two
files per run: `<stem>.json` (the canonical RunTrace) and `<stem>.csv`
(thin, values-only, for a human glance).

Kept separate from trace.py so trace construction stays unit-testable
without a filesystem, and so the evaluation framework can call
build_run_trace() directly (e.g. in-memory, across many runs) without
pulling in path/writing concerns.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict

import pandas as pd

from .models import AssembledTable
from .trace import RunTrace


def to_dataframe(
    table: AssembledTable,
    *,
    use_display_names: bool = False,
) -> pd.DataFrame:
    """
    Return a pandas DataFrame with entities as rows and attributes as
    columns, values only.

    Parameters
    ----------
    use_display_names:
        If True, use attribute display names (e.g. "Population (millions)")
        as column headers instead of keys (e.g. "population_millions").
    """
    rows = []
    for row in table.rows:
        record = {"entity": row.entity_name}
        for key in table.attribute_keys:
            col = table.attribute_names.get(key, key) if use_display_names else key
            cell = row.cells.get(key)
            record[col] = cell.value if cell else None
        rows.append(record)

    return pd.DataFrame(rows).set_index("entity")


def write_run_trace(
    trace: RunTrace,
    assembled_table: AssembledTable,
    *,
    output_dir: Path,
    stem: str,
) -> Dict[str, Path]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    trace_dict = trace.model_dump()
    for calls in trace_dict.get("retrieval", {}).values():
        for call in calls:
            for source in call.get("sources", []):
                source["content"] = None

    json_path = output_dir / f"{stem}.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(trace_dict, f, indent=2, ensure_ascii=False, default=str)

    csv_path = output_dir / f"{stem}.csv"
    to_dataframe(assembled_table, use_display_names=True).to_csv(csv_path)

    return {"json": json_path, "csv": csv_path}