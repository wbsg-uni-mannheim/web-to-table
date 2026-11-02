"""
Writes a run's trace and table to disk. The only module of the Output
Layer that touches the file system.

Files per run, all named after the stem:

    <stem>.json            run_info, run_summary, input_layer, cells
    <stem>.calls.json      llm_calls, with full prompts
    <stem>.retrieval.json  retrieval records, with full source content
    <stem>.turns.json      agent_turns (P3 only, not written when empty)
    <stem>.csv             values only, display names as columns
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
    """Return the table's values as a DataFrame, entities as rows (index
    "entity") and attributes as columns.

    Args:
        table: The assembled table.
        use_display_names: If True, columns are attribute names (e.g.
            "Population (millions)") instead of keys
            (e.g. "population_millions").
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
    """Write the run files (see module docstring) into output_dir, creating
    it if needed. Existing files with the same stem are overwritten.

    Returns:
        {label: path} for the files written: "json", "calls", "retrieval",
        "csv" and, for P3, "turns".
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    trace_dict = trace.model_dump()

    # -- <stem>.json: the main evaluation file --
    lean = {
        "run_info":    trace_dict["run_info"],
        "run_summary": trace_dict["run_summary"],
        "input_layer": trace_dict["input_layer"],
        "cells":       trace_dict["cells"],
    }
    json_path = output_dir / f"{stem}.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(lean, f, indent=2, ensure_ascii=False, default=str)

    # -- <stem>.calls.json: all model calls, prompts included --
    calls_path = output_dir / f"{stem}.calls.json"
    with open(calls_path, "w", encoding="utf-8") as f:
        json.dump(trace_dict["llm_calls"], f, indent=2, ensure_ascii=False, default=str)

    # -- <stem>.retrieval.json: all searches, source content included --
    retrieval_path = output_dir / f"{stem}.retrieval.json"
    with open(retrieval_path, "w", encoding="utf-8") as f:
        json.dump(trace_dict["retrieval"], f, indent=2, ensure_ascii=False, default=str)

    paths = {"json": json_path, "calls": calls_path, "retrieval": retrieval_path}

    # -- <stem>.turns.json: P3 only --
    if trace_dict.get("agent_turns"):
        turns_path = output_dir / f"{stem}.turns.json"
        with open(turns_path, "w", encoding="utf-8") as f:
            json.dump(trace_dict["agent_turns"], f, indent=2, ensure_ascii=False, default=str)
        paths["turns"] = turns_path

    csv_path = output_dir / f"{stem}.csv"
    to_dataframe(assembled_table, use_display_names=True).to_csv(csv_path)
    paths["csv"] = csv_path

    return paths