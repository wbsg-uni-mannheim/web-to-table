"""
output_layer/io.py

The only place in output_layer that touches disk. Writes, per run:
  - `<stem>.json`         lean trace: run_info, run_summary, input_layer, cells
  - `<stem>.calls.json`   llm_calls, full prompts included
  - `<stem>.retrieval.json`  retrieval metadata, source content NOT stripped
  - `<stem>.turns.json`   agent_turns — P3 only, omitted entirely for P1/P2
  - `<stem>.csv`          thin, values-only, for a human glance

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

    # -- <stem>.json: lean, primary eval file --
    lean = {
        "run_info":    trace_dict["run_info"],
        "run_summary": trace_dict["run_summary"],
        "input_layer": trace_dict["input_layer"],
        "cells":       trace_dict["cells"],
    }
    json_path = output_dir / f"{stem}.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(lean, f, indent=2, ensure_ascii=False, default=str)

    # -- <stem>.calls.json: full llm_calls, prompts included --
    calls_path = output_dir / f"{stem}.calls.json"
    with open(calls_path, "w", encoding="utf-8") as f:
        json.dump(trace_dict["llm_calls"], f, indent=2, ensure_ascii=False, default=str)

    # -- <stem>.retrieval.json: full retrieval, content NOT stripped --
    retrieval_path = output_dir / f"{stem}.retrieval.json"
    with open(retrieval_path, "w", encoding="utf-8") as f:
        json.dump(trace_dict["retrieval"], f, indent=2, ensure_ascii=False, default=str)

    paths = {"json": json_path, "calls": calls_path, "retrieval": retrieval_path}

    # -- <stem>.turns.json: P3 only, skip file entirely for P1/P2 --
    if trace_dict.get("agent_turns"):
        turns_path = output_dir / f"{stem}.turns.json"
        with open(turns_path, "w", encoding="utf-8") as f:
            json.dump(trace_dict["agent_turns"], f, indent=2, ensure_ascii=False, default=str)
        paths["turns"] = turns_path

    csv_path = output_dir / f"{stem}.csv"
    to_dataframe(assembled_table, use_display_names=True).to_csv(csv_path)
    paths["csv"] = csv_path

    return paths