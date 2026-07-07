"""
serializers.py

Output Layer serializers.

Five formats, all derived from an AssembledTable:

  to_value_dict(table)        -> Dict[entity_name, Dict[attr_key, value]]
  to_dataframe(table)         -> pd.DataFrame  (entities × attributes, values only)
  to_json(table, path)        -> writes clean value table as JSON
  to_csv(table, path)         -> writes clean value table as CSV
  to_provenance_json(table, path) -> writes full per-cell provenance as JSON

The "clean" formats (dict, DataFrame, JSON, CSV) contain only final values —
ready for the evaluation framework's accuracy comparison against ground truth.

The provenance format includes confidence, rationale, source URL, fusion
method, null_reason, and cast_error for every cell — useful for qualitative
error analysis.

All path arguments accept str or pathlib.Path.
"""

from __future__ import annotations

import csv
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import pandas as pd

from .models import AssembledTable

logger = logging.getLogger(__name__)

PathLike = Union[str, Path]


# ---------------------------------------------------------------------------
# 1. Value dict
# ---------------------------------------------------------------------------

def to_value_dict(
    table: AssembledTable,
) -> Dict[str, Dict[str, Any]]:
    """
    Return {entity_name: {attr_key: value}} — the minimal evaluation format.

    Values are cast Python types (float for numerical, str for categorical, etc.)
    or None for null cells.
    """
    return {row.entity_name: row.to_value_dict() for row in table.rows}


# ---------------------------------------------------------------------------
# 2. pandas DataFrame
# ---------------------------------------------------------------------------

def to_dataframe(
    table: AssembledTable,
    *,
    use_display_names: bool = False,
) -> pd.DataFrame:
    """
    Return a pandas DataFrame with entities as rows and attributes as columns.

    Parameters
    ----------
    use_display_names:
        If True, use attribute display names (e.g. "Population (millions)")
        as column headers instead of keys (e.g. "population_millions").
        Keys are the default since they're safer for downstream code.
    """
    rows = []
    for row in table.rows:
        record: Dict[str, Any] = {"entity": row.entity_name}
        for key in table.attribute_keys:
            col = (
                table.attribute_names.get(key, key)
                if use_display_names
                else key
            )
            cell = row.cells.get(key)
            record[col] = cell.value if cell else None
        rows.append(record)

    df = pd.DataFrame(rows).set_index("entity")
    return df


# ---------------------------------------------------------------------------
# 3. JSON (clean values)
# ---------------------------------------------------------------------------

def to_json(
    table: AssembledTable,
    path: PathLike,
    *,
    indent: int = 2,
) -> Path:
    """
    Write the clean value table to a JSON file.

    Format:
    {
      "table_title":  "...",
      "entity_type":  "...",
      "pipeline":     "...",
      "fill_rate":    0.92,
      "attributes":   ["population_millions", "mayor", ...],
      "attribute_names": {"population_millions": "Population (millions)", ...},
      "rows": {
        "Berlin": {"population_millions": 3.685, "mayor": "Kai Wegner", ...},
        ...
      }
    }
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "table_title":      table.table_title,
        "entity_type":      table.entity_type,
        "pipeline":         table.pipeline,
        "fill_rate":        round(table.fill_rate(), 4),
        "attributes":       table.attribute_keys,
        "attribute_names":  table.attribute_names,
        "rows":             to_value_dict(table),
    }

    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=indent, ensure_ascii=False, default=str)

    logger.info("JSON table written → %s", path)
    return path


# ---------------------------------------------------------------------------
# 4. CSV (clean values)
# ---------------------------------------------------------------------------

def to_csv(
    table: AssembledTable,
    path: PathLike,
    *,
    use_display_names: bool = True,
) -> Path:
    """
    Write the clean value table to a CSV file.

    Columns: entity_name, then one column per attribute.
    Header uses display names by default (more readable in spreadsheets).
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    if use_display_names:
        headers = ["entity_name"] + [
            table.attribute_names.get(k, k) for k in table.attribute_keys
        ]
    else:
        headers = ["entity_name"] + table.attribute_keys

    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(headers)
        for row in table.rows:
            values = [row.entity_name] + [
                row.cells[k].value if k in row.cells else None
                for k in table.attribute_keys
            ]
            writer.writerow(values)

    logger.info("CSV table written → %s", path)
    return path


# ---------------------------------------------------------------------------
# 5. Provenance JSON (full per-cell detail)
# ---------------------------------------------------------------------------

def to_provenance_json(
    table: AssembledTable,
    path: PathLike,
    *,
    indent: int = 2,
) -> Path:
    """
    Write full per-cell provenance to a JSON file.

    Format:
    {
      "table_title": "...",
      "pipeline":    "...",
      "fill_rate":   0.92,
      "rows": {
        "Berlin": {
          "population_millions": {
            "value":          3.685,
            "raw_value":      3.685,
            "source":         "p2_record_oriented",
            "confidence":     0.9,
            "fusion_method":  "recency_precision",
            "rationale":      "Source 1 is most recent (2026 census).",
            "winning_url":    "https://...",
            "null_reason":    null,
            "cast_error":     null
          },
          ...
        },
        ...
      }
    }
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "table_title":     table.table_title,
        "entity_type":     table.entity_type,
        "pipeline":        table.pipeline,
        "fill_rate":       round(table.fill_rate(), 4),
        "attributes":      table.attribute_keys,
        "attribute_names": table.attribute_names,
        "rows": {
            row.entity_name: row.to_provenance_dict()
            for row in table.rows
        },
    }

    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=indent, ensure_ascii=False, default=str)

    logger.info("Provenance JSON written → %s", path)
    return path


# ---------------------------------------------------------------------------
# Convenience: write all formats at once
# ---------------------------------------------------------------------------

def write_all(
    table: AssembledTable,
    output_dir: PathLike,
    stem: str,
) -> Dict[str, Path]:
    """
    Write all four file formats to output_dir with filename stem.

    Returns a dict of format -> path for logging.

    Example:
        write_all(table, "data/output", "cities_p2_run1")
        # writes:
        #   data/output/cities_p2_run1_table.json
        #   data/output/cities_p2_run1_table.csv
        #   data/output/cities_p2_run1_provenance.json
    """
    output_dir = Path(output_dir)
    paths = {
        "json":       to_json(table, output_dir / f"{stem}_table.json"),
        "csv":        to_csv(table, output_dir / f"{stem}_table.csv"),
        "provenance": to_provenance_json(table, output_dir / f"{stem}_provenance.json"),
    }
    logger.info(
        "write_all complete | dir=%s | stem=%r | files=%s",
        output_dir, stem, list(paths.keys()),
    )
    return paths
