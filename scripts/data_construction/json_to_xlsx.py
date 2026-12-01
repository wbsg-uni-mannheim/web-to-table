"""
Convert a dataset JSON file into an Excel sheet for reading by hand.

Accepts a ground-truth file ({entity_name: {...}}), a table file
({"entities": [{"name", "values"}]}) or a list of records. Nested objects
are flattened to dotted columns, lists are kept as JSON text.

Reads data/<dataset>/<input_file> (default ground_truth.json) and writes
data/<dataset>/<input stem>.xlsx unless --output is given. Paths are
resolved from the repository root, so the script runs from any folder.

Usage:
    python scripts/data_construction/json_to_xlsx.py city
    python scripts/data_construction/json_to_xlsx.py city input/partially_filled.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from openpyxl import Workbook
from openpyxl.utils import get_column_letter


# Repository root (this file is scripts/data_construction/json_to_xlsx.py).
ROOT = Path(__file__).resolve().parents[2]


def flatten(value: Any, prefix: str = "") -> dict[str, Any]:
    """Flatten nested objects; keep arrays and scalar values as JSON text."""
    if isinstance(value, dict):
        result: dict[str, Any] = {}

        for key, item in value.items():
            name = f"{prefix}.{key}" if prefix else str(key)
            result.update(flatten(item, name))

        return result or {prefix: ""}

    if isinstance(value, list):
        return {
            prefix: json.dumps(
                value,
                ensure_ascii=False,
            )
        }

    return {prefix: value}


def load_records(data: Any) -> tuple[list[tuple[str, Any]], str | None]:
    """
    Normalize supported JSON formats into:

        [(entity_name, record), ...]

    Returns:
        records
        optional table title
    """

    # ---------------------------------------------------------
    # Partially filled table format:
    #
    # {
    #   "table_title": "city",
    #   "entity_type": "city",
    #   "entities": [
    #       {
    #           "name": "Paris",
    #           "values": {...}
    #       }
    #   ]
    # }
    # ---------------------------------------------------------
    if isinstance(data, dict) and isinstance(data.get("entities"), list):
        records = []

        for entity in data["entities"]:
            if not isinstance(entity, dict):
                raise ValueError(
                    "Each item in 'entities' must be an object."
                )

            entity_name = entity.get("name", "")
            values = entity.get("values", {})

            if not isinstance(values, dict):
                raise ValueError(
                    f"'values' for entity '{entity_name}' must be an object."
                )

            records.append((str(entity_name), values))

        return records, data.get("table_title")

    # ---------------------------------------------------------
    # List format:
    #
    # [
    #   {"name": "Paris", ...},
    #   {"name": "London", ...}
    # ]
    # ---------------------------------------------------------
    if isinstance(data, list):
        records = []

        for record in data:
            if isinstance(record, dict):
                entity_name = record.get("entity_name") or record.get("name", "")
            else:
                entity_name = ""

            records.append((str(entity_name), record))

        return records, None

    # ---------------------------------------------------------
    # Ground truth format:
    #
    # {
    #   "Paris": {
    #       "coverage": "head",
    #       "country": "France",
    #       ...
    #   },
    #   "London": {
    #       ...
    #   }
    # }
    # ---------------------------------------------------------
    if isinstance(data, dict):
        records = []

        for entity_name, record in data.items():
            records.append((str(entity_name), record))

        return records, None

    # ---------------------------------------------------------
    # Scalar / unexpected format
    # ---------------------------------------------------------
    return [("", data)], None


def convert_to_xlsx(
    input_path: Path,
    output_path: Path,
    dataset: str,
) -> None:
    """Write the JSON file as one sheet: one row per entity, entity_name
    first, then the flattened fields in order of first appearance. The
    sheet is named after the table title, else the dataset."""
    with input_path.open("r", encoding="utf-8") as source:
        data = json.load(source)

    records, table_title = load_records(data)

    rows: list[dict[str, Any]] = []

    for entity_name, record in records:
        if isinstance(record, dict):
            row = flatten(record)
        else:
            row = {"value": record}

        row["entity_name"] = entity_name
        rows.append(row)

    # Preserve the order in which columns first appear.
    columns = ["entity_name"]

    for row in rows:
        for column in row:
            if column != "entity_name" and column not in columns:
                columns.append(column)

    workbook = Workbook()
    worksheet = workbook.active

    worksheet.title = (table_title or dataset)[:31]

    # Header
    worksheet.append(columns)

    # Data
    for row in rows:
        worksheet.append(
            [
                row.get(column, "")
                for column in columns
            ]
        )

    # Usability
    worksheet.freeze_panes = "A2"
    worksheet.auto_filter.ref = worksheet.dimensions

    # Column widths
    for index, column in enumerate(columns, start=1):
        values = [
            str(
                worksheet.cell(row=row_number, column=index).value
                or ""
            )
            for row_number in range(1, worksheet.max_row + 1)
        ]

        width = max(
            map(len, values),
            default=10,
        ) + 2

        worksheet.column_dimensions[
            get_column_letter(index)
        ].width = min(width, 60)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    workbook.save(output_path)

    print(f"Wrote {len(rows)} row(s) to {output_path}")


def main() -> None:
    """Parse the arguments and convert data/<dataset>/<input_file>."""
    parser = argparse.ArgumentParser(
        description="Convert JSON to an Excel table."
    )

    parser.add_argument(
        "dataset",
        nargs="?",
        default="city",
        help="Dataset under data/ (city, athlete, or product).",
    )

    parser.add_argument(
        "input_file",
        nargs="?",
        default="ground_truth.json",
        help=(
            "JSON file name. For partially filled tables, use "
            "input/partially_filled.json."
        ),
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional output XLSX path.",
    )

    args = parser.parse_args()

    input_path = ROOT / "data" / args.dataset / args.input_file

    if args.output is not None:
        output_path = args.output
    else:
        output_path = (
            ROOT
            / "data"
            / args.dataset
            / f"{Path(args.input_file).stem}.xlsx"
        )

    if not input_path.exists():
        raise FileNotFoundError(
            f"Input file does not exist:\n{input_path}"
        )

    convert_to_xlsx(
        input_path=input_path,
        output_path=output_path,
        dataset=args.dataset,
    )


if __name__ == "__main__":
    main()