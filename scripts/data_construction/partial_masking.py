"""
Build the partially filled-table input of a dataset by stratified random
masking of its ground truth.

Cells are stratified by entity coverage tier (head/mid/tail, from
ground_truth.json) and attribute difficulty (easy/medium/hard, from
schema.json). Within each of the nine strata, fill_rate of the cells are
kept and the rest are left open, so the prefill rate is the same across
tiers and difficulty levels. The seed is fixed for reproducibility.

The output follows the Input Layer's conventions:
- an omitted key is open, and the pipeline fills it,
- a key with null is a confirmed absence (a gold-null cell that was kept),
- a reference with alternatives is written as its first alternative,
- placeholder strings ("", "N/A", "unknown", "-") are never written.

Reads data/<dataset>/ground_truth.json and schema.json and writes
data/<dataset>/input/partially_filled.json. --data-dir is relative to the
working directory, so run from the repository root.

Usage:
    python scripts/data_construction/partial_masking.py --dataset athlete --fill-rate 0.5 --seed 42
"""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import defaultdict
from pathlib import Path
import sys
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = PROJECT_ROOT / "src"
sys.path.insert(0, str(SRC_DIR))

from input_layer.models import normalize_key

NON_ATTRIBUTE_FIELDS = {"coverage"}  # fields in ground_truth.json that are not cell values


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def load_ground_truth(path: Path) -> dict[str, dict[str, Any]]:
    """Load ground_truth.json as {entity_name: {attr_key: value, "coverage": tier}}."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_schema(path: Path) -> list[dict[str, Any]]:
    """Load the attribute list of schema.json ({"schema": [...]},
    {"attributes": [...]} or a bare list)."""
    with open(path, "r", encoding="utf-8") as f:
        schema = json.load(f)

    # Accept {"schema": [...]} or {"attributes": [...]}
    if isinstance(schema, dict):
        if "schema" in schema:
            schema = schema["schema"]
        elif "attributes" in schema:
            schema = schema["attributes"]

    if not isinstance(schema, list):
        raise ValueError(
            f"Expected schema to be a list, got {type(schema).__name__}"
        )

    return schema


def build_name_to_meta(schema):
    """Map each attribute key to {key, difficulty}. The key is the
    attribute's "key", else normalize_key(name), matching the keys of the
    ground truth.

    Raises:
        ValueError: If an attribute has no difficulty.
    """
    out = {}
    for attr in schema:
        key = attr.get("key") or normalize_key(attr["name"])
        difficulty = attr.get("difficulty")
        if difficulty is None:
            raise ValueError(f"schema.json attribute '{attr['name']}' is missing 'difficulty'")
        out[key] = {"key": key, "difficulty": difficulty}
    return out


def _canonical_value(value):
    """Return the first accepted alternative of a reference value (a list
    or an "a|b" string), or the value itself."""
    if isinstance(value, list):
        return value[0] if value else None
    if isinstance(value, str) and "|" in value:
        return value.split("|", 1)[0].strip()
    return value


# ---------------------------------------------------------------------------
# Stratified masking
# ---------------------------------------------------------------------------

def stratified_select_prefilled(
    ground_truth: dict[str, dict[str, Any]],
    name_to_meta: dict[str, dict[str, Any]],
    fill_rate: float = 0.5,
    seed: int = 42,
) -> tuple[set[tuple[str, str]], dict[tuple[str, str], int]]:
    """Choose the cells to keep, stratified by (coverage tier, difficulty).

    In each stratum, the cells are shuffled with the seed and
    round(n * fill_rate) are kept.

    Returns:
        (prefilled, strata_sizes): the (entity_name, attr_key) cells to keep,
        and the number of cells per stratum.

    Raises:
        ValueError: If an entity has no coverage, or an attribute is not in
            the schema.
    """
    rng = random.Random(seed)

    strata: dict[tuple[str, str], list[tuple[str, str]]] = defaultdict(list)
    for entity_name, row in ground_truth.items():
        tier = row.get("coverage")
        if tier is None:
            raise ValueError(f"Entity '{entity_name}' has no 'coverage' (tier) field")
        for attr_name in row:
            if attr_name in NON_ATTRIBUTE_FIELDS:
                continue
            if attr_name not in name_to_meta:
                raise ValueError(
                    f"Attribute '{attr_name}' on entity '{entity_name}' "
                    f"not found in schema.json"
                )
            difficulty = name_to_meta[attr_name]["difficulty"]
            strata[(tier, difficulty)].append((entity_name, attr_name))

    prefilled: set[tuple[str, str]] = set()
    strata_sizes: dict[tuple[str, str], int] = {}
    for stratum, cells in strata.items():
        cells = cells[:]
        rng.shuffle(cells)
        n_keep = round(len(cells) * fill_rate)
        prefilled.update(cells[:n_keep])
        strata_sizes[stratum] = len(cells)

    return prefilled, strata_sizes


# ---------------------------------------------------------------------------
# Partially filled table assembly
# ---------------------------------------------------------------------------

def build_partial_input(
    ground_truth: dict[str, dict[str, Any]],
    name_to_meta: dict[str, dict[str, Any]],
    prefilled: set[tuple[str, str]],
    table_title: str,
    entity_type: str,
) -> dict[str, Any]:
    """Build the partially filled table file. Kept cells are written with
    their first accepted alternative, gold-null cells as null. Masked cells
    are omitted."""
    entities = []
    for entity_name, row in ground_truth.items():
        values = {}
        for attr_name, value in row.items():
            if attr_name in NON_ATTRIBUTE_FIELDS:
                continue
            if (entity_name, attr_name) in prefilled:
                attr_key = name_to_meta[attr_name]["key"]
                values[attr_key] = _canonical_value(value)  # value may legitimately be None
        entities.append({"name": entity_name, "values": values})

    return {
        "table_title": table_title,
        "entity_type": entity_type,
        "entities": entities,
    }


# ---------------------------------------------------------------------------
# Reporting / sanity check
# ---------------------------------------------------------------------------

def report_density(
    prefilled: set[tuple[str, str]],
    strata_sizes: dict[tuple[str, str], int],
    ground_truth: dict[str, dict[str, Any]],
    name_to_meta: dict[str, dict[str, Any]],
) -> None:
    """Print the kept share per stratum and overall, as a check."""
    counts: dict[tuple[str, str], int] = defaultdict(int)
    for entity_name, attr_name in prefilled:
        tier = ground_truth[entity_name]["coverage"]
        difficulty = name_to_meta[attr_name]["difficulty"]
        counts[(tier, difficulty)] += 1

    print(f"{'tier':<6} {'difficulty':<10} {'kept':>5} / {'total':>5}   achieved")
    total_kept, total_cells = 0, 0
    for stratum in sorted(strata_sizes):
        tier, difficulty = stratum
        kept = counts.get(stratum, 0)
        total = strata_sizes[stratum]
        total_kept += kept
        total_cells += total
        print(f"{tier:<6} {difficulty:<10} {kept:>5} / {total:>5}   {kept/total:.1%}")
    print(f"\nOverall: {total_kept} / {total_cells} = {total_kept/total_cells:.1%}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    """Build data/<dataset>/input/partially_filled.json and print the check."""
    parser = argparse.ArgumentParser(description="Build the partially filled-table input from the ground truth.")
    parser.add_argument("--dataset", required=True, choices=["city", "product", "athlete"])
    parser.add_argument("--data-dir", default="data", type=Path)
    parser.add_argument("--fill-rate", default=0.5, type=float)
    parser.add_argument("--seed", default=42, type=int)
    args = parser.parse_args()

    dataset_dir = args.data_dir / args.dataset
    gt_path = dataset_dir / "ground_truth.json"
    schema_path = dataset_dir / "schema.json"
    out_path = dataset_dir / "input" / "partially_filled.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    ground_truth = load_ground_truth(gt_path)
    schema = load_schema(schema_path)
    name_to_meta = build_name_to_meta(schema)

    prefilled, strata_sizes = stratified_select_prefilled(
        ground_truth, name_to_meta, fill_rate=args.fill_rate, seed=args.seed
    )

    partial_input = build_partial_input(
        ground_truth, name_to_meta, prefilled,
        table_title=args.dataset, entity_type=args.dataset,
    )

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(partial_input, f, indent=2, ensure_ascii=False)

    print(f"Wrote {out_path}\n")
    report_density(prefilled, strata_sizes, ground_truth, name_to_meta)


if __name__ == "__main__":
    main()