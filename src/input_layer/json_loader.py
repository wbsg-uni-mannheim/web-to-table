"""
Native JSON input format for the Input Layer.

The JSON format is the recommended format for any caller that needs
full attribute metadata (type, unit, description) in a single
self-contained file or string.

Two supported JSON shapes, auto-detected:

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Type I Input — Schema + Entity List (InputMode.SCHEMA_ENTITY_LIST)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

{from_json_file
  "schema": [
    {
      "name": "Country",
      "attr_type": "categorical",
      "description": "Country where the city is located."
    },
    {
      "name": "Population",
      "attr_type": "numerical",
      "unit": "millions",
      "description": "City proper population in millions, most recent available figure."
    }
  ],
  "entities": [
    {"name": "Berlin (Berlin)",       "entity_type": "city"},
    {"name": "Berlin (New Hampshire)", "entity_type": "city"}
  ]
}

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Type II Input — Partial Table (InputMode.PARTIAL_TABLE)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

{
  "table_title": "Cities",
  "entity_type": "city",
  "partial_table": {
    "schema": [
        {
        "name": "Country",
        "attr_type": "categorical",
        "description": "Country where the city is located."
        },
        {
        "name": "Population",
        "attr_type": "numerical",
        "unit": "millions",
        "description": "City proper population in millions, most recent available figure."
        }
    ],
    "entities": [
      {
        "name": "Berlin (Berlin)",
        "entity_type": "city",
        "values": {"Country": "Germany"}
      },
      {
        "name": "Berlin (New Hampshire)",
        "entity_type": "city",
        "values": {"Country": "USA", "Population": 0.009}
      }
    ]
  }
}

TableSpec(
    input_mode=InputMode.SCHEMA_ENTITY_LIST,
    table_title="",
    entity_type="",
    attributes=[
        AttributeSchema(
            key="Country",
            attr_type="categorical",
            description="Country where the city is located."
        ),
        AttributeSchema(
            key="Population",
            attr_type="numerical",
            unit="millions",
            description="City proper population in millions, most recent available figure."
        )
    ],
    entities=[
        Entity(
            name="Berlin (Berlin)",
            entity_type="city",
            prefilled_values={}
        ),
        Entity(
            name="Berlin (New Hampshire)",
            entity_type="city",
            prefilled_values={}
        )
    ]
)

TableSpec(
    input_mode=InputMode.PARTIAL_TABLE,
    table_title="Cities",
    entity_type="city",
    attributes=[
        AttributeSchema(
            key="Country",
            attr_type="categorical",
            description="Country where the city is located."
        ),
        AttributeSchema(
            key="Population",
            attr_type="numerical",
            unit="millions",
            description="City proper population in millions, most recent available figure."
        )
    ],
    entities=[
        Entity(
            name="Berlin (Berlin)",
            entity_type="city",
            prefilled_values={
                "Country": CellValue("Germany")
            }
        ),
        Entity(
            name="Berlin (New Hampshire)",
            entity_type="city",
            prefilled_values={
                "Country": CellValue("USA"),
                "Population": CellValue(0.009)
            }
        )
    ]
)
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, Union

from .models import TableSpec
from .normalizer import normalize
from .validators import InputValidationError

logger = logging.getLogger(__name__)

# Explicit alias name avoids shadowing os.PathLike.
JsonSource = Union[str, Path]


def _parse_raw(text: str, label: str) -> Dict[str, Any]:
    """
    Parse a JSON string and return the top-level dict.
    Raises InputValidationError on syntax errors or wrong root type.
    `label` is used in error messages (e.g. a filename or "<string>").
    """
    try:
        raw = json.loads(text)
    except json.JSONDecodeError as exc:
        raise InputValidationError(
            f"Invalid JSON in {label}: {exc}", field="source"
        ) from exc

    if not isinstance(raw, dict):
        raise InputValidationError(
            f"JSON must contain a top-level object (dict), got "
            f"{type(raw).__name__} in {label}.",
            field="source",
        )
    return raw


def _apply_overrides(
    raw: Dict[str, Any],
    table_title: str,
    entity_type: str,
) -> None:
    """Mutate raw in-place: caller-supplied overrides win over file values."""
    if table_title:
        raw["table_title"] = table_title
    if entity_type:
        raw["entity_type"] = entity_type


def from_json_string(
    text: str,
    *,
    table_title: str = "",
    entity_type: str = "",
) -> TableSpec:
    """
    Load a TableSpec from a JSON string.

    Useful when JSON is already in memory — e.g. an API response,
    a pipeline checkpoint, or a test fixture — without writing to disk.

    Parameters
    ----------
    text:
        Raw JSON string (Type I or Type II format).
    table_title:
        Overrides the JSON's "table_title" field when non-empty.
    entity_type:
        Overrides the JSON's "entity_type" field when non-empty.

    Returns
    -------
    Fully validated TableSpec.
    """
    raw = _parse_raw(text, label="<string>")
    _apply_overrides(raw, table_title, entity_type)
    spec = normalize(raw)
    logger.info(
        "Loaded JSON from string | mode=%s shape=%s",
        spec.input_mode.value, spec.shape,
    )
    return spec

def _merge_schema_and_entities(
    schema_raw: Dict[str, Any],
    entities_raw: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Merge a standalone schema.json dict into an entities-only dict
    (Type I or Type II), producing the same shape normalize() expects.
    entities_raw's own table_title/entity_type win if present.
    """
    merged = dict(entities_raw)
    merged.setdefault("table_title", schema_raw.get("table_title", ""))
    merged.setdefault("entity_type", schema_raw.get("entity_type", ""))

    if "schema" not in schema_raw:
        raise InputValidationError(
            "schema.json missing required 'schema' field.", field="schema"
        )

    if "partial_table" in merged:
        # Type II: schema belongs inside partial_table
        partial = dict(merged["partial_table"])
        partial["schema"] = schema_raw["schema"]
        merged["partial_table"] = partial
    else:
        # Type I: schema at top level
        merged["schema"] = schema_raw["schema"]

    return merged


def from_json_file(
    source: JsonSource,
    *,
    schema_source: JsonSource | None = None,
    table_title: str = "",
    entity_type: str = "",
) -> TableSpec:
    """
    Load a TableSpec from a JSON file.

    If `schema_source` is given, `source` is treated as an entities-only
    file (Type I or Type II, minus "schema") and is merged with the
    schema file before normalization. If `schema_source` is omitted,
    `source` must be a self-contained file with an inline "schema"
    (backward-compatible with old combined files).
    """
    path = Path(source)
    if not path.exists():
        raise InputValidationError(
            f"JSON input file not found: {path}", field="source"
        )

    raw = _parse_raw(path.read_text(encoding="utf-8"), label=path.name)

    if schema_source is not None:
        schema_path = Path(schema_source)
        if not schema_path.exists():
            raise InputValidationError(
                f"Schema file not found: {schema_path}", field="schema_source"
            )
        schema_raw = _parse_raw(
            schema_path.read_text(encoding="utf-8"), label=schema_path.name
        )
        raw = _merge_schema_and_entities(schema_raw, raw)

    _apply_overrides(raw, table_title, entity_type)
    spec = normalize(raw)
    logger.info(
        "Loaded JSON file: %s%s | mode=%s shape=%s",
        path.name,
        f" + schema {Path(schema_source).name}" if schema_source else "",
        spec.input_mode.value, spec.shape,
    )
    return spec