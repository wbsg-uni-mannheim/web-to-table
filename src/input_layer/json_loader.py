"""
Native JSON input format for the Input Layer.

The JSON format is the recommended format for any caller that needs
full attribute metadata (type, unit, description) in a single
self-contained file or string.

Two supported JSON shapes, auto-detected:

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Type I Input — Schema + Entity List (InputMode.SCHEMA_ENTITY_LIST)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

{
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


def from_json_file(
    source: JsonSource,
    *,
    table_title: str = "",
    entity_type: str = "",
) -> TableSpec:
    """
    Load a TableSpec from a JSON file.

    Auto-detects Type I (schema + entity list) or Type II (partial table)
    from the top-level keys.  Caller-supplied table_title / entity_type
    override values found in the file.

    Parameters
    ----------
    source:
        Path to the .json file (str or Path).
    table_title:
        Overrides the file's "table_title" field when non-empty.
    entity_type:
        Overrides the file's "entity_type" field when non-empty.

    Returns
    -------
    Fully validated TableSpec.
    """
    path = Path(source)
    if not path.exists():
        raise InputValidationError(
            f"JSON input file not found: {path}", field="source"
        )

    raw = _parse_raw(path.read_text(encoding="utf-8"), label=path.name)
    _apply_overrides(raw, table_title, entity_type)
    spec = normalize(raw)
    logger.info(
        "Loaded JSON file: %s | mode=%s shape=%s",
        path.name, spec.input_mode.value, spec.shape,
    )
    return spec