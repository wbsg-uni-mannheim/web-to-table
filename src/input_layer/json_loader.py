"""
JSON loader of the Input Layer.

A table is described by two JSON files: a schema file ({"schema": [...]},
one per dataset) and a table file that lists the entities, each with a
'values' dict in the partially filled-table setting. The loader merges the two into the flat
dict that normalize() expects. A single file with an inline "schema" is
accepted as well.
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

# Path to a JSON file.
JsonSource = Union[str, Path]


def _parse_raw(text: str, label: str) -> Dict[str, Any]:
    """Parse JSON text and return its top-level object.

    label names the source in error messages (a file name or "<string>").

    Raises:
        InputValidationError: If the JSON is invalid or its root is not an
            object.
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
    """Overwrite table_title and entity_type in raw (in place) with the
    arguments that are non-empty."""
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
    """Load a TableSpec from a JSON string with an inline "schema".

    Useful when the JSON is already in memory, e.g. in tests.

    Args:
        text: JSON text in the flat shape (unfilled or partially filled table).
        table_title: Overrides the JSON's "table_title" if non-empty.
        entity_type: Overrides the JSON's "entity_type" if non-empty.

    Returns:
        The validated TableSpec.

    Raises:
        InputValidationError: If the JSON is invalid or fails validation.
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
    """Merge a schema file into a table file.

    The table file's own table_title and entity_type take precedence over
    the schema file's. The schema always comes from the schema file.

    Raises:
        InputValidationError: If the schema file has no "schema" field.
    """
    merged = dict(entities_raw)
    merged.setdefault("table_title", schema_raw.get("table_title", ""))
    merged.setdefault("entity_type", schema_raw.get("entity_type", ""))

    if "schema" not in schema_raw:
        raise InputValidationError(
            "schema.json missing required 'schema' field.", field="schema"
        )

    merged["schema"] = schema_raw["schema"]
    return merged


def from_json_file(
    source: JsonSource,
    *,
    schema_source: JsonSource | None = None,
    table_title: str = "",
    entity_type: str = "",
) -> TableSpec:
    """Load a TableSpec from a table file and, optionally, a schema file.

    Args:
        source: The table file (unfilled or partially filled table). Without schema_source,
            it must contain an inline "schema".
        schema_source: The dataset's schema file, merged into the table
            file before normalisation.
        table_title: Overrides the file's "table_title" if non-empty.
        entity_type: Overrides the file's "entity_type" if non-empty.

    Returns:
        The validated TableSpec.

    Raises:
        InputValidationError: If a file is missing, the JSON is invalid, or
            the input fails validation.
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