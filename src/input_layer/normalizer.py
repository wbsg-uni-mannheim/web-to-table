"""
Normalisation of the input into a TableSpec.

normalize() takes the parsed input dict, from_schema_and_entities() takes
the schema and entity lists separately. Both validate the input first, so
the coercion helpers can assume well-formed input. Nothing rewrites values:
formatting conventions live in the attribute descriptions and are applied
at extraction.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

from .models import (
    AttributeSchema, AttributeType, CellValue, Entity,
    InputMode, TableSpec, normalize_key,
)
from .validators import (
    InputValidationError,
    attribute_keys_from_schema,
    validate_entity_list, validate_schema,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Attribute type parsing
# ---------------------------------------------------------------------------

# Type names and aliases -> AttributeType. 'attr_type' must be an exact type
# name to pass validate_schema(), so the aliases are only reachable through
# the alternative 'type' key.
_TYPE_MAP: Dict[str, AttributeType] = {
    "numerical":   AttributeType.NUMERICAL,   "numeric":  AttributeType.NUMERICAL,
    "number":      AttributeType.NUMERICAL,   "int":      AttributeType.NUMERICAL,
    "float":       AttributeType.NUMERICAL,
    "categorical": AttributeType.CATEGORICAL, "category": AttributeType.CATEGORICAL,
    "enum":        AttributeType.CATEGORICAL,
    "temporal":    AttributeType.TEMPORAL,    "date":     AttributeType.TEMPORAL,
    "datetime":    AttributeType.TEMPORAL,    "year":     AttributeType.TEMPORAL,
    "boolean":     AttributeType.BOOLEAN,     "bool":     AttributeType.BOOLEAN,
}


def _parse_attribute_type(raw: str) -> AttributeType:
    """Map a type name or alias to an AttributeType (UNKNOWN if not recognised)."""
    return _TYPE_MAP.get(raw.strip().lower(), AttributeType.UNKNOWN)


# ---------------------------------------------------------------------------
# Coercion helpers
# ---------------------------------------------------------------------------

def _coerce_attribute(raw: str | dict) -> AttributeSchema:
    """Convert an attribute dict (or a bare name) into an AttributeSchema.

    name, description (fallback key 'desc') and unit are stripped. The type
    is read from 'attr_type' (fallback 'type') and mapped through _TYPE_MAP.
    fusion_resolver and difficulty are stripped and lowercased. key is left
    to AttributeSchema, which derives it from name. A bare name only occurs
    when the schema has not been validated, since validate_schema() rejects
    it.
    """
    if isinstance(raw, str):
        return AttributeSchema(name=raw.strip())

    name            = str(raw.get("name", "")).strip()
    rtype           = str(raw.get("attr_type", raw.get("type", ""))).strip()
    desc            = str(raw.get("description", raw.get("desc", ""))).strip()
    unit            = str(raw.get("unit", "")).strip()
    fusion_resolver = raw.get("fusion_resolver")
    difficulty      = raw.get("difficulty")
    fusion_resolver = str(fusion_resolver).strip().lower() if fusion_resolver is not None else None
    difficulty      = str(difficulty).strip().lower() if difficulty is not None else None

    return AttributeSchema(
        name=name,
        attr_type=_parse_attribute_type(rtype) if rtype else AttributeType.UNKNOWN,
        description=desc,
        unit=unit,
        fusion_resolver=fusion_resolver,
        difficulty=difficulty,
    )


def _coerce_prefilled_values(raw_values: Dict[str, Any]) -> Dict[str, CellValue]:
    """Convert an entity's 'values' dict into CellValues keyed by normalised
    attribute key.

    Values are stored as given, None included (confirmed absence).
    Placeholder strings never reach this point, since validate_entity_list()
    rejects them.
    """
    return {
        normalize_key(raw_key): CellValue(value=value, source="input")
        for raw_key, value in raw_values.items()
    }


def _coerce_entity(raw: str | dict, default_entity_type: str = "") -> Entity:
    """Convert a bare name or an entity dict into an Entity.

    The entity inherits default_entity_type (the table-level entity_type)
    unless it sets 'entity_type' or 'type'. Its 'values', if any, become
    prefilled_values.
    """
    if isinstance(raw, str):
        return Entity(name=raw.strip(), entity_type=default_entity_type)
    return Entity(
        name=str(raw.get("name", "")).strip(),
        entity_type=str(
            raw.get("entity_type", raw.get("type", default_entity_type))
        ).strip(),
        prefilled_values=_coerce_prefilled_values(raw.get("values") or {}),
    )


# ---------------------------------------------------------------------------
# Entry points
# ---------------------------------------------------------------------------

def from_schema_and_entities(
    schema: List[str | Dict[str, Any]],
    entities: List[str | Dict[str, Any]],
    *,
    table_title: str = "",
    entity_type: str = "",
    input_mode: Optional[InputMode] = None,
) -> TableSpec:
    """Validate a schema and an entity list and build a TableSpec.

    Args:
        schema: Attribute dicts, as in the schema file.
        entities: Bare names, or dicts with 'name' and optional 'values'.
        table_title: Title of the table.
        entity_type: Table-level entity type, inherited by entities that do
            not set their own.
        input_mode: Overrides the inferred input mode. Not used by the
            loaders, which always infer it.

    Returns:
        The TableSpec. Unless overridden, input_mode is PARTIAL_TABLE
        (Type II) if any entity has at least one prefilled cell, and
        SCHEMA_ENTITY_LIST (Type I) otherwise.

    Raises:
        InputValidationError: If the schema or the entity list is invalid.
    """
    validate_schema(schema)
    attr_keys = attribute_keys_from_schema(schema)
    validate_entity_list(entities, attr_keys=attr_keys)

    attr_objects   = [_coerce_attribute(a) for a in schema]
    entity_objects = [_coerce_entity(e, entity_type) for e in entities]

    resolved_mode = input_mode or (
        InputMode.PARTIAL_TABLE
        if any(e.prefilled_values for e in entity_objects)
        else InputMode.SCHEMA_ENTITY_LIST
    )

    spec = TableSpec(
        entities=entity_objects, attributes=attr_objects,
        input_mode=resolved_mode,
        table_title=table_title, entity_type=entity_type,
    )
    logger.info(
        "TableSpec created (%s): shape=%s, density=%.2f",
        resolved_mode.value, spec.shape, spec.get_prefilled_density(),
    )
    return spec


def normalize(raw_input: Dict[str, Any]) -> TableSpec:
    """Build a TableSpec from a parsed input dict.

    The dict has the flat shape
    {'table_title', 'entity_type', 'schema', 'entities'}, as produced by
    the JSON loader.

    Raises:
        InputValidationError: If raw_input is not a dict, lacks 'schema' or
            'entities', or fails validation.
    """
    if not isinstance(raw_input, dict):
        raise InputValidationError(
            "Input must be a dict.", field="raw_input", value=type(raw_input).__name__,
        )
    if "schema" not in raw_input or "entities" not in raw_input:
        received = sorted(raw_input.keys())
        raise InputValidationError(
            f"Input must contain both 'schema' and 'entities'. "
            f"Received keys: {received}",
            field="raw_input", value=received,
        )

    return from_schema_and_entities(
        raw_input["schema"], raw_input["entities"],
        table_title=str(raw_input.get("table_title", "")).strip(),
        entity_type=str(raw_input.get("entity_type", "")).strip(),
    )