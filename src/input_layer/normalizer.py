"""
Core normalisation entry points for the Input Layer.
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
    return _TYPE_MAP.get(raw.strip().lower(), AttributeType.UNKNOWN)


# ---------------------------------------------------------------------------
# Coercion helpers
# ---------------------------------------------------------------------------

def _coerce_attribute(raw: str | dict) -> AttributeSchema:
    """
    Convert a raw string or dict into an AttributeSchema.
    key is intentionally omitted — AttributeSchema derives it from name
    automatically via model_post_init.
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
    """
    Convert an entity's raw 'values' dict into normalized-key CellValues.

    No filtering happens here: validate_entity_list() has already
    rejected placeholder strings ("", "N/A", "unknown", "-") before this
    runs, so every entry reaching this function is either a real value
    or JSON null (confirmed "no value"), both stored as-is.
    """
    return {
        normalize_key(raw_key): CellValue(value=value, source="input") #, confidence=None
        for raw_key, value in raw_values.items()
    }


def _coerce_entity(raw: str | dict, default_entity_type: str = "") -> Entity:
    """
    Convert a raw string or dict into an Entity.

    If the entity doesn't specify its own entity_type/type, it inherits
    default_entity_type (normally the table-level entity_type). If the
    dict carries a 'values' key, it is coerced into prefilled_values via
    _coerce_prefilled_values(); entities without 'values' simply get an
    empty prefilled_values dict, identical to Type I input.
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
# Primary entry point
# ---------------------------------------------------------------------------
 
def from_schema_and_entities(
    schema: List[str | Dict[str, Any]],
    entities: List[str | Dict[str, Any]],
    *,
    table_title: str = "",
    entity_type: str = "",
    input_mode: Optional[InputMode] = None,
) -> TableSpec:
    """
    Build a TableSpec from a schema list and a flat entity list.
 
    Each entity may optionally carry a 'values' dict of already-known
    cell values — entities with none are left fully unfilled. input_mode
    is inferred from the resulting data (PARTIAL_TABLE if any entity ends
    up with at least one prefilled cell, SCHEMA_ENTITY_LIST otherwise),
    unless explicitly overridden.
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
 
 
# ---------------------------------------------------------------------------
# Dict entry point
# ---------------------------------------------------------------------------
 
def normalize(raw_input: Dict[str, Any]) -> TableSpec:
    """
    Build a TableSpec from a raw dict of the form
    {'table_title': ..., 'entity_type': ..., 'schema': [...], 'entities': [...]}.
 
    Thin unwrap around from_schema_and_entities() for callers
    holding a single parsed dict (e.g. json_loader) rather than separate
    schema/entities arguments.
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