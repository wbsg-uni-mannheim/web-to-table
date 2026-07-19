"""
Core normalisation entry points for the Input Layer.

Two explicit entry points:
    from_schema_entity_list(schema, entities, **kwargs) -> TableSpec
    from_partial_table(partial_table, **kwargs) -> TableSpec

One auto-routing convenience:
    normalize(raw_input) -> TableSpec

All three return a fully-validated TableSpec ready for any pipeline.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List

from .models import (
    AttributeSchema, AttributeType, CellValue, Entity,
    InputMode, TableSpec, normalize_key, is_missing_raw,
)
from .validators import (
    InputValidationError,
    validate_entity_list, validate_partial_table, validate_schema,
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
    automatically via model_post_init, so passing it explicitly here
    would be redundant.
    """
    if isinstance(raw, str):
        return AttributeSchema(name=raw.strip())

    name  = str(raw.get("name", "")).strip()
    rtype = str(raw.get("attr_type", raw.get("type", ""))).strip()
    desc  = str(raw.get("description", raw.get("desc", ""))).strip()
    unit  = str(raw.get("unit", "")).strip()

    return AttributeSchema(
        name=name,
        attr_type=_parse_attribute_type(rtype) if rtype else AttributeType.UNKNOWN,
        description=desc,
        unit=unit,
    )


def _coerce_entity(raw: str | dict, default_entity_type: str = "") -> Entity:
    """
    Convert a raw string or dict into an Entity.
    If the entity doesn't specify its own entity_type/type, it inherits
    default_entity_type (normally the table-level entity_type).
    """
    if isinstance(raw, str):
        return Entity(name=raw.strip(), entity_type=default_entity_type)
    return Entity(
        name=str(raw.get("name", "")).strip(),
        entity_type=str(
            raw.get("entity_type", raw.get("type", default_entity_type))
        ).strip(),
    )


# ---------------------------------------------------------------------------
# Entry points
# ---------------------------------------------------------------------------

def from_schema_entity_list(
    schema: List[str | Dict[str, Any]],
    entities: List[str | Dict[str, Any]],
    *,
    table_title: str = "",
    entity_type: str = "",
) -> TableSpec:
    # Validate first — duplicate checks are included inside both validators.
    validate_schema(schema)
    validate_entity_list(entities)

    attr_objects   = [_coerce_attribute(a) for a in schema]
    entity_objects = [_coerce_entity(e, entity_type) for e in entities]

    spec = TableSpec(
        entities=entity_objects, attributes=attr_objects,
        input_mode=InputMode.SCHEMA_ENTITY_LIST,
        table_title=table_title, entity_type=entity_type,
    )
    logger.info(
        "TableSpec created (schema+entity-list): shape=%s, density=%.2f",
        spec.shape, spec.get_prefilled_density(),
    )
    return spec


def from_partial_table(
    partial_table: Dict[str, Any],
    *,
    table_title: str = "",
    entity_type: str = "",
) -> TableSpec:
    # validate_partial_table already delegates to validate_schema and
    # validate_entity_list (which include duplicate checks) — no need to
    # repeat them here.
    validate_partial_table(partial_table)

    attr_objects = [_coerce_attribute(a) for a in partial_table["schema"]]

    entity_objects: List[Entity] = []
    for row in partial_table["entities"]:
        prefilled: Dict[str, CellValue] = {}
        for raw_key, value in row.get("values", {}).items():
            key = normalize_key(raw_key)
            if is_missing_raw(value):
                continue
            prefilled[key] = CellValue(value=value, source="input", confidence=None)

        entity_objects.append(Entity(
            name=str(row["name"]).strip(),
            entity_type=str(row.get("entity_type", row.get("type", entity_type))).strip(),
            prefilled_values=prefilled,
        ))

    spec = TableSpec(
        entities=entity_objects, attributes=attr_objects,
        input_mode=InputMode.PARTIAL_TABLE,
        table_title=table_title, entity_type=entity_type,
    )
    logger.info(
        "TableSpec created (partial-table): shape=%s, density=%.2f",
        spec.shape, spec.get_prefilled_density(),
    )
    return spec


def normalize(raw_input: Dict[str, Any]) -> TableSpec:
    """Auto-detect input mode and delegate to the appropriate entry point."""
    if not isinstance(raw_input, dict):
        raise InputValidationError(
            "Input must be a dict.", field="raw_input", value=type(raw_input).__name__,
        )

    title       = str(raw_input.get("table_title", "")).strip()
    entity_type = str(raw_input.get("entity_type", "")).strip()

    if "partial_table" in raw_input:
        return from_partial_table(
            raw_input["partial_table"],
            table_title=title, entity_type=entity_type,
        )
    if "schema" in raw_input and "entities" in raw_input:
        return from_schema_entity_list(
            raw_input["schema"], raw_input["entities"],
            table_title=title, entity_type=entity_type,
        )

    # Neither mode matched — report what keys were actually present so the
    # caller has a concrete hint about what went wrong.
    received = sorted(raw_input.keys())
    raise InputValidationError(
        f"Cannot determine input mode: provide either 'partial_table' "
        f"or both 'schema' and 'entities'. "
        f"Received keys: {received}",
        field="input_mode", value=received,
    )