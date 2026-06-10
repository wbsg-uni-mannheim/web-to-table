"""
Stateless validation helpers for the Input Layer.

Each function raises InputValidationError with structured metadata on
failure and returns None on success.  No side effects.
"""

from __future__ import annotations

from typing import Any, List, Set

from .models import AttributeType, normalize_key


class InputValidationError(ValueError):
    """Raised when raw user input cannot be normalised into a TableSpec."""

    def __init__(self, message: str, field: str | None = None, value: Any = None) -> None:
        super().__init__(message)
        self.field = field
        self.value = value

    def to_dict(self) -> dict:
        return {"error": str(self), "field": self.field, "value": repr(self.value)}


# ---------------------------------------------------------------------------
# Attribute type
# ---------------------------------------------------------------------------

def validate_attribute_type(attr_type: str, field: str) -> None:
    try:
        AttributeType(attr_type.lower())
    except Exception:
        raise InputValidationError(
            f"Invalid attribute type '{attr_type}'. "
            f"Valid values: {[e.value for e in AttributeType]}",
            field=field, value=attr_type,
        )


# ---------------------------------------------------------------------------
# Duplicate checks
# (called internally by validate_schema / validate_entity_list, but also
#  exported so callers can invoke them independently if needed)
# ---------------------------------------------------------------------------

def validate_no_duplicate_entities(names: List[str]) -> None:
    seen: Set[str] = set()
    for name in names:
        key = name.strip().lower()
        if key in seen:
            raise InputValidationError(
                f"Duplicate entity '{name}' found.", field="entities", value=name,
            )
        seen.add(key)


def validate_no_duplicate_attribute_keys(keys: List[str]) -> None:
    """
    keys may be raw attribute names or already-normalized keys;
    normalization is applied defensively before comparison.
    """
    seen: Set[str] = set()
    for key in keys:
        normalized = key.strip().lower()
        if normalized in seen:
            raise InputValidationError(
                f"Duplicate attribute key '{key}' found.", field="schema", value=key,
            )
        seen.add(normalized)


# ---------------------------------------------------------------------------
# Schema
# ---------------------------------------------------------------------------

def validate_schema(schema: Any) -> None:
    if not isinstance(schema, list):
        raise InputValidationError(
            "schema must be a list of attribute descriptors.",
            field="schema", value=schema,
        )
    if len(schema) == 0:
        raise InputValidationError(
            "schema is empty — at least one attribute is required.",
            field="schema",
        )
    for i, attr in enumerate(schema):
        if isinstance(attr, str):
            if not attr.strip():
                raise InputValidationError(
                    f"Attribute at index {i} is empty.",
                    field=f"schema[{i}]", value=attr,
                )
        elif isinstance(attr, dict):
            if "name" not in attr or not str(attr["name"]).strip():
                raise InputValidationError(
                    f"Attribute dict at index {i} missing non-empty 'name'.",
                    field=f"schema[{i}]", value=attr,
                )
            if "attr_type" in attr:
                validate_attribute_type(attr["attr_type"], field=f"schema[{i}].attr_type")
        else:
            raise InputValidationError(
                f"Attribute at index {i} must be a string or dict.",
                field=f"schema[{i}]", value=attr,
            )

    # Duplicate key check — derive keys the same way the normalizer will.
    validate_no_duplicate_attribute_keys([
        normalize_key(a["name"] if isinstance(a, dict) else a)
        for a in schema
    ])


# ---------------------------------------------------------------------------
# Entity list
# ---------------------------------------------------------------------------

def validate_entity_list(entities: Any) -> None:
    if not isinstance(entities, list):
        raise InputValidationError(
            "entities must be a list.", field="entities", value=entities,
        )
    if len(entities) == 0:
        raise InputValidationError(
            "entities list is empty — at least one entity is required.",
            field="entities",
        )
    for i, e in enumerate(entities):
        if isinstance(e, str):
            if not e.strip():
                raise InputValidationError(
                    f"Entity at index {i} is an empty string.",
                    field=f"entities[{i}]", value=e,
                )
        elif isinstance(e, dict):
            if "name" not in e or not str(e["name"]).strip():
                raise InputValidationError(
                    f"Entity dict at index {i} is missing a non-empty 'name'.",
                    field=f"entities[{i}]", value=e,
                )
        else:
            raise InputValidationError(
                f"Entity at index {i} must be a string or dict.",
                field=f"entities[{i}]", value=e,
            )

    # Duplicate entity check.
    names = [
        (e["name"] if isinstance(e, dict) else e)
        for e in entities
    ]
    validate_no_duplicate_entities(names)


# ---------------------------------------------------------------------------
# Partial table
# ---------------------------------------------------------------------------

def validate_partial_table(table: Any) -> None:
    if not isinstance(table, dict):
        raise InputValidationError(
            "partial_table must be a dict with 'schema' and 'entities'.",
            field="partial_table", value=table,
        )
    if "schema" not in table:
        raise InputValidationError(
            "Missing 'schema' in partial_table.", field="partial_table.schema",
        )
    if "entities" not in table:
        raise InputValidationError(
            "Missing 'entities' in partial_table.", field="partial_table.entities",
        )

    # Reuse full schema and entity-list validators — catches empty lists,
    # malformed entries, duplicate keys, and invalid attribute types before
    # we attempt to build attr_keys below.
    validate_schema(table["schema"])
    validate_entity_list(table["entities"])

    attr_keys: Set[str] = {
        normalize_key(a["name"] if isinstance(a, dict) else a)
        for a in table["schema"]
    }

    for i, row in enumerate(table["entities"]):
        # Shape already guaranteed by validate_entity_list above.
        values = row.get("values", {}) if isinstance(row, dict) else {}
        if not isinstance(values, dict):
            raise InputValidationError(
                "'values' must be a dict.",
                field=f"partial_table.entities[{i}].values",
            )
        unknown = {normalize_key(k) for k in values.keys()} - attr_keys
        if unknown:
            raise InputValidationError(
                f"Row '{row['name']}' contains unknown attributes: {sorted(unknown)}.",
                field=f"partial_table.entities[{i}].values", value=unknown,
            )