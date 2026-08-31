"""
Validation helpers for the Input Layer.
"""

from __future__ import annotations

from typing import Any, List, Optional, Set

from .models import AttributeType, normalize_key
from core.models import KNOWN_RESOLVERS


class InputValidationError(ValueError):
    """Raised when raw user input cannot be normalised into a TableSpec."""

    def __init__(self, message: str, field: str | None = None, value: Any = None) -> None:
        super().__init__(message)
        self.field = field
        self.value = value

    def to_dict(self) -> dict:
        return {"error": str(self), "field": self.field, "value": repr(self.value)}


# ---------------------------------------------------------------------------
# Missing value handling
# ---------------------------------------------------------------------------
# Only one thing means "no value": JSON null (Python None).
# Any other strings indicating confirmed-null is rejected at validation time.

_MISSING_STRINGS = {"", "n/a", "na", "unknown", "-"}

def is_missing_placeholder(value: Any) -> bool:
    """
    True for strings that look like a hand-written 'no value' stand-in.
    Does not match None as None is the one legitimate way to say 'no value'.
    """
    return isinstance(value, str) and value.strip().lower() in _MISSING_STRINGS


# ---------------------------------------------------------------------------
# Attribute type
# ---------------------------------------------------------------------------

def validate_attribute_type(attr_type: str, field: str) -> None:
    """attr_type must be a valid AttributeType."""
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
# ---------------------------------------------------------------------------

def validate_no_duplicate_entities(names: List[str]) -> None:
    """Entity names (case-insensitive) must not be duplicates."""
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
    Keys may be raw attribute names or already-normalized keys;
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
    """Schema must be a valid list of attribute descriptors."""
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

            resolver = str(attr.get("fusion_resolver", "")).strip().lower()
            if not resolver:
                raise InputValidationError(
                    f"Attribute {attr['name']!r} at index {i} has no fusion_resolver set.",
                    field=f"schema[{i}].fusion_resolver", value=attr.get("fusion_resolver"),
                )
            if resolver not in KNOWN_RESOLVERS:
                raise InputValidationError(
                    f"Attribute {attr['name']!r} at index {i} has unknown fusion_resolver "
                    f"{resolver!r}; expected one of {sorted(KNOWN_RESOLVERS)}.",
                    field=f"schema[{i}].fusion_resolver", value=attr.get("fusion_resolver"),
                )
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


def attribute_keys_from_schema(schema: List[Any]) -> Set[str]:
    """
    Derive the set of normalized attribute keys a schema will produce,
    the same way the Normalizer's _coerce_attribute()/AttributeSchema
    derivation will. Used to check that an entity's prefilled 'values'
    only reference attributes that actually exist in the schema.
    """
    return {
        normalize_key(a["name"] if isinstance(a, dict) else a)
        for a in schema
    }


# ---------------------------------------------------------------------------
# Entity list
# ---------------------------------------------------------------------------

def validate_entity_list(entities: Any, attr_keys: Optional[Set[str]] = None) -> None:
    """
    Validate a flat entity list, where each entity is either a bare name
    (str) or a dict with a required 'name' and an optional 'values' dict
    of already-known cell values (Type II input).
    """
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
            if "values" in e:
                values = e["values"]
                if not isinstance(values, dict):
                    raise InputValidationError(
                        f"Entity '{e['name']}' at index {i}: 'values' must be a dict.",
                        field=f"entities[{i}].values", value=values,
                    )
                if attr_keys is not None:
                    unknown = {normalize_key(k) for k in values.keys()} - attr_keys
                    if unknown:
                        raise InputValidationError(
                            f"Entity '{e['name']}' contains unknown attributes in "
                            f"'values': {sorted(unknown)}.",
                            field=f"entities[{i}].values", value=unknown,
                        )
                placeholder_keys = [
                    k for k, v in values.items() if is_missing_placeholder(v)
                ]
                if placeholder_keys:
                    raise InputValidationError(
                        f"Entity '{e['name']}' uses placeholder string(s) for "
                        f"{sorted(placeholder_keys)}. Use JSON null for a confirmed "
                        f"'no value' cell, or omit the key entirely to leave it "
                        f"unfilled — do not use \"\", \"N/A\", \"unknown\", or \"-\".",
                        field=f"entities[{i}].values", value=placeholder_keys,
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