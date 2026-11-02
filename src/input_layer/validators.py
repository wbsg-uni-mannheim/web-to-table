"""
Validators of the Input Layer.

Anything ambiguous is rejected here, before any search or model call,
rather than interpreted later. This covers placeholder strings, unknown
types and resolvers, duplicate attribute keys and entity names, and
values for attributes outside the schema.
"""

from __future__ import annotations

from typing import Any, List, Optional, Set

from .models import AttributeType, normalize_key
from core.models import KNOWN_RESOLVERS


class InputValidationError(ValueError):
    """Raised when the input cannot be normalised into a TableSpec.

    field names the offending location (e.g. 'schema[2].fusion_resolver'),
    and value holds the offending value.
    """

    def __init__(self, message: str, field: str | None = None, value: Any = None) -> None:
        super().__init__(message)
        self.field = field
        self.value = value

    def to_dict(self) -> dict:
        """Return the error as a JSON-serialisable dict."""
        return {"error": str(self), "field": self.field, "value": repr(self.value)}


# ---------------------------------------------------------------------------
# Missing values
# ---------------------------------------------------------------------------
# A confirmed absence is written as JSON null (None). Placeholder strings are
# rejected, since they could mean either "not applicable" (a confirmed
# absence) or "not available" (unknown).

_MISSING_STRINGS = {"", "n/a", "na", "unknown", "-"}


def is_missing_placeholder(value: Any) -> bool:
    """True if value is a placeholder string ("", "N/A", "NA", "unknown",
    "-", in any case, surrounding whitespace ignored). None is never a
    placeholder."""
    return isinstance(value, str) and value.strip().lower() in _MISSING_STRINGS


# ---------------------------------------------------------------------------
# Attribute type
# ---------------------------------------------------------------------------

def validate_attribute_type(attr_type: str, field: str) -> None:
    """Check that attr_type is an exact AttributeType value (case-insensitive).
    Aliases such as 'numeric' are not accepted."""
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
    """Reject repeated entity names (case-insensitive, whitespace stripped)."""
    seen: Set[str] = set()
    for name in names:
        key = name.strip().lower()
        if key in seen:
            raise InputValidationError(
                f"Duplicate entity '{name}' found.", field="entities", value=name,
            )
        seen.add(key)


def validate_no_duplicate_attribute_keys(keys: List[str]) -> None:
    """Reject repeated attribute keys (case-insensitive, whitespace stripped).
    validate_schema() passes normalised keys."""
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
    """Validate the schema list.

    The list must be non-empty. Each attribute must be a dict with a
    non-empty 'name' and a 'fusion_resolver' from KNOWN_RESOLVERS (stripped,
    case-insensitive). 'attr_type' is checked if present. Normalised keys
    must be unique.
    """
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
            raise InputValidationError(
                f"Attribute at index {i} must be a dict with 'name' and 'fusion_resolver'.",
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

    # Duplicate key check: derive keys the same way the normalizer will.
    validate_no_duplicate_attribute_keys([
        normalize_key(a["name"] if isinstance(a, dict) else a)
        for a in schema
    ])


def attribute_keys_from_schema(schema: List[Any]) -> Set[str]:
    """Return the normalised attribute keys a schema produces, derived the
    same way as in the Normalizer.

    Used to check that an entity's 'values' only reference attributes in
    the schema.
    """
    return {
        normalize_key(a["name"] if isinstance(a, dict) else a)
        for a in schema
    }


# ---------------------------------------------------------------------------
# Entity list
# ---------------------------------------------------------------------------

def validate_entity_list(entities: Any, attr_keys: Optional[Set[str]] = None) -> None:
    """Validate the entity list.

    The list must be non-empty. Each entity is a non-empty name or a dict
    with a non-empty 'name' and an optional 'values' dict. The keys of
    'values' must be in attr_keys (if given), and its values must not be
    placeholder strings. Entity names must be unique (case-insensitive).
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

    names = [
        (e["name"] if isinstance(e, dict) else e)
        for e in entities
    ]
    validate_no_duplicate_entities(names)