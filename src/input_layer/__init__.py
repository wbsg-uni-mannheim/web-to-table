"""
Input Layer: validate the input files and normalise them into one TableSpec.

A table is described by a schema file (one per dataset) and a table file
that lists the entities, optionally with known values. Unfilled table input gives
the entity names only, partially filled table input also gives prefilled cells. The input
mode is inferred from the data and never declared. Anything ambiguous is
rejected by the validators before any search or model call.
"""

from .models import (
    AttributeSchema,
    AttributeType,
    CellValue,
    Entity,
    InputMode,
    TableSpec,
    normalize_key,
)
from .validators import InputValidationError, is_missing_placeholder
from .normalizer import (
    from_schema_and_entities,
    normalize,
)
from .json_loader import from_json_file, from_json_string

__all__ = [
    # Models
    "TableSpec",
    "AttributeSchema",
    "AttributeType",
    "Entity",
    "CellValue",
    "InputMode",
    "normalize_key",
    # Validation helpers
    "is_missing_placeholder",
    # Dict / API entry points
    "from_schema_and_entities",
    "normalize",
    # JSON entry points
    "from_json_file",
    "from_json_string",
    # Errors
    "InputValidationError",
]