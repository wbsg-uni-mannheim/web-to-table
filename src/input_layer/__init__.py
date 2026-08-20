"""
input_layer  —  Validate and normalise user input into a canonical TableSpec.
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