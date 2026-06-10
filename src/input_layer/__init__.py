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
    is_missing_raw,
    normalize_key,
)
from .validators import InputValidationError
from .normalizer import (
    from_partial_table,
    from_schema_entity_list,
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
    "is_missing_raw",
    # Serialization
    "TableSpec.from_dict",   # TableSpec.from_dict is a classmethod; imported via TableSpec
    # Dict / API entry points
    "normalize",
    "from_schema_entity_list",
    "from_partial_table",
    # JSON entry points
    "from_json_file",
    "from_json_string",
    # Errors
    "InputValidationError",
]