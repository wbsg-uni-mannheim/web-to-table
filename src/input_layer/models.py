"""
Input Layer Models.
Pydantic v2 — validation, serialization, and round-trip from_dict are handled
by the framework; no manual __post_init__ bookkeeping needed.
"""

from __future__ import annotations

from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field, field_validator, model_validator


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------

class AttributeType(str, Enum):
    NUMERICAL   = "numerical"
    CATEGORICAL = "categorical"
    TEMPORAL    = "temporal" #change to date
    BOOLEAN     = "boolean" #consider dropping this, as boolean is a subset of categorical
    TEXT        = "text" #consider dropping this, as text is a subset of categorical
    UNKNOWN     = "unknown"


class InputMode(str, Enum):
    SCHEMA_ENTITY_LIST = "schema_entity_list"
    PARTIAL_TABLE      = "partial_table"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_MISSING_STRINGS = {"", "n/a", "na", "unknown", "none", "-", "null"}

def is_missing_raw(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, str):
        return value.strip().lower() in _MISSING_STRINGS
    return False

def normalize_key(name: str) -> str:
    """
    Lowercase, strip parens and common superscripts, replace spaces with underscores.
    e.g. 'Population (millions)' -> 'population_millions'
         'Area km²'              -> 'area_km2'
    """
    return (
        name.lower()
        .replace("(", "").replace(")", "")
        .replace("[", "").replace("]", "")
        .replace("²", "2").replace("³", "3")
        .replace(" ", "_")
    )


# ---------------------------------------------------------------------------
# CellValue
# ---------------------------------------------------------------------------

class CellValue(BaseModel):
    value: Any
    source: str = "input"
    confidence: Optional[float] = None

    @field_validator("confidence")
    @classmethod
    def confidence_in_range(cls, v: Optional[float]) -> Optional[float]:
        if v is not None and not (0.0 <= v <= 1.0):
            raise ValueError(f"confidence must be in [0, 1], got {v}.")
        return v

    def is_missing(self) -> bool:
        return is_missing_raw(self.value)

    # Pydantic v2 generates model_dump() automatically; to_dict() is a thin
    # alias so the rest of the codebase doesn't need to change.
    def to_dict(self) -> Dict[str, Any]:
        return self.model_dump()


# ---------------------------------------------------------------------------
# AttributeSchema
# ---------------------------------------------------------------------------

class AttributeSchema(BaseModel):
    name: str
    key: Optional[str] = None
    attr_type: AttributeType = AttributeType.UNKNOWN
    unit: str = ""
    description: str = ""

    @model_validator(mode="after")
    def set_default_key(self) -> "AttributeSchema":
        """Auto-derive key from name if not provided."""
        if not self.key:
            self.key = normalize_key(self.name)
        return self

    def to_dict(self) -> Dict[str, Any]:
        return self.model_dump()


# ---------------------------------------------------------------------------
# Entity
# ---------------------------------------------------------------------------

class Entity(BaseModel):
    name: str
    entity_type: str = ""
    prefilled_values: Dict[str, CellValue] = Field(default_factory=dict)

    @field_validator("name")
    @classmethod
    def name_nonempty(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("Entity.name must be non-empty.")
        return v

    @property
    def display_name(self) -> str:
        return self.name

    def get_cell(self, attribute_key: str) -> Optional[CellValue]:
        return self.prefilled_values.get(attribute_key)

    def set_cell(self, attribute_key: str, value: CellValue) -> None:
        self.prefilled_values[attribute_key] = value

    def is_prefilled(self, attr_key: str) -> bool:
        cell = self.get_cell(attr_key)
        return cell is not None and not cell.is_missing()

    def to_dict(self) -> Dict[str, Any]:
        return self.model_dump()


# ---------------------------------------------------------------------------
# TableSpec
# ---------------------------------------------------------------------------

class TableSpec(BaseModel):
    entities: List[Entity]
    attributes: List[AttributeSchema]
    input_mode: InputMode
    table_title: str = ""
    entity_type: str = ""
    metadata: Dict[str, Any] = Field(default_factory=dict)

    # Private lookup index — excluded from serialization.
    _entity_index: Dict[str, Entity] = {}

    def model_post_init(self, __context: Any) -> None:
        """Build the O(1) entity lookup index after construction."""
        object.__setattr__(
            self,
            "_entity_index",
            {e.name.strip().lower(): e for e in self.entities},
        )

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def n_entities(self) -> int:
        return len(self.entities)

    @property
    def n_attributes(self) -> int:
        return len(self.attributes)

    @property
    def shape(self) -> tuple:
        return (self.n_entities, self.n_attributes)

    @property
    def attribute_keys(self) -> List[str]:
        return [a.key for a in self.attributes]

    @property
    def entity_names(self) -> List[str]:
        return [e.name for e in self.entities]

    # ------------------------------------------------------------------
    # Cell access
    # ------------------------------------------------------------------

    def _is_missing(self, cell: Optional[CellValue]) -> bool:
        return cell is None or cell.is_missing()

    def get_prefilled_density(self) -> float:
        total = self.n_entities * self.n_attributes
        if total == 0:
            return 0.0
        filled = sum(
            1
            for e in self.entities
            for a in self.attributes
            if not self._is_missing(e.get_cell(a.key))
        )
        return filled / total

    def cells_to_fill(self) -> List[tuple]:
        return [
            (e.name, a.key)
            for e in self.entities
            for a in self.attributes
            if self._is_missing(e.get_cell(a.key))
        ]

    def set_cell(self, entity_name: str, attr_key: str, value: CellValue) -> None:
        entity = self._entity_index.get(entity_name.strip().lower())
        if entity is None:
            raise KeyError(f"Entity '{entity_name}' not found in TableSpec.")
        entity.set_cell(attr_key, value)

    def add_entity(self, entity: Entity) -> None:
        key = entity.name.strip().lower()
        if key in self._entity_index:
            raise ValueError(f"Duplicate entity '{entity.name}'.")
        self.entities.append(entity)
        self._entity_index[key] = entity

    # ------------------------------------------------------------------
    # Serialization — round-trip via Pydantic
    # ------------------------------------------------------------------

    def to_dict(self) -> Dict[str, Any]:
        return self.model_dump()

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "TableSpec":
        """Reconstruct a TableSpec from a previously serialized dict or JSON payload."""
        return cls.model_validate(d)