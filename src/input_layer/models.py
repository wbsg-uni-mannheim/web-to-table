"""
Input Layer Models.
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
    TEMPORAL    = "temporal"
    BOOLEAN     = "boolean"
    UNKNOWN     = "unknown"


class InputMode(str, Enum):
    SCHEMA_ENTITY_LIST = "schema_entity_list"
    PARTIAL_TABLE      = "partial_table"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def normalize_key(name: str) -> str:
    """
    Lowercase, strip parens and common superscripts, replace spaces with underscores.
    e.g. 'Population (millions)' -> 'population_millions'
         'Area km²'              -> 'area_km2'
    """
    return (
        name.strip().lower()
        .replace("(", "").replace(")", "")
        .replace("[", "").replace("]", "")
        .replace("²", "2").replace("³", "3")
        .replace(" ", "_")
        .replace("-", "_")
    )


# ---------------------------------------------------------------------------
# CellValue
# ---------------------------------------------------------------------------

class CellValue(BaseModel):
    value: Any
    source: str = "input"
    # confidence: Optional[float] = None

    # @field_validator("confidence")
    # @classmethod
    # def confidence_in_range(cls, v: Optional[float]) -> Optional[float]:
    #     if v is not None and not (0.0 <= v <= 1.0):
    #         raise ValueError(f"confidence must be in [0, 1], got {v}.")
    #     return v


# ---------------------------------------------------------------------------
# AttributeSchema
# ---------------------------------------------------------------------------

class AttributeSchema(BaseModel):
    name: str
    key: Optional[str] = None
    attr_type: AttributeType = AttributeType.UNKNOWN
    unit: str = ""
    description: str = ""
    fusion_resolver: Optional[str] = None
    difficulty: Optional[str] = None

    @model_validator(mode="after")
    def set_default_key(self) -> "AttributeSchema":
        """Auto-derive key from name if not provided."""
        if not self.key:
            self.key = normalize_key(self.name)
        return self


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
        """True if the cell exists, whether it holds a real value or a
        confirmed null (value=None), both count as "provided". Only an
        absent key (no cell at all) is not prefilled."""
        return self.get_cell(attr_key) is not None


# ---------------------------------------------------------------------------
# TableSpec
# ---------------------------------------------------------------------------

class TableSpec(BaseModel):
    entities: List[Entity]
    attributes: List[AttributeSchema]
    input_mode: InputMode
    table_title: str = ""
    entity_type: str = ""

    # Private lookup index — excluded from serialization.
    _entity_index: Dict[str, Entity] = {}

    def model_post_init(self, __context: Any) -> None:
        """Build the entity lookup index after construction.
        The index allows set_cell() to find entities efficiently."""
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
        """
        A cell counts as "to fill" iff it's absent entirely, matches
        Entity.is_prefilled()'s notion. A confirmed null (value=None) is
        present and therefore NOT missing.
        """
        return cell is None

    def get_prefilled_density(self) -> float:
        """Return fraction of cells that are prefilled (incl. confirmed nulls)."""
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
        """Return a list of (entity_name, attribute_key) pairs for missing cells."""
        return [
            (e.name, a.key)
            for e in self.entities
            for a in self.attributes
            if self._is_missing(e.get_cell(a.key))
        ]

    def set_cell(self, entity_name: str, attr_key: str, value: CellValue) -> None:
        """Set a cell's value for a given entity and attribute key."""
        entity = self._entity_index.get(entity_name.strip().lower())
        if entity is None:
            raise KeyError(f"Entity '{entity_name}' not found in TableSpec.")
        entity.set_cell(attr_key, value)

    def add_entity(self, entity: Entity) -> None:
        """Add a new entity to the TableSpec, checking for duplicates."""
        key = entity.name.strip().lower()
        if key in self._entity_index:
            raise ValueError(f"Duplicate entity '{entity.name}'.")
        self.entities.append(entity)
        self._entity_index[key] = entity