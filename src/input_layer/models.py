"""
Data models of the Input Layer.

A cell is in one of three states:

- known: the key exists and holds a value,
- confirmed absence: the key exists and holds None (JSON null),
- unknown: the key is omitted, and the pipeline fills the cell.

Known cells and confirmed absences both count as prefilled and are never
queried. Every component decides this with one predicate,
Entity.is_prefilled().
"""

from __future__ import annotations

from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field, field_validator, model_validator


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------

class AttributeType(str, Enum):
    """Attribute type. It determines casting and the comparison rules in
    evaluation. UNKNOWN is the fallback when no type is given."""

    NUMERICAL   = "numerical"
    CATEGORICAL = "categorical"
    TEMPORAL    = "temporal"
    BOOLEAN     = "boolean"
    UNKNOWN     = "unknown"


class InputMode(str, Enum):
    """Input condition, inferred from the data.

    UNFILLED_TABLE: entity names only, every cell is to be filled.
    PARTIALLY_FILLED_TABLE: at least one entity has a prefilled cell.
    """

    UNFILLED_TABLE              = "unfilled_table"
    PARTIALLY_FILLED_TABLE      = "partially_filled_table"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def normalize_key(name: str) -> str:
    """Derive an attribute key from an attribute name.

    Strips and lowercases the name, drops parentheses and square brackets,
    maps ² and ³ to 2 and 3, and replaces spaces and hyphens with
    underscores.

        'Population (millions)' -> 'population_millions'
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
    """A single cell. value=None marks a confirmed absence. source records
    where the value came from ("input" for cells from the table file)."""

    value: Any
    source: str = "input"


# ---------------------------------------------------------------------------
# AttributeSchema
# ---------------------------------------------------------------------------

class AttributeSchema(BaseModel):
    """One attribute (column), as given in the schema file.

    key defaults to normalize_key(name). attr_type determines casting and
    evaluation. unit and description state the target form in which
    extraction writes every value. fusion_resolver selects the fusion
    policy and is required by validate_schema(). difficulty (easy, medium,
    hard) is used by the query builder and to stratify the evaluation.
    """

    name: str
    key: Optional[str] = None
    attr_type: AttributeType = AttributeType.UNKNOWN
    unit: str = ""
    description: str = ""
    fusion_resolver: Optional[str] = None
    difficulty: Optional[str] = None

    @model_validator(mode="after")
    def set_default_key(self) -> "AttributeSchema":
        """Derive key from name when no key is given."""
        if not self.key:
            self.key = normalize_key(self.name)
        return self


# ---------------------------------------------------------------------------
# Entity
# ---------------------------------------------------------------------------

class Entity(BaseModel):
    """One row of the table.

    prefilled_values maps attribute keys to the cells given in the table
    file. It is empty in the unfilled-table setting.
    """

    name: str
    entity_type: str = ""
    prefilled_values: Dict[str, CellValue] = Field(default_factory=dict)

    @field_validator("name")
    @classmethod
    def name_nonempty(cls, v: str) -> str:
        """Strip the name and reject an empty one."""
        v = v.strip()
        if not v:
            raise ValueError("Entity.name must be non-empty.")
        return v

    @property
    def display_name(self) -> str:
        """Display name of the entity, currently identical to name."""
        return self.name

    def get_cell(self, attribute_key: str) -> Optional[CellValue]:
        """Return the cell for attribute_key, or None if the key is omitted."""
        return self.prefilled_values.get(attribute_key)

    def set_cell(self, attribute_key: str, value: CellValue) -> None:
        """Set the cell for attribute_key, replacing any existing cell."""
        self.prefilled_values[attribute_key] = value

    def is_prefilled(self, attr_key: str) -> bool:
        """True iff a cell exists for attr_key, a confirmed absence
        (value=None) included. Only an omitted key is left to fill."""
        return self.get_cell(attr_key) is not None


# ---------------------------------------------------------------------------
# TableSpec
# ---------------------------------------------------------------------------

class TableSpec(BaseModel):
    """Validated description of the table that every pipeline receives.

    Entities are looked up by name, case-insensitively, through a private
    index that is built after construction.
    """

    entities: List[Entity]
    attributes: List[AttributeSchema]
    input_mode: InputMode
    table_title: str = ""
    entity_type: str = ""

    # Private lookup index (lowercased name -> Entity), not serialised.
    _entity_index: Dict[str, Entity] = {}

    def model_post_init(self, __context: Any) -> None:
        """Build the entity lookup index."""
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
        """(n_entities, n_attributes)."""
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
        """True iff the cell is absent (key omitted). A confirmed absence
        (value=None) is present and therefore not missing. Mirrors
        Entity.is_prefilled()."""
        return cell is None

    def get_prefilled_density(self) -> float:
        """Fraction of all cells that are prefilled, confirmed absences
        included. Returns 0.0 for an empty table."""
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
        """Return (entity_name, attr_key) pairs of all cells that are not
        prefilled, in row order."""
        return [
            (e.name, a.key)
            for e in self.entities
            for a in self.attributes
            if self._is_missing(e.get_cell(a.key))
        ]

    def set_cell(self, entity_name: str, attr_key: str, value: CellValue) -> None:
        """Set a cell by entity name (case-insensitive) and attribute key.

        Raises:
            KeyError: If no entity has this name.
        """
        entity = self._entity_index.get(entity_name.strip().lower())
        if entity is None:
            raise KeyError(f"Entity '{entity_name}' not found in TableSpec.")
        entity.set_cell(attr_key, value)

    def add_entity(self, entity: Entity) -> None:
        """Append an entity and add it to the index.

        Raises:
            ValueError: If an entity with the same name (case-insensitive)
                already exists.
        """
        key = entity.name.strip().lower()
        if key in self._entity_index:
            raise ValueError(f"Duplicate entity '{entity.name}'.")
        self.entities.append(entity)
        self._entity_index[key] = entity