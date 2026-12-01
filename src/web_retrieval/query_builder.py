"""
Query builder: turns a TableSpec into template queries for the open cells.

Queries are built by rules, so they are identical across runs and cost no
model call, but they are phrased as full sentences rather than keyword
lists, following Exa's guidance for its neural search. Each query is
assembled from five blocks:

- template: "Provide ... for the ..." (cell query) or "Provide the
  following information about ..." (entity query),
- attribute phrase: the attribute name, or for a boolean cell query the
  description with "True if" rewritten to "whether",
- entity and type: the entity type followed by the entity name,
- time clause: "as of 2026" (city), "as of the 2026 Winter Olympics"
  (athlete), none (product),
- disambiguation suffix: "For disambiguation:" followed by up to three
  known values. It is empty in the unfilled-table setting.

A cell query asks for one attribute of one entity (P1). An entity query
asks for all open attributes of an entity at once (P2 and the entity-level
turns of P3). Only open cells are queried, so Type II input yields fewer
and narrower queries. The free-form cell-level queries of P3 are written
by a language model and are not built here.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

from input_layer.models import AttributeSchema, AttributeType, Entity, TableSpec


# ---------------------------------------------------------------------------
# Query config
# ---------------------------------------------------------------------------

@dataclass
class QueryConfig:
    """Settings for query construction.

    Attributes:
        max_context_cells: Maximum number of known values in the
            disambiguation suffix. 0 disables the suffix.
        reference_year: Year used in the time clause. The benchmark is
            pinned to 2026.
    """
    max_context_cells: int = 3
    reference_year: str = "2026"


_DEFAULT_CONFIG = QueryConfig()


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _context_values(
    entity: Entity,
    attr_key_map: Dict[str, AttributeSchema],
    max_cells: int,
    exclude_key: Optional[str],
) -> List[str]:
    """Collect up to max_cells known values for the disambiguation suffix.

    Each entry reads "<attribute name> <value> <unit>", e.g. "battery
    capacity 3046 mAh", since a bare value such as a year says little on
    its own. Confirmed absences (value=None) and the queried attribute
    (exclude_key) are skipped.

    Only easy and medium attributes are eligible, regardless of type. Hard
    attributes are time-sensitive, inferred or comparative, which makes
    them a weak and volatile signal. Easy values come before medium ones.
    """
    easy: List[str] = []
    medium: List[str] = []

    for key, cell in entity.prefilled_values.items():
        if key == exclude_key or cell.value is None:
            continue
        schema = attr_key_map.get(key)
        if schema is None:
            continue
        unit = f" {schema.unit}" if schema.unit else ""
        entry = f"{schema.name.lower()} {cell.value}{unit}"
        if schema.difficulty == "easy":
            easy.append(entry)
        elif schema.difficulty == "medium":
            medium.append(entry)

    return (easy + medium)[:max_cells]


def _naturalize_description(description: str) -> str:
    """Rewrite a leading "True if " to "whether ". Any other description is
    returned unchanged."""
    prefix = "True if "
    if description.startswith(prefix):
        return "whether " + description[len(prefix):]
    return description


def _lowercase_first(text: str) -> str:
    """Lowercase the first character only, for a name used mid-sentence."""
    return text[0].lower() + text[1:] if text else text


def _boolean_clause(attr: AttributeSchema) -> str:
    """Attribute phrase for a boolean cell query.

    Uses the description, e.g. "whether population exceeds that of the
    country's capital city", since a boolean name alone hides the
    comparison. Falls back to "whether <name>" if there is no description.
    """
    if attr.description:
        return _naturalize_description(attr.description)
    return f"whether {_lowercase_first(attr.name)}"


def _year_clause(entity_type: str, config: QueryConfig) -> str:
    """Time clause per entity type, with a leading space.

    city:    " as of <year>"
    athlete: " as of the <year> Winter Olympics"
    other:   "" (product attributes are launch specifications)

    "as of" is used rather than "at", since "at" could restrict a
    cumulative attribute such as Olympic appearances to a single Games.
    """
    if entity_type == "city":
        return f" as of {config.reference_year}"
    if entity_type == "athlete":
        return f" as of the {config.reference_year} Winter Olympics"
    return ""


def _disambiguation_suffix(
    entity: Entity,
    attr_key_map: Dict[str, AttributeSchema],
    config: QueryConfig,
    *,
    exclude_key: Optional[str] = None,
) -> str:
    """Return " For disambiguation: <values>." or "" if no value qualifies."""
    if config.max_context_cells <= 0:
        return ""
    ctx_values = _context_values(entity, attr_key_map, config.max_context_cells, exclude_key)
    if not ctx_values:
        return ""
    return f" For disambiguation: {', '.join(ctx_values)}."


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def build_cell_query(
    entity: Entity,
    attr: AttributeSchema,
    attr_key_map: Dict[str, AttributeSchema],
    *,
    config: QueryConfig = _DEFAULT_CONFIG,
) -> str:
    """Build the cell query for one attribute of one entity (P1).

    Examples:
        "Provide the Population for the city Manchester as of 2026."
        "Provide whether population exceeds that of the country's capital
        city for the city Manchester as of 2026. For disambiguation:
        country United Kingdom."
    """
    subject = f"the {entity.entity_type} {entity.name}" if entity.entity_type else entity.name

    clause = _boolean_clause(attr) if attr.attr_type == AttributeType.BOOLEAN else f"the {attr.name}"

    sentence = f"Provide {clause} for {subject}" + _year_clause(entity.entity_type, config) + "."
    sentence += _disambiguation_suffix(entity, attr_key_map, config, exclude_key=attr.key)
    return sentence


def build_entity_query(
    entity: Entity,
    attributes: List[AttributeSchema],
    attr_key_map: Dict[str, AttributeSchema],
    *,
    config: QueryConfig = _DEFAULT_CONFIG,
) -> str:
    """Build the entity query for all open attributes of one entity (P2 and
    the entity turns of P3).

    Only attribute names are listed, since full descriptions would make the
    query long and dilute it. Extraction later reads the full descriptions.
    Prefilled attributes, confirmed absences included, are left out. The
    entity's own entity_type is used.

    Example:
        "Provide the following information about the product Apple iPhone
        11 Pro: GPU, Larger Screen Than Predecessor. For disambiguation:
        launch os iOS 13, battery capacity 3046 mAh, chipset Apple A13
        Bionic."
    """
    target_attrs = [a for a in attributes if not entity.is_prefilled(a.key)]
    attr_names = [a.name for a in target_attrs]

    sentence = (
        f"Provide the following information about the {entity.entity_type} "
        f"{entity.name}" + _year_clause(entity.entity_type, config) + ": "
    )
    if attr_names:
        sentence += f"{', '.join(attr_names)}"
    sentence += "."

    sentence += _disambiguation_suffix(entity, attr_key_map, config, exclude_key=None)
    return sentence


def build_queries_for_spec(
    spec: TableSpec,
    *,
    mode: str = "cell",
    config: QueryConfig = _DEFAULT_CONFIG,
) -> Dict[str, str | Dict[str, str]]:
    """Build the queries for all open cells of a TableSpec.

    Args:
        spec: The TableSpec from the Input Layer.
        mode: "cell" returns {entity_name: {attr_key: query}} for every cell
            in spec.cells_to_fill(). "entity" returns {entity_name: query}
            and skips fully prefilled entities.
        config: Query settings.

    Raises:
        ValueError: If mode is neither "cell" nor "entity".
    """
    attr_key_map = {a.key: a for a in spec.attributes}

    if mode == "entity":
        return {
            entity.name: build_entity_query(
                entity, spec.attributes, attr_key_map, config=config,
            )
            for entity in spec.entities
            if any(not entity.is_prefilled(a.key) for a in spec.attributes)
        }

    if mode == "cell":
        entity_by_name = {e.name: e for e in spec.entities}
        result: Dict[str, Dict[str, str]] = {}
        # Single source of truth for "missing"
        for entity_name, attr_key in spec.cells_to_fill():
            entity = entity_by_name[entity_name]
            attr = attr_key_map[attr_key]
            query = build_cell_query(entity, attr, attr_key_map, config=config)
            result.setdefault(entity_name, {})[attr_key] = query
        return result

    raise ValueError(f"Unknown mode '{mode}'. Expected 'cell' or 'entity'.")