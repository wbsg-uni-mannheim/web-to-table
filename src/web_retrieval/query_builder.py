"""
query_builder.py

Builds search queries for each (entity, attribute) pair consumed by the
three pipelines.

Design goals (from project spec):
- Use attribute metadata (unit, description) for disambiguation when available.
  Description is the single source of truth for temporal scope, unit, and
  any other retrieval context — no separate retrieval_hint field needed.
- Include partially-filled sibling values to disambiguate entity identity
  (e.g. "Berlin" → "Berlin New Hampshire" when state is known).
- Support both single-cell queries (Pipeline 1 / value-oriented) and
  whole-entity queries (Pipelines 2 & 3 / record-oriented).
- Return a clean string ready to pass to the Tavily API.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

from input_layer.models import AttributeSchema, Entity, TableSpec


# ---------------------------------------------------------------------------
# Query config
# ---------------------------------------------------------------------------

@dataclass
class QueryConfig:
    """
    Tunable knobs for query construction.

    max_context_cells: how many prefilled sibling cells to include for
        entity disambiguation.  Set to 0 to disable context injection.
    include_unit: whether to append the unit token to numeric queries
        when no description is available.
    """
    max_context_cells: int = 3
    include_unit: bool = True


_DEFAULT_CONFIG = QueryConfig()


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _context_snippet(
    entity: Entity,
    exclude_key: str,
    attr_key_map: Dict[str, AttributeSchema],
    max_cells: int,
) -> str:
    """
    Build a short disambiguation string from the entity's prefilled values,
    e.g. "State: New Hampshire | Country: USA".

    Only non-missing cells are used, the attribute being queried is excluded
    to avoid circular hints, and pure numerical attributes are skipped since
    they offer weak disambiguation signal for web search queries.
    """
    WEAK_TYPES = {"numerical"}  # extend if needed, e.g. {"numerical", "embedding"}

    parts: List[str] = []
    for key, cell in entity.prefilled_values.items():
        if key == exclude_key:
            continue
        if cell.is_missing():
            continue
        schema = attr_key_map.get(key)
        if schema is None:
            continue
        if schema.attr_type in WEAK_TYPES:
            continue
        label = schema.name
        parts.append(f"{label}: {cell.value}")
        if len(parts) >= max_cells:
            break
    return " | ".join(parts)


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
    """
    Build a focused query for a single (entity, attribute) cell.

    Used by Pipeline 1 (value-oriented / claim verification).

    Description is the primary source of retrieval context — it already
    encodes temporal scope, unit, and any other disambiguation needed.
    Unit is used as a lightweight fallback when no description is provided.

    Example outputs:
      "Paris France Population Latest city population as reported in 2026 in millions"
      "Berlin New Hampshire Governing Leader Current governing leader as of 2026"
      "Apple iPhone 16 Pro Battery Capacity mAh"
    """
    tokens: List[str] = [entity.name]

    # --- Entity disambiguation via sibling context ---
    if config.max_context_cells > 0:
        ctx = _context_snippet(entity, attr.key, attr_key_map, config.max_context_cells)
        if ctx:
            # Flatten to values only (strip labels) to keep query concise
            ctx_values = [part.split(": ", 1)[-1] for part in ctx.split(" | ")]
            tokens.extend(ctx_values)

    # --- Attribute name ---
    tokens.append(attr.name)

    # --- Description carries type, unit, and temporal scope ---
    if attr.description:
        tokens.append(attr.description)
    elif config.include_unit and attr.unit:
        # Fallback: unit only when no description is provided
        tokens.append(attr.unit)

    return " ".join(tokens)


def build_entity_query(
    entity: Entity,
    attributes: List[AttributeSchema],
    attr_key_map: Dict[str, AttributeSchema],
    *,
    config: QueryConfig = _DEFAULT_CONFIG,
    entity_type: str = "",
) -> str:
    """
    Build a holistic query to retrieve all attributes for a single entity.

    Used by Pipeline 2 (record-oriented / IE + DI) and Pipeline 3 (agentic).

    Attribute names are appended for all attributes that still need filling.
    Descriptions are omitted here to keep the query short — at the entity
    level, attribute names are sufficient for broad retrieval, and the LLM
    handles extraction and disambiguation from the returned documents.

    Example output:
      "Paris France city Population Governing Leader Country GDP per Capita 2026"
    """
    tokens: List[str] = [entity.name]

    # --- Entity type hint ---
    if entity_type:
        tokens.append(entity_type)

    # --- Entity disambiguation via sibling context ---
    if config.max_context_cells > 0:
        ctx = _context_snippet(entity, "__none__", attr_key_map, config.max_context_cells)
        if ctx:
            ctx_values = [part.split(": ", 1)[-1] for part in ctx.split(" | ")]
            tokens.extend(ctx_values)

    # --- Attribute names for cells that still need retrieval ---
    missing_keys = {
        key for key, cell in entity.prefilled_values.items() if cell.is_missing()
    }
    target_attrs = [
        a for a in attributes
        if a.key not in entity.prefilled_values or a.key in missing_keys
    ]
    tokens.extend(a.name for a in target_attrs)

    return " ".join(tokens)


def build_queries_for_spec(
    spec: TableSpec,
    *,
    mode: str = "cell",
    config: QueryConfig = _DEFAULT_CONFIG,
) -> Dict[str, str | Dict[str, str]]:
    """
    Convenience: build all queries for a TableSpec.

    mode="cell"   → returns {entity_name: {attr_key: query}}
    mode="entity" → returns {entity_name: query}

    The returned dict is consumed by the retriever.
    """
    attr_key_map = {a.key: a for a in spec.attributes}

    if mode == "entity":
        return {
            entity.name: build_entity_query(
                entity,
                spec.attributes,
                attr_key_map,
                config=config,
                entity_type=spec.entity_type,
            )
            for entity in spec.entities
        }

    if mode == "cell":
        result: Dict[str, Dict[str, str]] = {}
        for entity in spec.entities:
            cell_queries: Dict[str, str] = {}
            for attr in spec.attributes:
                cell = entity.get_cell(attr.key)
                if cell is not None and not cell.is_missing():
                    continue  # already filled, skip
                cell_queries[attr.key] = build_cell_query(
                    entity, attr, attr_key_map, config=config
                )
            if cell_queries:
                result[entity.name] = cell_queries
        return result

    raise ValueError(f"Unknown mode '{mode}'. Expected 'cell' or 'entity'.")