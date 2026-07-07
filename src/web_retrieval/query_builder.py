"""
query_builder.py

Query construction layer between the Input Layer and Retrieval Layer.

Given a normalized TableSpec, this module generates retrieval queries for
missing table values while remaining independent of the original input format.

Supported query modes:
- Cell-level queries: one query per missing (entity, attribute) pair for
  targeted value retrieval.
- Entity-level queries: one query per entity containing all unresolved
  attributes for broader record-oriented retrieval.

Key features:
- Uses entity names as the primary retrieval anchor.
- Incorporates prefilled sibling values to improve entity disambiguation
  (e.g., distinguishing "Berlin (Berlin)" from "Berlin (New Hampshire)").
- Includes attribute descriptions in cell-level queries when available,
  with units used as a fallback retrieval hint.
- Excludes already populated cells from query generation.
- Produces plain-text queries ready for consumption by retrieval modules.

The module operates solely on the TableSpec abstraction and serves as the
interface between normalized table representations and downstream retrieval
components.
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

    Token order:
      1. Entity name
      2. Attribute name
      3. Description (primary retrieval context — encodes temporal scope,
         unit, and any other disambiguation needed) or unit as fallback
         when no description is provided.
      4. Sibling context values for entity disambiguation (e.g. "Germany")
         placed last so the attribute signal dominates retrieval relevance
         while context still narrows the entity when needed.

    Example outputs:
      "Tokyo Population City proper population in millions, most recent available figure Japan"
      "Berlin Mayor Current governing mayor or leader of the city as of 2026 USA"
      "Apple iPhone 16 Pro Battery Capacity mAh"
    """
    tokens: List[str] = [entity.name]

    # --- Attribute name ---
    tokens.append(attr.name)

    # --- Description carries type, unit, and temporal scope ---
    if attr.description:
        tokens.append(attr.description)
    elif config.include_unit and attr.unit:
        # Fallback: unit only when no description is provided
        tokens.append(attr.unit)

    # --- Entity disambiguation via sibling context (placed last) ---
    if config.max_context_cells > 0:
        ctx = _context_snippet(entity, attr.key, attr_key_map, config.max_context_cells)
        if ctx:
            ctx_values = [part.split(": ", 1)[-1] for part in ctx.split(" | ")]
            tokens.extend(ctx_values)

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

    Token order:
      1. Entity name
      2. Entity type hint (e.g. "city")
      3. Attribute names for all cells that still need retrieval
      4. Sibling context values for entity disambiguation (e.g. "Germany")
         placed last so attribute names dominate retrieval relevance while
         context still narrows the entity when needed.

    Descriptions are omitted to keep the query short — attribute names are
    sufficient for broad retrieval, and the LLM handles extraction from
    the returned documents.

    Example output:
      "Tokyo city Population Mayor Country GDP per Capita Japan"
      "Manchester city Country Population Population density Country GDP per Capita Councillor Bev Craig"
    """
    tokens: List[str] = [entity.name]

    # --- Entity type hint ---
    if entity_type:
        tokens.append(entity_type)

    # --- Attribute names for cells that still need retrieval ---
    missing_keys = {
        key for key, cell in entity.prefilled_values.items() if cell.is_missing()
    }
    target_attrs = [
        a for a in attributes
        if a.key not in entity.prefilled_values or a.key in missing_keys
    ]
    tokens.extend(a.name for a in target_attrs)

    # --- Entity disambiguation via sibling context (placed last) ---
    if config.max_context_cells > 0:
        ctx = _context_snippet(entity, "__none__", attr_key_map, config.max_context_cells)
        if ctx:
            ctx_values = [part.split(": ", 1)[-1] for part in ctx.split(" | ")]
            tokens.extend(ctx_values)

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