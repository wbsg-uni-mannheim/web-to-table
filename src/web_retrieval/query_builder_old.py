"""
query_builder.py

Query construction layer between the Input Layer and Retrieval Layer.

Given a normalized TableSpec, this module generates retrieval queries for
missing table values while remaining independent of the original input format.

Supported query modes:
- Cell-level queries: one query per missing (entity, attribute) pair for
  targeted value retrieval.
- Entity-level queries: one query per entity for broader record-oriented
  retrieval.

Queries are built as natural-language sentences rather than keyword-
concatenated strings. This aligns with Exa's neural (embeddings-based)
search, which is designed for long, semantically rich descriptions rather
than keyword strings, and incidentally reduces the odds of unintended
language filtering on multi-hop, keyword-style queries.

Key features:
- Uses entity names as the primary retrieval anchor.
- Incorporates prefilled sibling values, phrased as a natural
  disambiguation clause, to distinguish e.g. "Berlin (Berlin)" from
  "Berlin (New Hampshire)".
- P1 (cell) queries include the attribute description (temporal scope,
  unit, etc. already baked in by the schema author), naturalized so
  boolean "True if ..." schema phrasing reads as "whether ...".
- P2 (entity) queries string together attribute *names* only (e.g.
  "Country, Founding Year, Continent, Population, ..."), not full
  descriptions. Names are short enough across all three benchmark
  domains (product/city/athlete, 8 attributes each) to keep the sentence
  readable, while full descriptions per attribute would make an
  8-attribute query unreadably long and dilute its semantic focus. The
  downstream LLM extraction step still reads the full retrieved
  documents and the schema descriptions to pull out individual
  attributes precisely.
- Excludes already populated cells from cell-level query generation.
- Produces plain-text queries ready for consumption by retrieval modules.

The module operates solely on the TableSpec abstraction and serves as the
interface between normalized table representations and downstream retrieval
components.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Set

from input_layer.models import AttributeSchema, Entity, TableSpec


# ---------------------------------------------------------------------------
# Query config
# ---------------------------------------------------------------------------

@dataclass
class QueryConfig:
    """
    Tunable knobs for query construction.

    max_context_cells: how many prefilled sibling cells to include for
        entity disambiguation. Set to 0 to disable context injection.
    include_unit: whether to fall back to a unit-based clause in P1
        queries when no attribute description is available.
    reference_year: temporal anchor used in P2 overview queries (this
        thesis's benchmark is pinned to 2026; override for other years).
    """
    max_context_cells: int = 3
    include_unit: bool = True
    reference_year: str = "2026"


_DEFAULT_CONFIG = QueryConfig()


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _context_values(
    entity: Entity,
    exclude_key: str,
    attr_key_map: Dict[str, AttributeSchema],
    max_cells: int,
) -> List[str]:
    """
    Collect up to `max_cells` prefilled sibling values usable for entity
    disambiguation, e.g. ["New Hampshire", "USA"].

    Only non-missing cells are used, the attribute currently being queried
    is excluded to avoid circular hints, and purely numerical attributes
    are skipped since they offer weak, volatile disambiguation signal
    (e.g. a stale population figure should not anchor a search query).
    """
    WEAK_TYPES = {"numerical"}  # extend if needed, e.g. {"numerical", "embedding"}

    values: List[str] = []
    for key, cell in entity.prefilled_values.items():
        if key == exclude_key or cell.is_missing():
            continue
        schema = attr_key_map.get(key)
        if schema is None or schema.attr_type in WEAK_TYPES:
            continue
        values.append(str(cell.value))
        if len(values) >= max_cells:
            break
    return values


def _naturalize_description(description: str) -> str:
    """
    Rewrite schema-style boolean descriptions ("True if ...") into a
    natural-language clause ("whether ..."), so P1 queries stay
    grammatical regardless of attribute type without any per-attribute
    authoring. Non-boolean descriptions pass through unchanged.
    """
    prefix = "True if "
    if description.startswith(prefix):
        return "whether " + description[len(prefix):]
    return description


def _capitalize_first(text: str) -> str:
    """
    Capitalize only the first character, leaving the rest untouched.
    str.capitalize() lowercases the remainder of the string, which would
    mangle acronyms that legitimately appear mid-description across the
    three benchmark domains (e.g. "GPU", "GDP", "SoC", "USA").
    """
    return text[0].upper() + text[1:] if text else text


def _lowercase_first(text: str) -> str:
    """
    Lowercase only the first character, leaving the rest untouched.
    Schema descriptions are authored as standalone sentence fragments and
    so often start capitalized (e.g. "Current mayor ..."); once embedded
    mid-sentence after "The ", that leading capital needs to drop back
    down (-> "The current mayor ...").
    """
    return text[0].lower() + text[1:] if text else text


def _article(word: str) -> str:
    """
    Return the correct English indefinite article ("a"/"an") for `word`,
    based on whether it starts with a vowel sound. Good enough for the
    plain entity-type strings used across the three benchmark domains
    (e.g. "city", "athlete", "product").
    """
    return "an" if word[:1].lower() in "aeiou" else "a"


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def _year_clause(entity_type: str, config: QueryConfig) -> str:
    """
    Per-domain reference-time phrasing, inserted into the sentence body
    (leading space included, no trailing punctuation).
      city:    " as of {year}"
      athlete: " at Olympic {year}"
      product: ""  (no year mention)
    """
    if entity_type == "city":
        return f" as of {config.reference_year}"
    if entity_type == "athlete":
        return f" at Olympic {config.reference_year}"
    return ""


def _disambiguation_suffix(
    entity: Entity,
    exclude_key: str,
    attr_key_map: Dict[str, AttributeSchema],
    config: QueryConfig,
) -> str:
    """Shared 'For disambiguation: ...' suffix, matching build_entity_query."""
    if config.max_context_cells <= 0:
        return ""
    ctx_values = _context_values(entity, exclude_key, attr_key_map, config.max_context_cells)
    if not ctx_values:
        return ""
    return f" For disambiguation: {', '.join(ctx_values)}."


# Boolean attribute name -> sentence body template (no year, no trailing
# punctuation, no disambiguation — those are appended uniformly below).
_BOOLEAN_TEMPLATES: Dict[str, str] = {
    "population exceeds national capital":
        "Provide whether the {entity_type} {name}'s population exceeds national capital",
    "represent birth country":
        "Provide whether the {entity_type} {name} represented birth country",
    "country ranked above host country":
        "Provide whether the {entity_type} {name}'s country ranked above host country",
    "larger screen than predecessor":
        "Provide whether the {entity_type} {name}'s screen is larger than predecessor",
}


def _boolean_query(
    entity: Entity,
    attr: AttributeSchema,
    attr_key_map: Dict[str, AttributeSchema],
    config: QueryConfig,
) -> Optional[str]:
    template = _BOOLEAN_TEMPLATES.get(attr.name)
    if template is None:
        return None

    body = template.format(entity_type=entity.entity_type, name=entity.name)
    body += _year_clause(entity.entity_type, config)
    sentence = body + "."
    sentence += _disambiguation_suffix(entity, attr.key, attr_key_map, config)
    return sentence

# Non-boolean attribute names whose literal name reads redundantly once
# _year_clause appends "at Olympic {year}" (e.g. "olympic appearances" ->
# "...olympic appearances ... at Olympic 2026"). Values are trimmed/reworded
# forms of the same attribute name — no new info from attr.description.
_CLAUSE_OVERRIDES: Dict[str, str] = {
    "olympic appearances": "the number of Olympic Games attended, including 2026",
    "olympic medals 2026": "medals won",
}

# Attribute names for which the year clause should be omitted entirely —
# the clause text already carries the necessary time scope on its own,
# so appending "at Olympic {year}" would be redundant or contradictory.
_SKIP_YEAR_CLAUSE: Set[str] = {
    "olympic appearances",
}

def _clause_for(attr: AttributeSchema) -> str:
    return _CLAUSE_OVERRIDES.get(attr.name, attr.name)

def build_cell_query(
    entity: Entity,
    attr: AttributeSchema,
    attr_key_map: Dict[str, AttributeSchema],
    *,
    config: QueryConfig = _DEFAULT_CONFIG,
) -> str:

    if attr.attr_type == "boolean":
        boolean_query = _boolean_query(entity, attr, attr_key_map, config=config)
        if boolean_query is not None:
            return boolean_query

    subject = f"the {entity.entity_type} {entity.name}" if entity.entity_type else entity.name

    clause = _clause_for(attr)
    if attr.attr_type == "boolean":
        clause = f"whether {clause}"

    year_clause = "" if attr.name in _SKIP_YEAR_CLAUSE else _year_clause(entity.entity_type, config)
    sentence = f"Provide {clause} for {subject}" + year_clause + "."
    sentence += _disambiguation_suffix(entity, attr.key, attr_key_map, config)
    return sentence


def build_entity_query(
    entity: Entity,
    attributes: List[AttributeSchema],
    attr_key_map: Dict[str, AttributeSchema],
    *,
    config: QueryConfig = _DEFAULT_CONFIG,
    entity_type: str = "",
) -> str:
    """
    Build a natural-language overview query for a single entity.

    Used by Pipeline 2 (record-oriented / IE + DI) and Pipeline 3 (agentic).

    Shape:
      "Give me an overview as of {year} of {entity name}[, a {entity_type}],
      covering {attribute names, ...}. For disambiguation: {values}."

    Only attribute *names* are strung together here, not descriptions:
    across all three benchmark domains (product: 8 attrs, city: 8 attrs,
    athlete: 8 attrs) names are short enough to keep the sentence
    readable ("Country, Founding Year, Continent, Population, Population
    Density, Mayor, Higher Population Than Capital, GDP per Capita
    Trend"), whereas stringing together 8 full descriptions would produce
    an unreadably long, semantically diluted query. The retrieved
    documents are read in full by the downstream LLM extraction step,
    which also has access to the full attribute descriptions, so the
    query only needs to point retrieval at the right topics, not spell
    out every nuance.

    Only attributes still missing for this entity are named (already
    prefilled cells are excluded), so Type II (partial table) inputs
    generate a more targeted query than Type I (schema + entity list).

    Example outputs:
      "Provide a 2026 overview of the city Manchester, covering
      Country, Founding Year, Continent, Population, Population Density,
      Mayor, Higher Population Than Capital, Country GDP per Capita Trend 2025 -
      2026. For disambiguation: United Kingdom."
      "Provide a 2026 overview of the product Apple iPhone 16 Pro, covering
      Launch OS, Battery Capacity, Screen Area, Chipset, GPU,
      GPU Designer, Larger Screen Than Predecessor, Battery Capacity
      Difference to Predecessor."
    """
    missing_keys = {
        key for key, cell in entity.prefilled_values.items() if cell.is_missing()
    }
    target_attrs = [
        a for a in attributes
        if a.key not in entity.prefilled_values or a.key in missing_keys
    ]
    attr_names = [a.name for a in target_attrs]

    sentence = f"Provide the following information about the {entity_type} {entity.name} as of {config.reference_year}: "
    if attr_names:
        sentence += f"{', '.join(attr_names)}"
    sentence += "."

    if config.max_context_cells > 0:
        ctx_values = _context_values(entity, "__none__", attr_key_map, config.max_context_cells)
        if ctx_values:
            sentence += f" For disambiguation: {', '.join(ctx_values)}."

    return sentence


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