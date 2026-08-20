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
  "Berlin (New Hampshire)". Only easy and medium-categorical attributes
  are used as disambiguation context, easy prioritized over medium: hard
  attributes and medium numerical/boolean attributes are inference-prone
  or time-sensitive and make weak, volatile disambiguation signal.
- P1 (cell) queries for boolean attributes use the authored schema
  description, naturalized so "True if ..." phrasing reads as
  "whether ..." (e.g. "whether population exceeds that of the country's
  capital city"). Non-boolean attributes use the attribute name only,
  to keep queries concise.
- P2 (entity) queries string together attribute *names* only (e.g.
  "Country, Founding Year, Continent, Population, ..."), not full
  descriptions. Names are short enough across all three benchmark
  domains (product/city/athlete, 8 attributes each) to keep the sentence
  readable, while full descriptions per attribute would make an
  8-attribute query unreadably long and dilute its semantic focus. The
  downstream LLM extraction step still reads the full retrieved
  documents and the schema descriptions to pull out individual
  attributes precisely.
- Excludes already-prefilled cells (value present, incl. explicit null)
  from query generation, since those are either filled or confirmed to
  have no value.
- Per-domain time clause ("as of {year}" / "at Olympic {year}" / none)
  is applied consistently in both cell- and entity-level queries.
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
        entity disambiguation. Set to 0 to disable context injection.
    reference_year: temporal anchor used in P2 overview queries and in
        the per-domain year clause (this thesis's benchmark is pinned to
        2026; override for other years).
    """
    max_context_cells: int = 3
    reference_year: str = "2026"


_DEFAULT_CONFIG = QueryConfig()

# Sentinel for "no attribute to exclude" — used by build_entity_query when
# collecting disambiguation context for the whole entity rather than for
# one specific cell. Not a value normalize_key() can ever produce, since
# AttributeSchema.name is validated non-empty.
_NO_EXCLUDE = "__entity_level__"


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
    Collect up to `max_cells` prefilled sibling "name value" strings usable
    for entity disambiguation, e.g. ["founding year 1984", "mayor John Smith"].
    Naming the attribute alongside its value keeps the clause parseable
    when values alone are ambiguous (a bare year or name says little).

    Only cells with an actual value are eligible (a prefilled key with
    value=None is a confirmed non-answer, not disambiguation signal), and
    the attribute currently being queried is excluded to avoid circular
    hints.

    Difficulty gates which attributes are informative enough to use:
      - easy:   single-answer, time-stable, directly useful for disambiguation.
      - medium: usually stable, some with inference nature — still usable context.
      - hard:   time-sensitive/inferred/comparative — excluded entirely,
                weak and volatile disambiguation signal.
    All easy and medium attributes are eligible regardless of type (not
    just categorical): restricting to categorical would give datasets
    with fewer categorical attributes weaker, unevenly-sized disambiguation
    context. Easy values are prioritized over medium when truncating to
    max_cells.
    """
    easy: List[str] = []
    medium: List[str] = []

    for key, cell in entity.prefilled_values.items():
        if key == exclude_key or cell.value is None:
            continue
        schema = attr_key_map.get(key)
        if schema is None:
            continue
        entry = f"{schema.name.lower()} {cell.value}"
        if schema.difficulty == "easy":
            easy.append(entry)
        elif schema.difficulty == "medium":
            medium.append(entry)

    return (easy + medium)[:max_cells]


def _naturalize_description(description: str) -> str:
    """
    Rewrite schema-style boolean descriptions ("True if ...") into a
    natural-language clause ("whether ..."), so P1 queries stay
    grammatical regardless of attribute type without any per-attribute
    authoring. Non-boolean descriptions, or boolean descriptions not
    written in "True if ..." form, pass through unchanged.
    """
    prefix = "True if "
    if description.startswith(prefix):
        return "whether " + description[len(prefix):]
    return description


def _lowercase_first(text: str) -> str:
    """
    Lowercase only the first character, leaving the rest untouched.
    Used to drop a schema-authored capital when a name/description is
    embedded mid-sentence (e.g. after "Provide whether ...").
    """
    return text[0].lower() + text[1:] if text else text


def _boolean_clause(attr: AttributeSchema) -> str:
    """
    Build the natural-language clause for a boolean attribute, e.g.
    "whether population exceeds that of the country's capital city".

    Prefers the authored description — descriptions are written as
    precise "True if ..." definitional sentences, so naturalizing them
    is both grammatical and unambiguous. Falls back to the bare
    (lowercased) attribute name only if no description was supplied.
    """
    if attr.description:
        return _naturalize_description(attr.description)
    return f"whether {_lowercase_first(attr.name)}"


def _year_clause(entity_type: str, config: QueryConfig) -> str:
    """
    Per-domain reference-time phrasing, inserted into the sentence body
    (leading space included, no trailing punctuation).
      city:    " as of {year}"
      athlete: " as of the {year} Winter Olympics"
      product: ""  (no year mention — product attributes are launch-time
                    specs, not time-sensitive facts, so "as of 2026" is
                    misleading)

    Athlete uses "as of", not "at Olympic {year}": "at" reads as scoping
    the attribute to that single Games (e.g. "Olympic Appearances at
    Olympic 2026" misreads as events within the 2026 Games rather than
    the cumulative career count through 2026). "as of" is unambiguously
    a temporal anchor, correct for both cumulative attributes (Olympic
    Appearances) and Games-specific ones (Discipline, Medals Won 2026).
    """
    if entity_type == "city":
        return f" as of {config.reference_year}"
    if entity_type == "athlete":
        return f" as of the {config.reference_year} Winter Olympics"
    return ""


def _disambiguation_suffix(
    entity: Entity,
    exclude_key: str,
    attr_key_map: Dict[str, AttributeSchema],
    config: QueryConfig,
) -> str:
    """Shared 'For disambiguation: ...' suffix for both query modes."""
    if config.max_context_cells <= 0:
        return ""
    ctx_values = _context_values(entity, exclude_key, attr_key_map, config.max_context_cells)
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
    """
    Build a single-attribute retrieval query for Pipeline 1 (value-oriented).

    Example outputs:
      "Provide Population for the city Manchester as of 2026. For
      disambiguation: United Kingdom."
      "Provide Olympic Appearances for the athlete ABC as of the 2026
      Winter Olympics."
      "Provide whether population exceeds that of the country's capital
      city for the city Manchester as of 2026. For disambiguation:
      United Kingdom."
    """
    subject = f"the {entity.entity_type} {entity.name}" if entity.entity_type else entity.name

    clause = _boolean_clause(attr) if attr.attr_type == "boolean" else attr.name

    sentence = f"Provide {clause} for {subject}" + _year_clause(entity.entity_type, config) + "."
    sentence += _disambiguation_suffix(entity, attr.key, attr_key_map, config)
    return sentence


def build_entity_query(
    entity: Entity,
    attributes: List[AttributeSchema],
    attr_key_map: Dict[str, AttributeSchema],
    *,
    config: QueryConfig = _DEFAULT_CONFIG,
) -> str:
    """
    Build a simple natural-language overview query for a single entity.

    Used by Pipeline 2 (record-oriented) and Pipeline 3 (agent-oriented).

    Only attribute *names* are strung together here, not descriptions:
    across all three benchmark domains names are short enough to keep 
    the sentence readable, whereas stringing together 8 full 
    descriptions would produce an unreadably long, semantically 
    diluted query. The retrieved web chunks are read in full by the 
    downstream LLM extraction step, which also has access to the full
    attribute descriptions, so the query only needs to point retrieval
    at the right topics, not spell out every nuance.

    Only attributes not yet prefilled for this entity are named (already
    prefilled or confirmed-null cells are excluded), so Type II (partial
    table) inputs generate a more targeted query than Type I (schema +
    entity list). Uses the entity's own entity_type (not the table-level
    default), so a per-row type override is respected if one was supplied.
    The per-domain time clause is applied the same way as in cell queries
    (e.g. omitted for product, since specs aren't time-sensitive).

    Example outputs:
      "Provide the following information about the city Manchester as of
      2026: Country, Founding Year, Continent, Population, Population
      Density, Mayor, Higher Population Than Capital, GDP per Capita
      Trend 2025 - 2026. For disambiguation: United Kingdom."
      "Provide the following information about the product Apple iPhone
      16 Pro: Launch OS, Battery Capacity, Screen Area, Chipset, GPU,
      GPU Designer, Larger Screen Than Predecessor, Battery Capacity
      Difference To Predecessor."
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

    sentence += _disambiguation_suffix(entity, _NO_EXCLUDE, attr_key_map, config)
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
                entity, spec.attributes, attr_key_map, config=config,
            )
            for entity in spec.entities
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