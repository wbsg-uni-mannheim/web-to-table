"""
usage_example.py

Demonstrates how each pipeline consumes the Web Retrieval Module.

Workflow:
  1. Run without TAVILY_API_KEY to inspect query strings for free.
  2. Set TAVILY_API_KEY and run once to populate the disk cache.
  3. All subsequent runs replay from cache at zero cost.

    python usage_example.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from dotenv import load_dotenv

# ---------------------------------------------------------------------------
# Path bootstrap — allows running from any working directory
# ---------------------------------------------------------------------------

sys.path.insert(0, str(Path(__file__).parent.parent))

from input_layer.models import (
    AttributeSchema,
    AttributeType,
    CellValue,
    Entity,
    InputMode,
    TableSpec,
)
from input_layer.normalizer import normalize_key
from web_retrieval import (
    TavilyRetriever,
    QueryConfig,
    retrieve_for_cells,
    retrieve_for_entities,
    format_context_for_prompt,
    build_exclusion_list,
)
from web_retrieval.query_builder import build_queries_for_spec


# ---------------------------------------------------------------------------
# Sample TableSpec (Cities dataset)
# ---------------------------------------------------------------------------

def make_sample_spec() -> TableSpec:
    """
    Build a small Cities TableSpec that exercises the key design challenges:

    - Disambiguation: two entities named "Berlin" disambiguated via name
      suffix and prefilled country value flowing into query context.
    - Head vs tail: Berlin (Germany) is a head entity; Berlin (New Hampshire)
      is a tail entity with much lower page views.
    - Partially filled: Country is pre-filled for both Berlin entities,
      leaving Population and Mayor to retrieve.
    - Fully missing: Paris has no prefilled values.
    """
    attributes = [
        AttributeSchema(
            name="Country",
            key=normalize_key("Country"),
            attr_type=AttributeType.CATEGORICAL,
            description="Country where the city is located.",
        ),
        AttributeSchema(
            name="Population",
            key=normalize_key("Population"),
            attr_type=AttributeType.NUMERICAL,
            unit="millions",
            description="Latest city population as reported in 2026, in millions.",
        ),
        AttributeSchema(
            name="Mayor",
            key=normalize_key("Mayor"),
            attr_type=AttributeType.CATEGORICAL,
            description="Current governing mayor or leader as of 2026.",
        ),
    ]

    entities = [
        # Head entity — country prefilled, Population + Mayor to retrieve
        Entity(
            name="Berlin (Berlin)",
            entity_type="city",
            prefilled_values={
                "country": CellValue(value="Germany", source="input"),
            },
        ),
        # Tail entity — same disambiguation pattern
        Entity(
            name="Berlin (New Hampshire)",
            entity_type="city",
            prefilled_values={
                "country": CellValue(value="United States", source="input"),
            },
        ),
        # # No prefilled values — all three attributes to retrieve
        # Entity(
        #     name="Tokyo",
        #     entity_type="city",
        # ),
    ]

    return TableSpec(
        entities=entities,
        attributes=attributes,
        input_mode=InputMode.PARTIAL_TABLE,
        table_title="World Cities 2026",
        entity_type="city",
    )


# ---------------------------------------------------------------------------
# Offline demo: inspect query strings without any API calls
# ---------------------------------------------------------------------------

def demo_query_construction(spec: TableSpec) -> None:
    """
    Print all query strings that would be sent to Tavily.
    Zero cost — use this to verify query quality before spending credits.
    """
    cfg = QueryConfig(max_context_cells=3, include_unit=True)

    print("=" * 60)
    print("OFFLINE: Query construction (no API calls)")
    print("=" * 60)

    print("\n--- Cell queries (Pipeline 1 / value-oriented) ---")
    cell_qs = build_queries_for_spec(spec, mode="cell", config=cfg)
    for entity_name, attr_queries in cell_qs.items():
        for attr_key, query in attr_queries.items():
            print(f"  [{entity_name} / {attr_key}]")
            print(f"    {query!r}")

    print("\n--- Entity queries (Pipeline 2+3 / record-oriented) ---")
    entity_qs = build_queries_for_spec(spec, mode="entity", config=cfg)
    for entity_name, query in entity_qs.items():
        print(f"  [{entity_name}]")
        print(f"    {query!r}")

    print()


# ---------------------------------------------------------------------------
# Live demo: Pipeline 1 — per-cell retrieval
# ---------------------------------------------------------------------------

# def demo_pipeline1(spec: TableSpec, retriever: TavilyRetriever) -> None:
#     """
#     retrieve_for_cells: one Tavily search per missing (entity, attribute) cell.

#     Call count: sum of missing cells across all entities.
#     For this spec: 2 (Berlin DE) + 2 (Berlin NH) + 3 (Paris) = 7 calls on
#     first run; 0 on subsequent runs (cache).
#     """
#     print("=" * 60)
#     print("Pipeline 1: retrieve_for_cells")
#     print("=" * 60)

#     cell_results = retrieve_for_cells(spec, retriever)

#     for entity_name, attr_map in cell_results.items():
#         print(f"\n  Entity: {entity_name!r}")
#         for attr_key, result in attr_map.items():
#             print(f"    Attribute: {attr_key!r}")
#             print(f"    Query:     {result.query!r}")
#             if result.error:
#                 print(f"    ERROR:     {result.error}")
#                 continue
#             print(
#                 f"    Docs: {len(result.results)} | "
#                 f"cached={result.cached} | "
#                 f"{result.retrieval_time_ms:.0f}ms"
#             )
#             # Show how context would be injected into an LLM prompt
#             context = format_context_for_prompt(result, top_k=2)
#             if context:
#                 preview = context[:400] + "..." if len(context) > 400 else context
#                 print(f"    --- Context preview ---\n{preview}")


# ---------------------------------------------------------------------------
# Live demo: Pipeline 2 / 3 — per-entity retrieval
# ---------------------------------------------------------------------------

def demo_pipeline2_3(spec: TableSpec, retriever: TavilyRetriever) -> None:
    """
    retrieve_for_entities: one Tavily search per entity covering all attributes.

    Call count: number of entities = 3 calls on first run; 0 on subsequent runs.
    Note: cell and entity queries are different strings so they cache separately.
    """
    print("=" * 60)
    print("Pipeline 2 / 3: retrieve_for_entities")
    print("=" * 60)

    entity_results = retrieve_for_entities(spec, retriever)
    print(entity_results)

    for entity_name, result in entity_results.items():
        print(f"\n  Entity: {entity_name!r}")
        print(f"  Query:  {result.query!r}")
        if result.error:
            print(f"  ERROR:  {result.error}")
            continue
        print(
            f"  Docs: {len(result.results)} | "
            f"cached={result.cached} | "
            f"{result.retrieval_time_ms:.0f}ms"
        )
        context = format_context_for_prompt(result, top_k=2)
        if context:
            preview = context[:400] + "..." if len(context) > 400 else context
            print(f"  --- Context preview ---\n{preview}")


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------

def main() -> None:
    spec = make_sample_spec()

    print(f"\nTableSpec: {spec.table_title!r}")
    print(f"Shape: {spec.n_entities} entities × {spec.n_attributes} attributes")
    print(f"Prefill density: {spec.get_prefilled_density():.0%}")
    print(f"Cells to fill: {len(spec.cells_to_fill())}\n")

    # Always show query construction — free, useful for sanity-checking
    demo_query_construction(spec)
    
    load_dotenv()
    api_key = os.environ.get("TAVILY_API_KEY", "")
    if not api_key:
        print(
            "TAVILY_API_KEY not set.\n"
            "Query construction shown above. Set the key to run live retrieval.\n"
        )
        return

    print("Exclusion list:", build_exclusion_list(spec.entity_type), "\n")

    retriever = TavilyRetriever(
        api_key=api_key,
        top_k=5,
        search_depth="advanced",
        cache_dir=".retrieval_cache",
        entity_type=spec.entity_type,
    )

    # demo_pipeline1(spec, retriever)
    print()
    demo_pipeline2_3(spec, retriever)
    print("\nDone.")


if __name__ == "__main__":
    main()