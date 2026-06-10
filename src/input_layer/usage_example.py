"""
usage_sample.py — Input Layer Usage Examples

Demonstrates the two input modes across three entry points:
  1. from_schema_entity_list()  — schema + bare entity list (Type 1 Input)
  2. from_partial_table()       — partially filled grid   (Type 2 Input)
  3. from_json_file()           — load either mode from a .json file

Also shows:
  - How to inspect a TableSpec
  - How to iterate cells_to_fill() as pipelines would
  - How to write a filled CellValue back via set_cell()
  - How InputValidationError surfaces bad input

Run:
    python usage_sample.py
"""

from __future__ import annotations

from .normalizer import from_schema_entity_list, from_partial_table
from .models import CellValue, TableSpec
from .validators import InputValidationError
from .json_loader import from_json_file


# ===========================================================================
# Helper
# ===========================================================================

def print_spec(spec: TableSpec, label: str) -> None:
    """Pretty-print a TableSpec summary."""
    print(f"\n{'='*60}")
    print(f"  {label}")
    print(f"{'='*60}")
    print(f"  Title      : {spec.table_title or '(none)'}")
    print(f"  Entity type: {spec.entity_type or '(none)'}")
    print(f"  Input mode : {spec.input_mode.value}")
    print(f"  Shape      : {spec.n_entities} entities × {spec.n_attributes} attributes")
    print(f"  Density    : {spec.get_prefilled_density():.0%} prefilled")
    print()

    # Attributes
    print("  Attributes:")
    for a in spec.attributes:
        meta = f"  [{a.attr_type.value}]"
        if a.unit:
            meta += f"  unit={a.unit}"
        if a.retrieval_hint:
            meta += f"  hint='{a.retrieval_hint}'"
        print(f"    • {a.name}{meta}")
    print()

    # Entities and their prefilled values
    print("  Entities:")
    for e in spec.entities:
        filled = {k: v.value for k, v in e.prefilled_values.items() if not v.is_missing()}
        print(f"    • {e.name}  prefilled={filled or '{}'}")
    print()

    # Cells still to fill
    to_fill = spec.cells_to_fill()
    print(f"  Cells to fill ({len(to_fill)}):")
    for entity_name, attr_key in to_fill[:8]:          # cap at 8 for readability
        print(f"    ({entity_name!r}, {attr_key!r})")
    if len(to_fill) > 8:
        print(f"    ... and {len(to_fill) - 8} more")


# ===========================================================================
# Example 1 — Type 1 Input: Schema + Entity List
# Dataset: Winter Olympics Athletes (Milan-Cortina 2026)
# ===========================================================================

def example_schema_entity_list() -> None:
    schema = [
        {
            "name": "Discipline",
            "attr_type": "categorical",
            "retrieval_hint": "olympic sport discipline 2026",
        },
        {
            "name": "Country",
            "attr_type": "categorical",
            "retrieval_hint": "nationality country represented",
        },
        {
            "name": "Medal",
            "attr_type": "categorical",
            "retrieval_hint": "Milan-Cortina 2026 medal gold silver bronze",
        },
        {
            "name": "Finishing Time",
            "attr_type": "numerical",
            "unit": "seconds",
            "retrieval_hint": "official race time Milan-Cortina 2026",
        },
        {
            "name": "Age at Competition",
            "attr_type": "numerical",
            "unit": "years",
            "retrieval_hint": "athlete age February 2026",
        },
    ]

    # Disambiguated names in the name field itself — no aliases needed.
    entities = [
        {"name": "Mikaela Shiffrin (USA)", "entity_type": "athlete"},
        {"name": "Marco Odermatt (SUI)",   "entity_type": "athlete"},
        {"name": "Eileen Gu (CHN)",        "entity_type": "athlete"},
    ]

    spec = from_schema_entity_list(
        schema,
        entities,
        table_title="Milan-Cortina 2026 — Selected Athletes",
        entity_type="athlete",
    )

    print_spec(spec, "Example 1 — Schema + Entity List (Winter Olympics Athletes)")


# ===========================================================================
# Example 2 — Type 2 Input: Partial Table
# Dataset: World Cities
# Shows how prefilled values are carried through and cells_to_fill() shrinks.
# ===========================================================================

def example_partial_table() -> None:
    partial_table = {
        "schema": [
            {"name": "Country",     "attr_type": "categorical"},
            {"name": "Population",  "attr_type": "numerical", "unit": "millions",
             "retrieval_hint": "city population 2026"},
            {"name": "Mayor",       "attr_type": "categorical",
             "retrieval_hint": "current mayor 2026"},
            {"name": "Area (km²)",  "attr_type": "numerical", "unit": "km²"},
            {"name": "Founded Year","attr_type": "temporal"},
        ],
        "entities": [
            {
                # Disambiguated name; Country prefilled to guide retrieval.
                "name": "Berlin (Germany)",
                "entity_type": "city",
                "values": {
                    "Country": "Germany",
                    "Population": 3.645,
                },
            },
            {
                # Tail entity — low pageviews, tests retrieval vs. memorisation.
                "name": "Berlin (NH, USA)",
                "entity_type": "city",
                "values": {
                    "Country": "USA",
                },
            },
            {
                "name": "Paris (France)",
                "entity_type": "city",
                "values": {
                    "Country": "France",
                    "Population": 2.161,
                    "Founded Year": "~250 BC",
                },
            },
        ],
    }

    spec = from_partial_table(
        partial_table,
        table_title="World Cities 2026",
        entity_type="city",
    )

    print_spec(spec, "Example 2 — Partial Table (World Cities)")


# ===========================================================================
# Example 3 — Load from JSON file
# Mirrors Example 2 but reads from disk, as pipelines will in practice.
# ===========================================================================

def example_json_file() -> None:
    import json, tempfile, os

    # Build the same partial table dict and write it to a temp file,
    # simulating a real .json input file supplied by the user.
    data = {
        "table_title": "Consumer Electronics 2026",
        "entity_type": "smartphone",
        "partial_table": {
            "schema": [
                {"name": "Brand",        "attr_type": "categorical"},
                {"name": "RAM (GB)",     "attr_type": "numerical", "unit": "GB",
                 "retrieval_hint": "RAM memory GB spec sheet 2026"},
                {"name": "Storage (GB)", "attr_type": "numerical", "unit": "GB"},
                {"name": "Release Date", "attr_type": "temporal",
                 "retrieval_hint": "official release date 2026"},
                {"name": "Price (USD)",  "attr_type": "numerical", "unit": "USD",
                 "retrieval_hint": "retail price USD launch 2026"},
            ],
            "entities": [
                {
                    "name": "Samsung Galaxy S26 Ultra",
                    "entity_type": "smartphone",
                    "values": {"Brand": "Samsung"},
                },
                {
                    "name": "Apple iPhone 18 Pro",
                    "entity_type": "smartphone",
                    "values": {"Brand": "Apple", "Release Date": "September 2026"},
                },
                {
                    # Tail entity — obscure device, tests retrieval quality.
                    "name": "Fairphone 6",
                    "entity_type": "smartphone",
                    "values": {"Brand": "Fairphone"},
                },
            ],
        },
    }

    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".json", delete=False, encoding="utf-8"
    ) as f:
        json.dump(data, f, indent=2)
        tmp_path = f.name

    try:
        spec = from_json_file(tmp_path)
        print_spec(spec, "Example 3 — Loaded from JSON File (Consumer Electronics)")
    finally:
        os.unlink(tmp_path)


# ===========================================================================
# Example 4 — Simulated pipeline: read cells_to_fill, write results back
# Shows how a pipeline would consume TableSpec and write CellValues via set_cell.
# ===========================================================================

def example_pipeline_simulation() -> None:
    spec = from_schema_entity_list(
        schema=[
            {"name": "Capital",    "attr_type": "categorical"},
            {"name": "Population", "attr_type": "numerical", "unit": "millions",
             "retrieval_hint": "country population 2026 millions"},
            {"name": "GDP (USD trillion)", "attr_type": "numerical", "unit": "USD trillion",
             "retrieval_hint": "GDP nominal USD trillion 2026"},
        ],
        entities=[
            {"name": "Germany", "entity_type": "country"},
            {"name": "France",  "entity_type": "country"},
            {"name": "Andorra", "entity_type": "country"},   # tail entity
        ],
        table_title="European Countries 2026",
        entity_type="country",
    )

    print(f"\n{'='*60}")
    print("  Example 4 — Pipeline Simulation (European Countries)")
    print(f"{'='*60}")
    print(f"  Cells to fill before pipeline: {len(spec.cells_to_fill())}")

    # Simulate what Pipeline 1 / Pipeline 2 would do after retrieval + LLM extraction.
    # In real code this loop body is replaced by a Tavily call + LLM extraction.
    mock_results = {
        ("Germany", "capital"):           ("Berlin",  0.99),
        ("Germany", "population"):        (84.4,      0.95),
        ("Germany", "gdp_usd_trillion"):  (4.46,      0.90),
        ("France",  "capital"):           ("Paris",   0.99),
        ("France",  "population"):        (68.2,      0.95),
        ("France",  "gdp_usd_trillion"):  (3.13,      0.88),
        ("Andorra", "capital"):           ("Andorra la Vella", 0.97),
        ("Andorra", "population"):        (None,      0.0),   # null — no reliable source
        ("Andorra", "gdp_usd_trillion"):  (0.0037,    0.60),
    }

    for entity_name, attr_key in spec.cells_to_fill():
        result = mock_results.get((entity_name, attr_key))
        if result is None:
            continue
        value, confidence = result
        spec.set_cell(
            entity_name,
            attr_key,
            CellValue(value=value, source="llm", confidence=confidence),
        )

    print(f"  Cells to fill after pipeline:  {len(spec.cells_to_fill())}")
    print(f"  Final density: {spec.get_prefilled_density():.0%}")
    print()

    # Print final table state
    attr_keys  = spec.attribute_keys
    attr_names = [a.name for a in spec.attributes]
    col_w = 22

    header = f"  {'Entity':<28}" + "".join(f"{n:<{col_w}}" for n in attr_names)
    print(header)
    print("  " + "-" * (28 + col_w * len(attr_names)))

    for e in spec.entities:
        row = f"  {e.name:<28}"
        for key in attr_keys:
            cell = e.get_cell(key)
            if cell is None or cell.is_missing():
                val_str = "NULL"
            else:
                val_str = str(cell.value)
                if cell.confidence is not None:
                    val_str += f" ({cell.confidence:.0%})"
            row += f"{val_str:<{col_w}}"
        print(row)


# ===========================================================================
# Example 5 — Validation errors surface cleanly
# ===========================================================================

def example_validation_errors() -> None:
    print(f"\n{'='*60}")
    print("  Example 5 — Validation Error Handling")
    print(f"{'='*60}")

    cases = [
        (
            "Empty schema",
            lambda: from_schema_entity_list([], ["Germany"]),
        ),
        (
            "Duplicate entity names",
            lambda: from_schema_entity_list(
                [{"name": "Capital", "attr_type": "categorical"}],
                ["Germany", "Germany"],
            ),
        ),
        (
            "Invalid attribute type",
            lambda: from_schema_entity_list(
                [{"name": "Population", "attr_type": "badtype"}],
                ["Germany"],
            ),
        ),
        (
            "Partial table references unknown attribute",
            lambda: from_partial_table({
                "schema": [{"name": "Capital", "attr_type": "categorical"}],
                "entities": [{"name": "Germany", "values": {"NonExistent": "Berlin"}}],
            }),
        ),
        (
            "set_cell with unknown entity",
            lambda: _set_cell_unknown_entity(),
        ),
    ]

    for label, fn in cases:
        try:
            fn()
            print(f"  [UNEXPECTED PASS] {label}")
        except InputValidationError as e:
            print(f"  [InputValidationError] {label}")
            print(f"    field={e.field!r}  msg={e}")
        except KeyError as e:
            print(f"  [KeyError] {label}: {e}")


def _set_cell_unknown_entity() -> None:
    spec = from_schema_entity_list(
        [{"name": "Capital", "attr_type": "categorical"}],
        ["Germany"],
    )
    spec.set_cell("NonExistent", "capital", CellValue(value="X", source="llm"))


# ===========================================================================
# Main
# ===========================================================================

if __name__ == "__main__":
    example_schema_entity_list()
    example_partial_table()
    example_json_file()
    example_pipeline_simulation()
    example_validation_errors()