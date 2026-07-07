"""
few_shots.py

Type-conditional few-shot examples for Pipeline 1's single-attribute
extraction prompt.

Mirrors p2_record_oriented/few_shots.py but each example shows extraction
for ONE attribute only — matching the single _LLMAttribute output schema
P1 uses.

The fallback for unknown entity types is the "city" example.
"""

from __future__ import annotations

from typing import Dict

_FEW_SHOT_EXAMPLES: Dict[str, str] = {

    # ------------------------------------------------------------------
    # City
    # ------------------------------------------------------------------
    "city": """
EXAMPLE (entity_type = city, attribute = population):

Entity: Example City
Context: Country = Germany

Attribute to extract:
- Population (key: population, type: numerical, unit: millions, fusion: recency_precision)
  Description: Latest city population as reported in 2026, in millions.

Sources provided:
[Source 1] City of Example — Official Site (https://example-city.gov)
  Example City had a population of 1,234,567 as of the 2025 census.

[Source 2] World Data (https://worlddata.example.com)
  Example City population: approximately 1.2 million (2024 estimate).

Expected JSON output:
{
  "candidates": [
    {"source_index": 1, "source_url": "https://example-city.gov",
     "raw_value": 1234567, "unit": "absolute", "timestamp": "2025"},
    {"source_index": 2, "source_url": "https://worlddata.example.com",
     "raw_value": 1.2, "unit": "millions", "timestamp": "2024"}
  ],
  "fused_value": 1.234567,
  "confidence": 0.85,
  "fusion_method": "recency_precision",
  "rationale": "Source 1 is more recent (2025) and more precise; normalised 1,234,567 to 1.234567 millions.",
  "winning_source_url": "https://example-city.gov",
  "null_reason": null
}
""",

    # ------------------------------------------------------------------
    # Consumer electronics product
    # ------------------------------------------------------------------
    "product": """
EXAMPLE (entity_type = product, attribute = battery_capacity):

Entity: ExamplePhone Pro
Context: Brand = ExampleBrand

Attribute to extract:
- Battery Capacity (key: battery_capacity, type: numerical, unit: mAh, fusion: recency_precision)
  Description: Battery capacity in mAh.

Sources provided:
[Source 1] GSMArena (https://gsmarena.com/example_phone)
  ExamplePhone Pro — Battery: 5000 mAh.

[Source 2] Manufacturer spec sheet (https://example-brand.com/specs)
  ExamplePhone Pro: 5000 mAh battery.

Expected JSON output:
{
  "candidates": [
    {"source_index": 1, "source_url": "https://gsmarena.com/example_phone",
     "raw_value": 5000, "unit": "mAh", "timestamp": null},
    {"source_index": 2, "source_url": "https://example-brand.com/specs",
     "raw_value": 5000, "unit": "mAh", "timestamp": null}
  ],
  "fused_value": 5000,
  "confidence": 0.98,
  "fusion_method": "recency_precision",
  "rationale": "Both sources agree on 5000 mAh; manufacturer spec preferred as winning source.",
  "winning_source_url": "https://example-brand.com/specs",
  "null_reason": null
}
""",

    # ------------------------------------------------------------------
    # Winter Olympics athlete
    # ------------------------------------------------------------------
    "athlete": """
EXAMPLE (entity_type = athlete, attribute = medals_won):

Entity: Example Athlete
Context: Country Represented = Norway, Discipline = Cross-Country Skiing

Attribute to extract:
- Medals Won (key: medals_won, type: numerical, unit: count, fusion: recency_precision)
  Description: Total medals won at Milan-Cortina 2026.

Sources provided:
[Source 1] Olympics.com (https://olympics.com/athlete/example)
  Example Athlete won 2 gold medals at the 2026 Winter Olympics representing Norway.

[Source 2] FIS records (https://fis-ski.com/athlete/example)
  Example Athlete — 2026 Winter Olympics medals: 2 (gold).

Expected JSON output:
{
  "candidates": [
    {"source_index": 1, "source_url": "https://olympics.com/athlete/example",
     "raw_value": 2, "unit": "count", "timestamp": "2026"},
    {"source_index": 2, "source_url": "https://fis-ski.com/athlete/example",
     "raw_value": 2, "unit": "count", "timestamp": "2026"}
  ],
  "fused_value": 2,
  "confidence": 0.99,
  "fusion_method": "recency_precision",
  "rationale": "Both sources agree on 2 medals at the 2026 Games.",
  "winning_source_url": "https://olympics.com/athlete/example",
  "null_reason": null
}
""",
}

_FALLBACK_ENTITY_TYPE = "city"


def get_few_shot(entity_type: str) -> str:
    """
    Return the few-shot example string for the given entity type.
    Falls back to the city example for unknown entity types.
    """
    return _FEW_SHOT_EXAMPLES.get(
        entity_type.strip().lower(),
        _FEW_SHOT_EXAMPLES[_FALLBACK_ENTITY_TYPE],
    )
