"""
few_shots.py

Type-conditional few-shot examples for Pipeline 2's combined IE + DI prompt.

One example per entity type (city, product, athlete) matching the three
benchmark datasets defined in the project spec. Each example shows the LLM:
  - How to extract candidates per source with provenance fields.
  - How to apply the correct fusion method per attribute type.
  - How to emit the exact JSON structure the parser expects.

Adding a new entity type: add a key to _FEW_SHOT_EXAMPLES below.
The fallback for unknown entity types is the "city" example.
"""

from __future__ import annotations

from typing import Dict

_FEW_SHOT_EXAMPLES: Dict[str, str] = {

    # ------------------------------------------------------------------
    # City
    # ------------------------------------------------------------------
  "city": """
EXAMPLE (entity_type = city):

Sources provided:
[Source 1] City of Example — Official Site (https://example-city.gov)
Example City had a population of 1,234,567 as of the 2025 census. The current
mayor is Jane Smith, who took office in January 2024. The city covers 892 km².

[Source 2] World Data (https://worlddata.example.com)
Example City population: approximately 1.2 million (2024 estimate). Mayor: Jane Smith.
Note: the previous mayor, Bob Jones, served until 2023.

Schema:
- Population (key: population, type: numerical, unit: millions, fusion: recency_precision)
  Description: Latest city population in millions.
- Mayor (key: mayor, type: categorical, fusion: majority_vote)
  Description: Current governing mayor as of 2026.
- GDP per Capita (key: gdp_per_capita, type: numerical, unit: thousands USD, fusion: recency_precision)
  Description: City GDP per capita in thousands USD, most recent figure.

Expected JSON output:
{
  "attributes": {
    "population": {
      "candidates": [
        {"source_index": 1, "source_url": "https://example-city.gov", "raw_value": 1.234567, "unit": "millions", "timestamp": "2025"},
        {"source_index": 2, "source_url": "https://worlddata.example.com", "raw_value": 1.2, "unit": "millions", "timestamp": "2024"}
      ],
      "fused_value": 1.234567,
      "confidence": 0.85,
      "fusion_method": "recency_precision",
      "rationale": "Source 1 is more recent (2025 census) and more precise.",
      "winning_source_url": "https://example-city.gov",
      "null_reason": null
    },
    "mayor": {
      "candidates": [
        {"source_index": 1, "source_url": "https://example-city.gov", "raw_value": "Jane Smith", "unit": null, "timestamp": "2024"},
        {"source_index": 2, "source_url": "https://worlddata.example.com", "raw_value": "Jane Smith", "unit": null, "timestamp": null}
      ],
      "fused_value": "Jane Smith",
      "confidence": 0.95,
      "fusion_method": "majority_vote",
      "rationale": "Both sources agree on Jane Smith; Bob Jones is confirmed as the previous mayor, not current.",
      "winning_source_url": "https://example-city.gov",
      "null_reason": null
    },
    "gdp_per_capita": {
      "candidates": [],
      "fused_value": null,
      "confidence": 0.0,
      "fusion_method": "recency_precision",
      "rationale": "Neither source mentions GDP per capita.",
      "winning_source_url": null,
      "null_reason": "No source provides GDP per capita data."
    }
  }
}
""",

    # ------------------------------------------------------------------
    # Consumer electronics product
    # ------------------------------------------------------------------
    "product": """
EXAMPLE (entity_type = product):

Sources provided:
[Source 1] Tech Review 1 (https://example-tech.com/example_phone)
ExamplePhone Pro — Battery: 5000 mAh. Chipset: Snapdragon 8 Gen 3. GPU: Adreno 750.

[Source 2] Tech Review 2 (https://example-brand.com/specs)
ExamplePhone Pro: 5000 mAh battery, Snapdragon 8 Gen 3 chipset, Adreno 750 GPU.

Schema:
- Battery Capacity (key: battery_capacity, type: numerical, unit: mAh, fusion: recency_precision)
  Description: Battery capacity in mAh.
- Chipset (key: chipset, type: categorical, fusion: majority_vote)
  Description: System-on-chip (SoC) used by the device.

Expected JSON output:
{
  "attributes": {
    "battery_capacity": {
      "candidates": [
        {
          "source_index": 1,
          "source_url": "https://gsmarena.com/example_phone",
          "raw_value": 5000,
          "unit": "mAh",
          "timestamp": null
        },
        {
          "source_index": 2,
          "source_url": "https://example-brand.com/specs",
          "raw_value": 5000,
          "unit": "mAh",
          "timestamp": null
        }
      ],
      "fused_value": 5000,
      "confidence": 0.98,
      "fusion_method": "recency_precision",
      "rationale": "Both sources agree on 5000 mAh; manufacturer specification selected as winning source.",
      "winning_source_url": "https://example-brand.com/specs",
      "null_reason": null
    },
    "chipset": {
      "candidates": [
        {
          "source_index": 1,
          "source_url": "https://gsmarena.com/example_phone",
          "raw_value": "Snapdragon 8 Gen 3",
          "unit": null,
          "timestamp": null
        },
        {
          "source_index": 2,
          "source_url": "https://example-brand.com/specs",
          "raw_value": "Snapdragon 8 Gen 3",
          "unit": null,
          "timestamp": null
        }
      ],
      "fused_value": "Snapdragon 8 Gen 3",
      "confidence": 0.99,
      "fusion_method": "majority_vote",
      "rationale": "Both sources agree on the chipset.",
      "winning_source_url": "https://example-brand.com/specs",
      "null_reason": null
    }
  }
}
""",

    # ------------------------------------------------------------------
    # Winter Olympics athlete
    # ------------------------------------------------------------------
    "athlete": """
EXAMPLE (entity_type = athlete):

Sources provided:
[Source 1] Olympics.com (https://olympics.com/athlete/example)
Example Athlete won 2 gold medals at the 2026 Winter Olympics representing Norway. Coach: Lars Hansen (Norwegian).

[Source 2] FIS records (https://fis-ski.com/athlete/example)
Example Athlete — Country: Norway. 2026 Winter Olympics medals: 2 (gold). Discipline: Cross-Country Skiing.

Schema:
- Country Represented (key: country_represented, type: categorical, fusion: majority_vote)
  Description: Country the athlete represented at Milan-Cortina 2026.
- Medals Won (key: medals_won, type: numerical, unit: count, fusion: recency_precision)
  Description: Total medals won at Milan-Cortina 2026.

Expected JSON output:
{
  "attributes": {
    "country_represented": {
      "candidates": [
        {"source_index": 1, "source_url": "https://olympics.com/athlete/example", "raw_value": "Norway", "unit": null, "timestamp": "2026"},
        {"source_index": 2, "source_url": "https://fis-ski.com/athlete/example", "raw_value": "Norway", "unit": null, "timestamp": "2026"}
      ],
      "fused_value": "Norway",
      "confidence": 0.99,
      "fusion_method": "majority_vote",
      "rationale": "Both sources agree: Norway.",
      "winning_source_url": "https://olympics.com/athlete/example",
      "null_reason": null
    },
    "medals_won": {
      "candidates": [
        {"source_index": 1, "source_url": "https://olympics.com/athlete/example", "raw_value": 2, "unit": "count", "timestamp": "2026"},
        {"source_index": 2, "source_url": "https://fis-ski.com/athlete/example", "raw_value": 2, "unit": "count", "timestamp": "2026"}
      ],
      "fused_value": 2,
      "confidence": 0.99,
      "fusion_method": "recency_precision",
      "rationale": "Both sources agree on 2 medals at the 2026 Games.",
      "winning_source_url": "https://olympics.com/athlete/example",
      "null_reason": null
    }
  }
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