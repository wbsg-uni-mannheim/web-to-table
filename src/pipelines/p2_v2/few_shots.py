"""
few_shots.py

Type-conditional few-shot examples for P2-V2's combined extraction + normalisation prompt.
...
"""

from __future__ import annotations

from typing import Dict

_FEW_SHOT_EXAMPLES: Dict[str, str] = {

"city": """
EXAMPLE (entity_type = city):

Attributes to extract:
- country (key: country, type: categorical)
  Description: Country where the city is located.
- population (key: population, type: numerical, unit: millions)
  Description: Most recent city population.
- higher_population_than_capital (key: higher_population_than_capital, type: boolean)
  Description: True if the city's population exceeds that of its country's capital; False otherwise or if the city is the capital.

Sources provided:
[Source 1] City of Example — Official Site (https://example-city.gov) — Published: 2026-07-20T00:00:00.000Z
Example City, located in Panduria, had a population of 2,500,000 as of the 2025 census.
The capital of Panduria, Example Capital, has a population of approximately 2.1 million.

[Source 2] World Data (https://worlddata.example.com)
Example City population: approximately 2.5 million (2024 estimate). Located in Panduria.

Expected JSON output:
{
  "attributes": {
    "country": [
      {"source_index": 1, "source_url": "https://example-city.gov",      "value": "Panduria", "unit": null, "timestamp": "2026", "rationale": "City explicitly located in Panduria.", "excerpt": "Example City, located in Panduria"},
      {"source_index": 2, "source_url": "https://worlddata.example.com", "value": "Panduria", "unit": null, "timestamp": null, "rationale": "Explicitly stated location.", "excerpt": "Located in Panduria"}
    ],
    "population": [
      {"source_index": 1, "source_url": "https://example-city.gov",      "value": 2.5, "unit": "millions", "timestamp": "2025", "rationale": "Census figure 2,500,000 converted to millions.", "excerpt": "population of 2,500,000 as of the 2025 census"},
      {"source_index": 2, "source_url": "https://worlddata.example.com", "value": 2.5, "unit": "millions", "timestamp": "2024", "rationale": "Already stated in millions.", "excerpt": "approximately 2.5 million (2024 estimate)"}
    ],
    "higher_population_than_capital": [
      {"source_index": 1, "source_url": "https://example-city.gov", "value": true, "unit": null, "timestamp": "2025", "rationale": "Derived: Example City's population (2,500,000) > Example Capital's population (2.1 million) in the same page, so True.", "excerpt": "population of 2,500,000... Example Capital, has a population of approximately 2.1 million"}
    ]
  }
}
""",

    "product": """
EXAMPLE (entity_type = product):

Attributes to extract:
- battery_capacity (key: battery_capacity, type: numerical, unit: mAh, fusion: median)
  Description: Battery capacity in mAh.
- display_size (key: display_size, type: numerical, unit: inches, fusion: median)
  Description: Display diagonal in inches.
- release_year (key: release_year, type: temporal, fusion: most_recent)
  Description: Year the product was released.
- chipset (key: chipset, type: categorical, fusion: voting)
  Description: Chipset/SoC manufacturer used in this device.

Sources provided:
[Source 1] GSMArena (https://gsmarena.com/example_phone)
ExamplePhone Pro — Battery: 5000 mAh. Display: 6.7 inches AMOLED. Released: March 2025.
Chipset: Exynos 2500, an octa-core SoC manufactured by Samsung Semiconductor.

[Source 2] Manufacturer spec sheet (https://example-brand.com/specs)
ExamplePhone Pro: 5000 mAh battery, 6.7" Super AMOLED, launched Q1 2025.

Expected JSON output:
{
  "attributes": {
    "battery_capacity": [
      {"source_index": 1, "source_url": "https://gsmarena.com/example_phone", "value": 5000, "unit": "mAh", "timestamp": null, "rationale": "Directly stated battery figure.", "excerpt": "Battery: 5000 mAh"},
      {"source_index": 2, "source_url": "https://example-brand.com/specs",    "value": 5000, "unit": "mAh", "timestamp": null, "rationale": "Directly stated battery figure.", "excerpt": "5000 mAh battery"}
    ],
    "display_size": [
      {"source_index": 1, "source_url": "https://gsmarena.com/example_phone", "value": 6.7, "unit": "inches", "timestamp": null, "rationale": "Directly stated display size.", "excerpt": "Display: 6.7 inches AMOLED"},
      {"source_index": 2, "source_url": "https://example-brand.com/specs",    "value": 6.7, "unit": "inches", "timestamp": null, "rationale": "Directly stated display size.", "excerpt": "6.7\\\" Super AMOLED"}
    ],
    "release_year": [
      {"source_index": 1, "source_url": "https://gsmarena.com/example_phone", "value": "2025", "unit": null, "timestamp": "2025", "rationale": "Release month stated; year extracted.", "excerpt": "Released: March 2025"},
      {"source_index": 2, "source_url": "https://example-brand.com/specs",    "value": "2025", "unit": null, "timestamp": "2025", "rationale": "Quarter stated; year extracted.", "excerpt": "launched Q1 2025"}
    ],
    "chipset": [
      {"source_index": 1, "source_url": "https://gsmarena.com/example_phone", "value": "Samsung", "unit": null, "timestamp": null, "rationale": "Derived: source states the SoC is 'Exynos 2500... manufactured by Samsung Semiconductor', both facts present in the same source.", "excerpt": "Chipset: Exynos 2500, an octa-core SoC manufactured by Samsung Semiconductor"}
    ]
  }
}

Note: chipset is a DERIVED value — the source never states "chipset manufacturer: Samsung"
directly, but both facts needed (SoC name -> manufacturer) are explicit in Source 1's text,
so the derivation is deterministic and fully traceable to the excerpt. Source 2 does not
mention the chipset at all, so it has no candidate for that attribute.
""",

    "athlete": """
EXAMPLE (entity_type = athlete):

Attributes to extract:
- country_represented (key: country_represented, type: categorical, fusion: voting)
  Description: Country the athlete represented at Milan-Cortina 2026.
- medals_won (key: medals_won, type: numerical, unit: count, fusion: median)
  Description: Total medals (gold + silver + bronze) won at Milan-Cortina 2026.
- discipline (key: discipline, type: categorical, fusion: voting)
  Description: Olympic sport discipline.

Sources provided:
[Source 1] Olympics.com (https://olympics.com/athlete/example)
Example Athlete won 2 gold medals at the 2026 Winter Olympics representing Norway.
Discipline: Cross-Country Skiing.

[Source 2] FIS records (https://fis-ski.com/athlete/example)
Example Athlete — Country: Norway. 2026 Winter Olympics medals: 2 (gold).

Expected JSON output:
{
  "attributes": {
    "country_represented": [
      {"source_index": 1, "source_url": "https://olympics.com/athlete/example", "value": "Norway", "unit": null, "timestamp": "2026", "rationale": "Explicitly stated country represented.", "excerpt": "representing Norway"},
      {"source_index": 2, "source_url": "https://fis-ski.com/athlete/example",  "value": "Norway", "unit": null, "timestamp": "2026", "rationale": "Explicitly stated country.", "excerpt": "Country: Norway"}
    ],
    "medals_won": [
      {"source_index": 1, "source_url": "https://olympics.com/athlete/example", "value": 2, "unit": "count", "timestamp": "2026", "rationale": "2 gold medals stated; total medal count is 2.", "excerpt": "won 2 gold medals"},
      {"source_index": 2, "source_url": "https://fis-ski.com/athlete/example",  "value": 2, "unit": "count", "timestamp": "2026", "rationale": "Medal count explicitly stated as 2.", "excerpt": "2026 Winter Olympics medals: 2"}
    ],
    "discipline": [
      {"source_index": 1, "source_url": "https://olympics.com/athlete/example", "value": "Cross-Country Skiing", "unit": null, "timestamp": null, "rationale": "Explicitly labeled discipline.", "excerpt": "Discipline: Cross-Country Skiing"}
    ]
  }
}
""",
}

_FALLBACK_ENTITY_TYPE = "city"


def get_few_shot(entity_type: str) -> str:
    return _FEW_SHOT_EXAMPLES.get(
        entity_type.strip().lower(),
        _FEW_SHOT_EXAMPLES[_FALLBACK_ENTITY_TYPE],
    )