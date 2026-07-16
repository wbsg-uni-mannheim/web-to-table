"""
few_shots.py

Type-conditional few-shot examples for P2-V2's combined extraction + normalisation prompt.

Key difference from P2-V1 few_shots.py: value in candidates already reflects
semantic normalisation (e.g. 3.685 not 3,685,000 when unit="millions"), since
extraction and normalisation are combined into one LLM call in P2-V2. Each
candidate also carries a one-sentence rationale, and candidates may be
DERIVED from facts within a single source (see product example) rather than
only directly stated.

One example per entity type matching the three benchmark datasets.
Fallback for unknown types is the "city" example.
"""

from __future__ import annotations

from typing import Dict

_FEW_SHOT_EXAMPLES: Dict[str, str] = {

    # ------------------------------------------------------------------
    # City — demonstrates scale normalisation (population to millions)
    # ------------------------------------------------------------------
    "city": """
EXAMPLE (entity_type = city):

Attributes to extract:
- population (key: population, type: numerical, unit: millions, fusion: recency_precision)
  Description: Latest city population in millions.
- mayor (key: mayor, type: categorical, fusion: majority_vote)
  Description: Current governing mayor as of 2026.
- gdp_per_capita (key: gdp_per_capita, type: numerical, unit: thousands USD, fusion: recency_precision)
  Description: Country GDP per capita in thousands USD, most recent figure.

Sources provided:
[Source 1] City of Example — Official Site (https://example-city.gov)
Example City had a population of 1,234,567 as of the 2025 census. The current
mayor is Jane Smith, who took office in January 2024. The city covers 892 km².

[Source 2] World Data (https://worlddata.example.com)
Example City population: approximately 1.2 million (2024 estimate). Mayor: Jane Smith.
Note: the previous mayor, Bob Jones, served until 2023.

[Source 3] National Stats (https://stats.example.org)
Example City GDP per capita: $42,500 (2026 IMF estimate).

Expected JSON output:
{
  "attributes": {
    "population": [
      {"source_index": 1, "source_url": "https://example-city.gov",      "value": 1.234567, "unit": "millions", "timestamp": "2025", "rationale": "Census figure 1,234,567 converted to millions.", "excerpt": "population of 1,234,567 as of the 2025 census"},
      {"source_index": 2, "source_url": "https://worlddata.example.com", "value": 1.2,      "unit": "millions", "timestamp": "2024", "rationale": "Already stated in millions.", "excerpt": "approximately 1.2 million (2024 estimate)"}
    ],
    "mayor": [
      {"source_index": 1, "source_url": "https://example-city.gov",      "value": "Jane Smith", "unit": null, "timestamp": "2024", "rationale": "Explicitly named as current mayor.", "excerpt": "current mayor is Jane Smith"},
      {"source_index": 2, "source_url": "https://worlddata.example.com", "value": "Jane Smith", "unit": null, "timestamp": null,   "rationale": "Listed as mayor; Bob Jones noted as previous, not current.", "excerpt": "Mayor: Jane Smith"}
    ],
    "gdp_per_capita": [
      {"source_index": 3, "source_url": "https://stats.example.org",     "value": 42.5, "unit": "thousands USD", "timestamp": "2026", "rationale": "$42,500 converted to thousands USD.", "excerpt": "GDP per capita: $42,500 (2026 IMF estimate)"}
    ]
  }
}

Note: value for population is 1.234567 (millions), not 1,234,567 — normalised on extraction.
Note: gdp_per_capita is 42.5 (thousands USD), not 42,500 — normalised on extraction.
""",

    # ------------------------------------------------------------------
    # Consumer electronics product — demonstrates manufacturer source
    # authority, unit consistency, AND a derived value from a single
    # source (chipset inferred from stated SoC + brand facts on one page)
    # ------------------------------------------------------------------
    "product": """
EXAMPLE (entity_type = product):

Attributes to extract:
- battery_capacity (key: battery_capacity, type: numerical, unit: mAh, fusion: recency_precision)
  Description: Battery capacity in mAh.
- display_size (key: display_size, type: numerical, unit: inches, fusion: recency_precision)
  Description: Display diagonal in inches.
- release_year (key: release_year, type: temporal, fusion: recency)
  Description: Year the product was released.
- chipset (key: chipset, type: categorical, fusion: majority_vote)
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

    # ------------------------------------------------------------------
    # Winter Olympics athlete — demonstrates 2026-specific retrieval
    # ------------------------------------------------------------------
    "athlete": """
EXAMPLE (entity_type = athlete):

Attributes to extract:
- country_represented (key: country_represented, type: categorical, fusion: majority_vote)
  Description: Country the athlete represented at Milan-Cortina 2026.
- medals_won (key: medals_won, type: numerical, unit: count, fusion: recency_precision)
  Description: Total medals (gold + silver + bronze) won at Milan-Cortina 2026.
- discipline (key: discipline, type: categorical, fusion: majority_vote)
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