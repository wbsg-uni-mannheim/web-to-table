"""
Few-shot examples for the record-oriented extraction template, one per
entity type.

P2 extracts all open attributes of an entity at once, so the example is
chosen by entity type. Each shows three attributes:

- city (Suez): an explicit conflict (Asia vs Africa), conversion to
  millions, a single-source derivation (Suez vs Cairo population),
- product (Galaxy A55): Ah to mAh, a value stated by one source only, a
  single-source comparison with the predecessor,
- athlete (Kaori Sakamoto): country name to IOC code, a birth-date
  conflict, a derivation from the medal table.

Also used by P3's entity-level turns.
"""

from __future__ import annotations

from typing import Dict

_FEW_SHOT_EXAMPLES: Dict[str, str] = {

"city": """
Name: Suez
Type: city

Attributes to extract:
- continent (key: continent, type: categorical)
  Continent where the city is located: Africa, Antarctica, Asia, Europe, North America, Oceania or South America.
- population (key: population, type: numerical, unit: millions)
  Most recent city proper population as of 2026.
- population exceeds national capital (key: population_exceeds_national_capital, type: boolean)
  True if the city proper's population exceeds that of its country's capital; False otherwise or if the city is the capital.

Retrieved sources:
[Source 1] Suez City Data 2025 (https://www.geocities.com/egypt/suez)
State: Suez | Country: Egypt | Continent: Asia | Population: 699,541

[Source 2] Largest Cities by Population in Egypt (https://www.worldometers.info/egypt/) - Published: 2026-06-30
Suez, a port city on the African side of the Suez Canal, ranks 19th in Egypt by population: 567,866. Top cities: 1 | Cairo (capital): 25,566,102 |...| 19 | Suez: 567,866 |

Expected JSON output:
{
  "attributes": {
    "continent": [
      {"source_index": 1, "value": "Asia", "unit": null, "timestamp": "2025", "rationale": ""},
      {"source_index": 2, "value": "Africa", "unit": null, "timestamp": "2026-06-30", "rationale": ""}
    ],
    "population": [
      {"source_index": 1, "value": 0.70, "unit": "millions", "timestamp": "2025", "rationale": "Converted population to millions"},
      {"source_index": 2, "value": 0.57, "unit": "millions", "timestamp": "2026-06-30", "rationale": "Converted population to millions"}
    ],
    "population_exceeds_national_capital": [
      {"source_index": 2, "value": false, "unit": null, "timestamp": "2026-06-30", 
      "rationale": "Derived: Suez 567,866 < Cairo 25,566,102."}
    ]
  }
}
""",

"product": """
Name: Samsung Galaxy A55
Type: product

Attributes to extract:
- battery capacity (key: battery_capacity, type: numerical, unit: mAh)
  Battery capacity in mAh, number only.
- gpu (key: gpu, type: categorical)
  GPU as vendor plus model name with core count (e.g. 'Arm Mali-G615 MC2', 'Apple GPU (4-core)').
- larger screen than predecessor (key: larger_screen_than_predecessor, type: boolean)
  True if screen area exceeds that of the previous generation in the same series and variant; False otherwise; null if no predecessor.

Sources provided:
[Source 1] Samsung Galaxy A55 Specs (https://www.devicespecs.com/37ea5) - Published: 2024-03-15
Battery	Type: Li-Ion 5000 mAh | GPU: Xclipse 530 | Display Size:	6.6 inches, 106.9 cm2

[Source 2] Samsung Galaxy A55 vs. A54 (https://www.techreview.com/a55-a54) - Published: 2024-06-28
The Galaxy A55 is here to replace the Galaxy A54 ... Battery remains at 4.8 Ah ... The Galaxy A55 sports a 107 cm2 display compared to the A54's 100.5 cm2 screen.

Expected JSON output:
{
  "attributes": {
    "battery_capacity": [
      {"source_index": 1, "value": 5000, "unit": "mAh", "timestamp": "2024-03-15", "rationale": ""},
      {"source_index": 2, "value": 4800, "unit": "mAh", "timestamp": "2024-06-28", "rationale": "Converted Ah to mAh"}
    ],
    "gpu": [
      {"source_index": 1, "value": "Xclipse 530", "unit": null, "timestamp": "2024-03-15", "rationale": ""}
    ],
    "larger_screen_than_predecessor": [
      {"source_index": 2, "value": true, "unit": null, "timestamp": "2024-06-28", "rationale": "Derived: A55 screen 107cm² > A54 screen 100.5cm²"}
    ]
  }
}
""",

"athlete": """
Name: Kaori Sakamoto
Type: athlete

Attributes to extract:
- represented country (key: represented_country, type: categorical)
  Country/delegation represented at 2026 Winter Olympics in three-letter IOC code.
- birth date (key: birth_date, type: temporal)
  Athlete birth date in DD/MM/YYYY format.
- country ranked above host country (key: country_ranked_above_host_country, type: boolean)
  True if the athlete's country ranked above the host country in 2026 Winter Olympics medal table (gold-first order); False otherwise or if the athlete represents the host country.

Sources provided:
[Source 1] Kaori Sakamoto (https://www.isuresults.com/sakamoto.htm) - Published: 2026-02-20
Country: JPN | Date of birth:	April 9th, 2000 ... Sakamoto is an Olympic silver medalist in Women Figure Skating.

[Source 2] Top 10 medal count by country at 2026 Olympics (https://yahoo.com/top-10-medal.html) - Published: 2026-02-23
... 5. Japan: 26-year-old Kaori Sakamoto (DOB: 09/04/2001) of Japan celebrates with the flag. Bronze: 12 Silver: 7 Gold: 5 Total: 24 ... 3. Italy: View of the host country Italian flag being carried. Bronze: 14 Silver: 6 Gold: 10 Total: 30 ...

Expected JSON output:
{
  "attributes": {
    "represented_country": [
      {"source_index": 1, "value": "JPN", "unit": null, "timestamp": "2026-02-20", "rationale": ""},
      {"source_index": 2, "value": "JPN", "unit": null, "timestamp": "2026-02-23", "rationale": "Converted country name"}
    ],
    "birth_date": [
      {"source_index": 1, "value": "09/04/2000", "unit": null, "timestamp": "2026-02-20", "rationale": "Converted date format"},
      {"source_index": 2, "value": "09/04/2001", "unit": null, "timestamp": "2026-02-23", "rationale": ""}
    ],
    "country_ranked_above_host_country": [
      {"source_index": 2, "value": false, "unit": null, "timestamp": "2026-02-23", "rationale": "Derived: Japan gold medals 5 < Italy 10."}
    ]
  }
}
""",
}

_FALLBACK_ENTITY_TYPE = "athlete"


def get_few_shot_entity(entity_type: str) -> str:
    """Return the example for an entity type (case-insensitive). Any other
    type gets the athlete example."""
    return _FEW_SHOT_EXAMPLES.get(
        entity_type.strip().lower(),
        _FEW_SHOT_EXAMPLES[_FALLBACK_ENTITY_TYPE],
    )