"""
pipelines/p1_value_oriented/few_shots.py

Attribute-type-conditional few-shot examples for P1's cell-oriented
extraction prompt (CELL_ORIENTED_TEMPLATE).

P1 extracts one attribute at a time and permits cross-source reasoning,
so examples are selected by AttributeType rather than entity domain.
Each example demonstrates a distinct reconciliation pattern: unit
normalisation, specificity-based preference, deterministic derivation,
and (below) genuine irreconcilable conflict emitting multiple candidates
rather than a guessed single value.

Re-exported by pipelines/p3/few_shots.py as get_few_shot_cell, since P3's
cell-level turns reuse P1's extraction chain and prompt template.
"""

from __future__ import annotations

from typing import Dict

from input_layer.models import AttributeType


# ---------------------------------------------------------------------------
# Few-shot examples
# ---------------------------------------------------------------------------

_NUMERICAL_EXAMPLE = """\
Attribute:
- battery capacity (key: battery_capacity, type: numerical, unit: mAh)
  Battery capacity in mAh, number only.

Sources:
[Source 1] Samsung Galaxy A55 Specs (https://www.devicespecs.com/37ea5) - Published: 2024-03-15
Battery	Type: Li-Ion 5000 mAh | GPU: Xclipse 530

[Source 2] Samsung Galaxy A55 vs. A54 (https://www.techreview.com/a55-a54) - Published: 2024-06-28
The Galaxy A55 is here to replace the Galaxy A54 ... Battery remains the same at 4.8 Ah ...

Expected output:

{
  "attributes": {
    "battery_capacity": [
      {"source_index": 1, "value": 5000, "unit": "mAh", "timestamp": "2024-03-15", "rationale": ""},
      {"source_index": 2, "value": 4800, "unit": "mAh", "timestamp": "2024-06-28", "rationale": "Converted Ah to mAh"}
    ]
  }
}
"""


_CATEGORICAL_EXAMPLE = """\
Attribute:
- continent (key: continent, type: categorical)
  Continent where the city is located: Africa, Antarctica, Asia, Europe, North America, Oceania or South America.

Sources:
[Source 1] Suez City Data 2025 (https://www.geocities.com/egypt/suez)
State: Suez | Country: Egypt | Continent: Asia | Population: 699,541

[Source 2] Largest Cities by Population in Egypt (https://www.worldometers.info/egypt/) - Published: 2026-06-30
Suez, a port city on the African side of the Suez Canal, ranks 19th in Egypt by population: 567,866.

Expected output:

{
  "attributes": {
    "continent": [
      {"source_index": 1, "value": "Asia", "unit": null, "timestamp": "2025", "rationale": ""},
      {"source_index": 2, "value": "Africa", "unit": null, "timestamp": "2026-06-30", "rationale": ""}
    ]
  }
}
"""


_TEMPORAL_EXAMPLE = """\
Attribute:
- birth date (key: birth_date, type: temporal)
  Athlete birth date in DD/MM/YYYY format.

Sources:
[Source 1] Kaori Sakamoto (https://www.isuresults.com/sakamoto.htm) - Published: 2026-02-20
Country: Japan | Date of birth:	April 9th, 2000.

[Source 2] Top 10 medal count by country at 2026 Olympics (https://yahoo.com/top-10-medal.html) - Published: 2026-02-23
... 5. Japan: 26-year-old Kaori Sakamoto (DOB: 09/04/2001) of Japan celebrates with the flag ...

Expected output:

{
  "attributes": {
    "birth_date": [
      {"source_index": 1, "value": "09/04/2000", "unit": null, "timestamp": "2026-02-20", "rationale": "Converted date format"},
      {"source_index": 2, "value": "09/04/2001", "unit": null, "timestamp": "2026-02-23", "rationale": ""}
    ]
  }
}
"""

# Boolean combined with cross-source derivation
_BOOLEAN_EXAMPLE = """\
Attribute:
- population exceeds national capital (key: population_exceeds_national_capital, type: boolean)
  True if the city proper's population exceeds that of its country's capital; False otherwise or if the city is the capital.

Sources:
[Source 1] Suez City Data 2026 (https://www.geocountries.com/egypt/suez)
State: Suez | Country: Egypt | Continent: Asia | Population: 699,541

[Source 2] Largest Cities by Population in Egypt (https://www.worldometers.info/egypt/) - Published: 2026-06-30
Top cities: 1 | Cairo (capital): 25,566,102 |...

Expected output:

{
  "attributes": {
    "population_exceeds_national_capital": [
    {"source_index": 2, "value": false, "unit": null, "timestamp": "2026-06-30", "rationale": "Derived: Suez 699,541 < Cairo 25,566,102, both 2026 (Source 1, 2)"}
    ]
  }
}
"""

# ---------------------------------------------------------------------------
# Lookup
# ---------------------------------------------------------------------------

_FEW_SHOT_EXAMPLES: Dict[str, str] = {
    AttributeType.NUMERICAL.value: _NUMERICAL_EXAMPLE,
    AttributeType.CATEGORICAL.value: _CATEGORICAL_EXAMPLE,
    AttributeType.TEMPORAL.value: _TEMPORAL_EXAMPLE,
    AttributeType.BOOLEAN.value: _BOOLEAN_EXAMPLE,
}


def get_few_shot_cell(attr_type: AttributeType) -> str:
    """
    Return the P1 cell-oriented few-shot example for an attribute's type.
    Unknown/unsupported types fall back to _BOOLEAN_EXAMPLE: it is the only
    example demonstrating both rationale branches ("" vs. a derivation
    note) and a multi-candidate/conflict-shaped output, making it the most
    representative single example for an attribute type with no dedicated
    few-shot.
    """
    key = (
        attr_type.value
        if isinstance(attr_type, AttributeType)
        else str(attr_type).strip().lower()
    )
    return _FEW_SHOT_EXAMPLES.get(key, _BOOLEAN_EXAMPLE)