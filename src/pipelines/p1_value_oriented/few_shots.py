"""
Few-shot examples for the cell-oriented extraction template, one per
attribute type.

P1 extracts one attribute at a time, so the example is chosen by attribute
type rather than by entity type. Each shows one pattern:

- numerical (Galaxy A55 battery): unit conversion, two candidates,
- categorical (Suez continent): an irreconcilable conflict, both kept,
- temporal (Sakamoto birth date): date-format conversion, conflict kept,
- boolean (Suez vs Cairo population): derivation across two sources,
  citing the highest source number and listing both in the rationale.

Also used by P3's cell-level turns.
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

# Boolean, derived across two sources.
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
    """Return the example for an attribute type (an AttributeType or its
    string value, case-insensitive). Any other type gets the boolean
    example."""
    key = (
        attr_type.value
        if isinstance(attr_type, AttributeType)
        else str(attr_type).strip().lower()
    )
    return _FEW_SHOT_EXAMPLES.get(key, _BOOLEAN_EXAMPLE)