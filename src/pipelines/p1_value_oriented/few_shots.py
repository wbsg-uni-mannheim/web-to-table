"""
few_shots.py

Type-conditional few-shot examples for P1's combined entity-check +
extraction + normalisation prompt.

Unlike p2_v2/few_shots.py (which demonstrates extraction across several
attributes at once, per the "Combined Prompt (P2-V1)" / P2-V2 few-shot
design), each example here shows extraction for ONE attribute only,
matching the project doc's note that "Prompt few-shot example shows
extraction for ONE attribute only" for Pipeline 1. Each example also
includes one "conflict" source (a same-name/near-name but different
entity) so the model sees the entity-check classification in action, not
just extraction — this replaces the standalone entity_match.py stage that
P2-V2 uses.
"""

from __future__ import annotations

from typing import Dict

_FEW_SHOT_EXAMPLES: Dict[str, str] = {

"city": """
EXAMPLE (entity_type = city):

Target entity: Berlin (New Hampshire)
Known context (for disambiguation): State = New Hampshire, Country = USA

Attribute to extract:
- mayor (key: mayor, type: categorical)
  Description: Current mayor or equivalent city leader as of 2026.

Sources provided:
[Source 1] City of Berlin, NH — Official Site (https://berliannh.example.gov) — Published: 2026-03-10T00:00:00.000Z
The City of Berlin, New Hampshire is governed by Mayor Jane Doe, first elected in 2023 and re-elected in 2025.

[Source 2] Berlin.de — Official Portal (https://berlin.de/rbmskzl) — Published: 2026-01-05T00:00:00.000Z
Der Regierende Buergermeister von Berlin ist Kai Wegner. Berlin ist die Hauptstadt der Bundesrepublik Deutschland.

[Source 3] Coos County News (https://coosnews.example.com) — Published: 2025-11-02T00:00:00.000Z
Local coverage of White Mountains towns did not mention Berlin's city government this week.

Expected JSON output:
{
  "candidates": [
    {
      "source_index": 1,
      "source_url": "https://berliannh.example.gov",
      "entity_match": "match",
      "value": "Jane Doe",
      "unit": null,
      "timestamp": "2026",
      "rationale": "Official city site of Berlin, New Hampshire explicitly names the current mayor."
    },
    {
      "source_index": 2,
      "source_url": "https://berlin.de/rbmskzl",
      "entity_match": "conflict",
      "value": "Kai Wegner",
      "unit": null,
      "timestamp": "2026",
      "rationale": "Source is about Berlin, the capital of Germany (a different Berlin), not Berlin, New Hampshire; excluded despite having a mayor value."
    },
    {
      "source_index": 3,
      "source_url": "https://coosnews.example.com",
      "entity_match": "no_signal",
      "value": null,
      "unit": null,
      "timestamp": null,
      "rationale": "Source does not mention Berlin or its city government at all."
    }
  ]
}

Note: Source 2 DOES contain a value for "mayor", but it is about the wrong entity (Berlin,
Germany, not Berlin, New Hampshire — resolved via the State=New Hampshire disambiguation
context). It is still reported with entity_match="conflict" so downstream fusion can see and
discard it, exactly as P2-V2's entity_match stage would drop a conflicting source.
""",

    "product": """
EXAMPLE (entity_type = product):

Target entity: ExamplePhone Pro (5G)
Known context (for disambiguation): Region = Global, Storage variant = 256GB

Attribute to extract:
- battery_capacity (key: battery_capacity, type: numerical, unit: mAh)
  Description: Battery capacity in milliamp-hours.

Sources provided:
[Source 1] GSMArena (https://gsmarena.com/example_phone_pro_5g)
ExamplePhone Pro (5G) — Battery: 5000 mAh, 65W wired charging. Released March 2025.

[Source 2] GSMArena (https://gsmarena.com/example_phone_pro_lite)
ExamplePhone Pro Lite — a separate, lower-tier model in the same lineup. Battery: 4500 mAh.

[Source 3] Manufacturer spec sheet (https://example-brand.com/pro-5g/specs)
ExamplePhone Pro (5G), 256GB: 5000 mAh battery.

Expected JSON output:
{
  "candidates": [
    {
      "source_index": 1,
      "source_url": "https://gsmarena.com/example_phone_pro_5g",
      "entity_match": "match",
      "value": 5000,
      "unit": "mAh",
      "timestamp": null,
      "rationale": "Directly stated battery figure for the exact model (Pro 5G)."
    },
    {
      "source_index": 2,
      "source_url": "https://gsmarena.com/example_phone_pro_lite",
      "entity_match": "conflict",
      "value": 4500,
      "unit": "mAh",
      "timestamp": null,
      "rationale": "Page is explicitly about the 'Pro Lite' variant, a different SKU from the target 'Pro (5G)'."
    },
    {
      "source_index": 3,
      "source_url": "https://example-brand.com/pro-5g/specs",
      "entity_match": "match",
      "value": 5000,
      "unit": "mAh",
      "timestamp": null,
      "rationale": "Manufacturer spec sheet for the exact model and storage variant."
    }
  ]
}
""",

    "athlete": """
EXAMPLE (entity_type = athlete):

Target entity: Example Athlete
Known context (for disambiguation): Discipline = Cross-Country Skiing, Country = Norway

Attribute to extract:
- olympic_medals_2026 (key: olympic_medals_2026, type: numerical, unit: count)
  Description: Medals (gold + silver + bronze) won at Milan-Cortina 2026.

Sources provided:
[Source 1] Olympics.com (https://olympics.com/athlete/example-nor)
Example Athlete (Norway, Cross-Country Skiing) won 2 gold medals at the 2026 Winter Olympics.

[Source 2] Olympics.com (https://olympics.com/athlete/example-swe)
Example Athlete (Sweden, Biathlon) won 1 bronze medal at the 2026 Winter Olympics. Not to be
confused with other athletes of the same name.

[Source 3] FIS records (https://fis-ski.com/athlete/example)
Example Athlete — Country: Norway. 2026 Winter Olympics medals: 2 (gold).

Expected JSON output:
{
  "candidates": [
    {
      "source_index": 1,
      "source_url": "https://olympics.com/athlete/example-nor",
      "entity_match": "match",
      "value": 2,
      "unit": "count",
      "timestamp": "2026",
      "rationale": "Matches target's country (Norway) and discipline (Cross-Country Skiing)."
    },
    {
      "source_index": 2,
      "source_url": "https://olympics.com/athlete/example-swe",
      "entity_match": "conflict",
      "value": 1,
      "unit": "count",
      "timestamp": "2026",
      "rationale": "Same name but explicitly a different athlete: Sweden/Biathlon instead of Norway/Cross-Country Skiing."
    },
    {
      "source_index": 3,
      "source_url": "https://fis-ski.com/athlete/example",
      "entity_match": "match",
      "value": 2,
      "unit": "count",
      "timestamp": "2026",
      "rationale": "Matches target's country; medal count explicitly stated."
    }
  ]
}
""",
}

_FALLBACK_ENTITY_TYPE = "city"


def get_few_shot(entity_type: str) -> str:
    return _FEW_SHOT_EXAMPLES.get(
        entity_type.strip().lower(),
        _FEW_SHOT_EXAMPLES[_FALLBACK_ENTITY_TYPE],
    )
