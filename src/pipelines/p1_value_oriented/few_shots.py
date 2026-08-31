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
Attribute: Battery Capacity (key: battery_capacity_mah, type: numerical, unit: mAh)

Sources:

[Source 1] https://example-reviews.test/aurora-x200 — Published: 2025-03-10
The Aurora X200 ships with a 4800 mAh battery, up slightly from its predecessor.

[Source 2] https://example-specs.test/aurora-x200 — Published: 2025-03-02
Aurora X200 technical sheet: Battery: 4.8 Ah.

Expected output:

{
  "attributes": {
    "battery_capacity_mah": [
      {
        "source_index": 1,
        "value": 4800,
        "unit": "mAh",
        "timestamp": "2025",
        "rationale": "Source 1 states 4800 mAh directly; Source 2 states 4.8 Ah, which converts to 4800 mAh — sources agree after unit normalisation."
      }
    ]
  }
}
"""


_CATEGORICAL_EXAMPLE = """\
Attribute: GPU Designer (key: gpu_designer, type: categorical)

Sources:

[Source 1] https://example-wiki.test/aurora-x200 — Published: 2024-11-01
The device uses an integrated GPU from Nova Graphics.

[Source 2] https://example-forum.test/thread/882 — Published: 2026-01-15
Can confirm the X200's GPU is a Nova Graphics N7 core, same family as last year's model.

Expected output:

{
  "attributes": {
    "gpu_designer": [
      {
        "source_index": 2,
        "value": "Nova Graphics",
        "unit": null,
        "timestamp": "2026",
        "rationale": "Source 1 and Source 2 agree the GPU designer is Nova Graphics; Source 2 is more recent and more specific, naming the N7 core, so it is used as the primary citation."
      }
    ]
  }
}
"""


_TEMPORAL_EXAMPLE = """\
Attribute: Founding Year (key: founding_year, type: temporal)

Sources:

[Source 1] https://example-encyclopedia.test/rivermouth — Published: 2023-06-01
Rivermouth was officially founded in 1842 as a trading post.

[Source 2] https://example-municipal.test/rivermouth/history — Published: 2026-02-20
Historical records place the settlement's founding around 1840, with formal incorporation following in 1842.

Expected output:

{
  "attributes": {
    "founding_year": [
      {
        "source_index": 1,
        "value": 1842,
        "unit": null,
        "timestamp": null,
        "rationale": "Source 1 gives 1842 as the official founding date; Source 2 distinguishes an earlier approximate settlement date from the formal 1842 event. The more precisely defined 1842 value is therefore selected."
      }
    ]
  }
}
"""


_BOOLEAN_EXAMPLE = """\
Attribute: Larger Screen Than Predecessor (key: larger_screen_than_predecessor, type: boolean)

Description: True if screen area exceeds the previous model in the same product line.

Sources:

[Source 1] https://example-specs.test/aurora-x200 — Published: 2025-03-02
Aurora X200 screen area: 96.4 cm^2 (previous model, X100: 91.2 cm^2).

[Source 2] https://example-reviews.test/aurora-x200 — Published: 2025-03-10
The X200's display is noticeably larger than the X100's.

Expected output:

{
  "attributes": {
    "larger_screen_than_predecessor": [
      {
        "source_index": 1,
        "value": true,
        "unit": null,
        "timestamp": "2025",
        "rationale": "Source 1 states that the X200 screen area is 96.4 cm^2 and the X100 screen area is 91.2 cm^2, allowing the boolean value to be derived deterministically. Source 2 corroborates the conclusion qualitatively."
      }
    ]
  }
}
"""


_CONFLICT_EXAMPLE = """\
Attribute: Mayor (key: mayor, type: categorical)

Sources:

[Source 1] https://example-news.test/rivermouth/election — Published: 2026-01-04
Newly certified results confirm Alex Rowan as Rivermouth's mayor.

[Source 2] https://example-directory.test/rivermouth/officials — Published: 2026-01-20
Rivermouth city officials directory lists Jamie Cole as the current mayor.

Expected output:

{
  "attributes": {
    "mayor": [
      {
        "source_index": 1,
        "value": "Alex Rowan",
        "unit": null,
        "timestamp": "2026",
        "rationale": "Source 1 reports certified election results naming Alex Rowan as mayor."
      },
      {
        "source_index": 2,
        "value": "Jamie Cole",
        "unit": null,
        "timestamp": "2026",
        "rationale": "Source 2 is a similarly authoritative, similarly recent official directory naming a different person as mayor. Neither source is stale, retracted, or less authoritative than the other, so the conflict cannot be reconciled — both candidates are reported rather than guessing one is correct."
      }
    ]
  }
}
"""


_GENERIC_EXAMPLE = """\
Attribute: (see schema for the actual attribute and type)

Sources:

[Source 1] https://example.test/a — Published: 2025-01-01
States the attribute value directly.

[Source 2] https://example.test/b — Published: 2026-01-01
States a different or more specific value for the same attribute.

Expected output:

{
  "attributes": {
    "<attr_key>": [
      {
        "source_index": 2,
        "value": "<normalised value>",
        "unit": null,
        "timestamp": "2026",
        "rationale": "Explain how the sources relate, whether they agree, conflict, or differ in specificity, and why the selected source and value are preferred — or, if genuinely irreconcilable, emit one candidate per conflicting source instead."
      }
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
    Return the P1 cell-oriented few-shot example associated with an
    attribute's type, followed by the irreconcilable-conflict example
    (instruction #6 in CELL_ORIENTED_TEMPLATE) -- shown alongside every
    type rather than only categorical, since numerical/temporal/boolean
    attributes can be just as irreconcilably conflicting as categorical
    ones (e.g. two equally authoritative population figures).

    Unknown or unsupported attribute types receive a generic example
    rather than being treated as categorical.
    """
    key = (
        attr_type.value
        if isinstance(attr_type, AttributeType)
        else str(attr_type).strip().lower()
    )

    base = _FEW_SHOT_EXAMPLES.get(key, _GENERIC_EXAMPLE)
    return f"{base}\n{_CONFLICT_EXAMPLE}"