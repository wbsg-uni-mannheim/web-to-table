"""
Few-shot examples of P3, taken from the static pipelines.

Entity turns use P2's examples (by entity type) with the record template,
and cell turns use P1's examples (by attribute type) with the cell
template. P3 has no examples of its own.
"""

from __future__ import annotations

from pipelines.p1_value_oriented.few_shots import get_few_shot_cell
from pipelines.p2_record_oriented.few_shots import get_few_shot_entity

__all__ = ["get_few_shot_cell", "get_few_shot_entity"]