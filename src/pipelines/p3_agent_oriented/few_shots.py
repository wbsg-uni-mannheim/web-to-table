"""few_shots.py

P3 doesn't own new few-shot content: entity-level turns use the exact same
record-oriented extraction call as P2, and cell-level turns use the exact
same cell-oriented extraction call as P1. Duplicating examples here would
just create a second place to keep them in sync.

Assumes p1.few_shots exposes get_few_shot(entity_type) -> str with the
same signature as p2.few_shots (per the project's stated pipeline
contract: same core.extraction.ExtractionChain, only prompt_template and
few_shot differ). If P1's function is named differently, update the two
imports below -- nothing else in P3 needs to change.
"""

from __future__ import annotations

from pipelines.p1_value_oriented.few_shots import get_few_shot_cell
from pipelines.p2_record_oriented.few_shots import get_few_shot as get_few_shot_entity

__all__ = ["get_few_shot_cell", "get_few_shot_entity"]
