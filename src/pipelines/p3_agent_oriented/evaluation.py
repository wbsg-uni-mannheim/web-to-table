"""pipelines/p3/evaluation.py

Deterministic Evaluation step: decides, per attribute, whether evidence is
already sufficient, whether it still needs an entity-level query, or
whether it has earned a cell-level free-form query. Also decides the
single next action for a turn.

Kept fully deterministic and separate from the agent loop (runner.py) so
"what counts as enough evidence" and "what to search next" are two
independently testable, independently tunable concerns -- the agent
controls *what* to search, this module controls *when to stop*.
"""

from __future__ import annotations

from typing import Dict, Literal, Optional

from input_layer.models import AttributeSchema
from .memory import EntityMemory

Tag = Literal["entity_level", "cell_level", "sufficient", "exhausted"]

_DIFFICULTY_ORDER = {"easy": 0, "medium": 1, "hard": 2}


def evaluate(memory: EntityMemory) -> Dict[str, Tag]:
    """Tag every attribute in memory. Called fresh after every single turn."""
    tags: Dict[str, Tag] = {}
    for key, attr_mem in memory.attrs.items():
        if attr_mem.is_sufficient():
            tags[key] = "sufficient"
        elif attr_mem.can_query_entity_level():
            tags[key] = "entity_level"
        elif attr_mem.can_query_cell_level():
            tags[key] = "cell_level"
        else:
            tags[key] = "exhausted"
    return tags


class NextAction:
    """One of: run an entity-level turn covering `attr_keys`, run a
    cell-level turn for `attr_keys[0]`, or stop."""

    def __init__(self, kind: Literal["entity_level", "cell_level", "stop"], attr_keys):
        self.kind = kind
        self.attr_keys = attr_keys


def decide_next_action(
    memory: EntityMemory, tags: Dict[str, Tag], attr_key_map: Dict[str, AttributeSchema]
) -> NextAction:
    if memory.budget_remaining() <= 0:
        return NextAction("stop", [])

    entity_level_attrs = [k for k, t in tags.items() if t == "entity_level"]
    if entity_level_attrs:
        return NextAction("entity_level", entity_level_attrs)

    cell_level_attrs = [k for k, t in tags.items() if t == "cell_level"]
    if cell_level_attrs:
        cell_level_attrs.sort(
            key=lambda k: (
                len(memory.attrs[k].candidates) > 0,
                _DIFFICULTY_ORDER.get(attr_key_map[k].difficulty, 1),
            )
        )
        return NextAction("cell_level", [cell_level_attrs[0]])

    return NextAction("stop", [])


def stop_reason(memory: EntityMemory, tags: Dict[str, Tag]) -> Optional[str]:
    if memory.budget_remaining() <= 0:
        return "budget_exhausted"
    if all(t in ("sufficient", "exhausted") for t in tags.values()):
        return "sufficient_evidence"
    return None