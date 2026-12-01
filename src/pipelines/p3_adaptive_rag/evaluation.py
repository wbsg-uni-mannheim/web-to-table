"""
Deterministic evaluation step of P3: tags each attribute and chooses the
next action.

Before every turn, each open attribute is tagged:

- sufficient: the sufficiency check of AttributeMemory.is_sufficient()
  holds,
- entity_level: otherwise, if it has entity-level queries left,
- cell_level: otherwise, if it has cell-level queries left,
- exhausted: otherwise.

The next action follows a fixed priority: stop if the entity's search
budget is spent, otherwise one entity turn for all entity_level
attributes, otherwise one cell turn for one cell_level attribute,
otherwise stop. The model controls what to search in cell turns, and this
module controls when to stop.
"""

from __future__ import annotations

from typing import Dict, Literal, Optional

from input_layer.models import AttributeSchema
from .memory import EntityMemory

Tag = Literal["entity_level", "cell_level", "sufficient", "exhausted"]

# Order in which cell turns serve attributes of equal standing. Unknown
# difficulty counts as medium.
_DIFFICULTY_ORDER = {"easy": 0, "medium": 1, "hard": 2}


def evaluate(memory: EntityMemory) -> Dict[str, Tag]:
    """Tag every attribute in memory."""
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
    """The next action: an entity turn covering attr_keys, a cell turn for
    attr_keys[0], or stop (attr_keys empty)."""

    def __init__(self, kind: Literal["entity_level", "cell_level", "stop"], attr_keys):
        self.kind = kind
        self.attr_keys = attr_keys


def decide_next_action(
    memory: EntityMemory, tags: Dict[str, Tag], attr_key_map: Dict[str, AttributeSchema]
) -> NextAction:
    """Choose the next action by fixed priority.

    1. Stop if the entity's search budget is spent.
    2. Otherwise, one entity turn for all attributes tagged entity_level.
    3. Otherwise, one cell turn for one attribute tagged cell_level:
       attributes without candidates first, then easy before medium
       before hard.
    4. Otherwise, stop.
    """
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
    """Return "sufficient_evidence" if every tag is sufficient or exhausted
    (checked first), "budget_exhausted" if the search budget is spent, and
    None otherwise."""
    if all(t in ("sufficient", "exhausted") for t in tags.values()):
        return "sufficient_evidence"
    if memory.budget_remaining() <= 0:
        return "budget_exhausted"
    return None