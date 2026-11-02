"""
Prompt building blocks shared by the language-model stages.

Entity matching and both extraction templates begin with the same prefix
(SHARED_PREFIX_TEMPLATE: entity, known values, retrieved sources). Matching
writes this prefix to the provider's input cache, and extraction reads it
when its context is unchanged. Query generation does not use the prefix.
"""

from __future__ import annotations

from typing import Dict, List
from langchain_core.messages import HumanMessage

from input_layer.models import AttributeSchema, Entity


SHARED_PREFIX_TEMPLATE = """\
## Entity
Name: {entity_name}
Type: {entity_type}

## Known values
{prefilled_block}

## Retrieved sources
{context}
"""

def build_cached_messages(prefix: str, suffix: str, *, breakpoint: bool) -> list:
    """Build one user message from the shared prefix and the stage-specific
    suffix. If breakpoint is True, the prefix part carries an explicit
    cache breakpoint. The suffix is never cached."""
    prefix_block = {"type": "text", "text": prefix}
    if breakpoint:
        prefix_block["prompt_cache_breakpoint"] = {"mode": "explicit"}
    return [HumanMessage(content=[prefix_block, {"type": "text", "text": suffix}])]


def build_schema_block(attributes: List[AttributeSchema]) -> str:
    """List attributes as "- <name> (key: ..., type: ...[, unit: ...])",
    each followed by its indented description."""
    lines: List[str] = []
    for attr in attributes:
        header = f"- {attr.name} (key: {attr.key}, type: {attr.attr_type.value}"
        if attr.unit:
            header += f", unit: {attr.unit}"
        header += ")"
        lines.append(header)
        if attr.description:
            lines.append(f"  {attr.description}")
    return "\n".join(lines)


def build_prefilled_block(entity: Entity, attr_key_map: Dict[str, AttributeSchema]) -> str:
    """List the entity's known values as "  <name>: <value>".

    Confirmed absences (value=None) are skipped, since there is no value to
    show. A key missing from attr_key_map is labelled with the raw key.
    Returns "  (none)" if no value is shown.
    """
    lines: List[str] = []
    for key, cell in entity.prefilled_values.items():
        if cell.value is None:
            continue
        label = attr_key_map[key].name if key in attr_key_map else key
        lines.append(f"  {label}: {cell.value}")
    return "\n".join(lines) if lines else "  (none)"