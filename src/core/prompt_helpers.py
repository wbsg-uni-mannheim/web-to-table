"""
core/prompt_helpers.py

Shared prompt-building helpers, used by every pipeline (P1/P2, and P3's
entity-level turns) — not P2-specific. LLM plumbing (build_llm, retry,
token counting, cost estimation, structured-output fallback) lives in
core/llm.py, and source-context parsing (split_sources, filter_context,
build_source_index) lives in core/source_context.py, since all three are
identical logic needed by every pipeline; kept in a pipeline's own module
it would either duplicate or force pipeline-to-pipeline imports.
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
    """Prefix block gets the cache breakpoint; suffix (task) is never cached."""
    prefix_block = {"type": "text", "text": prefix}
    if breakpoint:
        prefix_block["prompt_cache_breakpoint"] = {"mode": "explicit"}
    return [HumanMessage(content=[prefix_block, {"type": "text", "text": suffix}])]


def build_schema_block(attributes: List[AttributeSchema]) -> str:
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
    """Skip confirmed-null cells (value is None) — nothing to show the LLM.
    This is distinct from Entity.is_prefilled()/TableSpec._is_missing(),
    which check cell existence, not whether the cell holds a displayable
    value."""
    lines: List[str] = []
    for key, cell in entity.prefilled_values.items():
        if cell.value is None:
            continue
        label = attr_key_map[key].name if key in attr_key_map else key
        lines.append(f"  {label}: {cell.value}")
    return "\n".join(lines) if lines else "  (none)"