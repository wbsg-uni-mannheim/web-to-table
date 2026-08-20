"""
helpers.py

P1-specific helper(s) plus re-exports of the P2-V2 infrastructure that is
identical at cell granularity (LLM factory, retry/backoff, token counting,
cost estimation, structured-output + raw-JSON fallback, fusion-resolver
lookup, prefilled-context formatting). Keeping these in one place in
pipelines.p2_v2.helpers avoids two copies of retry/pricing logic drifting
apart; P1 only adds what's genuinely cell-specific.
"""

from __future__ import annotations

from typing import List

from input_layer.models import AttributeSchema

from ..p2_record_oriented.helpers import (  # noqa: F401 — re-exported for p1.extraction / p1.runner
    TokenCountHandler,
    build_llm,
    build_prefilled_block,
    estimate_cost,
    invoke_structured_with_fallback,
    resolver_name_for,
    _DEFAULT_MODELS,
    MAX_TOKENS,
)


def build_attribute_block(attr: AttributeSchema) -> str:
    """
    Single-attribute analogue of p2_v2.helpers.build_schema_block, which
    formats a List[AttributeSchema]. P1's extraction prompt only ever
    targets one attribute per call, so this renders just that one entry
    (name, key, type, unit, description) in the same format P2-V2 uses,
    to keep the two prompts visually/structurally consistent.
    """
    header = f"- {attr.name} (key: {attr.key}, type: {attr.attr_type.value}"
    if attr.unit:
        header += f", unit: {attr.unit}"
    header += ")"
    lines: List[str] = [header]
    if attr.description:
        lines.append(f"  {attr.description}")
    return "\n".join(lines)
