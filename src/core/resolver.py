"""
resolver.py

Fusion-resolver lookup, shared by Output Layer's fusion.py. Lives here
(not in output_layer or a pipeline module) since any pipeline's schema
may carry a fusion_resolver override that fusion.py needs to read.
"""

from __future__ import annotations

from typing import Dict, Optional

from input_layer.models import AttributeSchema

TYPE_DEFAULT_RESOLVER: Dict[str, str] = {
    "categorical": "voting",
    "numerical":   "median",
    "temporal":    "most_recent",
}


def resolver_name_for(schema: AttributeSchema) -> str:
    """Explicit schema.fusion_resolver wins if set, else type default fallback."""
    explicit: Optional[str] = getattr(schema, "fusion_resolver", None)
    if explicit:
        return explicit.strip().lower()
    return TYPE_DEFAULT_RESOLVER.get(schema.attr_type.value, "voting")