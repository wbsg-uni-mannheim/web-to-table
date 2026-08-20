"""
fusion.py

Stage 2 of P1: fusion.

The resolver logic (median / voting / weighted_voting / most_recent /
...) is exactly the same problem at cell granularity as it is at entity
granularity: "given N candidate values for ONE attribute, pick one and
report confidence/provenance." pipelines.p2_v2.fusion.FusionRunner
already implements that per-attribute, including the local most_recent
path and the PyDI-backed path for everything else (see its module
docstring) — P1 just calls it with a singleton attribute list instead of
an entity's full attribute set, so there's no separate implementation to
maintain here.

This module only adds the cell-shaped convenience wrapper (`resolve_cell`)
and the "drop conflict candidates first" step that P2-V2 doesn't need
(P2-V2's entity_match.py already filtered the context before extraction
ever ran; P1's extraction.py sees ALL sources and reports conflicts
inline instead — see extraction.py's docstring).
"""

from __future__ import annotations

import logging
from typing import List

from input_layer.models import AttributeSchema

from ..p2_record_oriented.fusion import FusionRunner
from ..p2_record_oriented.helpers import resolver_name_for
from .models import CandidateValue, FusedCell

logger = logging.getLogger(__name__)

__all__ = ["FusionRunner", "resolve_cell"]


def resolve_cell(
    fusion_runner: FusionRunner,
    *,
    entity_name: str,
    attr: AttributeSchema,
    candidates: List[CandidateValue],
) -> FusedCell:
    """
    Fuse the candidates for ONE (entity, attribute) cell into a single
    FusedCell.

    - Drops "conflict" candidates before fusion (wrong-entity sources must
      never influence the resolved value).
    - Delegates everything else — zero/one/many-candidate handling,
      most_recent vs. PyDI resolver routing, confidence thresholds — to
      FusionRunner.run(), called with schemas=[attr] so it operates on
      exactly this one attribute.
    """
    usable = [c for c in candidates if c.match_status != "conflict"]

    if not usable:
        reason = (
            "All candidate sources were classified as referring to a different entity "
            "(conflict)." if candidates else
            "No candidates found in any retrieved source for this cell."
        )
        return FusedCell.null(
            attr_key=attr.key,
            resolver=resolver_name_for(attr),
            fusion_reason=reason,
        )

    fused = fusion_runner.run(
        entity_name=entity_name,
        schemas=[attr],
        candidates={attr.key: usable},
    )
    return fused[attr.key]
