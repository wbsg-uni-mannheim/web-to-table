"""
models.py

Pipeline 1 shares all output models with Pipeline 2.
Re-exported here so the rest of p1_value_oriented imports from a local
sibling rather than reaching across into p2_record_oriented.

If P1 ever needs P1-specific fields, extend here rather than modifying
the shared P2 models.
"""

from pipelines.p2_record_oriented.models import (  # noqa: F401
    CandidateValue,
    ChainResult,
    EntityRecord,
    FusedCell,
    VALID_FUSION_METHODS,
)
