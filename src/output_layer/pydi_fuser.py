"""
pydi_fuser.py

PyDI DataFusionEngine integration for the Output Layer.

Role in the pipeline
--------------------
The LLM pipelines (P1/P2) already perform semantic fusion per cell:
each FusedCell carries a single resolved value with a rationale.
PyDI fusion here is a *structural cross-source validation* step, not a
replacement for the LLM's reasoning.

Concretely: we treat each pipeline run (P1, P2, or a future P3) as a
"source" in PyDI's sense. When multiple pipeline outputs are available
for the same entity (e.g. running both P1 and P2), PyDI can apply its
conflict resolution functions to pick a final consensus value per cell.

When only one pipeline output is available (the common case during
development), PyDI still validates types via its normalization layer and
returns the single-source result with provenance metadata.

Input format expected by PyDI
------------------------------
DataFusionEngine.run() expects:
  - datasets:          List[pd.DataFrame], each with attrs['dataset_name']
                       and a '_id' column identifying the entity.
  - correspondences:   pd.DataFrame with columns [id1, id2, score].
                       For our use case, same entity always corresponds 1:1
                       across pipeline sources, so score = 1.0 throughout.
  - include_singletons=True: include entities that appear in only one source.

Output
------
A fused pd.DataFrame with one row per entity, plus PyDI provenance columns:
  _fusion_sources, _fusion_source_datasets, _fusion_confidence

Fusion method mapping (from project spec, Li et al. 2016)
----------------------------------------------------------
  CATEGORICAL -> voting          (general.voting)
  NUMERICAL   -> average         (numeric.average)   *see note below
  TEMPORAL    -> most_recent     (date.most_recent)
  TEXT/UNKNOWN-> voting          (safe default)

Note on NUMERICAL: PyDI's `average` is used here as the inter-pipeline
resolver, NOT recency_precision. Recency + precision preference is already
applied inside the LLM prompt (intra-source fusion). By the time values
reach the Output Layer, each pipeline has already produced its best
estimate, so averaging across pipelines is the appropriate structural step.
If you want recency_precision at this level too, swap `average` for a
custom resolver (see _build_strategy).
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

import pandas as pd

from input_layer.models import AttributeSchema, AttributeType, TableSpec

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# PyDI imports — lazy so the module is importable even if uma-pydi is absent
# ---------------------------------------------------------------------------

def _import_pydi():
    try:
        from PyDI.fusion.strategy import DataFusionStrategy
        from PyDI.fusion.engine import DataFusionEngine
        from PyDI.fusion.conflict_resolution.general import voting
        from PyDI.fusion.conflict_resolution.numeric import average
        from PyDI.fusion.conflict_resolution.date import most_recent
        return DataFusionStrategy, DataFusionEngine, voting, average, most_recent
    except ImportError as e:
        raise ImportError(
            "uma-pydi is required for PyDI fusion. "
            "Install with: pip install uma-pydi"
        ) from e


# ---------------------------------------------------------------------------
# Strategy builder
# ---------------------------------------------------------------------------

def _build_strategy(
    attributes: List[AttributeSchema],
    strategy_name: str = "web_to_table",
):
    """
    Build a DataFusionStrategy with one conflict resolver per attribute,
    selected by AttributeType per the project spec.
    """
    DataFusionStrategy, _, voting, average, most_recent = _import_pydi()

    strategy = DataFusionStrategy(name=strategy_name)
    for attr in attributes:
        if attr.attr_type == AttributeType.NUMERICAL:
            resolver = average
        elif attr.attr_type == AttributeType.TEMPORAL:
            resolver = most_recent
        else:
            # CATEGORICAL, TEXT, UNKNOWN -> majority vote
            resolver = voting
        strategy.add_attribute_fuser(attr.key, resolver)
        logger.debug(
            "Registered fuser for %r (%s) → %s",
            attr.key, attr.attr_type.value, resolver.__name__,
        )

    return strategy


# ---------------------------------------------------------------------------
# DataFrame builder
# ---------------------------------------------------------------------------

def _assembled_table_to_df(
    rows_data: Dict[str, Dict[str, Any]],
    attribute_keys: List[str],
    dataset_name: str,
) -> pd.DataFrame:
    """
    Convert {entity_name: {attr_key: value}} to a PyDI-compatible DataFrame.

    The DataFrame must have:
      - '_id' column (entity name)
      - attrs['dataset_name']
      - one column per attribute key
    """
    records = []
    for entity_name, values in rows_data.items():
        row = {"_id": entity_name}
        for key in attribute_keys:
            row[key] = values.get(key)
        records.append(row)

    df = pd.DataFrame(records)
    df.attrs["dataset_name"] = dataset_name
    return df


def _build_correspondences(entity_names: List[str]) -> pd.DataFrame:
    """
    Build a self-correspondence DataFrame for a single set of entity names.
    Used when fusing multiple pipeline outputs for the same entities.

    PyDI requires columns: id1, id2, score.
    All scores = 1.0 (same entity, known correspondence).
    """
    return pd.DataFrame({
        "id1":   entity_names,
        "id2":   entity_names,
        "score": [1.0] * len(entity_names),
    })


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def run_pydi_fusion(
    pipeline_outputs: Dict[str, Dict[str, Dict[str, Any]]],
    spec: TableSpec,
    *,
    strategy_name: str = "web_to_table",
    debug: bool = False,
) -> pd.DataFrame:
    """
    Run PyDI DataFusionEngine over one or more pipeline outputs.

    Parameters
    ----------
    pipeline_outputs:
        Dict mapping pipeline_label -> {entity_name -> {attr_key -> value}}.
        Example:
            {
                "p1": {"Berlin": {"population": 3.685, "mayor": "Kai Wegner"}},
                "p2": {"Berlin": {"population": 3.700, "mayor": "Wegner"}},
            }
        Single-pipeline use (most common during dev):
            {"p2": records_to_table(records, spec)}

    spec:
        The original TableSpec — carries schema metadata for strategy building.

    strategy_name:
        Label for the DataFusionStrategy (cosmetic, appears in PyDI debug output).

    debug:
        Pass True to enable PyDI's debug output (written to a temp JSON file).

    Returns
    -------
    pd.DataFrame with one row per entity, columns = attribute_keys, plus
    PyDI provenance columns (_fusion_sources, _fusion_source_datasets,
    _fusion_confidence). Index is the entity name (_id column).
    """
    _, DataFusionEngine, _, _, _ = _import_pydi()

    attribute_keys = [a.key for a in spec.attributes]
    entity_names   = spec.entity_names

    # Build one DataFrame per pipeline output
    datasets: List[pd.DataFrame] = []
    for label, entity_dict in pipeline_outputs.items():
        df = _assembled_table_to_df(entity_dict, attribute_keys, dataset_name=label)
        datasets.append(df)
        logger.info("PyDI source: %r | shape=%s", label, df.shape)

    if not datasets:
        raise ValueError("pipeline_outputs is empty — nothing to fuse.")

    # When only one pipeline is provided, PyDI still validates and annotates
    # via include_singletons=True. The "correspondences" DataFrame is a
    # self-join (same entity appears only once), which is valid — PyDI
    # returns the single-source row with provenance metadata.
    correspondences = _build_correspondences(entity_names)

    strategy = _build_strategy(spec.attributes, strategy_name=strategy_name)
    engine   = DataFusionEngine(strategy=strategy, debug=debug)

    logger.info(
        "Running PyDI fusion | sources=%d | entities=%d | attributes=%d",
        len(datasets), len(entity_names), len(attribute_keys),
    )

    fused_df = engine.run(
        datasets=datasets,
        correspondences=correspondences,
        include_singletons=True,
    )

    # Set entity name as index for easier downstream lookup
    if "_id" in fused_df.columns:
        fused_df = fused_df.set_index("_id")

    logger.info(
        "PyDI fusion complete | output shape=%s | columns=%s",
        fused_df.shape, fused_df.columns.tolist(),
    )

    return fused_df
