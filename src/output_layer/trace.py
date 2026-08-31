"""
output_layer/trace.py

Pure construction of a run's canonical trace -- no filesystem access here
(see output_layer/io.py for writing). Pipeline-agnostic: everything below
consumes StageCall / AgentTurn / RetrievalCallMeta from core.models and an
AssembledTable from this package; it never branches on which pipeline
produced them.

CellReport is the fused, per-cell view -- the join between the assembled
table and the LLM calls that produced it. No candidates here; look them
up via entity_match_call_id / extraction_call_id in llm_calls.

RunTrace additionally carries:
  - agent_turns: empty for P1/P2, populated for P3's search-trace section
    (iteration count, E/C tag distribution, budget exhaustion, stop reason).
  - retrieval: Dict[entity_name, List[RetrievalCallMeta]], uniform across
    all three pipelines, so "number of retrieval calls" and "distinct
    sources visited" are one generic function in the eval framework
    instead of three pipeline-specific parsers.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple

from core.models import AgentTurn, RetrievalCallMeta, RunInfo, StageCall
from input_layer.models import TableSpec
from pydantic import BaseModel

from .models import AssembledTable

logger = logging.getLogger(__name__)


class CellReport(BaseModel):
    """
    Fused, per-cell view. Carries raw_value and cast_error alongside the
    cast `value`, so this model fully subsumes the old standalone
    provenance JSON -- there is no separate provenance file format. No
    confidence field: neither the input layer nor fusion.py produces one.
    """
    entity_name: str
    attr_key:    str

    value:              Any
    raw_value:          Any = None
    is_null:            bool
    null_reason:        Optional[str] = None
    resolver:           Optional[str] = None
    fusion_reason:      str = ""
    winning_source_url: Optional[str] = None
    cell_source:        str = "unknown"  # AssembledCell.source: "input" | resolver name | "unknown"
    cast_error:         Optional[str] = None

    entity_match_call_id: Optional[str] = None
    extraction_call_id:   Optional[str] = None


class RunTrace(BaseModel):
    run_info:    RunInfo
    run_summary: Dict[str, Any]
    input_layer: Dict[str, Any]

    llm_calls:   Dict[str, StageCall]
    retrieval:   Dict[str, List[RetrievalCallMeta]]
    agent_turns: Dict[str, List[AgentTurn]] = {}   # empty for P1/P2
    cells:       Dict[str, CellReport]


# ---------------------------------------------------------------------------
# Construction
# ---------------------------------------------------------------------------

def build_call_index(calls: List[StageCall]) -> Dict[Tuple[str, str], Dict[str, str]]:
    """(entity_name, attr_key) -> {"entity_match": call_id, "extraction": call_id}

    If an attribute was targeted by more than one call (P3's repeated
    turns), the LAST call for that stage wins -- the trace's cells always
    reference the call that produced the fused value's final candidates,
    which for a repeatedly-queried attribute is the most recent one.
    """
    index: Dict[Tuple[str, str], Dict[str, str]] = {}
    for call in sorted(calls, key=lambda c: c.turn_index):
        for attr_key in call.attr_keys:
            index.setdefault((call.entity_name, attr_key), {})[call.stage] = call.call_id
    return index


def build_cells(
    assembled_table: AssembledTable,
    call_index: Dict[Tuple[str, str], Dict[str, str]],
) -> Dict[str, CellReport]:
    """One CellReport per (entity, attr_key) actually present in the
    assembled table, fused values read directly off AssembledCell -- no
    re-derivation of fusion logic here."""
    cells: Dict[str, CellReport] = {}
    for row in assembled_table.rows:
        for attr_key in assembled_table.attribute_keys:
            ac = row.cells.get(attr_key)
            if ac is None:
                continue
            ids = call_index.get((row.entity_name, attr_key), {})
            cells[f"{row.entity_name}::{attr_key}"] = CellReport(
                entity_name=row.entity_name,
                attr_key=attr_key,
                value=ac.value,
                raw_value=ac.raw_value,
                is_null=ac.is_null,
                null_reason=ac.null_reason,
                resolver=ac.fusion_method,
                fusion_reason=ac.rationale or "",
                winning_source_url=ac.winning_url,
                cell_source=ac.source,
                cast_error=ac.cast_error,
                entity_match_call_id=ids.get("entity_match"),
                extraction_call_id=ids.get("extraction"),
            )
    return cells


def build_run_trace(
    *,
    run_info: RunInfo,
    spec: TableSpec,
    assembled_table: AssembledTable,
    calls: List[StageCall],
    retrieval: Dict[str, List[RetrievalCallMeta]],
    agent_turns: Optional[Dict[str, List[AgentTurn]]] = None,
) -> RunTrace:
    """
    spec, assembled_table, calls (from the pipeline's own
    build_stage_calls()), retrieval (uniform RetrievalCallMeta shape),
    and agent_turns (P3 only) are combined into the single canonical
    trace. run_summary is computed here, once, from `calls` and
    `assembled_table` directly -- not re-derived per pipeline, so P1/P2/P3
    run summaries are computed identically.
    """
    llm_calls = {c.call_id: c for c in calls}
    cells     = build_cells(assembled_table, build_call_index(calls))

    total_in     = sum(c.llm_input_tokens        for c in calls)
    total_cached = sum(c.llm_cached_input_tokens  for c in calls)
    total_out    = sum(c.llm_output_tokens        for c in calls)
    total_cost   = sum(c.llm_cost_usd             for c in calls)
    total_candidates = sum(
        len(v) for c in calls if c.stage == "extraction" for v in c.candidates_by_attr.values()
    )
    filled_cells = sum(1 for cell in cells.values() if not cell.is_null)

    n_retrieval_calls = sum(len(v) for v in retrieval.values())
    # Sources without a URL (rare) are excluded from this count -- see
    # RetrievalCallMeta.urls. If URL-loss rate differs systematically
    # across pipelines this could bias the comparison; not expected to
    # matter in practice since Exa results reliably include a url.
    distinct_sources = {
        url for calls_for_entity in retrieval.values()
        for call in calls_for_entity for url in call.urls
    }

    run_summary = {
        "n_entities":                spec.n_entities,
        "n_attributes":              spec.n_attributes,
        "total_candidates":          total_candidates,
        "filled_cells":              filled_cells,
        "total_cells":               assembled_table.n_rows * assembled_table.n_cols,
        "fill_rate":                 round(assembled_table.fill_rate(), 4),
        "total_input_tokens":        total_in,
        "total_cached_input_tokens": total_cached,
        "total_output_tokens":       total_out,
        "total_cost_usd":            round(total_cost, 6),
        "n_retrieval_calls":         n_retrieval_calls,
        "n_distinct_sources":        len(distinct_sources),
    }

    return RunTrace(
        run_info=run_info,
        run_summary=run_summary,
        input_layer=spec.model_dump(),
        llm_calls=llm_calls,
        retrieval=retrieval,
        agent_turns=agent_turns or {},
        cells=cells,
    )