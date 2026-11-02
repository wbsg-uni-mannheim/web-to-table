"""
Construction of a run's trace, without disk access (see io.py).

Works the same for every pipeline: it consumes the shared StageCall,
AgentTurn and RetrievalCallMeta models and the AssembledTable, and never
branches on which pipeline produced them. CellReport joins each cell of
the table with its candidates and the model calls that produced them.
"""

from __future__ import annotations

from datetime import datetime
import logging
from typing import Any, Dict, List, Optional, Tuple

from core.models import CandidateValue, AgentTurn, RetrievalCallMeta, RunInfo, StageCall
from input_layer.models import TableSpec
from pydantic import BaseModel

from .models import AssembledTable

logger = logging.getLogger(__name__)


class CellReport(BaseModel):
    """Per-cell view of the run, keyed "<entity>::<attr_key>" in the trace.

    Holds the final value with its provenance (raw value, null reason,
    resolver, fusion reason, winning URL, source, cast error), the
    candidates fusion considered, and the call_ids of the last matching,
    extraction and query-generation calls for the cell. For P3 it also
    holds the attribute's final tag and insufficiency reason.
    """
    entity_name: str
    attr_key:    str

    value:              Any
    raw_value:          Any = None
    is_null:            bool
    null_reason:        Optional[str] = None
    candidates:         List[CandidateValue] = [] 
    resolver:           Optional[str] = None
    fusion_reason:      str = ""
    winning_source_url: Optional[str] = None
    cell_source:        str = "unknown"  # AssembledCell.source: "input" | pipeline label | "missing"
    cast_error:         Optional[str] = None

    entity_match_call_id:     Optional[str] = None
    extraction_call_id:       Optional[str] = None
    query_generation_call_id: Optional[str] = None   # P3 cell-level only, else None

    # P3 only, else None: the attribute's tag when the entity's loop
    # stopped (see _last_agent_tag).
    agent_final_tag:    Optional[str] = None
    agent_final_reason: Optional[str] = None


class RunTrace(BaseModel):
    """Complete record of one run and the only input to the evaluation.

    run_summary  run-level counts, tokens, cost and duration.
    input_layer  the TableSpec as given.
    llm_calls    {call_id: StageCall}, every model call.
    retrieval    {entity_name: [RetrievalCallMeta]}, every search.
    agent_turns  {entity_name: [AgentTurn]}, P3 only.
    cells        {"<entity>::<attr_key>": CellReport}.
    """
    run_info:    RunInfo
    run_summary: Dict[str, Any]
    input_layer: Dict[str, Any]

    llm_calls:   Dict[str, StageCall]
    retrieval:   Dict[str, List[RetrievalCallMeta]]
    agent_turns: Dict[str, List[AgentTurn]] = {}
    cells:       Dict[str, CellReport]

def _last_agent_tag(
    agent_turns: Dict[str, List[AgentTurn]], entity_name: str, attr_key: str
) -> Tuple[Optional[str], Optional[str]]:
    """Return (tag, insufficiency_reason) of an attribute at the end of
    P3's loop: from the last turn's final_tags, else from the latest turn
    whose pre-turn tags contain it. (None, None) if not found."""
    turns = agent_turns.get(entity_name, [])
    if turns and attr_key in turns[-1].final_tags:
       t = turns[-1].final_tags[attr_key]
       return t.tag, t.insufficiency_reason
    for turn in reversed(agent_turns.get(entity_name, [])):
        tag = turn.tagged.get(attr_key)
        if tag is not None:
            return tag.tag, tag.insufficiency_reason
    return None, None

# ---------------------------------------------------------------------------
# Construction
# ---------------------------------------------------------------------------

def build_call_index(calls: List[StageCall]) -> Dict[Tuple[str, str], Dict[str, str]]:
    """Map (entity_name, attr_key) to {stage: call_id}.

    If several calls of a stage covered the attribute (P3), the one with
    the highest turn_index wins. The cell then refers to the last call,
    while its candidates may come from earlier turns as well.
    """
    index: Dict[Tuple[str, str], Dict[str, str]] = {}
    for call in sorted(calls, key=lambda c: c.turn_index):
        for attr_key in call.attr_keys:
            index.setdefault((call.entity_name, attr_key), {})[call.stage] = call.call_id
    return index


def build_cells(
    assembled_table: AssembledTable,
    call_index,
    candidates_by_entity: Optional[Dict[str, Dict[str, List[CandidateValue]]]] = None,
    agent_turns: Optional[Dict[str, List[AgentTurn]]] = None,
) -> Dict[str, CellReport]:
    """Build one CellReport per assembled cell, keyed
    "<entity>::<attr_key>". candidates are taken from candidates_by_entity
    (empty if not given), and P3 tags from agent_turns."""
    cells: Dict[str, CellReport] = {}
    for row in assembled_table.rows:
        for attr_key in assembled_table.attribute_keys:
            ac = row.cells.get(attr_key)
            if ac is None:
                continue
            ids = call_index.get((row.entity_name, attr_key), {})
            agent_tag, agent_reason = (
                _last_agent_tag(agent_turns, row.entity_name, attr_key)
                if agent_turns else (None, None)
            )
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
                query_generation_call_id=ids.get("query_generation"),
                candidates=(candidates_by_entity or {}).get(row.entity_name, {}).get(attr_key, []),
                agent_final_tag=agent_tag,
                agent_final_reason=agent_reason,
            )
    return cells


def build_run_trace(
    *,
    run_info: RunInfo,
    spec: TableSpec,
    assembled_table: AssembledTable,
    calls: List[StageCall],
    retrieval: Dict[str, List[RetrievalCallMeta]],
    candidates_by_entity: Optional[Dict[str, Dict[str, List[CandidateValue]]]] = None,
    agent_turns: Optional[Dict[str, List[AgentTurn]]] = None,
) -> RunTrace:
    """Build the RunTrace of a run.

    Args:
        run_info: Identity and settings of the run.
        spec: The TableSpec, stored as input_layer.
        assembled_table: The final table.
        calls: All StageCalls, from the pipeline's build_stage_calls().
        retrieval: From the pipeline's build_retrieval_meta().
        candidates_by_entity: The pre-fusion candidates, stored per cell.
        agent_turns: P3's turns, from build_agent_turns().

    run_summary holds n_entities, n_attributes, total_candidates,
    filled_cells, total_cells and fill_rate (whole table, prefilled cells
    included), duration_s, the token totals by category, total_cost_usd,
    n_retrieval_calls and n_distinct_sources (distinct non-empty URLs).
    """
    llm_calls = {c.call_id: c for c in calls}
    candidates_by_entity = candidates_by_entity or {}
    cells = build_cells(assembled_table, build_call_index(calls), candidates_by_entity, agent_turns)

    total_in     = sum(c.llm_input_tokens        for c in calls)
    total_cached = sum(c.llm_cached_input_tokens  for c in calls)
    total_write  = sum(c.llm_cache_write_tokens   for c in calls)
    total_out    = sum(c.llm_output_tokens        for c in calls)
    total_cost   = sum(c.llm_cost_usd             for c in calls)
    total_candidates = sum(len(cell.candidates) for cell in cells.values())
    filled_cells = sum(1 for cell in cells.values() if not cell.is_null)

    n_retrieval_calls = sum(len(v) for v in retrieval.values())
    distinct_sources = {
        url for calls_for_entity in retrieval.values()
        for call in calls_for_entity for url in call.urls
    }

    started = datetime.fromisoformat(run_info.started_at)
    finished = datetime.fromisoformat(run_info.finished_at)

    run_summary = {
        "n_entities":                spec.n_entities,
        "n_attributes":              spec.n_attributes,
        "total_candidates":          total_candidates,
        "filled_cells":              filled_cells,
        "total_cells":               assembled_table.n_rows * assembled_table.n_cols,
        "fill_rate":                 round(assembled_table.fill_rate(), 4),
        "duration_s":                round((finished - started).total_seconds(), 2),
        "total_input_tokens":        total_in,
        "total_cached_input_tokens": total_cached,
        "total_cache_write_tokens":  total_write,
        "total_output_tokens":       total_out,
        "total_cost_usd":            round(total_cost, 6),
        "n_retrieval_calls":         n_retrieval_calls,
        "n_distinct_sources":        len(distinct_sources),
    }

    return RunTrace(
        run_info=run_info, run_summary=run_summary, input_layer=spec.model_dump(),
        llm_calls=llm_calls, retrieval=retrieval, agent_turns=agent_turns or {}, cells=cells,
    )