"""
pipelines/p3/graph.py

LangGraph implementation of P3's per-entity agent loop, with an
explicit state graph: node = one turn type, conditional edge = the
Evaluation-driven routing decision.

Graph shape:

    START -> evaluate --(entity_level)--> entity_turn --> evaluate
                       --(cell_level)--> cell_turn --> evaluate
                       --(stop)--> END

One graph is built once per run_pipeline3_agent_oriented() call (chains
are shared across entities, same as before); one *invocation* of that
graph runs a single entity to completion.
"""

from __future__ import annotations

import operator
from typing import Annotated, Dict, List, Optional, Set, TypedDict

from langgraph.graph import END, START, StateGraph

from core.entity_match import EntityMatchChain
from core.extraction import ExtractionChain
from core.models import (
    AgentTurn,
    AttrTag,
    EntityMatchResult,
    ExtractionResult,
    RetrievalCallMeta,
    StageCall,
    sources_from_results,
)
from core.query_gen import QueryGenerationChain
from core.source_context import build_source_index, filter_context
from input_layer.models import AttributeSchema, Entity
from web_retrieval.query_builder import QueryConfig, build_entity_query
from web_retrieval.retriever import ExaRetriever, build_exclusion_list, url_to_exclude_entry
from web_retrieval.web_retrieval import format_context_for_prompt, retrieve_single_query

from .evaluation import NextAction, decide_next_action, evaluate, stop_reason
from .few_shots import get_few_shot_cell, get_few_shot_entity
from .memory import EntityMemory
from .models import EntityAgentResult


def _format_excluded_domains(entity_type: str, attr_seen_urls: Set[str]) -> str:
    """Two-line block for the query-gen prompt: static dataset-wide
    exclusions (always active) vs. dynamic per-attribute exclusions
    (sources already consumed for this specific attribute)."""
    permanent = build_exclusion_list(entity_type)
    dynamic = sorted({url_to_exclude_entry(u) for u in attr_seen_urls})
    lines = [f"Permanently excluded: {', '.join(permanent) or '(none)'}"]
    lines.append(f"Already tried: {', '.join(dynamic) if dynamic else '(none yet)'}")
    return "\n".join(lines)

class P3State(TypedDict):
    entity: Entity
    entity_type: str
    attr_key_map: Dict[str, AttributeSchema]
    memory: EntityMemory  # mutated in place by turn nodes -- deliberately
                           # NOT a reducer field; see turn nodes below.
    turn_index: int
    next_action: Optional[NextAction]
    # Set once, on the terminating evaluate_node call, then read back in
    # run_entity_via_graph. NOT stamped onto turns[-1] in place inside
    # the node -- see evaluate_node's docstring for why.
    final_stop_reason: Optional[str]
    # Annotated + operator.add: each node returns only the NEW items for
    # this turn, and LangGraph concatenates them onto the running list.
    # This is the graph-native replacement for the plain loop's
    # `stage_calls.append(...)` / `turns.append(...)` calls.
    stage_calls: Annotated[List[StageCall], operator.add]
    retrieval_calls: Annotated[List[RetrievalCallMeta], operator.add]
    turns: Annotated[List[AgentTurn], operator.add]
    current_tags: Optional[Dict[str, AttrTag]]   # last-write-wins, set by evaluate_node


def _null_match_and_extraction(attr_keys: List[str], error: str):
    """A failed retrieval means there's nothing to match or extract from --
    skip both LLM calls entirely rather than running EntityMatchChain
    against a blank context."""
    match = EntityMatchResult(error=error)
    extraction = ExtractionResult(attributes={k: [] for k in attr_keys}, error=error)
    return match, extraction


def build_p3_graph(
    *,
    retriever: ExaRetriever,
    match_chain: EntityMatchChain,
    entity_extraction_chain: ExtractionChain,
    cell_extraction_chain: ExtractionChain,
    query_gen_chain: QueryGenerationChain,
    top_k_context: int,
    query_config: QueryConfig,
):
    """Builds the graph once per run_pipeline3_agent_oriented() call.

    Node functions close over the chains/retriever/config passed here
    rather than carrying them in P3State: they're shared, constant-for-
    the-run dependencies, not per-turn data -- putting them in state
    would mean re-threading the same objects through every node's return
    value for no benefit, and would make them look like something the
    graph's checkpointer should persist, which they shouldn't (they're
    not serializable and not run-specific).
    """

    def evaluate_node(state: P3State) -> dict:
        """Deliberately does NOT mutate state["turns"][-1] in place to stamp
        the stop reason (an earlier version of this file did, copying the
        pre-LangGraph loop's convention). That mutation is invisible to
        LangGraph's state machinery -- it isn't threaded through a
        reducer, so it doesn't survive being re-read/re-emitted on the
        next step. The stop reason is instead returned as its own
        top-level field and applied to the last turn once, in plain
        Python, after graph execution finishes (see run_entity_via_graph).
        """
        memory = state["memory"]
        tags = evaluate(memory)                      # Dict[attr_key, Tag]
        reason = stop_reason(memory, tags)
        action = decide_next_action(memory, tags, state["attr_key_map"])
        final_reason = (reason or "budget_exhausted") if (reason or action.kind == "stop") else None
        attr_tags = {
            k: AttrTag(tag=t, insufficiency_reason=memory.attrs[k].insufficiency_reason())
            for k, t in tags.items()
        }
        return {"next_action": action, "final_stop_reason": final_reason, "current_tags": attr_tags}

    def route_after_evaluate(state: P3State) -> str:
        kind = state["next_action"].kind
        if kind == "entity_level":
            return "entity_turn"
        if kind == "cell_level":
            return "cell_turn"
        return END

    def entity_turn_node(state: P3State) -> dict:
        entity, entity_type = state["entity"], state["entity_type"]
        attr_key_map, memory = state["attr_key_map"], state["memory"]
        turn_index = state["turn_index"]
        attr_keys = state["next_action"].attr_keys

        attrs_batch = [attr_key_map[k] for k in attr_keys]
        all_attrs = list(attr_key_map.values())
        query = build_entity_query(entity, attrs_batch, attr_key_map, config=query_config)

        retrieval = retrieve_single_query(
            query, retriever, seen_urls=memory.excluded_urls_for(attr_keys), top_k=top_k_context  # CHANGED
        )
        urls = [r.url for r in retrieval.results if r.url]

        if retrieval.error or retrieval.is_empty:
            match_result, extraction = _null_match_and_extraction(
                attr_keys, retrieval.error or "No sources retrieved.")
        else:
            context = format_context_for_prompt(retrieval, top_k=top_k_context)
            source_index = build_source_index(retrieval, top_k=top_k_context)
            match_result = match_chain.run(
                entity=entity,
                entity_type=entity_type,
                context=context,
                all_attrs=all_attrs,
                source_index=source_index,
            )
            # matched_context = (
            #     filter_context(context, match_result.matching_indices)
            #     if not match_result.error and match_result.matching_indices
            #     else context
            # )
            n_total_sources = len(match_result.source_matches)
            n_matched = len(match_result.matching_indices)
            if match_result.error or n_matched == n_total_sources:
                matched_context = context  # nothing dropped — reuse original string for cache hit
            else:
                matched_context = filter_context(context, match_result.matching_indices)
            extraction = entity_extraction_chain.run(
                entity=entity,
                target_attrs=attrs_batch,
                all_attrs=all_attrs,
                context=matched_context,
                entity_type=entity_type,
                source_matches=match_result.source_matches,
                source_index=source_index,
                few_shot=get_few_shot_entity(entity_type),
                call_id=f"{entity.name}::t{turn_index}::extraction",   # <-- add
                reuse_cached_prefix=(not match_result.error and matched_context is context),
            )

        # Mutating `memory` here (not returning it) is deliberate: it's
        # the same EntityMemory instance already in state, so the
        # mutation is visible to evaluate_node on the next step without
        # needing a reducer -- only the append-only trace lists below
        # need one, since those must be threaded explicitly through
        # each node's return value.
        memory.record_entity_turn(attr_keys, extraction.attributes, urls)

        stage_calls = [
            StageCall(
                call_id=f"{entity.name}::t{turn_index}::entity_match",
                stage="entity_match",
                entity_name=entity.name,
                attr_keys=attr_keys,
                turn_index=turn_index,
                query_mode="entity_level",
                query=query, 
                prompt=match_result.prompt,
                source_matches=match_result.source_matches,
                llm_input_tokens=match_result.llm_input_tokens,
                llm_cached_input_tokens=match_result.llm_cached_input_tokens,
                llm_cache_write_tokens=match_result.llm_cache_write_tokens,
                llm_output_tokens=match_result.llm_output_tokens,
                llm_cost_usd=match_result.llm_cost_usd,
                error=match_result.error,
            ),
            StageCall(
                call_id=f"{entity.name}::t{turn_index}::extraction",
                stage="extraction",
                entity_name=entity.name,
                attr_keys=attr_keys,
                turn_index=turn_index,
                query_mode="entity_level",
                query=query, 
                prompt=extraction.prompt,
                candidates_by_attr=extraction.attributes,
                llm_input_tokens=extraction.llm_input_tokens,
                llm_cached_input_tokens=extraction.llm_cached_input_tokens,
                llm_cache_write_tokens=extraction.llm_cache_write_tokens,
                llm_output_tokens=extraction.llm_output_tokens,
                llm_cost_usd=extraction.llm_cost_usd,
                error=extraction.error,
            ),
        ]
        retrieval_meta = RetrievalCallMeta(
            entity_name=entity.name,
            attr_key=None,  # P3's entity-level retrieval is not per-attribute
            query=query,
            cached=retrieval.cached,
            n_results=len(retrieval.results),
            sources=sources_from_results(retrieval.results),
            retrieval_time_ms=retrieval.retrieval_time_ms,
            turn_index=turn_index,
            query_mode="entity_level",
        )
        turn = AgentTurn(
            entity_name=entity.name,
            action_kind="entity_level",
            turn_index=turn_index,
            tagged=state["current_tags"],
            queries_issued=1,
            budget_remaining=memory.budget_remaining(),
        )
        stage_calls = [c for c in stage_calls if c.prompt is not None]  # drop synthetic (no LLM call)
        return {
            "stage_calls": stage_calls,
            "retrieval_calls": [retrieval_meta],
            "turns": [turn],
            "turn_index": turn_index + 1,
        }

    def cell_turn_node(state: P3State) -> dict:
        entity, entity_type = state["entity"], state["entity_type"]
        attr_key_map, memory = state["attr_key_map"], state["memory"]
        turn_index = state["turn_index"]
        attr_key = state["next_action"].attr_keys[0]
        attr = attr_key_map[attr_key]
        all_attrs = list(attr_key_map.values())
        attr_mem = memory.attrs[attr_key]

        # NEW: attribute-scoped exclusion, not memory.seen_urls (entity-wide)
        excluded_urls = memory.excluded_urls_for([attr_key])
        # excluded_domains_block = _format_excluded_domains(entity_type, excluded_urls)  # NEW

        qgen = query_gen_chain.run(
            entity=entity,
            entity_type=entity_type,
            attr=attr,
            query_tried=attr_mem.queries_tried_block(),
            # search_status_block=attr_mem.search_status_block(),
            # memory_snippet=attr_mem.snippet(),
            # excluded_domains_block=excluded_domains_block,
        )
        query = qgen.query or f"{entity.display_name} {attr.name}"  # last-resort fallback

        qgen_call = StageCall(
            call_id=f"{entity.name}::t{turn_index}::query_generation",
            stage="query_generation",
            entity_name=entity.name,
            attr_keys=[attr_key],
            turn_index=turn_index,
            query_mode="cell_level",
            query=qgen.query,
            prompt=qgen.prompt,
            reasoning=qgen.reasoning,
            llm_input_tokens=qgen.llm_input_tokens,
            llm_cached_input_tokens=qgen.llm_cached_input_tokens,
            llm_cache_write_tokens=qgen.llm_cache_write_tokens,
            llm_output_tokens=qgen.llm_output_tokens,
            llm_cost_usd=qgen.llm_cost_usd,
            error=qgen.error,
        )

        retrieval = retrieve_single_query(
            query, retriever, seen_urls=excluded_urls, top_k=top_k_context  # CHANGED
        )
        urls = [r.url for r in retrieval.results if r.url]

        if retrieval.error or retrieval.is_empty:
            match_result, extraction = _null_match_and_extraction(
                [attr_key], retrieval.error or "No sources retrieved.")
        else:
            context = format_context_for_prompt(retrieval, top_k=top_k_context)
            source_index = build_source_index(retrieval, top_k=top_k_context)
            match_result = match_chain.run(
                entity=entity,
                entity_type=entity_type,
                context=context,
                all_attrs=all_attrs,
                source_index=source_index,
                query=query,   # NEW
            )
            # matched_context = (
            #     filter_context(context, match_result.matching_indices)
            #     if not match_result.error and match_result.matching_indices
            #     else context
            # )
            n_total_sources = len(match_result.source_matches)
            n_matched = len(match_result.matching_indices)
            if match_result.error or n_matched == n_total_sources:
                matched_context = context
            else:
                matched_context = filter_context(context, match_result.matching_indices)
            extraction = cell_extraction_chain.run(
                entity=entity,
                target_attrs=[attr],
                all_attrs=all_attrs,
                context=matched_context,
                entity_type=entity_type,
                source_matches=match_result.source_matches,
                source_index=source_index,
                few_shot=get_few_shot_cell(attr.attr_type),
                call_id=f"{entity.name}::t{turn_index}::extraction",   # <-- add
                reuse_cached_prefix=(not match_result.error and matched_context is context),
            )

        memory.record_cell_turn(attr_key, query, extraction.attributes.get(attr_key, []), urls)

        stage_calls = [
            qgen_call,
            StageCall(
                call_id=f"{entity.name}::t{turn_index}::entity_match",
                stage="entity_match",
                entity_name=entity.name,
                attr_keys=[attr_key],
                turn_index=turn_index,
                query_mode="cell_level",
                query=query, 
                prompt=match_result.prompt,
                source_matches=match_result.source_matches,
                llm_input_tokens=match_result.llm_input_tokens,
                llm_cached_input_tokens=match_result.llm_cached_input_tokens,
                llm_cache_write_tokens=match_result.llm_cache_write_tokens,
                llm_output_tokens=match_result.llm_output_tokens,
                llm_cost_usd=match_result.llm_cost_usd,
                error=match_result.error,
            ),
            StageCall(
                call_id=f"{entity.name}::t{turn_index}::extraction",
                stage="extraction",
                entity_name=entity.name,
                attr_keys=[attr_key],
                turn_index=turn_index,
                query_mode="cell_level",
                query=query, 
                prompt=extraction.prompt,
                candidates_by_attr=extraction.attributes,
                llm_input_tokens=extraction.llm_input_tokens,
                llm_cached_input_tokens=extraction.llm_cached_input_tokens,
                llm_cache_write_tokens=extraction.llm_cache_write_tokens,
                llm_output_tokens=extraction.llm_output_tokens,
                llm_cost_usd=extraction.llm_cost_usd,
                error=extraction.error,
            ),
        ]
        retrieval_meta = RetrievalCallMeta(
            entity_name=entity.name,
            attr_key=attr_key,
            query=query,
            cached=retrieval.cached,
            n_results=len(retrieval.results),
            sources=sources_from_results(retrieval.results),
            retrieval_time_ms=retrieval.retrieval_time_ms,
            turn_index=turn_index,
            query_mode="cell_level",
        )
        turn = AgentTurn(
            entity_name=entity.name,
            action_kind="cell_level",
            turn_index=turn_index,
            tagged=state["current_tags"],
            queries_issued=1,
            budget_remaining=memory.budget_remaining(),
        )
        stage_calls = [c for c in stage_calls if c.prompt is not None]  # drop synthetic (no LLM call)
        return {
            "stage_calls": stage_calls,
            "retrieval_calls": [retrieval_meta],
            "turns": [turn],
            "turn_index": turn_index + 1,
        }

    graph = StateGraph(P3State)
    graph.add_node("evaluate", evaluate_node)
    graph.add_node("entity_turn", entity_turn_node)
    graph.add_node("cell_turn", cell_turn_node)
    graph.add_edge(START, "evaluate")
    graph.add_conditional_edges(
        "evaluate",
        route_after_evaluate,
        {"entity_turn": "entity_turn", "cell_turn": "cell_turn", END: END},
    )
    graph.add_edge("entity_turn", "evaluate")
    graph.add_edge("cell_turn", "evaluate")

    # No checkpointer: an earlier version used one (MemorySaver) purely
    # to recover partial state if a node raised mid-entity, but
    # checkpointing round-trips state through msgpack serialization,
    # which (a) doesn't support EntityMemory/Entity/AttributeSchema
    # without registration and (b) LangGraph warns will be enforced,
    # not just warned about, in a future version. graph.stream() below
    # gets the same partial-recovery benefit for free, with no
    # serialization involved at all -- just keep the last state yielded
    # before an exception propagates.
    return graph.compile()


def run_entity_via_graph(
    graph,
    *,
    entity: Entity,
    entity_type: str,
    attr_key_map: Dict[str, AttributeSchema],
) -> EntityAgentResult:
    """Runs one entity to completion, streaming state rather than using a
    single invoke() call: keeping the last state yielded gives the same
    partial-recovery-on-exception behavior a checkpointer would, with no
    serialization involved (see build_p3_graph's docstring)."""
    target_keys = [k for k in attr_key_map if not entity.is_prefilled(k)]
    if not target_keys:
        return EntityAgentResult(entity_name=entity.name, stop_reason="all_prefilled")

    target_attrs = [attr_key_map[k] for k in target_keys]      # <-- new
    memory = EntityMemory.for_attrs(entity.name, target_attrs) # <-- changed arg
    initial_state: P3State = {
        "entity": entity,
        "entity_type": entity_type,
        "attr_key_map": attr_key_map,
        "memory": memory,
        "turn_index": 0,
        "next_action": None,
        "final_stop_reason": None,
        "stage_calls": [],
        "retrieval_calls": [],
        "turns": [],
    }
    config = {"recursion_limit": 50}
    last_state: P3State = initial_state

    try:
        for state in graph.stream(initial_state, config=config, stream_mode="values"):
            last_state = state
        turns = last_state["turns"]
        reason = last_state.get("final_stop_reason") or "sufficient_evidence"
        if turns:
            turns[-1].stop_reason = reason
            turns[-1].final_tags = last_state.get("current_tags") or {}
        return EntityAgentResult(
            entity_name=entity.name,
            candidates=last_state["memory"].all_candidates(),
            turns=turns,
            stage_calls=last_state["stage_calls"],
            retrieval_calls=last_state["retrieval_calls"],
            stop_reason=reason,
        )
    except Exception as exc:  # keep one bad entity from failing the whole run
        return EntityAgentResult(
            entity_name=entity.name,
            candidates=last_state["memory"].all_candidates(),
            turns=last_state.get("turns", []),
            stage_calls=last_state.get("stage_calls", []),
            retrieval_calls=last_state.get("retrieval_calls", []),
            error=str(exc),
        )