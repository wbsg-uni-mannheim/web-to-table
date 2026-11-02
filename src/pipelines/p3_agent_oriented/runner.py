"""
Runner of P3 Agent-Oriented, plus the adapters that hand its results to
the Output Layer.

The runner builds the four chains and the graph once per run, then runs
the graph for each entity. Retrieval happens inside the loop, so the run
script only constructs the ExaRetriever.
"""

from __future__ import annotations

from typing import Dict, List, Optional

from core.entity_match import DEFAULT_MATCH_THRESHOLD, EntityMatchChain
from core.extraction import CELL_ORIENTED_TEMPLATE, RECORD_ORIENTED_TEMPLATE, ExtractionChain
from core.models import AgentTurn, CandidateValue, RetrievalCallMeta, StageCall
from core.query_gen import QueryGenerationChain
from input_layer.models import AttributeSchema, TableSpec
from web_retrieval.query_builder import QueryConfig
from web_retrieval.retriever import ExaRetriever

from .graph import build_p3_graph, run_entity_via_graph
from .models import EntityAgentResult

DEFAULT_TOP_K_CONTEXT = 5


def run_pipeline3_agent_oriented(
    spec: TableSpec,
    retriever: ExaRetriever,
    *,
    llm_provider: str = "openrouter",
    model: Optional[str] = None,
    match_threshold: float = DEFAULT_MATCH_THRESHOLD,
    top_k_context: int = DEFAULT_TOP_K_CONTEXT,
    query_config: Optional[QueryConfig] = None,
    prompt_cache_key: Optional[str] = None,
) -> Dict[str, EntityAgentResult]:
    """Run P3 over every entity of the TableSpec.

    Args:
        spec: The TableSpec from the Input Layer.
        retriever: The shared ExaRetriever.
        llm_provider: "openai" or "openrouter".
        model: Model name (falls back to the provider default).
        match_threshold: Confidence below which a conflict is kept.
        top_k_context: Results per search and sources shown to the model.
        query_config: Settings for the template entity queries.
        prompt_cache_key: OpenAI prompt-cache routing key.

    Returns:
        {entity_name: EntityAgentResult} for every entity. The table-level
        entity_type is shown in the prompts and selects the few-shot
        example.
    """
    query_config = query_config or QueryConfig()
    attr_key_map: Dict[str, AttributeSchema] = {a.key: a for a in spec.attributes}

    entity_match_chain = EntityMatchChain(
        provider=llm_provider, model=model, match_threshold=match_threshold,
        prompt_cache_key=prompt_cache_key,
    )
    entity_extraction_chain = ExtractionChain(
        provider=llm_provider, model=model, prompt_cache_key=prompt_cache_key,
        prompt_template=RECORD_ORIENTED_TEMPLATE,
    )
    cell_extraction_chain = ExtractionChain(
        provider=llm_provider, model=model, prompt_cache_key=prompt_cache_key,
        prompt_template=CELL_ORIENTED_TEMPLATE,
    )
    query_gen_chain = QueryGenerationChain(
        provider=llm_provider, model=model, prompt_cache_key=prompt_cache_key
    )

    # Built once and reused for every entity. The nodes close over the
    # chains and the retriever.
    graph = build_p3_graph(
        retriever=retriever,
        match_chain=entity_match_chain,
        entity_extraction_chain=entity_extraction_chain,
        cell_extraction_chain=cell_extraction_chain,
        query_gen_chain=query_gen_chain,
        top_k_context=top_k_context,
        query_config=query_config,
    )

    return {
        entity.name: run_entity_via_graph(
            graph, entity=entity, entity_type=spec.entity_type, attr_key_map=attr_key_map
        )
        for entity in spec.entities
    }


# --- Adapters for the Output Layer and the run trace ---


def candidates_by_entity(
    results: Dict[str, EntityAgentResult]
) -> Dict[str, Dict[str, List[CandidateValue]]]:
    """Reshape P3 results into {entity_name: {attr_key: candidates}} for
    output_layer.assembler.assemble()."""
    return {name: r.candidates for name, r in results.items()}


def build_stage_calls(results: Dict[str, EntityAgentResult]) -> List[StageCall]:
    """Concatenate the StageCalls of all entities for the run trace."""
    calls: List[StageCall] = []
    for r in results.values():
        calls.extend(r.stage_calls)
    return calls


def build_retrieval_meta(
    results: Dict[str, EntityAgentResult]
) -> Dict[str, List[RetrievalCallMeta]]:
    """Return {entity_name: retrieval records}, one per turn."""
    return {name: r.retrieval_calls for name, r in results.items()}


def build_agent_turns(results: Dict[str, EntityAgentResult]) -> Dict[str, List[AgentTurn]]:
    """Return {entity_name: turns} for the run trace (.turns.json)."""
    return {name: r.turns for name, r in results.items()}