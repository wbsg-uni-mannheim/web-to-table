"""
p2_record_oriented
==================

Pipeline 2: Record-Oriented (Information Extraction + Data Integration).

Public API
----------
Callers only need to import from this package — internal modules are
an implementation detail.

    from p2_record_oriented import run_pipeline2, records_to_table
    from p2_record_oriented import EntityRecord, FusedCell, CandidateValue

Typical usage
-------------
    from input_layer import from_json_file
    from web_retrieval import TavilyRetriever
    from p2_record_oriented import run_pipeline2, records_to_table

    spec = from_json_file("cities.json")
    retriever = TavilyRetriever(entity_type=spec.entity_type)

    records = run_pipeline2(spec, retriever)
    table = records_to_table(records, spec)

Module layout
-------------
models.py      CandidateValue, FusedCell, EntityRecord — Pydantic models
few_shots.py   Type-conditional few-shot examples (Brinkmann et al., 2024)
chain.py       LangChain IE + DI chain: prompt template, structured LLM output,
               response mapper, fusion method selector, token count callback.
               Replaces: fusion.py, prompt_builder.py, llm_client.py, parser.py
runner.py      Orchestrator: run_pipeline2, records_to_table
"""

from .chain import DEFAULT_CONFIDENCE_THRESHOLD, P2Chain, fusion_method
from .models import CandidateValue, EntityRecord, FusedCell
from .runner import run_pipeline2

__all__ = [
    # Dataclasses
    "CandidateValue",
    "FusedCell",
    "EntityRecord",
    # Entry points
    "run_pipeline2",
    "records_to_table",
    # Chain (exposed for callers that want to instantiate directly,
    # e.g. tests or notebooks that bypass run_pipeline2)
    "P2Chain",
    # Config / utilities
    "DEFAULT_CONFIDENCE_THRESHOLD",
    "fusion_method",
]