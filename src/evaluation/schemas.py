"""
Read-side data models for the evaluation reader (Web-to-Table, section 6.1).

These mirror the shapes written by output_layer.io.write_run_trace(), but are
defined independently rather than imported from core.models / output_layer.models.
Two reasons:

1. DAG discipline: the project's import graph is
       core -> input_layer -> output_layer -> pipelines
   Evaluation sits outside that graph entirely and must stay a pure consumer
   of the JSON artifacts on disk. Importing core/output_layer types here would
   create a dependency the rest of the codebase doesn't have, and would break
   the reader the moment someone runs it against an old run directory using a
   prior version of those classes.
2. Forward/backward tolerance: every model below uses `extra="allow"` and only
   requires the handful of fields evaluation actually needs. Unknown/renamed
   fields on the producer side don't hard-crash the reader; they just ride
   along in `.model_extra` if anyone wants them later.

Do not add computation here (no metrics, no aggregation) -- this module only
describes what is on disk. Metrics live in a later module (section 6.2).
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, ConfigDict


class _Lenient(BaseModel):
    """Base for all read-side models: tolerate unknown/missing-but-defaulted fields."""

    model_config = ConfigDict(extra="allow")


# --------------------------------------------------------------------------- #
# <stem>.json  (lean trace: run_info, run_summary, input_layer, cells)
# --------------------------------------------------------------------------- #

class RunInfo(_Lenient):
    pipeline: str
    dataset: str
    table_title: str = ""
    input_mode: str = ""
    llm_provider: str = ""
    llm_model: str = ""
    prompt_version: Optional[str] = None
    config_hash: Optional[str] = None
    started_at: Optional[str] = None
    finished_at: Optional[str] = None
    input_file: Optional[str] = None
    output_dir: Optional[str] = None
    top_k: Optional[int] = None
    match_threshold: Optional[float] = None
    prompt_cache_key: Optional[str] = None


class CandidateValue(_Lenient):
    source_index: Optional[int] = None
    source_call_id: Optional[str] = None
    source_url: Optional[str] = None
    value: Any = None
    unit: Optional[str] = None
    timestamp: Optional[str] = None
    rationale: str = ""
    match_status: Optional[str] = None
    reputation_score: Optional[float] = None


class CellReport(_Lenient):
    entity_name: str
    attr_key: str
    value: Any = None
    raw_value: Any = None
    is_null: bool = True
    null_reason: Optional[str] = None
    candidates: List[CandidateValue] = []
    resolver: Optional[str] = None
    fusion_reason: str = ""
    winning_source_url: Optional[str] = None
    cell_source: str = "unknown"
    cast_error: Optional[str] = None
    entity_match_call_id: Optional[str] = None
    extraction_call_id: Optional[str] = None
    query_generation_call_id: Optional[str] = None
    agent_final_tag: Optional[str] = None
    agent_final_reason: Optional[str] = None


class LeanRunTrace(_Lenient):
    """The exact contents of <stem>.json. No llm_calls/retrieval/agent_turns here
    by design -- those live in the sibling .calls/.retrieval/.turns files and
    are joined in lazily via RunArtifact, only when a later analysis needs them."""

    run_info: RunInfo
    run_summary: Dict[str, Any] = {}
    input_layer: Dict[str, Any] = {}
    cells: Dict[str, CellReport] = {}


# --------------------------------------------------------------------------- #
# <stem>.calls.json  (llm_calls, full prompts included)
# --------------------------------------------------------------------------- #

class StageCall(_Lenient):
    call_id: str
    stage: Optional[str] = None
    entity_name: Optional[str] = None
    attr_keys: List[str] = []
    turn_index: int = 0
    query_mode: Optional[str] = None
    query: Optional[str] = None
    reasoning: Optional[str] = None
    prompt: Optional[str] = None
    source_matches: List[Dict[str, Any]] = []
    llm_input_tokens: int = 0
    llm_cached_input_tokens: int = 0
    llm_output_tokens: int = 0
    llm_cost_usd: float = 0.0
    error: Optional[str] = None


# --------------------------------------------------------------------------- #
# <stem>.retrieval.json  (retrieval metadata, source content NOT stripped)
# --------------------------------------------------------------------------- #

class SourceMeta(_Lenient):
    url: Optional[str] = None
    title: Optional[str] = None
    content: Optional[str] = None
    published_date: Optional[str] = None
    reputation_score: Optional[float] = None
    detected_language: Optional[str] = None


class RetrievalCallMeta(_Lenient):
    entity_name: str
    query: str = ""
    cached: bool = False
    n_results: int = 0
    sources: List[SourceMeta] = []
    retrieval_time_ms: float = 0.0
    turn_index: int = 0
    query_mode: Optional[str] = None

    @property
    def urls(self) -> List[str]:
        return [s.url for s in self.sources if s.url]


# --------------------------------------------------------------------------- #
# <stem>.turns.json  (agent_turns -- P3 only; file absent for P1/P2)
# --------------------------------------------------------------------------- #

class AttrTag(_Lenient):
    tag: str
    insufficiency_reason: str = ""


class AgentTurn(_Lenient):
    entity_name: str
    turn_index: int = 0
    tagged: Dict[str, AttrTag] = {}
    queries_issued: int = 0
    budget_remaining: int = 0
    stop_reason: Optional[str] = None
