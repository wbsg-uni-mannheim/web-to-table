"""
Agent-Oriented Pipeline Analysis (Web-to-Table, section 6.4). P3 only.

Per the doc: P3's deterministic control loop makes tool-use/planning/memory
evaluation out of scope by design. What's left to evaluate is (a) search
behavior, fully automatable from trace fields, and (b) query decomposition
quality, which the doc itself says is manual ("scale TBD") -- so this module
automates (a) fully and, for (b), only prepares the sample for a human to
score rather than inventing a scoring rubric.

Known trace gap: AgentTurn (turns.json) does NOT record whether a turn was
itself an entity-level or cell-level action -- only the post-turn attribute
tags, queries_issued, budget_remaining, stop_reason. To classify a turn, we
join to retrieval.json via (entity_name, turn_index) and read
RetrievalCallMeta.query_mode. If retrieval.json is unavailable, turn-kind
classification degrades to None (counts still work off turns.json alone).
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from .dataset import DatasetGroundTruth, DatasetSchema
from .matching import MatchConfig, values_match
from .metrics import attr_type_for, gt_value_for, non_prefilled_cells
from .reader import RunArtifact

P3_PIPELINE = "p3_agent_oriented"

# Tags as produced by pipelines/p3/evaluation.py's evaluate()
FINAL_TAGS = ("sufficient", "entity_level", "cell_level", "exhausted")


def _require_p3_turns(run: RunArtifact) -> Dict[str, list]:
    if run.pipeline != P3_PIPELINE:
        raise ValueError(f"{run.stem_path}: not a P3 run (pipeline={run.pipeline!r})")
    turns = run.turns()
    if turns is None:
        raise ValueError(f"{run.stem_path}: no .turns.json found for this run")
    return turns


def _turn_kind_lookup(run: RunArtifact, entity_name: str) -> Dict[int, str]:
    """turn_index -> "entity_level" | "cell_level", from retrieval.json.
    Empty dict if retrieval.json is unavailable for this run."""
    retrieval = run.retrieval()
    if retrieval is None:
        return {}
    lookup: Dict[int, str] = {}
    for call in retrieval.get(entity_name, []):
        if call.query_mode:
            lookup[call.turn_index] = call.query_mode
    return lookup


@dataclass
class EntitySearchTrace:
    entity_name: str
    n_turns: int
    n_entity_level_turns: int
    n_cell_level_turns: int
    n_unclassified_turns: int  # turn kind unknown (no retrieval.json, or no match)
    n_distinct_sources: int
    stop_reason: Optional[str]

    @property
    def budget_exhausted(self) -> bool:
        return self.stop_reason == "budget_exhausted"


def entity_search_trace(run: RunArtifact, entity_name: str) -> EntitySearchTrace:
    turns_by_entity = _require_p3_turns(run)
    turns = sorted(turns_by_entity.get(entity_name, []), key=lambda t: t.turn_index)
    kind_lookup = _turn_kind_lookup(run, entity_name)

    n_entity = n_cell = n_unclassified = 0
    for t in turns:
        kind = kind_lookup.get(t.turn_index)
        if kind == "entity_level":
            n_entity += 1
        elif kind == "cell_level":
            n_cell += 1
        else:
            n_unclassified += 1

    retrieval = run.retrieval()
    urls = set()
    if retrieval is not None:
        for call in retrieval.get(entity_name, []):
            urls.update(call.urls)

    stop_reason = turns[-1].stop_reason if turns else None
    return EntitySearchTrace(
        entity_name=entity_name,
        n_turns=len(turns),
        n_entity_level_turns=n_entity,
        n_cell_level_turns=n_cell,
        n_unclassified_turns=n_unclassified,
        n_distinct_sources=len(urls),
        stop_reason=stop_reason,
    )


def search_trace_stats(run: RunArtifact) -> List[EntitySearchTrace]:
    """One EntitySearchTrace per entity in a P3 run -- the raw material for
    the doc's turn-count / distinct-source / reformulation-count / budget-
    exhaustion-rate statistics. Aggregate/stratify (e.g. by attribute
    difficulty, which is a per-attribute not per-entity axis, so it applies
    to attribute_final_tags below, not here) as needed downstream."""
    turns_by_entity = _require_p3_turns(run)
    return [entity_search_trace(run, name) for name in turns_by_entity]


# --------------------------------------------------------------------------- #
# Stop reason / exhaustion, at attribute granularity
# --------------------------------------------------------------------------- #

def attribute_final_tags(run: RunArtifact) -> Dict[Tuple[str, str], str]:
    """(entity_name, attr_key) -> final tag, read from each entity's LAST
    turn (evaluate() recomputes every attribute's tag every turn, so the
    last turn's snapshot is each attribute's end-of-run status)."""
    turns_by_entity = _require_p3_turns(run)
    result: Dict[Tuple[str, str], str] = {}
    for entity_name, turns in turns_by_entity.items():
        if not turns:
            continue
        last = max(turns, key=lambda t: t.turn_index)
        for attr_key, attr_tag in last.tagged.items():
            result[(entity_name, attr_key)] = attr_tag.tag
    return result


def stop_reason_distribution(run: RunArtifact, schema: Optional[DatasetSchema] = None) -> List[dict]:
    """One row per (difficulty tier, final tag) with a count -- "one row per
    attribute-difficulty tier, columns = final tag" per the doc. If no
    schema is given, difficulty is reported as None (ungrouped)."""
    tags = attribute_final_tags(run)
    counts: Dict[Tuple[Optional[str], str], int] = Counter()
    for (entity_name, attr_key), tag in tags.items():
        difficulty = schema.attr_key_map[attr_key].difficulty if (schema and attr_key in schema.attr_key_map) else None
        counts[(difficulty, tag)] += 1
    return [
        {"difficulty": difficulty, "tag": tag, "count": count}
        for (difficulty, tag), count in sorted(counts.items(), key=lambda kv: (str(kv[0][0]), kv[0][1]))
    ]


@dataclass
class ExhaustionBreakdown:
    """Splits the non-"sufficient" outcomes into the two failure modes the
    doc distinguishes:
    - exhausted: the attribute used up BOTH its entity-level attempts and
      its one cell-level free-form query, per pipelines/p3/evaluation.py's
      own tag logic -- "even the agent's own free-form query couldn't
      resolve it".
    - cut_short_by_budget: final tag is still "entity_level" or
      "cell_level" (it had attempts left under its own per-attribute cap)
      but the entity's total 5-query budget ran out first -- "entity-level
      search wasn't enough [to even get a full attempt]", not a failure of
      the free-form query itself, since it was never tried.
    """

    sufficient: int = 0
    exhausted: int = 0
    cut_short_by_budget: int = 0

    @property
    def total(self) -> int:
        return self.sufficient + self.exhausted + self.cut_short_by_budget

    @property
    def exhausted_rate(self) -> Optional[float]:
        denom = self.exhausted + self.cut_short_by_budget
        return self.exhausted / denom if denom else None


def exhaustion_breakdown(run: RunArtifact) -> ExhaustionBreakdown:
    bd = ExhaustionBreakdown()
    for tag in attribute_final_tags(run).values():
        if tag == "sufficient":
            bd.sufficient += 1
        elif tag == "exhausted":
            bd.exhausted += 1
        else:  # "entity_level" or "cell_level" -- still had budget of its own, cut short
            bd.cut_short_by_budget += 1
    return bd


# --------------------------------------------------------------------------- #
# Trajectory Description (data shaping only -- visualization is a separate step)
# --------------------------------------------------------------------------- #

def entity_trajectory(run: RunArtifact, entity_name: str) -> List[str]:
    """Ordered turn-kind sequence plus a trailing "stop:<reason>" marker,
    e.g. ["entity_level", "entity_level", "cell_level", "stop:budget_exhausted"].
    Intended as input to a Sankey/sequence plot, not a plot itself -- the doc
    leaves the visualization choice open (Sankey / turn-by-turn / LangSmith)."""
    turns_by_entity = _require_p3_turns(run)
    turns = sorted(turns_by_entity.get(entity_name, []), key=lambda t: t.turn_index)
    kind_lookup = _turn_kind_lookup(run, entity_name)
    path = [kind_lookup.get(t.turn_index, "unknown") for t in turns]
    if turns and turns[-1].stop_reason:
        path.append(f"stop:{turns[-1].stop_reason}")
    return path


def all_trajectories(run: RunArtifact) -> Dict[str, List[str]]:
    turns_by_entity = _require_p3_turns(run)
    return {name: entity_trajectory(run, name) for name in turns_by_entity}


# --------------------------------------------------------------------------- #
# Query Decomposition Quality -- sampling only; scoring is manual (doc: "scale TBD")
# --------------------------------------------------------------------------- #

def sample_free_form_queries(
    run: RunArtifact,
    schema: DatasetSchema,
    *,
    difficulties: Tuple[str, ...] = ("medium", "hard"),
) -> List[dict]:
    """Pulls every free-form (cell-level) query-generation call for
    medium/hard attributes, with enough context for a human reviewer to
    read and score. Does not score anything itself -- `score` and `notes`
    are left blank for manual fill-in, per the doc's own "manually read,
    analyze and score (scale TBD)"."""
    calls = run.calls()
    if calls is None:
        raise ValueError(f"{run.stem_path}: no .calls.json found for this run")
    rows = []
    for call in calls.values():
        if call.stage != "query_generation":
            continue
        attr_key = call.attr_keys[0] if call.attr_keys else None
        attr = schema.attr_key_map.get(attr_key) if attr_key else None
        difficulty = attr.difficulty if attr else None
        if difficulty not in difficulties:
            continue
        rows.append(
            {
                "run_stem": str(run.stem_path),
                "entity_name": call.entity_name,
                "attr_key": attr_key,
                "difficulty": difficulty,
                "query": call.query,
                "reasoning": call.reasoning,
                "score": None,
                "notes": "",
            }
        )
    return rows


# --------------------------------------------------------------------------- #
# Discussion support: per-entity search behavior joined with per-entity accuracy
# --------------------------------------------------------------------------- #

def entity_level_summary(
    run: RunArtifact,
    schema: DatasetSchema,
    gt: DatasetGroundTruth,
    *,
    match_config: Optional[MatchConfig] = None,
) -> List[dict]:
    """One row per entity: search behavior (turns, budget exhaustion) next
    to that entity's own correctness rate -- the join the doc's Discussion
    subsection wants ("does number of turns or budget exhaustion correlate
    with final cell accuracy"). The correlation/plotting itself is a
    section-7 analysis step, not computed here."""
    match_config = match_config or MatchConfig()
    per_entity_cells: Dict[str, List[bool]] = defaultdict(list)
    for cell in non_prefilled_cells(run).values():
        gt_value, has_gt = gt_value_for(gt, cell.entity_name, cell.attr_key)
        if not has_gt:
            continue
        if gt_value is None:
            ok = cell.is_null
        else:
            attr_type = attr_type_for(schema, cell.attr_key)
            ok = (not cell.is_null) and values_match(
                cell.value, gt_value, attr_type=attr_type, attr_key=cell.attr_key, config=match_config
            )
        per_entity_cells[cell.entity_name].append(ok)

    rows = []
    for trace in search_trace_stats(run):
        flags = per_entity_cells.get(trace.entity_name, [])
        accuracy = (sum(flags) / len(flags)) if flags else None
        rows.append(
            {
                "entity_name": trace.entity_name,
                "n_turns": trace.n_turns,
                "n_entity_level_turns": trace.n_entity_level_turns,
                "n_cell_level_turns": trace.n_cell_level_turns,
                "n_distinct_sources": trace.n_distinct_sources,
                "stop_reason": trace.stop_reason,
                "budget_exhausted": trace.budget_exhausted,
                "entity_accuracy": accuracy,
            }
        )
    return rows
