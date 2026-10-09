"""
Agent-Oriented Pipeline Analysis (Web-to-Table, section 6.4). P3 only.

Per the doc: P3's deterministic control loop makes tool-use/planning/memory
evaluation out of scope by design. What's left to evaluate is (a) search
behavior, fully automatable from trace fields, and (b) query decomposition
quality, which the doc itself says is manual ("scale TBD") -- so this module
automates (a) fully and, for (b), only prepares the sample for a human to
score rather than inventing a scoring rubric.

Turn classification: AgentTurn.action_kind ("entity_level"/"cell_level") is
set directly by graph.py's turn nodes at construction time and is the
primary source.

Covers 6.4.1 (search stats, stop-reason/difficulty distribution, exhaustion
breakdown, reformulation counts), 6.4.2 (trajectory shaping), 6.4.3
(sampling only -- scoring is manual), and 6.4.4 (attribute-level join for
the turns-vs-accuracy discussion). Interpretation/write-up for 6.4.1's
difficulty-correlation and 6.4.4's discussion is manual; this module only
produces the tables.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from .dataset import DatasetGroundTruth, DatasetSchema
from .matching import MatchConfig, values_match
from .metrics import attr_type_for, gt_value_for, fusion_resolver_for
from .reader import RunArtifact, non_prefilled_cells

P3_PIPELINE = "p3_agent_oriented"

# Tags as produced by pipelines/p3/evaluation.py's evaluate().
FINAL_TAGS = ("sufficient", "entity_level", "cell_level", "exhausted")


def _require_p3_turns(run: RunArtifact) -> Dict[str, list]:
    """Guards every function below that reads turns.json: fails loudly on a
    non-P3 run or a missing turns file, rather than returning an empty/
    misleading result that looks like "no turns happened"."""
    if run.pipeline != P3_PIPELINE:
        raise ValueError(f"{run.stem_path}: not a P3 run (pipeline={run.pipeline!r})")
    turns = run.turns()
    if turns is None:
        raise ValueError(f"{run.stem_path}: no .turns.json found for this run")
    return turns


def _turn_kind_lookup(run: RunArtifact, entity_name: str, turns: list) -> Dict[int, str]:
    """turn_index -> "entity_level" | "cell_level" for one entity's turns.
    Prefers AgentTurn.action_kind; falls back to retrieval.json's
    query_mode for older runs that predate action_kind."""
    direct = {t.turn_index: t.action_kind for t in turns if t.action_kind is not None}
    if direct:
        return direct
    retrieval = run.retrieval()
    if retrieval is None:
        return {}
    return {c.turn_index: c.query_mode for c in retrieval.get(entity_name, []) if c.query_mode}


@dataclass
class EntitySearchTrace:
    entity_name: str
    n_turns: int
    n_entity_level_turns: int
    n_cell_level_turns: int
    n_unclassified_turns: int  # turn kind unknown (no action_kind, no retrieval.json, or no match)
    n_distinct_sources: int
    stop_reason: Optional[str]

    @property
    def budget_exhausted(self) -> bool:
        return self.stop_reason == "budget_exhausted"


def entity_search_trace(run: RunArtifact, entity_name: str) -> EntitySearchTrace:
    turns_by_entity = _require_p3_turns(run)
    turns = sorted(turns_by_entity.get(entity_name, []), key=lambda t: t.turn_index)
    kind_lookup = _turn_kind_lookup(run, entity_name, turns)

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
    """One EntitySearchTrace per entity in a P3 run: turn counts, distinct
    sources visited, stop reason. Reformulation count and difficulty
    slicing are per-attribute, not per-entity -- see
    query_reformulation_counts / reformulation_distribution and
    stop_reason_distribution below instead of trying to fold them in here."""
    turns_by_entity = _require_p3_turns(run)
    return [entity_search_trace(run, name) for name in turns_by_entity]


def search_trace_table(run: RunArtifact) -> List[dict]:
    """One row per entity: turns, distinct sources, stop reason/exhaustion --
    the per-entity numbers 6.4.1 asks for."""
    return [
        {
            "entity_name": t.entity_name,
            "n_turns": t.n_turns,
            "n_entity_level_turns": t.n_entity_level_turns,
            "n_cell_level_turns": t.n_cell_level_turns,
            "n_unclassified_turns": t.n_unclassified_turns,
            "n_distinct_sources": t.n_distinct_sources,
            "stop_reason": t.stop_reason,
            "budget_exhausted": t.budget_exhausted,
        }
        for t in search_trace_stats(run)
    ]


def exhaustion_breakdown_by_difficulty(run: RunArtifact, schema: Optional[DatasetSchema]) -> List[dict]:
    """ExhaustionBreakdown sliced by attribute difficulty."""
    tags = attribute_final_tags(run)
    counts: Dict[Optional[str], ExhaustionBreakdown] = defaultdict(ExhaustionBreakdown)
    for (_entity_name, attr_key), tag in tags.items():
        difficulty = schema.attr_key_map[attr_key].difficulty if (schema and attr_key in schema.attr_key_map) else None
        bd = counts[difficulty]
        if tag == "sufficient":
            bd.sufficient += 1
        elif tag == "exhausted":
            bd.exhausted += 1
        else:
            bd.cut_short_by_budget += 1
    return [
        {"difficulty": d, "sufficient": bd.sufficient, "exhausted": bd.exhausted,
         "cut_short_by_budget": bd.cut_short_by_budget, "exhausted_rate": bd.exhausted_rate, "exhausted_rate_total": bd.exhausted_rate_total}
        for d, bd in counts.items()
    ]


# --------------------------------------------------------------------------- #
# Reformulation counts (6.4.1) -- one query_generation call = one attempt
# --------------------------------------------------------------------------- #

def query_reformulation_counts(run: RunArtifact) -> Dict[Tuple[str, str], int]:
    """(entity_name, attr_key) -> number of query_generation calls issued
    -- each one is a free-form re-search attempt (max 2/attr by budget)."""
    calls = run.calls()
    if calls is None:
        raise ValueError(f"{run.stem_path}: no .calls.json found for this run")
    counts: Dict[Tuple[str, str], int] = Counter()
    for call in calls.values():
        if call.stage != "query_generation" or not call.attr_keys:
            continue
        counts[(call.entity_name, call.attr_keys[0])] += 1
    return counts


def reformulation_distribution(run: RunArtifact, schema: Optional[DatasetSchema] = None) -> List[dict]:
    """One row per (difficulty, n_reformulations) with a count -- shape of
    the reformulation-count histogram, sliced by difficulty."""
    counts = query_reformulation_counts(run)
    dist: Dict[Tuple[Optional[str], int], int] = Counter()
    for (_entity_name, attr_key), n in counts.items():
        difficulty = schema.attr_key_map[attr_key].difficulty if (schema and attr_key in schema.attr_key_map) else None
        dist[(difficulty, n)] += 1
    return [
        {"difficulty": d, "n_reformulations": n, "count": c}
        for (d, n), c in sorted(dist.items(), key=lambda kv: (str(kv[0][0]), kv[0][1]))
    ]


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
        for attr_key, attr_tag in (last.final_tags or last.tagged).items():
            result[(entity_name, attr_key)] = attr_tag.tag
    return result


def stop_reason_distribution(run: RunArtifact, schema: Optional[DatasetSchema] = None) -> List[dict]:
    """One row per (difficulty tier, final tag) with a count -- "one row per
    attribute-difficulty tier, columns = final tag" per the doc. Whether
    difficulty correlates with resolution rate is read off this table by
    hand, not computed here. If no schema is given, difficulty is reported
    as None (ungrouped)."""
    tags = attribute_final_tags(run)
    counts: Dict[Tuple[Optional[str], str], int] = Counter()
    for (_entity_name, attr_key), tag in tags.items():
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
      but the entity's total 6-query budget ran out first -- "entity-level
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
    def exhausted_rate_total(self) -> Optional[float]:
        return self.exhausted / self.total if self.total else None
    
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


def exhaustion_vs_correctness(run, schema, gt, *, match_config=None) -> List[dict]:
    """Cross-tab of final_tag x is_correct, per attribute -- answers
    whether 'exhausted'/'cut_short_by_budget' actually correlates with
    wrong answers, or just means evaluation wanted more corroboration
    for an answer that was already right."""
    rows = attribute_level_discussion(run, schema, gt, match_config=match_config)
    counts = Counter((r["final_tag"], r["is_correct"]) for r in rows)
    return [{"final_tag": tag, "is_correct": ok, "count": n} for (tag, ok), n in counts.items()]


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
    kind_lookup = _turn_kind_lookup(run, entity_name, turns)
    path = [kind_lookup.get(t.turn_index, "unclassified") for t in turns]
    if turns and turns[-1].stop_reason:
        path.append(f"stop:{turns[-1].stop_reason}")
    return path


def all_trajectories(run: RunArtifact) -> Dict[str, List[str]]:
    turns_by_entity = _require_p3_turns(run)
    return {name: entity_trajectory(run, name) for name in turns_by_entity}


def trajectory_flow_counts(run: RunArtifact) -> List[Tuple[str, str, int]]:
    """Aggregates all_trajectories() into (source_step, target_step, count)
    triples -- direct input for a Sankey diagram. Each triple counts how
    many entities took that step-to-step transition, across their full
    path (including the trailing "stop:<reason>" node). Plotting itself
    stays in run_evaluation.py / notebook, not here."""
    edge_counts: Counter[Tuple[str, str]] = Counter()
    for path in all_trajectories(run).values():
        for i in range(len(path) - 1):
            edge_counts[(path[i], path[i + 1])] += 1
    return [(src, tgt, n) for (src, tgt), n in edge_counts.items()]

# --------------------------------------------------------------------------- #
# Query Decomposition Quality -- full export + sample marking; scoring is
# manual (doc: "scale TBD")
# --------------------------------------------------------------------------- #

def _insufficiency_reason_for(run: RunArtifact, entity_name: str, turn_index: int, attr_key: str) -> Optional[str]:
    """Looks up WHY a free-form query was issued for this attribute at this
    turn -- read from AgentTurn.tagged[attr_key].insufficiency_reason
    (candidate count / reputation / freshness deficiency, per
    AttributeMemory.insufficiency_reason()). None if turns.json is
    unavailable or the attribute isn't tagged at that turn."""
    turns = run.turns()
    if turns is None:
        return None
    for t in turns.get(entity_name, []):
        if t.turn_index == turn_index and attr_key in t.tagged:
            return t.tagged[attr_key].insufficiency_reason
    return None


def export_free_form_queries(run: RunArtifact, schema: DatasetSchema) -> List[dict]:
    """One row per free-form (cell-level) query-generation call, ALL
    difficulties -- free-form queries can fire on easy attributes too (not
    enough candidates / reputation / freshness), so difficulty alone
    doesn't explain why a query was issued. insufficiency_reason carries
    that. `score`/`notes` left blank for manual fill-in; `is_sample`
    defaults False, set by mark_query_sample() below."""
    calls = run.calls()
    if calls is None:
        raise ValueError(f"{run.stem_path}: no .calls.json found for this run")
    rows = []
    for call in calls.values():
        if call.stage != "query_generation":
            continue
        attr_key = call.attr_keys[0] if call.attr_keys else None
        attr = schema.attr_key_map.get(attr_key) if attr_key else None
        reason = _insufficiency_reason_for(run, call.entity_name, call.turn_index, attr_key) if attr_key else None
        rows.append(
            {
                "run_stem": str(run.stem_path),
                "entity_name": call.entity_name,
                "attr_key": attr_key,
                "attr_type": attr.attr_type.value if attr else None,
                "difficulty": attr.difficulty if attr else None,
                "turn_index": call.turn_index,       # 1st vs 2nd reformulation attempt
                "insufficiency_reason": reason,       # why this query was issued
                "query": call.query,
                "reasoning": call.reasoning,
                "is_sample": False,
                "score": None,
                "notes": "",
            }
        )
    return rows


def mark_query_sample(
    rows: List[dict],
    *,
    difficulties: Optional[Tuple[str, ...]] = None,
    n: Optional[int] = None,
    seed: int = 0,
) -> List[dict]:
    """Sets is_sample=True on eligible rows -- either all of them (n=None;
    do this if the pool is small) or a reproducible random subset of size
    n. difficulties=None (default) samples across ALL difficulties, since
    easy attributes can issue free-form queries too; pass a tuple to
    restrict. Returns a new list; does not mutate the input."""
    import random

    rows = [dict(r) for r in rows]
    eligible = [i for i, r in enumerate(rows) if difficulties is None or r["difficulty"] in difficulties]
    chosen = eligible if n is None else random.Random(seed).sample(eligible, min(n, len(eligible)))
    for i in chosen:
        rows[i]["is_sample"] = True
    return rows


# --------------------------------------------------------------------------- #
# Discussion support (6.4.4)
# --------------------------------------------------------------------------- #

def entity_level_summary(
    run: RunArtifact,
    schema: DatasetSchema,
    gt: DatasetGroundTruth,
    *,
    match_config: Optional[MatchConfig] = None,
) -> List[dict]:
    """One row per entity: search behavior (turns, budget exhaustion) next
    to that entity's own correctness rate. Coarser than
    attribute_level_discussion below -- use this only for an entity-level
    view; the doc's "stratified by difficulty" ask needs the attribute-level
    join instead, since exhaustion/tags are decided per attribute."""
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
                cell.value, gt_value, attr_type=attr_type, attr_key=cell.attr_key, config=match_config, fusion_resolver=fusion_resolver_for(schema, cell.attr_key)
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


def attribute_level_discussion(
    run: RunArtifact,
    schema: DatasetSchema,
    gt: DatasetGroundTruth,
    *,
    match_config: Optional[MatchConfig] = None,
) -> List[dict]:
    """One row per (entity, attr_key): final tag, reformulation count, and
    correctness -- the granularity the doc's Discussion actually needs
    ("does budget exhaustion correlate with accuracy, stratified by
    difficulty"). entity_level_summary's per-entity aggregate hides this,
    since exhaustion/tags are decided per attribute, not per entity."""
    match_config = match_config or MatchConfig()
    tags = attribute_final_tags(run)
    reformulations = query_reformulation_counts(run)
    rows = []
    for cell in non_prefilled_cells(run).values():
        key = (cell.entity_name, cell.attr_key)
        if key not in tags:
            continue
        gt_value, has_gt = gt_value_for(gt, cell.entity_name, cell.attr_key)
        if not has_gt:
            continue
        attr = schema.attr_key_map.get(cell.attr_key)
        attr_type = attr_type_for(schema, cell.attr_key)
        is_correct = (cell.is_null and gt_value is None) or (
            gt_value is not None and not cell.is_null and
            values_match(cell.value, gt_value, attr_type=attr_type, attr_key=cell.attr_key,
                         fusion_resolver=fusion_resolver_for(schema, cell.attr_key), config=match_config)
        )
        rows.append({
            "entity_name": cell.entity_name,
            "attr_key": cell.attr_key,
            "difficulty": attr.difficulty if attr else None,
            "final_tag": tags[key],
            "attr_exhausted": tags[key] == "exhausted",
            "n_reformulations": reformulations.get(key, 0),
            "is_correct": is_correct,
        })
    return rows