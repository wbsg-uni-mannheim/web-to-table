"""
Analysis of P3's search behaviour. P3 runs only.

P3's controller is deterministic and its tools run in a fixed order, so
what remains to evaluate is its search behaviour and its free-form
queries:

- search statistics per entity: turns by kind, distinct sources, stop
  reason,
- final tags per attribute, by difficulty, and the exhaustion breakdown,
- trajectories: turn sequences and their step-to-step transitions,
- free-form queries: counts per attribute, and an export with a sample
  for manual reading (scoring is manual),
- joins of tags and query counts with correctness.

Turn kinds come from AgentTurn.action_kind. Every function that needs the
turns raises for a non-P3 run or a missing turns file.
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

# Tags of P3's evaluation step. Not used in this module.
FINAL_TAGS = ("sufficient", "entity_level", "cell_level", "exhausted")


def _require_p3_turns(run: RunArtifact) -> Dict[str, list]:
    """Return the run's turns, or raise ValueError for a non-P3 run or a
    missing turns file, so that a missing file is not read as "no
    turns"."""
    if run.pipeline != P3_PIPELINE:
        raise ValueError(f"{run.stem_path}: not a P3 run (pipeline={run.pipeline!r})")
    turns = run.turns()
    if turns is None:
        raise ValueError(f"{run.stem_path}: no .turns.json found for this run")
    return turns


def _turn_kind_lookup(run: RunArtifact, entity_name: str, turns: list) -> Dict[int, str]:
    """Map turn_index to "entity_level" or "cell_level" for one entity:
    from AgentTurn.action_kind, else (older runs) from the query_mode of
    the entity's retrieval records."""
    direct = {t.turn_index: t.action_kind for t in turns if t.action_kind is not None}
    if direct:
        return direct
    retrieval = run.retrieval()
    if retrieval is None:
        return {}
    return {c.turn_index: c.query_mode for c in retrieval.get(entity_name, []) if c.query_mode}


@dataclass
class EntitySearchTrace:
    """Search statistics of one P3 entity."""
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
    """Turn counts by kind, distinct source URLs and stop reason (from the
    last turn) of one entity."""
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
    """One EntitySearchTrace per entity with turns. Fully prefilled entities
    have no turns and are left out."""
    turns_by_entity = _require_p3_turns(run)
    return [entity_search_trace(run, name) for name in turns_by_entity]


def search_trace_table(run: RunArtifact) -> List[dict]:
    """search_trace_stats() as one flat row per entity."""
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
    """ExhaustionBreakdown counts and rates per attribute difficulty
    (None without a schema entry)."""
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
# Reformulations: one query-generation call = one free-form query
# --------------------------------------------------------------------------- #

def query_reformulation_counts(run: RunArtifact) -> Dict[Tuple[str, str], int]:
    """Map (entity_name, attr_key) to the number of free-form queries (at
    most 2). Attributes without any are absent.

    Raises:
        ValueError: If calls.json is missing.
    """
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
    """Count of attributes per (difficulty, number of free-form queries).
    Attributes with no free-form query do not appear."""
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
# Final tags and exhaustion, per attribute
# --------------------------------------------------------------------------- #

def attribute_final_tags(run: RunArtifact) -> Dict[Tuple[str, str], str]:
    """Map (entity_name, attr_key) to the attribute's tag after the last
    turn: the last turn's final_tags, else (older runs) its pre-turn
    tags."""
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
    """Count of attributes per (difficulty, final tag). Difficulty is None
    without a schema."""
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
    """Final outcomes of P3's attributes.

    sufficient: the sufficiency check holds.
    exhausted: the attribute used all its own queries (two entity-level,
        two cell-level) without becoming sufficient.
    cut_short_by_budget: its final tag is still entity_level or
        cell_level, i.e. it had queries left when the entity's six
        searches ran out.

    exhausted_rate = exhausted / (exhausted + cut_short_by_budget), a
    process measure, not a failure rate. exhausted_rate_total =
    exhausted / all.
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
    """ExhaustionBreakdown over all attributes of a run."""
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
    """Count of attributes per (final tag, correct), to test whether the
    sufficiency tags signal correctness."""
    rows = attribute_level_discussion(run, schema, gt, match_config=match_config)
    counts = Counter((r["final_tag"], r["is_correct"]) for r in rows)
    return [{"final_tag": tag, "is_correct": ok, "count": n} for (tag, ok), n in counts.items()]


# --------------------------------------------------------------------------- #
# Trajectories (data only, plotting is done elsewhere)
# --------------------------------------------------------------------------- #

def entity_trajectory(run: RunArtifact, entity_name: str) -> List[str]:
    """The entity's turn kinds in order, followed by "stop:<reason>", e.g.
    ["entity_level", "entity_level", "cell_level", "stop:budget_exhausted"].
    A turn of unknown kind is "unclassified"."""
    turns_by_entity = _require_p3_turns(run)
    turns = sorted(turns_by_entity.get(entity_name, []), key=lambda t: t.turn_index)
    kind_lookup = _turn_kind_lookup(run, entity_name, turns)
    path = [kind_lookup.get(t.turn_index, "unclassified") for t in turns]
    if turns and turns[-1].stop_reason:
        path.append(f"stop:{turns[-1].stop_reason}")
    return path


def all_trajectories(run: RunArtifact) -> Dict[str, List[str]]:
    """entity_trajectory() for every entity with turns."""
    turns_by_entity = _require_p3_turns(run)
    return {name: entity_trajectory(run, name) for name in turns_by_entity}


def trajectory_flow_counts(run: RunArtifact) -> List[Tuple[str, str, int]]:
    """Count step-to-step transitions over all trajectories, including the
    final stop node, as (source, target, count) triples for a Sankey
    diagram."""
    edge_counts: Counter[Tuple[str, str]] = Counter()
    for path in all_trajectories(run).values():
        for i in range(len(path) - 1):
            edge_counts[(path[i], path[i + 1])] += 1
    return [(src, tgt, n) for (src, tgt), n in edge_counts.items()]

# --------------------------------------------------------------------------- #
# Free-form queries: export and sample for manual reading
# --------------------------------------------------------------------------- #

def _insufficiency_reason_for(run: RunArtifact, entity_name: str, turn_index: int, attr_key: str) -> Optional[str]:
    """Why the attribute was still insufficient at this turn, from the
    turn's pre-turn tags. None if not available."""
    turns = run.turns()
    if turns is None:
        return None
    for t in turns.get(entity_name, []):
        if t.turn_index == turn_index and attr_key in t.tagged:
            return t.tagged[attr_key].insufficiency_reason
    return None


def export_free_form_queries(run: RunArtifact, schema: DatasetSchema) -> List[dict]:
    """One row per free-form query of a run, for all difficulties, with the
    attribute's type and difficulty, the turn, why the attribute was still
    insufficient, the query and the model's reasoning. is_sample is False
    and score and notes are empty, for manual reading.

    Raises:
        ValueError: If calls.json is missing.
    """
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
    """Return a copy of the rows with is_sample set on all eligible rows
    (n=None) or on a seeded random subset of size n. difficulties
    restricts the eligible rows (None: all)."""
    import random

    rows = [dict(r) for r in rows]
    eligible = [i for i, r in enumerate(rows) if difficulties is None or r["difficulty"] in difficulties]
    chosen = eligible if n is None else random.Random(seed).sample(eligible, min(n, len(eligible)))
    for i in chosen:
        rows[i]["is_sample"] = True
    return rows


# --------------------------------------------------------------------------- #
# Joins with correctness
# --------------------------------------------------------------------------- #

def entity_level_summary(
    run: RunArtifact,
    schema: DatasetSchema,
    gt: DatasetGroundTruth,
    *,
    match_config: Optional[MatchConfig] = None,
) -> List[dict]:
    """One row per entity: its search statistics next to its share of
    correct GT-covered non-prefilled cells (a correctly empty gold-null
    cell counts as correct)."""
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
    """One row per GT-covered non-prefilled attribute with a final tag:
    difficulty, final tag, whether it was exhausted, number of free-form
    queries, and correctness (a correctly empty gold-null cell counts as
    correct)."""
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