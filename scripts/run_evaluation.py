"""
Run the evaluation framework over a folder of runs and write one Excel
workbook, <out-dir>/evaluation_results<suffix>.xlsx, with one sheet per
table. No CSV files are written, and no plots are made (see
notebooks/evaluation_report.ipynb), so the script can be rerun at any time.

Expected layout:
    data/<dataset>/schema.json, ground_truth.json
    data/<dataset>/output/round<N>/...   (run traces, at any depth)

The run folder is the first path component named round<N> or run<N>. It
groups runs for the Type I vs Type II pairing and the mixed-group warning.

Run selection (case-insensitive substring match on the path relative to
--data-root, written with "/" and a leading "/", so use "/round1/" to
avoid matching "round10"):
    --include-runs A B      keep a run only if its path contains all of A, B
    --exclude-runs A B      drop a run if its path contains any of A, B
    --model M               keep runs whose run_info.llm_model contains M
    --dataset / --pipeline  exact match on run_info.dataset / pipeline
Evaluate one (model, run folder) group per call: the case flags and the
review order compare rows across everything that is loaded.

Costs: cost_usd is the model cost from the trace. exa_cost_usd is
n_retrieval_calls * --exa-price (default 0.007 USD per call, Exa list
price). total_cost_usd and total_cost_per_filled_cell include both.

Numerical time-sensitivity is taken from fusion_resolver == "most_recent"
in schema.json. Optional --match-config file:
    {"city": {"time_sensitive_tolerance": 0.05}, "athlete": {}, "product": {}}
Datasets not listed use the MatchConfig() defaults.

Sheets (names keep their earlier section-number prefixes and are
abbreviated to Excel's 31 characters):
    metrics:            6.2_metrics, 6.2_null_breakdown
      --stratified:     6.2_stratified_metrics, 6.2_attribute_metrics,
                        6.2_stratified_null_breakdown, 6.2_input_type_comparison
    stage attribution:  6.3.1_stage_attribution, 6.3.1_entity_matching
      --stratified:     6.3.1_stratified_stage_attribution
    cases (--cell-comparison):
                        6.3.2_cell_comparisons (with case_disagreement,
                        case_all_wrong, review_pool, review_order and empty
                        pattern/representative columns), 6.3.2_candidates
    P3 (whenever P3 runs are loaded):
                        6.4.1_search_trace, 6.4.1_stop_reason_distribution,
                        6.4.1_exhaustion_breakdown,
                        6.4.1_exhaustion_breakdown_by_difficulty,
                        6.4.1_exhaustion_vs_correctness,
                        6.4.1_reformulation_distribution,
                        6.4.2_trajectories, 6.4.2_trajectory_flow,
                        6.4.3_query_samples (--query-samples),
                        6.4.4_attribute_level_discussion

Examples (PowerShell):
    # round 1: Type I and Type II, gpt-6.1-sol (includes the input-type comparison)
    python scripts/run_evaluation.py `
      --data-root data/ --out-dir results/ --suffix _round1_gpt61sol `
      --include-runs /round1/ `
      --stratified --cell-comparison --query-samples -v

    # rounds 2 and 3: Type I, gpt-6.1-sol (one call per round)
    python scripts/run_evaluation.py `
      --data-root data/ --out-dir results/ --suffix _round2_gpt61sol `
      --include-runs /round2/ `
      --stratified --cell-comparison --query-samples -v

    # round 4: Type I athlete, gpt-5.5
    python scripts/run_evaluation.py `
      --data-root data/ --out-dir results/ --suffix _round4_gpt55 `
      --include-runs /round4/ `
      --stratified --cell-comparison --query-samples -v

    # round 1, Type I only ("typei" is part of "typeii", so exclude typeii)
    python scripts/run_evaluation.py `
      --data-root data/ --out-dir results/ --suffix _round1_gpt61sol_typei `
      --include-runs /round1/ --exclude-runs typeii `
      --stratified --cell-comparison --query-samples -v
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from evaluation import (  # noqa: E402
    DatasetGroundTruth,
    DatasetSchema,
    MatchConfig,
    compute_metrics,
    compute_stage_attribution,
    input_type_comparison,
    load_dataset_schema,
    load_ground_truth,
    load_runs,
    stratified_metrics,
    stratified_null_breakdown,
)
from evaluation.metrics import EXA_PRICE_PER_CALL_USD, attr_type_for, is_type2
from evaluation.stage_attribution import stratified_stage_attribution, entity_matching_stats  # noqa: E402
from evaluation.case_analysis import (  # noqa: E402
    assign_review_order,
    export_candidates,
    export_cell_comparisons,
    mark_case_flags,
)
from evaluation.agent_analysis import (  # noqa: E402
    P3_PIPELINE,
    all_trajectories,
    attribute_level_discussion,
    exhaustion_breakdown,
    exhaustion_breakdown_by_difficulty,
    exhaustion_vs_correctness,
    export_free_form_queries,
    mark_query_sample,
    reformulation_distribution,
    search_trace_table,
    stop_reason_distribution,
    trajectory_flow_counts,
)

logger = logging.getLogger("run_evaluation")
WRITTEN_TABLES: List[tuple] = []  # (sheet stem, rows, fieldnames) -> xlsx only, no CSVs

# --------------------------------------------------------------------------- #
# Fixed column orders (kept explicit so sheets are stable/reviewable even when
# a run is missing an optional field)
# --------------------------------------------------------------------------- #

METRICS_COLUMNS = [
    "run_stem", "run_folder", "pipeline", "table_title", "dataset", "input_mode",
    "output_density", "density_gain", "fusion_ratio", "schema_validity",
    "cell_accuracy", "fully_correct_rate", "null_precision", "null_recall",
    "cost_usd", "exa_cost_usd", "total_cost_usd",
    "total_tokens", "n_retrieval_calls", "runtime_s",
    "n_filled_cells", "cost_per_filled_cell", "total_cost_per_filled_cell", "runtime_per_filled_cell",
    "input_tokens", "cached_input_tokens", "cache_write_tokens", "output_tokens", "cache_hit_rate", "cache_reuse_ratio",
]

NULL_BREAKDOWN_COLUMNS = [
    "dataset", "pipeline", "run_stem", "correct_fill", "incorrect_fill",
    "incorrect_null", "correct_null", "hallucination", "null_precision", "null_recall",
]

STRATIFIED_METRICS_COLUMNS = [
    "dataset", "pipeline", "input_mode", "dimension", "value", "cell_accuracy",
    "fusion_ratio", "output_density", "n_cells", "run_stem",
]

STRATIFIED_NULL_COLUMNS = [
    "dataset", "pipeline", "input_mode", "dimension", "value", "correct_fill",
    "incorrect_fill", "incorrect_null", "correct_null", "hallucination",
    "null_precision", "null_recall", "run_stem",
]

INPUT_TYPE_COMPARISON_COLUMNS = [
    "dataset", "pipeline", "dimension", "value", "n_cells",
    "type1_cell_accuracy", "type1_fusion_ratio", "type1_output_density",
    "type2_cell_accuracy", "type2_fusion_ratio", "type2_output_density",
    "type1_run_stem", "type2_run_stem",
]

STAGE_ATTRIBUTION_COLUMNS = [
    "pipeline", "dataset", "total_failures", "retrieval_failure", "retrieval_failure_pct",
    "matching_failure", "matching_failure_pct", "extraction_failure", "extraction_failure_pct",
    "fusion_failure", "fusion_failure_pct", "unattributed", "unattributed_pct", "run_stem",
]

CELL_COMPARISONS_COLUMNS = [
    "pipeline", "dataset", "input_mode", "entity_name", "attr_key", "attr_type", "difficulty", "coverage",
    "source_quality", "gt_value", "pred_value", "candidate_values", "n_candidates",
    "is_correct", "failure_kind", "stage", "any_candidate_matches_gt", "is_null", "null_reason",
    "resolver", "fusion_reason", "winning_source_url",
    "case_disagreement", "case_all_wrong", "review_pool", "review_order",
    "pattern", "representative", "run_stem",
]

CANDIDATES_COLUMNS = [
    "pipeline", "dataset", "input_mode", "entity_name", "attr_key", "candidate_index", "candidate_value",
    "unit", "timestamp", "source_index", "source_call_id", "source_url", "match_status",
    "reputation_score", "rationale", "cell_pred_value", "cell_is_null", "run_stem",
]

ENTITY_MATCHING_COLUMNS = [
    "dataset", "pipeline", "input_mode", "dimension", "value",
    "n_calls", "n_call_errors", "n_sources", "n_match", "n_no_signal", "n_conflict",
    "n_calls_any_dropped", "n_calls_all_dropped", "source_drop_rate", "calls_any_dropped_rate",
    "run_stem",
]

STRATIFIED_STAGE_ATTRIBUTION_COLUMNS = [
    "dataset", "pipeline", "dimension", "value", "n_cells", "n_failures", "failure_rate", "retrieval_failure", "retrieval_failure_pct", "matching_failure", "matching_failure_pct", "extraction_failure", "extraction_failure_pct", "fusion_failure", "fusion_failure_pct", "unattributed", "unattributed_pct", "run_stem"
]

SEARCH_TRACE_COLUMNS = [
    "dataset", "pipeline", "entity_name", "budget_exhausted", "stop_reason", "n_turns", "n_entity_level_turns", "n_cell_level_turns", "n_distinct_sources", "n_unclassified_turns", "run_stem"
]

STOP_REASON_COLUMNS = [
    "dataset", "pipeline", "difficulty", "tag", "count", "run_stem"
]

EXHAUSTION_COLUMNS = [
    "dataset", "pipeline", "sufficient", "cut_short_by_budget", "exhausted", "exhausted_rate", "exhausted_rate_total", "run_stem"
]

EXHAUSTION_BY_DIFFICULTY_COLUMNS = [
    "dataset", "pipeline", "difficulty", "sufficient", "cut_short_by_budget", "exhausted", "exhausted_rate", "exhausted_rate_total", "run_stem"
]

EXHAUSTION_VS_CORRECTNESS_COLUMNS = [
    "dataset", "pipeline", "is_correct", "final_tag", "count", "run_stem"
]

REFORMULATION_COLUMNS = [
    "dataset", "pipeline", "difficulty", "n_reformulations", "count", "run_stem"
]

TRAJECTORY_COLUMNS = [
    "dataset", "pipeline", "entity_name", "trajectory", "run_stem"
]

TRAJECTORY_FLOW_COLUMNS = [
    "dataset", "pipeline", "source", "target", "count", "run_stem"
]

QUERY_SAMPLES_COLUMNS = [
    "dataset", "pipeline", "input_mode", "entity_name", "attr_key", "attr_type", "difficulty", "insufficiency_reason", "query", "reasoning", "turn_index", "is_sample", "score", "notes", "run_stem"
]

AGENT_COLUMNS = [
    "dataset", "pipeline", "input_mode", "entity_name", "attr_key", "attr_type", "difficulty", "is_correct", "attr_exhausted", "final_tag", "n_reformulations", "run_stem"
]


def discover_datasets(data_root: Path) -> Dict[str, tuple]:
    """Load every schema.json with a sibling ground_truth.json under
    data_root, keyed by entity_type (which must equal run_info.dataset),
    else by folder name."""
    found = {}
    for schema_path in data_root.rglob("schema.json"):
        gt_path = schema_path.with_name("ground_truth.json")
        if not gt_path.exists():
            logger.warning("Skipping %s: no sibling ground_truth.json", schema_path)
            continue
        schema = load_dataset_schema(schema_path)
        gt = load_ground_truth(gt_path, schema=schema)
        key = schema.entity_type or schema_path.parent.name
        found[key] = (schema, gt)
    return found


def load_match_configs(path: Optional[Path]) -> Dict[str, MatchConfig]:
    """Load per-dataset MatchConfig overrides from --match-config, or {}."""
    if path is None:
        return {}
    with path.open("r", encoding="utf-8") as f:
        raw = json.load(f)
    configs = {}
    for dataset, cfg in raw.items():
        configs[dataset] = MatchConfig(
            numerical_tolerance=cfg.get("numerical_tolerance", 0.0),
            time_sensitive_tolerance=cfg.get("time_sensitive_tolerance", 0.05),
        )
    return configs


# --------------------------------------------------------------------------- #
# Run folder + selection
# --------------------------------------------------------------------------- #

_RUN_FOLDER_RE = re.compile(r"^(round|run)\d+$", re.IGNORECASE)


def run_folder(run) -> str:
    """Return the round<N> or run<N> folder the trace lies under, at any
    depth (e.g. data/athlete/output/round1/.../<stem>.json -> "round1").
    Falls back to the grandparent folder."""
    for part in reversed(run.stem_path.parts):
        if _RUN_FOLDER_RE.match(part):
            return part.lower()
    return run.stem_path.parent.parent.name


def _rel_posix(run, root: Path) -> str:
    """Lower-cased path of the run's trace relative to --data-root, with "/"
    separators and a leading "/", so "/round1/" matches a folder named round1
    but not round10, and folders above data/ can never cause a false match."""
    p = run.stem_path
    try:
        p = p.resolve().relative_to(root.resolve())
    except ValueError:
        pass
    return "/" + p.as_posix().lower()


def select_runs(runs, root: Path, include, exclude, model: Optional[str]):
    """Keep runs whose relative path contains all include strings and no
    exclude string, and whose model contains model (case-insensitive)."""
    inc = [t.lower() for t in include]
    exc = [t.lower() for t in exclude]
    out = []
    for r in runs:
        path = _rel_posix(r, root)
        if any(t not in path for t in inc):      # include: ALL must match
            continue
        if any(t in path for t in exc):          # exclude: ANY drops the run
            continue
        if model and model.lower() not in (r.trace.run_info.llm_model or "").lower():
            continue
        out.append(r)
    return out


# --------------------------------------------------------------------------- #
# Output (xlsx only)
# --------------------------------------------------------------------------- #

def write_csv(rows: List[dict], path: Path, *, fieldnames: Optional[List[str]] = None) -> None:
    """Collect a table for the workbook. No CSV is written despite the
    name: only path.stem is used, as the sheet name. Rows with keys outside
    fieldnames raise ValueError. Empty tables are skipped."""
    if not rows:
        logger.info("No rows for %s, skipping.", path.stem)
        return
    if fieldnames is None:
        fieldnames = sorted({k for row in rows for k in row.keys()})
    extra = {k for row in rows for k in row.keys()} - set(fieldnames)
    if extra:  # same strictness as the old csv.DictWriter
        raise ValueError(f"{path.stem}: row keys not in column list: {sorted(extra)}")
    WRITTEN_TABLES.append((path.stem, rows, fieldnames))
    logger.info("Collected %d rows for sheet %s", len(rows), path.stem)


# Excel sheet names are capped at 31 characters, so long names are abbreviated.
_SHEET_ABBREV = [("stratified", "strat"), ("distribution", "dist"), ("breakdown", "bkdn"),
                 ("attribution", "attr"), ("discussion", "disc"), ("comparison", "comp"),
                 ("difficulty", "diff")]


def _sheet_name(stem: str, used: set) -> str:
    """Abbreviate a stem to a unique sheet name of at most 31 characters."""
    name = stem
    for long, short in _SHEET_ABBREV:
        name = name.replace(long, short)
    name = base = name[:31]
    i = 2
    while name in used:
        suffix = f"_{i}"
        name = base[:31 - len(suffix)] + suffix
        i += 1
    used.add(name)
    return name


def write_excel(tables: List[tuple], path: Path) -> None:
    """One sheet per collected table, in the order the tables were added."""
    if not tables:
        logger.warning("No tables collected, nothing written.")
        return
    import pandas as pd
    path.parent.mkdir(parents=True, exist_ok=True)
    used: set = set()
    with pd.ExcelWriter(path, engine="openpyxl") as xw:
        for stem, rows, fieldnames in tables:
            df = pd.DataFrame(rows, columns=fieldnames)
            sheet = _sheet_name(stem, used)
            df.to_excel(xw, sheet_name=sheet, index=False)
            ws = xw.sheets[sheet]
            ws.freeze_panes = "A2"
            ws.auto_filter.ref = ws.dimensions
    logger.info("Wrote %d sheets -> %s", len(tables), path)


def write_input_type_comparison(runs, datasets, match_configs, out_dir: Path) -> None:
    """Pair the Type I and Type II run of each (dataset, pipeline, model,
    run folder) and collect their comparison on paired cells. Grouping by
    model and run folder keeps runs of different rounds apart."""
    by_key: Dict[tuple, Dict[str, object]] = defaultdict(dict)
    for run in runs:
        mode = "type2" if is_type2(run) else "type1"
        key = (run.dataset, run.pipeline, run.trace.run_info.llm_model, run_folder(run))
        by_key[key].setdefault(mode, run)

    rows: List[dict] = []
    for (dataset, *_), pair in by_key.items():
        if len(pair) < 2 or dataset not in datasets:
            continue
        schema, gt = datasets[dataset]
        for r in input_type_comparison(
            pair["type1"], pair["type2"], schema, gt,
            match_config=match_configs.get(dataset, MatchConfig()),
        ):
            r["type1_run_stem"] = str(pair["type1"].stem_path)
            r["type2_run_stem"] = str(pair["type2"].stem_path)
            rows.append(r)
    write_csv(rows, out_dir / "6.2_input_type_comparison.csv", fieldnames=INPUT_TYPE_COMPARISON_COLUMNS)


def parse_args() -> argparse.Namespace:
    """Parse the CLI arguments (see the module docstring)."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-root", type=Path, required=True, help="Folder to search for schema.json/ground_truth.json and run traces (e.g. data/)")
    parser.add_argument("--out-dir", type=Path, required=True, help="Folder for the xlsx (e.g. results/)")
    parser.add_argument("--suffix", default="", help="Appended to the xlsx name, e.g. _round1_gpt61sol -> evaluation_results_round1_gpt61sol.xlsx")
    parser.add_argument("--match-config", type=Path, default=None, help="Optional JSON file of per-dataset MatchConfig overrides")
    parser.add_argument("--dataset", default=None, help="Only evaluate runs for this dataset")
    parser.add_argument("--pipeline", default=None, help="Only evaluate runs for this pipeline")
    parser.add_argument("--include-runs", nargs="*", default=[], help="Keep only runs whose path (relative to --data-root) contains ALL of these strings, e.g. /round1/")
    parser.add_argument("--exclude-runs", nargs="*", default=[], help="Drop runs whose path (relative to --data-root) contains ANY of these strings, e.g. typeii")
    parser.add_argument("--model", default=None, help="Keep only runs whose run_info.llm_model contains this string (e.g. gpt-5.5)")
    parser.add_argument("--exa-price", type=float, default=EXA_PRICE_PER_CALL_USD, help="USD per Exa call for exa_cost_usd (default: %(default)s)")
    parser.add_argument("--stratified", action="store_true", help="Also add the 6.2 stratified/attribute/input-type sheets and 6.3.1_stratified_stage_attribution")
    parser.add_argument("--cell-comparison", action="store_true", help="Also add 6.3.2_cell_comparisons (incl. 6.3.3 case flags) and 6.3.2_candidates")
    parser.add_argument("--query-samples", action="store_true", help="Also add 6.4.3_query_samples (P3 free-form queries, all difficulties, with a manual-scoring sample marked)")
    parser.add_argument("--n-query-samples", type=int, default=None, help="Sample size for the 6.4.3_query_samples manual-scoring subset (default: mark all rows)")
    parser.add_argument("-v", "--verbose", action="store_true")
    return parser.parse_args()


def main() -> None:
    """Load datasets and runs, compute every table and write the workbook."""
    args = parse_args()
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING, format="%(levelname)s: %(message)s")

    datasets = discover_datasets(args.data_root)
    if not datasets:
        logger.error("No schema.json/ground_truth.json pairs found under %s", args.data_root)
        sys.exit(1)
    logger.info("Datasets found: %s", ", ".join(datasets))

    match_configs = load_match_configs(args.match_config)

    runs = load_runs(args.data_root, dataset=args.dataset, pipeline=args.pipeline)
    runs = select_runs(runs, args.data_root, args.include_runs, args.exclude_runs, args.model)
    if not runs:
        logger.error("No run traces left under %s (dataset=%s, pipeline=%s, include=%s, exclude=%s, model=%s)",
                     args.data_root, args.dataset, args.pipeline, args.include_runs, args.exclude_runs, args.model)
        sys.exit(1)
    groups = {(r.trace.run_info.llm_model, run_folder(r)) for r in runs}
    if len(groups) > 1:
        logger.warning("Runs from several (model, run folder) groups are loaded together: %s. "
                       "The 6.3.3 case flags and 6.3.2 review order will mix them; filter to one group per invocation.",
                       sorted(groups, key=str))
    logger.info("Runs found: %d (groups: %s)", len(runs), sorted(groups, key=str))

    # 6.2
    metrics_rows: List[dict] = []
    null_rows: List[dict] = []
    stratified_metric_rows: List[dict] = []
    attribute_metric_rows: List[dict] = []
    stratified_null_rows: List[dict] = []

    # 6.3.1
    stage_rows: List[dict] = []
    stratified_stage_rows: List[dict] = []

    # 6.3.2 / 6.3.3
    cell_rows: List[dict] = []
    candidate_rows: List[dict] = []

    # 6.4 (P3 only)
    search_trace_rows: List[dict] = []
    stop_reason_rows: List[dict] = []
    exhaustion_rows: List[dict] = []
    exhaustion_by_difficulty_rows: List[dict] = []
    exhaustion_vs_correctness_rows: List[dict] = []
    reformulation_rows: List[dict] = []
    trajectory_rows: List[dict] = []
    trajectory_flow_rows: List[dict] = []
    query_rows: List[dict] = []
    agent_rows: List[dict] = []  # 6.4.4 attribute-level discussion
    matching_rows: List[dict] = []

    for run in runs:
        schema_gt = datasets.get(run.dataset)
        if schema_gt is None:
            logger.warning("Run %s: no schema/ground_truth for dataset %r, computing RF-only metrics", run.stem_path, run.dataset)
            schema, gt = None, None
        else:
            schema, gt = schema_gt
        match_config = match_configs.get(run.dataset, MatchConfig())

        # -- 6.2 metrics ------------------------------------------------- #
        m = compute_metrics(run, schema=schema, ground_truth=gt, match_config=match_config,
                            exa_price_per_call=args.exa_price)
        row = m.to_row()
        row["run_stem"] = str(run.stem_path)
        row["run_folder"] = run_folder(run)
        metrics_rows.append(row)

        if m.null_breakdown is not None:
            bd = m.null_breakdown
            null_rows.append({
                "dataset": m.dataset, "pipeline": m.pipeline, "run_stem": str(run.stem_path),
                "correct_fill": bd.correct_fill, "incorrect_fill": bd.incorrect_fill,
                "incorrect_null": bd.incorrect_null, "correct_null": bd.correct_null,
                "hallucination": bd.hallucination,
                "null_precision": bd.null_precision, "null_recall": bd.null_recall,
            })
        for r in entity_matching_stats(run, gt):
            r["run_stem"] = str(run.stem_path)
            matching_rows.append(r)

        if schema is not None and gt is not None:
            # -- 6.3.1 stage attribution ---------------------------------- #
            stage_result = compute_stage_attribution(run, schema, gt, match_config=match_config)
            stage_row = stage_result.to_row()
            stage_row["run_stem"] = str(run.stem_path)
            stage_rows.append(stage_row)

            if args.stratified:
                for r in stratified_stage_attribution(run, schema, gt, match_config=match_config):
                    r["run_stem"] = str(run.stem_path)
                    stratified_stage_rows.append(r)
                for r in stratified_metrics(run, schema, gt, match_config=match_config):
                    r["run_stem"] = str(run.stem_path)
                    stratified_metric_rows.append(r)
                for r in stratified_metrics(run, schema, gt, dimensions=("attr_key",), match_config=match_config):
                    r["run_stem"] = str(run.stem_path)
                    attribute_metric_rows.append(r)
                for r in stratified_null_breakdown(run, schema, gt, match_config=match_config):
                    r["run_stem"] = str(run.stem_path)
                    stratified_null_rows.append(r)

            # -- 6.3.2 / 6.3.3 -------------------------------------------- #
            if args.cell_comparison:
                for r in export_cell_comparisons(run, schema, gt, match_config=match_config):
                    r["run_stem"] = str(run.stem_path)
                    cell_rows.append(r)
                for r in export_candidates(run):
                    r["input_mode"] = row.get("input_mode")
                    r["run_stem"] = str(run.stem_path)
                    candidate_rows.append(r)

        # -- 6.4 P3 process-trace tables ---------------------------------- #
        # Need `schema` (difficulty slicing) but not GT; exhaustion_vs_correctness
        # and attribute_level_discussion additionally need GT, so they get their
        # own inner check rather than gating the whole block.
        if schema is not None and run.pipeline == P3_PIPELINE:
            for r in search_trace_table(run):
                r.update(run_stem=str(run.stem_path), dataset=run.dataset, pipeline=run.pipeline)
                search_trace_rows.append(r)

            for r in stop_reason_distribution(run, schema):
                r.update(run_stem=str(run.stem_path), dataset=run.dataset, pipeline=run.pipeline)
                stop_reason_rows.append(r)

            eb = exhaustion_breakdown(run)
            exhaustion_rows.append({
                "run_stem": str(run.stem_path), "dataset": run.dataset, "pipeline": run.pipeline,
                "sufficient": eb.sufficient, "exhausted": eb.exhausted,
                "cut_short_by_budget": eb.cut_short_by_budget, "exhausted_rate": eb.exhausted_rate,
                "exhausted_rate_total": eb.exhausted_rate_total,
            })

            for r in exhaustion_breakdown_by_difficulty(run, schema):
                r.update(run_stem=str(run.stem_path), dataset=run.dataset, pipeline=run.pipeline)
                exhaustion_by_difficulty_rows.append(r)

            for r in reformulation_distribution(run, schema):
                r.update(run_stem=str(run.stem_path), dataset=run.dataset, pipeline=run.pipeline)
                reformulation_rows.append(r)

            for entity_name, path in all_trajectories(run).items():
                trajectory_rows.append({
                    "run_stem": str(run.stem_path), "dataset": run.dataset, "pipeline": run.pipeline,
                    "entity_name": entity_name, "trajectory": " -> ".join(path),
                })
            for src, tgt, n in trajectory_flow_counts(run):
                trajectory_flow_rows.append({
                    "run_stem": str(run.stem_path), "dataset": run.dataset, "pipeline": run.pipeline,
                    "source": src, "target": tgt, "count": n,
                })

            if gt is not None:
                for r in exhaustion_vs_correctness(run, schema, gt, match_config=match_config):
                    r.update(run_stem=str(run.stem_path), dataset=run.dataset, pipeline=run.pipeline)
                    exhaustion_vs_correctness_rows.append(r)

                for r in attribute_level_discussion(run, schema, gt, match_config=match_config):
                    r.update(run_stem=str(run.stem_path), dataset=run.dataset, pipeline=run.pipeline,
                             input_mode=row.get("input_mode"), attr_type=attr_type_for(schema, r["attr_key"]))
                    agent_rows.append(r)

            if args.query_samples:
                all_q = export_free_form_queries(run, schema)
                sampled = mark_query_sample(all_q, n=args.n_query_samples)
                for q in sampled:
                    q.update(dataset=run.dataset, pipeline=run.pipeline, input_mode=row.get("input_mode"))
                    query_rows.append(q)

    # -- collect: 6.2 ----------------------------------------------------- #
    # (write_csv only collects a table; the sheet name is the file stem)
    write_csv(metrics_rows, args.out_dir / "6.2_metrics.csv", fieldnames=METRICS_COLUMNS)
    write_csv(null_rows, args.out_dir / "6.2_null_breakdown.csv", fieldnames=NULL_BREAKDOWN_COLUMNS)
    if args.stratified:
        write_csv(stratified_metric_rows, args.out_dir / "6.2_stratified_metrics.csv", fieldnames=STRATIFIED_METRICS_COLUMNS)
        write_csv(attribute_metric_rows, args.out_dir / "6.2_attribute_metrics.csv", fieldnames=STRATIFIED_METRICS_COLUMNS)
        write_csv(stratified_null_rows, args.out_dir / "6.2_stratified_null_breakdown.csv", fieldnames=STRATIFIED_NULL_COLUMNS)
        write_input_type_comparison(runs, datasets, match_configs, args.out_dir)

    # -- collect: 6.3.1 --------------------------------------------------- #
    write_csv(stage_rows, args.out_dir / "6.3.1_stage_attribution.csv", fieldnames=STAGE_ATTRIBUTION_COLUMNS)
    write_csv(matching_rows, args.out_dir / "6.3.1_entity_matching.csv", fieldnames=ENTITY_MATCHING_COLUMNS)
    if args.stratified:
        write_csv(stratified_stage_rows, args.out_dir / "6.3.1_stratified_stage_attribution.csv", fieldnames=STRATIFIED_STAGE_ATTRIBUTION_COLUMNS)

    # -- collect: 6.3.2 / 6.3.3 -------------------------------------------- #
    if args.cell_comparison:
        cell_rows = assign_review_order(mark_case_flags(cell_rows))
        write_csv(cell_rows, args.out_dir / "6.3.2_cell_comparisons.csv", fieldnames=CELL_COMPARISONS_COLUMNS)
        write_csv(candidate_rows, args.out_dir / "6.3.2_candidates.csv", fieldnames=CANDIDATES_COLUMNS)

    # -- collect: 6.4 (P3-only, whenever any P3 runs were found) ----------- #
    if search_trace_rows or exhaustion_rows:
        write_csv(search_trace_rows, args.out_dir / "6.4.1_search_trace.csv", fieldnames=SEARCH_TRACE_COLUMNS)
        write_csv(stop_reason_rows, args.out_dir / "6.4.1_stop_reason_distribution.csv", fieldnames=STOP_REASON_COLUMNS)
        write_csv(exhaustion_rows, args.out_dir / "6.4.1_exhaustion_breakdown.csv", fieldnames=EXHAUSTION_COLUMNS)
        write_csv(exhaustion_by_difficulty_rows, args.out_dir / "6.4.1_exhaustion_breakdown_by_difficulty.csv", fieldnames=EXHAUSTION_BY_DIFFICULTY_COLUMNS)
        write_csv(exhaustion_vs_correctness_rows, args.out_dir / "6.4.1_exhaustion_vs_correctness.csv", fieldnames=EXHAUSTION_VS_CORRECTNESS_COLUMNS)
        write_csv(reformulation_rows, args.out_dir / "6.4.1_reformulation_distribution.csv", fieldnames=REFORMULATION_COLUMNS)
        write_csv(trajectory_rows, args.out_dir / "6.4.2_trajectories.csv", fieldnames=TRAJECTORY_COLUMNS)
        write_csv(trajectory_flow_rows, args.out_dir / "6.4.2_trajectory_flow.csv", fieldnames=TRAJECTORY_FLOW_COLUMNS)
        if args.query_samples:
            write_csv(query_rows, args.out_dir / "6.4.3_query_samples.csv", fieldnames=QUERY_SAMPLES_COLUMNS)
        write_csv(agent_rows, args.out_dir / "6.4.4_attribute_level_discussion.csv", fieldnames=AGENT_COLUMNS)

    write_excel(WRITTEN_TABLES, args.out_dir / f"evaluation_results{args.suffix}.xlsx")


if __name__ == "__main__":
    main()