"""
scripts/run_evaluation.py

Orchestrates src/evaluation over a folder of runs. Discovers every dataset
(a schema.json + ground_truth.json pair) and every run trace under
--data-root, and writes one CSV per metric/table described in sections
6.2-6.4 of the doc. Plotting/visualization is NOT done here -- see
notebooks/evaluation_report.ipynb, which reads these CSVs. This script
only shapes and writes data, so it stays a clean, deterministic step you
can rerun any time without touching plot code.

Usage:
python scripts/run_evaluation.py `
  --data-root data/ --out-dir results/ `
  --stratified --cell-comparison --query-samples `
  -v

python scripts/run_evaluation.py `
  --data-root data/ --out-dir results/ `
  --stratified --cell-comparison --query-samples `
  --dataset city -v

Numerical time-sensitivity is auto-detected from schema.json's
fusion_resolver=="most_recent" (no manual attr list needed).

match_config.json (optional) shape:
    {
      "city": {"time_sensitive_tolerance": 0.05},
      "athlete": {},
      "product": {}
    }
Datasets not mentioned fall back to MatchConfig() defaults.

Output files, by section:
  6.2  6.2_metrics.csv, 6.2_null_breakdown.csv
       (--stratified) 6.2_stratified_metrics.csv, 6.2_attribute_metrics.csv,
                       6.2_stratified_null_breakdown.csv, 6.2_input_type_comparison.csv
  6.3.1 6.3.1_stage_attribution.csv
       (--stratified) 6.3.1_stratified_stage_attribution.csv
  6.3.2/6.3.3 (--cell-comparison) 6.3.2_cell_comparisons.csv, 6.3.2_candidates.csv
       -- 6.3.3 cases live as extra columns (case_disagreement/case_all_wrong/
       case_sample_6_3_3) on 6.3.2_cell_comparisons.csv, not a separate file.
  6.4  (P3 runs only, written whenever any are found)
       6.4.1_search_trace.csv, 6.4.1_stop_reason_distribution.csv,
       6.4.1_exhaustion_breakdown.csv, 6.4.1_exhaustion_breakdown_by_difficulty.csv,
       6.4.1_exhaustion_vs_correctness.csv, 6.4.1_reformulation_distribution.csv,
       6.4.2_trajectories.csv, 6.4.2_trajectory_flow.csv,
       (--query-samples) 6.4.3_query_samples.csv,
       6.4.4_attribute_level_discussion.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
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
from evaluation.metrics import is_type2
from evaluation.stage_attribution import stratified_stage_attribution, entity_matching_stats  # noqa: E402
from evaluation.case_analysis import (  # noqa: E402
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
WRITTEN_CSVS: List[Path] = []

# --------------------------------------------------------------------------- #
# Fixed column orders (kept explicit so CSVs are stable/reviewable even when
# a run is missing an optional field)
# --------------------------------------------------------------------------- #

METRICS_COLUMNS = [
    "run_stem", "pipeline", "table_title", "dataset", "input_mode",
    "output_density", "density_gain", "fusion_ratio", "schema_validity",
    "cell_accuracy", "fully_correct_rate", "null_precision", "null_recall",
    "cost_usd", "total_tokens", "n_retrieval_calls", "runtime_s",
    "cost_per_filled_cell", "runtime_per_filled_cell", "input_tokens", "cached_input_tokens", "cache_write_tokens", "output_tokens", "cache_hit_rate", "cache_reuse_ratio",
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
    "case_disagreement", "case_all_wrong", "case_sample_6_3_3", "run_stem",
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

def discover_datasets(data_root: Path) -> Dict[str, tuple]:
    """Finds every (schema.json, ground_truth.json) pair under data_root and
    loads them, keyed by the dataset's entity_type (must match run_info.dataset)."""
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


def write_csv(rows: List[dict], path: Path, *, fieldnames: Optional[List[str]] = None) -> None:
    if not rows:
        logger.info("No rows to write for %s, skipping.", path)
        return
    if fieldnames is None:
        fieldnames = sorted({k for row in rows for k in row.keys()})
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    logger.info("Wrote %d rows -> %s", len(rows), path)
    WRITTEN_CSVS.append(path)


# Excel sheet names are capped at 31 characters, so long file names are abbreviated.
_SHEET_ABBREV = [("stratified", "strat"), ("distribution", "dist"), ("breakdown", "bkdn"),
                 ("attribution", "attr"), ("discussion", "disc"), ("comparison", "comp"),
                 ("difficulty", "diff")]


def _sheet_name(stem: str, used: set) -> str:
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


def write_excel(csv_paths: List[Path], path: Path) -> None:
    """One sheet per CSV, in the order the CSVs were written."""
    if not csv_paths:
        return
    import pandas as pd
    used: set = set()
    with pd.ExcelWriter(path, engine="openpyxl") as xw:
        for csv_path in csv_paths:
            # Only empty cells become NaN, so values like "NA" or "None" stay as text.
            df = pd.read_csv(csv_path, keep_default_na=False, na_values=[""])
            sheet = _sheet_name(csv_path.stem, used)
            df.to_excel(xw, sheet_name=sheet, index=False)
            ws = xw.sheets[sheet]
            ws.freeze_panes = "A2"
            ws.auto_filter.ref = ws.dimensions
    logger.info("Wrote %d sheets -> %s", len(csv_paths), path)


def write_input_type_comparison(runs, datasets, match_configs, out_dir: Path) -> None:
    """Pairs each (dataset, pipeline)'s Type I and Type II runs and writes
    the like-for-like comparison on their shared non-prefilled cells."""
    by_key: Dict[tuple, Dict[str, object]] = defaultdict(dict)
    for run in runs:
        mode = "type2" if is_type2(run) else "type1"
        by_key[(run.dataset, run.pipeline)].setdefault(mode, run)

    rows: List[dict] = []
    for (dataset, _pipeline), pair in by_key.items():
        if len(pair) < 2 or dataset not in datasets:
            continue
        schema, gt = datasets[dataset]
        rows.extend(input_type_comparison(
            pair["type1"], pair["type2"], schema, gt,
            match_config=match_configs.get(dataset, MatchConfig()),
        ))
    write_csv(rows, out_dir / "6.2_input_type_comparison.csv")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-root", type=Path, required=True, help="Folder to search for schema.json/ground_truth.json and run traces (e.g. data/)")
    parser.add_argument("--out-dir", type=Path, required=True, help="Where to write output CSVs")
    parser.add_argument("--match-config", type=Path, default=None, help="Optional JSON file of per-dataset MatchConfig overrides")
    parser.add_argument("--dataset", default=None, help="Only evaluate runs for this dataset")
    parser.add_argument("--pipeline", default=None, help="Only evaluate runs for this pipeline")
    parser.add_argument("--stratified", action="store_true", help="Also write 6.2 stratified/attribute/input-type tables and 6.3.1_stratified_stage_attribution.csv")
    parser.add_argument("--cell-comparison", action="store_true", help="Also write 6.3.2_cell_comparisons.csv (incl. 6.3.3 case flags) and 6.3.2_candidates.csv")
    parser.add_argument("--query-samples", action="store_true", help="Also write 6.4.3_query_samples.csv (P3 free-form queries, all difficulties, with a manual-scoring sample marked)")
    parser.add_argument("--n-query-samples", type=int, default=None, help="Sample size for 6.4.3_query_samples.csv manual-scoring subset (default: mark all rows)")
    parser.add_argument("-v", "--verbose", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING, format="%(levelname)s: %(message)s")

    datasets = discover_datasets(args.data_root)
    if not datasets:
        logger.error("No schema.json/ground_truth.json pairs found under %s", args.data_root)
        sys.exit(1)
    logger.info("Datasets found: %s", ", ".join(datasets))

    match_configs = load_match_configs(args.match_config)

    runs = load_runs(args.data_root, dataset=args.dataset, pipeline=args.pipeline)
    if not runs:
        logger.error("No run traces found under %s (filters: dataset=%s, pipeline=%s)", args.data_root, args.dataset, args.pipeline)
        sys.exit(1)
    logger.info("Runs found: %d", len(runs))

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
        m = compute_metrics(run, schema=schema, ground_truth=gt, match_config=match_config)
        row = m.to_row()
        row["run_stem"] = str(run.stem_path)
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
                    r.update(run_stem=str(run.stem_path), dataset=run.dataset, pipeline=run.pipeline)
                    agent_rows.append(r)

            if args.query_samples:
                all_q = export_free_form_queries(run, schema)
                sampled = mark_query_sample(all_q, n=args.n_query_samples)
                for q in sampled:
                    q.update(dataset=run.dataset, pipeline=run.pipeline)
                    query_rows.append(q)

    # -- write: 6.2 ------------------------------------------------------- #
    write_csv(metrics_rows, args.out_dir / "6.2_metrics.csv", fieldnames=METRICS_COLUMNS)
    write_csv(null_rows, args.out_dir / "6.2_null_breakdown.csv", fieldnames=NULL_BREAKDOWN_COLUMNS)
    if args.stratified:
        write_csv(stratified_metric_rows, args.out_dir / "6.2_stratified_metrics.csv", fieldnames=STRATIFIED_METRICS_COLUMNS)
        write_csv(attribute_metric_rows, args.out_dir / "6.2_attribute_metrics.csv", fieldnames=STRATIFIED_METRICS_COLUMNS)
        write_csv(stratified_null_rows, args.out_dir / "6.2_stratified_null_breakdown.csv", fieldnames=STRATIFIED_NULL_COLUMNS)
        write_input_type_comparison(runs, datasets, match_configs, args.out_dir)

    # -- write: 6.3.1 ------------------------------------------------------ #
    write_csv(stage_rows, args.out_dir / "6.3.1_stage_attribution.csv", fieldnames=STAGE_ATTRIBUTION_COLUMNS)
    write_csv(matching_rows, args.out_dir / "6.3.1_entity_matching.csv", fieldnames=ENTITY_MATCHING_COLUMNS)
    if args.stratified:
        write_csv(stratified_stage_rows, args.out_dir / "6.3.1_stratified_stage_attribution.csv")

    # -- write: 6.3.2 / 6.3.3 ----------------------------------------------- #
    if args.cell_comparison:
        cell_rows = mark_case_flags(cell_rows)
        write_csv(cell_rows, args.out_dir / "6.3.2_cell_comparisons.csv", fieldnames=CELL_COMPARISONS_COLUMNS)
        write_csv(candidate_rows, args.out_dir / "6.3.2_candidates.csv", fieldnames=CANDIDATES_COLUMNS)

    # -- write: 6.4 (P3-only, written whenever any P3 runs were found) ----- #
    if search_trace_rows or exhaustion_rows:
        write_csv(search_trace_rows, args.out_dir / "6.4.1_search_trace.csv")
        write_csv(stop_reason_rows, args.out_dir / "6.4.1_stop_reason_distribution.csv")
        write_csv(exhaustion_rows, args.out_dir / "6.4.1_exhaustion_breakdown.csv")
        write_csv(exhaustion_by_difficulty_rows, args.out_dir / "6.4.1_exhaustion_breakdown_by_difficulty.csv")
        write_csv(exhaustion_vs_correctness_rows, args.out_dir / "6.4.1_exhaustion_vs_correctness.csv")
        write_csv(reformulation_rows, args.out_dir / "6.4.1_reformulation_distribution.csv")
        write_csv(trajectory_rows, args.out_dir / "6.4.2_trajectories.csv")
        write_csv(trajectory_flow_rows, args.out_dir / "6.4.2_trajectory_flow.csv")
        if args.query_samples:
            write_csv(query_rows, args.out_dir / "6.4.3_query_samples.csv")
        write_csv(agent_rows, args.out_dir / "6.4.4_attribute_level_discussion.csv")
        
    write_excel(WRITTEN_CSVS, args.out_dir / "evaluation_results.xlsx")


if __name__ == "__main__":
    main()