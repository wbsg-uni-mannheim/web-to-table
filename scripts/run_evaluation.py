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
  --failure-patterns --value-comparison --query-samples --case-review `
  -v

python scripts/run_evaluation.py `
  --data-root data/ --out-dir results/ `
  --failure-patterns --value-comparison --query-samples --case-review `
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
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
from pathlib import Path
from typing import Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from evaluation import (  # noqa: E402
    DatasetGroundTruth,
    DatasetSchema,
    MatchConfig,
    compute_metrics,
    compute_stage_attribution,
    load_dataset_schema,
    load_ground_truth,
    load_runs,
    stratified_metrics,
)
from evaluation.agent_trace import (  # noqa: E402
    P3_PIPELINE,
    all_trajectories,
    attribute_level_discussion,
    exhaustion_breakdown,
    exhaustion_vs_correctness,
    export_free_form_queries,
    mark_query_sample,
    reformulation_distribution,
    stop_reason_distribution,
    trajectory_flow_counts,
)
from evaluation.case_review import sample_disagreement_cases  # noqa: E402
from evaluation.failure_patterns import (  # noqa: E402
    difficulty_reliability_crosstab,
    stratified_failure_distribution,
)
from evaluation.value_comparison import export_candidates, export_value_comparison  # noqa: E402

logger = logging.getLogger("run_evaluation")

METRICS_COLUMNS = [
    "run_stem", "pipeline", "table_title", "dataset", "input_mode",
    "output_density", "density_gain", "fusion_ratio", "schema_validity",
    "cell_accuracy", "fully_correct_rate",
    "null_correct_fill", "null_correct_null", "null_hallucination",
    "null_incorrect_fill", "null_precision", "null_recall", "null_retrieval_failure",
    "cost_usd", "total_tokens", "n_retrieval_calls", "runtime_s",
    "cost_per_filled_cell", "runtime_per_filled_cell",
]

STRATIFIED_METRICS_COLUMNS = [
    "dataset", "dimension", "value", "cell_accuracy", "fusion_ratio",
    "output_density", "n_cells", "pipeline", "run_stem",
]

VALUE_COMPARISONS_COLUMNS = [
    "pipeline", "entity_name", "attr_key", "attr_type", "coverage", "dataset",
    "difficulty", "gt_value", "pred_value", "candidate_values", "n_candidates",
    "is_correct", "any_candidate_matches_gt", "is_null", "null_reason",
    "resolver", "fusion_reason", "stage", "winning_source_url",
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-root", type=Path, required=True, help="Folder to search for schema.json/ground_truth.json and run traces (e.g. data/)")
    parser.add_argument("--out-dir", type=Path, required=True, help="Where to write output CSVs")
    parser.add_argument("--match-config", type=Path, default=None, help="Optional JSON file of per-dataset MatchConfig overrides")
    parser.add_argument("--dataset", default=None, help="Only evaluate runs for this dataset")
    parser.add_argument("--pipeline", default=None, help="Only evaluate runs for this pipeline")
    parser.add_argument("--case-review", action="store_true", help="Also write case_review/<dataset>.json (disagreement/all-wrong cells across pipelines)")
    parser.add_argument("--all-wrong-only", action="store_true", help="With --case-review, only include cells where every pipeline is wrong (skip disagreements)")
    parser.add_argument("--failure-patterns", action="store_true", help="Also write 6.3.2_stratified_failure.csv, 6.3.2_reliability_crosstab.csv, and 6.2_stratified_metrics.csv")
    parser.add_argument("--query-samples", action="store_true", help="Also write query_samples.csv (P3 free-form queries, all difficulties, with a manual-scoring sample marked)")
    parser.add_argument("--n-query-samples", type=int, default=None, help="Sample size for query_samples.csv manual-scoring subset (default: mark all rows)")
    parser.add_argument("--value-comparison", action="store_true", help="Also write value_comparison.csv (pred vs GT per cell, for spotting accepted-alternative candidates)")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args()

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

    metrics_rows: List[dict] = []
    stage_rows: List[dict] = []
    stratified_rows: List[dict] = []
    crosstab_rows: List[dict] = []
    stratified_metric_rows: List[dict] = []
    query_rows: List[dict] = []
    value_rows: List[dict] = []
    candidate_rows: List[dict] = []
    stop_reason_rows: List[dict] = []
    exhaustion_rows: List[dict] = []
    exhaustion_vs_correctness_rows: List[dict] = []
    reformulation_rows: List[dict] = []
    trajectory_rows: List[dict] = []
    trajectory_flow_rows: List[dict] = []
    agent_rows: List[dict] = []  # 6.4.4 attribute-level discussion

    for run in runs:
        schema_gt = datasets.get(run.dataset)
        if schema_gt is None:
            logger.warning("Run %s: no schema/ground_truth for dataset %r, computing RF-only metrics", run.stem_path, run.dataset)
            schema, gt = None, None
        else:
            schema, gt = schema_gt
        match_config = match_configs.get(run.dataset, MatchConfig())

        m = compute_metrics(run, schema=schema, ground_truth=gt, match_config=match_config)
        row = m.to_row()
        row["run_stem"] = str(run.stem_path)
        metrics_rows.append(row)

        if schema is not None and gt is not None:
            stage_result = compute_stage_attribution(run, schema, gt, match_config=match_config)
            stage_row = stage_result.to_row()
            stage_row["run_stem"] = str(run.stem_path)
            stage_rows.append(stage_row)

            if args.failure_patterns:
                for r in stratified_failure_distribution(run, schema, gt, match_config=match_config):
                    r["run_stem"] = str(run.stem_path)
                    stratified_rows.append(r)
                for r in difficulty_reliability_crosstab(run, schema, gt, match_config=match_config):
                    r["run_stem"] = str(run.stem_path)
                    crosstab_rows.append(r)
                for r in stratified_metrics(run, schema, gt, match_config=match_config):
                    r["run_stem"] = str(run.stem_path)
                    stratified_metric_rows.append(r)

            if args.value_comparison:
                value_rows.extend(export_value_comparison(run, schema, gt, match_config=match_config))
                candidate_rows.extend(export_candidates(run))

        # P3 process-trace tables need `schema` (difficulty slicing) but not GT --
        # only exhaustion_vs_correctness/attribute_level_discussion below need GT,
        # so they get their own inner check rather than gating the whole block.
        if schema is not None and run.pipeline == P3_PIPELINE:
            for r in stop_reason_distribution(run, schema):
                r.update(run_stem=str(run.stem_path), dataset=run.dataset, pipeline=run.pipeline)
                stop_reason_rows.append(r)

            eb = exhaustion_breakdown(run)
            exhaustion_rows.append({
                "run_stem": str(run.stem_path), "dataset": run.dataset, "pipeline": run.pipeline,
                "sufficient": eb.sufficient, "exhausted": eb.exhausted,
                "cut_short_by_budget": eb.cut_short_by_budget, "exhausted_rate": eb.exhausted_rate,
            })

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

        if args.query_samples and schema is not None and run.pipeline == P3_PIPELINE:
            all_q = export_free_form_queries(run, schema)
            sampled = mark_query_sample(all_q, n=args.n_query_samples)
            for q in sampled:
                q.update(dataset=run.dataset, pipeline=run.pipeline)
                query_rows.append(q)

    write_csv(metrics_rows, args.out_dir / "6.2_metrics.csv", fieldnames=METRICS_COLUMNS)
    write_csv(stage_rows, args.out_dir / "6.3.1_stage_attribution.csv")
    write_csv(agent_rows, args.out_dir / "6.4.4_attribute_level_discussion.csv")

    if args.failure_patterns:
        write_csv(stratified_rows, args.out_dir / "6.3.2_stratified_failure.csv")
        write_csv(crosstab_rows, args.out_dir / "6.3.2_reliability_crosstab.csv")
        write_csv(stratified_metric_rows, args.out_dir / "6.2_stratified_metrics.csv", fieldnames=STRATIFIED_METRICS_COLUMNS)

    if args.query_samples:
        write_csv(query_rows, args.out_dir / "6.4.3_query_samples.csv")

    if args.value_comparison:
        write_csv(value_rows, args.out_dir / "6.3.3_value_comparison.csv", fieldnames=VALUE_COMPARISONS_COLUMNS)
        write_csv(candidate_rows, args.out_dir / "6.3.3_candidates.csv")

    # P3-only tables -- written whenever any P3 runs were found, independent
    # of --query-samples/--failure-patterns.
    if stop_reason_rows or exhaustion_rows:
        write_csv(stop_reason_rows, args.out_dir / "6.4.1_stop_reason_distribution.csv")
        write_csv(exhaustion_rows, args.out_dir / "6.4.1_exhaustion_breakdown.csv")
        write_csv(exhaustion_vs_correctness_rows, args.out_dir / "6.4.1_exhaustion_vs_correctness.csv")
        write_csv(reformulation_rows, args.out_dir / "6.4.1_reformulation_distribution.csv")
        write_csv(trajectory_rows, args.out_dir / "6.4.2_trajectories.csv")
        write_csv(trajectory_flow_rows, args.out_dir / "6.4.2_trajectory_flow.csv")

    if args.case_review:
        write_case_review(runs, datasets, match_configs, args.out_dir, args.all_wrong_only)


def write_case_review(runs, datasets, match_configs, out_dir: Path, all_wrong_only: bool) -> None:
    """One run per pipeline per dataset -- if a (dataset, pipeline) pair has
    multiple runs, the first one found wins and the rest are skipped with a
    warning (sample_disagreement_cases compares one run per pipeline)."""
    by_dataset: Dict[str, Dict[str, object]] = {}
    for run in runs:
        slot = by_dataset.setdefault(run.dataset, {})
        if run.pipeline in slot:
            logger.warning("Multiple runs for dataset=%s pipeline=%s; using %s, skipping %s",
                            run.dataset, run.pipeline, slot[run.pipeline].stem_path, run.stem_path)
            continue
        slot[run.pipeline] = run

    for dataset, runs_by_pipeline in by_dataset.items():
        schema_gt = datasets.get(dataset)
        if schema_gt is None or len(runs_by_pipeline) < 2:
            continue
        schema, gt = schema_gt
        match_config = match_configs.get(dataset, MatchConfig())
        cases = sample_disagreement_cases(runs_by_pipeline, schema, gt, match_config=match_config, all_wrong_only=all_wrong_only)
        out_path = out_dir / "case_review" / f"6.3.3_{dataset}.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8") as f:
            json.dump(cases, f, indent=2, default=str)
        logger.info("Wrote %d cases -> %s", len(cases), out_path)


if __name__ == "__main__":
    main()