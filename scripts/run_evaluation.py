"""
scripts/run_evaluation.py

Orchestrates src/evaluation over a folder of runs. Discovers every dataset
(a schema.json + ground_truth.json pair) and every run trace under
--data-root, computes:
  - metrics.csv            one row per run (section 6.2)
  - stage_attribution.csv  one row per run (section 6.3.1)
  - agent_trace.csv        one row per (P3 run, entity) (section 6.4), only if any P3 runs found

Usage:
    python scripts/run_evaluation.py --data-root data/ --out-dir eval_out/
    python scripts/run_evaluation.py --data-root data/ --out-dir eval_out/ \
        --match-config match_config.json --dataset city --pipeline p2_record_oriented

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
)
from evaluation.agent_trace import P3_PIPELINE, entity_level_summary, sample_free_form_queries  # noqa: E402
from evaluation.case_review import sample_disagreement_cases  # noqa: E402
from evaluation.failure_patterns import (  # noqa: E402
    difficulty_reliability_crosstab,
    groundedness_rate,
    stratified_failure_distribution,
)
from evaluation.value_comparison import export_value_comparison  # noqa: E402

logger = logging.getLogger("run_evaluation")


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


def write_csv(rows: List[dict], path: Path) -> None:
    if not rows:
        logger.info("No rows to write for %s, skipping.", path)
        return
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
    parser.add_argument("--out-dir", type=Path, required=True, help="Where to write metrics.csv / stage_attribution.csv / agent_trace.csv")
    parser.add_argument("--match-config", type=Path, default=None, help="Optional JSON file of per-dataset MatchConfig overrides")
    parser.add_argument("--dataset", default=None, help="Only evaluate runs for this dataset")
    parser.add_argument("--pipeline", default=None, help="Only evaluate runs for this pipeline")
    parser.add_argument("--case-review", action="store_true", help="Also write case_review/<dataset>.json (disagreement/all-wrong cells across pipelines)")
    parser.add_argument("--all-wrong-only", action="store_true", help="With --case-review, only include cells where every pipeline is wrong (skip disagreements)")
    parser.add_argument("--failure-patterns", action="store_true", help="Also write stratified_failure.csv, reliability_crosstab.csv, and add groundedness_rate to metrics.csv")
    parser.add_argument("--query-samples", action="store_true", help="Also write query_samples.csv (P3 free-form queries for manual scoring)")
    parser.add_argument("--difficulties", nargs="+", default=["medium", "hard"], help="Difficulty tiers to include in --query-samples (default: medium hard)")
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

    metrics_rows, stage_rows, agent_rows = [], [], []
    stratified_rows, crosstab_rows, query_rows, value_rows = [], [], [], []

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
        if args.failure_patterns and schema is not None:
            row["groundedness_rate"] = groundedness_rate(run, schema, match_config=match_config)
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

            if args.value_comparison:
                value_rows.extend(export_value_comparison(run, schema, gt, match_config=match_config))

            if run.pipeline == P3_PIPELINE:
                for entity_row in entity_level_summary(run, schema, gt, match_config=match_config):
                    entity_row["run_stem"] = str(run.stem_path)
                    entity_row["dataset"] = run.dataset
                    entity_row["pipeline"] = run.pipeline
                    agent_rows.append(entity_row)

        if args.query_samples and schema is not None and run.pipeline == P3_PIPELINE:
            for q in sample_free_form_queries(run, schema, difficulties=tuple(args.difficulties)):
                q["dataset"] = run.dataset
                q["pipeline"] = run.pipeline
                query_rows.append(q)

    write_csv(metrics_rows, args.out_dir / "metrics.csv")
    write_csv(stage_rows, args.out_dir / "stage_attribution.csv")
    write_csv(agent_rows, args.out_dir / "agent_trace.csv")
    if args.failure_patterns:
        write_csv(stratified_rows, args.out_dir / "stratified_failure.csv")
        write_csv(crosstab_rows, args.out_dir / "reliability_crosstab.csv")
    if args.query_samples:
        write_csv(query_rows, args.out_dir / "query_samples.csv")
    if args.value_comparison:
        write_csv(value_rows, args.out_dir / "value_comparison.csv")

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
        out_path = out_dir / "case_review" / f"{dataset}.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8") as f:
            json.dump(cases, f, indent=2, default=str)
        logger.info("Wrote %d cases -> %s", len(cases), out_path)


if __name__ == "__main__":
    main()
