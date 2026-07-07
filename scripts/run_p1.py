"""
run_p1.py

End-to-end Pipeline 1 runner: reads a JSON input file, runs Pipeline 1,
and writes a structured output JSON with full provenance for evaluation.

Pipeline 1 is value-oriented: one Tavily retrieval + one LLM call per
(entity, attribute) cell. Expect n_entities × n_attributes Tavily calls —
use --cache-dir to avoid redundant network requests across runs.

Usage
-----
python scripts/run_p1.py --input data/input/cities_berlin_only.json --output data/output/cities_berlin_only_p1_run1.json --task-name    "cities_berlin_p1_smoke" --task-desc "Single-entity P1 smoke test: Berlin (Berlin), 2 prefilled cells" --dataset "cities_benchmark_v1" --provider     openrouter --model openai/gpt-oss-120b:free --top-k 5 --confidence 0.5

python scripts/run_p1.py \
    --input        data/input/cities_berlin_only.json \
    --output       data/output/cities_berlin_only_p1_run1.json \
    --task-name    "cities_berlin_p1_smoke" \
    --task-desc    "Single-entity P1 smoke test: Berlin (Berlin), 2 prefilled cells" \
    --dataset      "cities_benchmark_v1" \
    --provider     openrouter \
    --model        openai/gpt-oss-120b:free \
    --top-k        5 \
    --confidence   0.5

Environment variables (used as fallback if --*-key flags are not passed):
    OPENAI_API_KEY
    ANTHROPIC_API_KEY
    OPENROUTER_API_KEY
    TAVILY_API_KEY
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"

sys.path.insert(0, str(SRC_DIR))

from output_layer import assemble, run_pydi_fusion, write_all, to_dataframe

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("run_p1")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Run Pipeline 1 (value-oriented) end-to-end from a JSON input file."
    )

    # I/O
    p.add_argument("--input",  required=True, help="Path to input JSON file (Type I or II).")
    p.add_argument("--output", required=True, help="Path to write the output JSON file.")

    # Run metadata
    p.add_argument("--task-name", default="p1_run",
                   help="Short run identifier (e.g. cities_berlin_p1_smoke).")
    p.add_argument("--task-desc", default="",
                   help="One-sentence description of what this run tests.")
    p.add_argument("--dataset",   default="",
                   help="Dataset name / version (e.g. cities_benchmark_v1).")
    p.add_argument("--notes",     default="",
                   help="Free-text notes attached to the output.")

    # Provider / model
    p.add_argument("--provider", default="openrouter",
                   choices=["openai", "anthropic", "openrouter"])
    p.add_argument("--model",         default=None)
    p.add_argument("--openai-key",    default=os.environ.get("OPENAI_API_KEY",    ""))
    p.add_argument("--anthropic-key", default=os.environ.get("ANTHROPIC_API_KEY", ""))
    p.add_argument("--openrouter-key",default=os.environ.get("OPENROUTER_API_KEY",""))
    p.add_argument("--tavily-key",    default=os.environ.get("TAVILY_API_KEY",    ""))

    # Pipeline config
    p.add_argument("--top-k",        type=int,   default=5)
    p.add_argument("--confidence",   type=float, default=0.5)
    p.add_argument("--search-depth", default="advanced", choices=["basic", "advanced"])
    p.add_argument("--no-cache",     action="store_true",
                   help="Disable Tavily disk cache. NOT recommended for P1 (many calls).")
    p.add_argument("--cache-dir",    default=".retrieval_cache")

    return p.parse_args()


# ---------------------------------------------------------------------------
# Output builder
# ---------------------------------------------------------------------------

def _build_output(
    args: argparse.Namespace,
    spec,
    records: dict,
    all_cell_retrievals: dict,
    started_at: datetime,
    finished_at: datetime,
) -> dict:
    """
    Assemble the full output dict written to JSON.

    Structure
    ---------
    {
      "run_info":          metadata about the run configuration
      "run_summary":       aggregate metrics across all entities
      "input_layer":       serialised TableSpec
      "retrieval":         per-entity, per-attribute Tavily results
      "records":           per-entity EntityRecord with full provenance
    }

    Key difference from run_p2.py output:
      "retrieval" is nested: entity_name -> attr_key -> RetrievalResult
      This reflects P1's cell-level retrieval rather than P2's entity-level.
    """
    duration_s   = (finished_at - started_at).total_seconds()
    total_filled = sum(
        sum(1 for c in r.fused_cells.values() if not c.is_null)
        for r in records.values()
    )
    total_cells  = sum(len(r.fused_cells) for r in records.values())
    fill_rate    = (total_filled / total_cells) if total_cells > 0 else 0.0
    total_in     = sum(r.llm_input_tokens  for r in records.values())
    total_out    = sum(r.llm_output_tokens for r in records.values())
    total_cost   = sum(r.llm_cost_usd      for r in records.values())
    total_tavily = sum(
        len(cr) for cr in all_cell_retrievals.values()
    )

    return {
        # ── run metadata ──────────────────────────────────────────────
        "run_info": {
            "task_name":            args.task_name,
            "task_desc":            args.task_desc,
            "dataset":              args.dataset,
            "notes":                args.notes,
            "pipeline":             "p1_value_oriented",
            "provider":             args.provider,
            "model":                args.model,
            "input_file":           str(Path(args.input).resolve()),
            "output_file":          str(Path(args.output).resolve()),
            "git_commit":           _git_commit(),
            "started_at":           started_at.isoformat(),
            "finished_at":          finished_at.isoformat(),
            "duration_s":           round(duration_s, 3),
            "top_k":                args.top_k,
            "confidence_threshold": args.confidence,
            "search_depth":         args.search_depth,
        },

        # ── aggregate metrics ─────────────────────────────────────────
        "run_summary": {
            "n_entities":           spec.n_entities,
            "n_attributes":         spec.n_attributes,
            "filled_cells":         total_filled,
            "null_cells":           total_cells - total_filled,
            "fill_rate":            round(fill_rate, 4),
            "total_tavily_calls":   total_tavily,       # P1-specific
            "total_input_tokens":   total_in,
            "total_output_tokens":  total_out,
            "total_cost_usd":       round(total_cost, 6),
        },

        # ── input layer output ────────────────────────────────────────
        "input_layer": spec.model_dump(),

        # ── web retrieval output ──────────────────────────────────────
        # Nested: entity_name -> attr_key -> RetrievalResult
        # Reflects P1's cell-level retrieval (vs P2's entity-level).
        "retrieval": {
            entity_name: {
                attr_key: result.model_dump()
                for attr_key, result in cell_retrievals.items()
            }
            for entity_name, cell_retrievals in all_cell_retrievals.items()
        },

        # ── pipeline 1 records ────────────────────────────────────────
        "records": {
            name: record.model_dump()
            for name, record in records.items()
        },
    }


# ---------------------------------------------------------------------------
# Git helper
# ---------------------------------------------------------------------------

def _git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True,
        ).strip()
    except Exception:
        return "unknown"


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    args = _parse_args()

    # --- Validate keys ---
    if not args.tavily_key:
        logger.error("No Tavily API key. Pass --tavily-key or set TAVILY_API_KEY.")
        sys.exit(1)

    if args.provider == "openai":
        api_key = args.openai_key
        env_var = "OPENAI_API_KEY"
    elif args.provider == "anthropic":
        api_key = args.anthropic_key
        env_var = "ANTHROPIC_API_KEY"
    else:  # openrouter
        api_key = args.openrouter_key or os.environ.get("OPENROUTER_API_KEY", "")
        env_var = "OPENROUTER_API_KEY"

    if not api_key:
        logger.error("No %s API key. Set %s.", args.provider, env_var)
        sys.exit(1)

    # --- Validate input file ---
    input_path = Path(args.input)
    if not input_path.exists():
        logger.error("Input file not found: %s", input_path)
        sys.exit(1)

    # --- Build the dated run folder: {dataset}_p1_{DDMMYYYY} ---
    run_date = datetime.now(timezone.utc).strftime("%d%m%Y")
    run_dir_name = f"{args.dataset}_p1_{run_date}"
    output_dir = Path(args.output).parent / run_dir_name
    output_dir.mkdir(parents=True, exist_ok=True)

    # keep the original filename the user asked for, just inside the new folder
    output_path = output_dir / Path(args.output).name

    # ------------------------------------------------------------------ #
    # 1. Load TableSpec
    # ------------------------------------------------------------------ #
    logger.info("=== Step 1: Loading input ===")
    from input_layer.json_loader import from_json_file

    spec = from_json_file(input_path)
    cells_to_fill = spec.cells_to_fill()
    logger.info(
        "TableSpec loaded | title=%r | entity_type=%r | shape=%s"
        " | cells_to_fill=%d | expected_tavily_calls=%d",
        spec.table_title, spec.entity_type, spec.shape,
        len(cells_to_fill), len(cells_to_fill),
    )

    # ------------------------------------------------------------------ #
    # 2. Initialise retriever
    #    P1 does NOT pre-retrieve — retrieval is cell-level inside runner.
    #    The retriever is passed to run_pipeline1() directly.
    # ------------------------------------------------------------------ #
    logger.info("=== Step 2: Initialising retriever ===")
    from web_retrieval import TavilyRetriever

    retriever = TavilyRetriever(
        api_key=args.tavily_key,
        top_k=args.top_k,
        search_depth=args.search_depth,
        cache_dir=None if args.no_cache else args.cache_dir,
        entity_type=spec.entity_type,
    )
    logger.info(
        "TavilyRetriever ready | top_k=%d | depth=%s | cache=%s",
        args.top_k, args.search_depth,
        "disabled" if args.no_cache else args.cache_dir,
    )

    # ------------------------------------------------------------------ #
    # 3. Run Pipeline 1
    # ------------------------------------------------------------------ #
    logger.info("=== Step 3: Running Pipeline 1 ===")
    from pipelines.p1_value_oriented import run_pipeline1

    started_at = datetime.now(timezone.utc)

    records, all_cell_retrievals = run_pipeline1(
        spec,
        retriever,
        llm_provider=args.provider,
        model=args.model,
        confidence_threshold=args.confidence,
        top_k_context=args.top_k,
    )

    finished_at = datetime.now(timezone.utc)

    # ------------------------------------------------------------------ #
    # 4. Assemble and write output JSON
    # ------------------------------------------------------------------ #
    logger.info("=== Step 4: Writing output ===")
    output = _build_output(
        args, spec, records, all_cell_retrievals, started_at, finished_at
    )

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False, default=str)

    logger.info("Output written → %s", output_path)

    # ------------------------------------------------------------------ #
    # 5. Output Layer — assemble, fuse (PyDI), and write table outputs   #
    # ------------------------------------------------------------------ #

    logger.info("=== Step 5: Output Layer ===")
    from output_layer import assemble, run_pydi_fusion, write_all, to_dataframe, records_to_table

    PIPELINE_LABEL = "p1_value_oriented"   # change to p1 in run_p1.py

    # --- 5a. Assemble: merge prefilled + pipeline results, apply type casting ---
    assembled_table = assemble(spec, records, pipeline=PIPELINE_LABEL)

    # --- 5b. PyDI fusion: structural cross-source validation + provenance ---
    #     For a single pipeline, PyDI annotates the table with provenance
    #     metadata and applies conflict resolution (no-op for single source,
    #     meaningful when comparing P1 vs P2 outputs in the evaluation phase).
    value_dict = records_to_table(records, spec)
    fused_df   = run_pydi_fusion({PIPELINE_LABEL: value_dict}, spec)

    logger.info(
        "PyDI fused table:\\n%s",
        fused_df.to_string(),
    )

    # --- 5c. Write all table output formats ---
    # stem = task name so output files are named consistently with the run JSON.
    stem = f"{Path(args.input).stem}_p1"
    table_paths = write_all(
        assembled_table,
        output_dir=output_path.parent,
        stem=stem,
    )

    # Log the filled table to terminal for quick inspection
    df = to_dataframe(assembled_table, use_display_names=True)
    logger.info(
        "\\n=== Filled Table ===\\n%s",
        df.to_string(),
    )

    # ------------------------------------------------------------------ #
    # What gets written to disk after adding Step 5                       #
    # ------------------------------------------------------------------ #
    #
    # Existing (unchanged):
    #   data/output/<task_name>.json          ← full provenance run JSON
    #
    # New from Output Layer:
    #   data/output/<task_name>_table.json    ← clean value table (JSON)
    #   data/output/<task_name>_table.csv     ← clean value table (CSV)
    #   data/output/<task_name>_provenance.json ← per-cell provenance
    #
    # The full run JSON already contains everything for deep debugging.
    # The _table files are what the evaluation framework consumes for
    # accuracy / fill-rate metrics against ground truth.
    # The _provenance.json is for qualitative error analysis.
    # ------------------------------------------------------------------ #

    # ------------------------------------------------------------------ #
    # 6. Terminal summary
    # ------------------------------------------------------------------ #
    s = output["run_summary"]
    logger.info(
        "\n=== Run complete ===\n"
        "  task:          %s\n"
        "  model:         %s (%s)\n"
        "  entities:      %d  |  attributes: %d\n"
        "  filled:        %d / %d cells  (fill rate %.1f%%)\n"
        "  tavily calls:  %d\n"
        "  tokens:        in=%d  out=%d\n"
        "  cost:          $%.6f\n"
        "  duration:      %.1fs\n"
        "  output:        %s",
        args.task_name,
        args.model, args.provider,
        s["n_entities"], s["n_attributes"],
        s["filled_cells"], s["filled_cells"] + s["null_cells"],
        s["fill_rate"] * 100,
        s["total_tavily_calls"],
        s["total_input_tokens"], s["total_output_tokens"],
        s["total_cost_usd"],
        output["run_info"]["duration_s"],
        output_path,
    )


if __name__ == "__main__":
    main()
