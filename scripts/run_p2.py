"""
run_p2.py

End-to-end Pipeline 2 runner: reads a JSON input file, runs Pipeline 2,
and writes a structured output JSON with full provenance for evaluation.

Usage
-----

python scripts/run_p2.py `
    --dataset           "city" `
    --input             berlin_type_i.json `
    --output            berlin_type_i_p2_run01.json `
    --task-name         "city" `
    --task-desc         "test chunk_per_source" `
    --provider          openrouter `
    --model             tencent/hy3:free `
    --chunks-per-source 3 `
    --top-k             5 `
    --confidence        0.5

Environment variables (used as fallback if --*-key flags are not passed):
    OPENAI_API_KEY
    ANTHROPIC_API_KEY
    TAVILY_API_KEY
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from dotenv import load_dotenv
import subprocess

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
logger = logging.getLogger("run_p2")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Run Pipeline 2 V2 (staged) end-to-end from a JSON input file."
    )

    # I/O — mirrors run_p2.py's convention: --dataset selects the folder under
    # data/<dataset>/, --input/--output are filenames only (not full paths).
    p.add_argument("--dataset", required=True,
                   help="Dataset folder name under data/ (e.g. 'city', 'athlete', 'product').")
    p.add_argument("--input",  required=True,
                   help="Input filename under data/<dataset>/input/ (e.g. berlin_type_i.json).")
    p.add_argument("--output", required=True,
                   help="Output filename, written under data/<dataset>/output/<dataset>_p2v2_<date>/.")

    # Run metadata
    p.add_argument("--task-name", default="p2_v2_run",
                   help="Short run identifier (e.g. cities_berlin_smoke_v2).")
    p.add_argument("--task-desc", default="",
                   help="One-sentence description of what this run tests.")
    p.add_argument("--notes",     default="",
                   help="Free-text notes attached to the output.")

    # Provider / model
    p.add_argument("--provider", default="openrouter",
                   choices=["openai", "anthropic", "openrouter"])
    p.add_argument("--model",          default="openai/gpt-oss-120b:free")
    p.add_argument("--openrouter-key", default=os.environ.get("OPENROUTER_API_KEY", ""))
    p.add_argument("--openai-key",     default=os.environ.get("OPENAI_API_KEY",     ""))
    p.add_argument("--anthropic-key",  default=os.environ.get("ANTHROPIC_API_KEY",  ""))
    p.add_argument("--exa-key",        default=os.environ.get("EXA_API_KEY",        ""))

    # Pipeline config
    p.add_argument("--top-k",           type=int,   default=5)
    p.add_argument("--confidence",      type=float, default=0.5,
                   help="Fusion confidence threshold — cells below this are null (default 0.5).")
    p.add_argument("--match-threshold", type=float, default=0.6,
                   help="Entity match confidence threshold — 'conflict' sources at or above "
                        "this confidence are dropped (default 0.6).")
    p.add_argument("--exa-type",        default="auto",
                   choices=["auto", "fast", "neural", "deep", "deep-reasoning", "instant"],
                   help="Exa search type (replaces Tavily's --search-depth). Default 'auto'.")
    p.add_argument("--chunks-per-source", type=int, default=3,
                   help="Content chunks/highlights per source (mirrors V1's --chunks-per-source; "
                        "verify this maps correctly to your ExaRetriever's contents config).")
    p.add_argument("--no-cache",        action="store_true", help="Disable retriever disk cache.")
    p.add_argument("--cache-dir",       default=".retrieval_cache")

    return p.parse_args()


# ---------------------------------------------------------------------------
# Output builder
# ---------------------------------------------------------------------------

def _build_output(
    args: argparse.Namespace,
    spec,
    retrieval_results: dict,
    records: dict,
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
      "input_layer":       serialised TableSpec (schema + entities as loaded)
      "retrieval":         per-entity Tavily results (query, docs, timing)
      "records":           per-entity EntityRecord.model_dump() with full provenance:
                             retrieval_context, prompt, fused_cells, tokens, cost
    }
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

    return {
        # ── run metadata ──────────────────────────────────────────────
        "run_info": {
            "task_name":            args.task_name,
            "task_desc":            args.task_desc,
            "dataset":              args.dataset,
            "notes":                args.notes,
            "pipeline":             "p2_record_oriented",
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
            "chunks_per_source":    args.chunks_per_source,
        },

        # ── aggregate metrics ─────────────────────────────────────────
        "run_summary": {
            "n_entities":           spec.n_entities,
            "n_attributes":         spec.n_attributes,
            "filled_cells":         total_filled,
            "null_cells":           total_cells - total_filled,
            "fill_rate":            round(fill_rate, 4),
            "total_input_tokens":   total_in,
            "total_output_tokens":  total_out,
            "total_cost_usd":       round(total_cost, 6),
        },

        # ── input layer output ────────────────────────────────────────
        # Full TableSpec as parsed from the input JSON, including prefilled
        # cells. Useful to verify the input was loaded and normalised correctly
        # before blaming the pipeline for wrong values.
        "input_layer": spec.model_dump(),

        # ── web retrieval output ──────────────────────────────────────
        # Per-entity Tavily results: the exact query sent, all retrieved
        # documents, relevance scores, and whether the result was cached.
        # Stored separately from EntityRecord so the raw retrieval evidence
        # is always available even if the chain step fails.
        "retrieval": {
            entity_name: result.model_dump()
            for entity_name, result in retrieval_results.items()
        },

        # ── pipeline 2 records ────────────────────────────────────────
        # Full EntityRecord per entity. Each record contains:
        #   retrieval_context  — formatted source docs injected into the prompt
        #   prompt             — exact prompt string sent to the LLM
        #   fused_cells        — per-attribute extraction + fusion results
        #                        with candidates, confidence, rationale, source URL
        #   llm_input_tokens / llm_output_tokens / llm_cost_usd
        #   error              — set if retrieval or chain failed
        "records": {
            name: record.model_dump()
            for name, record in records.items()
        },
    }


# ---------------------------------------------------------------------------
# Git Helper
# ---------------------------------------------------------------------------

def _git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            text=True,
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
        env_var  = "OPENAI_API_KEY"
    elif args.provider == "anthropic":
        api_key = args.anthropic_key
        env_var  = "ANTHROPIC_API_KEY"
    else:  # openrouter
        api_key = args.openrouter_key or os.environ.get("OPENROUTER_API_KEY", "")
        env_var  = "OPENROUTER_API_KEY"

    if not api_key:
        logger.error(
            "No %s API key. Set %s.",
            args.provider, env_var,
        )
        sys.exit(1)

    # --- Validate input file ---
    input_path = Path("data") / args.dataset / "input" / args.input
    schema_path = Path("data") / args.dataset / "schema.json"
    if not input_path.exists():
        logger.error("Input file not found: %s", input_path)
        sys.exit(1)
    if not schema_path.exists():
        logger.error("Schema file not found: %s", schema_path)
        sys.exit(1)

    # --- Build the dated run folder: {dataset}_p2_{DDMMYYYY} ---
    run_date = datetime.now(timezone.utc).strftime("%d%m%Y")
    run_dir_name = f"{args.dataset}_p2_{run_date}"
    output_dir = Path("data") / args.dataset / "output" / run_dir_name
    output_dir.mkdir(parents=True, exist_ok=True)

    # --- Ensure output directory exists ---
    output_path = output_dir / args.output

    # ------------------------------------------------------------------ #
    # 1. Load TableSpec from JSON input
    # ------------------------------------------------------------------ #
    logger.info("=== Step 1: Loading input ===")
    from input_layer.json_loader import from_json_file

    spec = from_json_file(input_path, schema_source=schema_path)
    logger.info(
        "TableSpec loaded | title=%r | entity_type=%r | shape=%s | cells_to_fill=%d",
        spec.table_title, spec.entity_type, spec.shape, len(spec.cells_to_fill()),
    )

    # ------------------------------------------------------------------ #
    # 2. Retrieval — run separately so we can capture the raw results
    #    for the output JSON before passing them to the pipeline.
    # ------------------------------------------------------------------ #
    logger.info("=== Step 2: Web retrieval ===")
    from web_retrieval import TavilyRetriever, retrieve_for_entities

    retriever = TavilyRetriever(
        api_key=args.tavily_key,
        top_k=args.top_k,
        search_depth=args.search_depth,
        cache_dir=None if args.no_cache else args.cache_dir,
        entity_type=spec.entity_type,
    )

    retrieval_results = retrieve_for_entities(spec, retriever)

    for entity_name, result in retrieval_results.items():
        if result.error:
            logger.warning("Retrieval error for %r: %s", entity_name, result.error)
        else:
            logger.info(
                "  %r → %d docs | query=%r | cached=%s | %.0f ms",
                entity_name, len(result.results),
                result.query, result.cached, result.retrieval_time_ms,
            )

    # ------------------------------------------------------------------ #
    # 3. Run Pipeline 2
    #    Retrieval results are cached on disk, so the retriever calls
    #    inside run_pipeline2() are served from cache at no extra cost.
    # ------------------------------------------------------------------ #
    logger.info("=== Step 3: Running Pipeline 2 ===")
    from pipelines.p2_record_oriented import run_pipeline2

    started_at = datetime.now(timezone.utc)

    records = run_pipeline2(
        spec,
        retriever,
        retrieval_results=retrieval_results,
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
        args, spec, retrieval_results, records, started_at, finished_at
    )

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False, default=str)

    logger.info("Output written → %s", output_path)

    # ------------------------------------------------------------------ #
    # 5. Output Layer — assemble, fuse (PyDI), and write table outputs   #
    # ------------------------------------------------------------------ #

    logger.info("=== Step 5: Output Layer ===")
    from output_layer import assemble, run_pydi_fusion, write_all, to_dataframe, records_to_table

    PIPELINE_LABEL = "p2_record_oriented"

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
    stem = f"{Path(args.input).stem}_p2"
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
        "  task:       %s\n"
        "  model:      %s (%s)\n"
        "  entities:   %d  |  attributes: %d\n"
        "  filled:     %d / %d cells  (fill rate %.1f%%)\n"
        "  tokens:     in=%d  out=%d\n"
        "  cost:       $%.6f\n"
        "  duration:   %.1fs\n"
        "  output:     %s",
        args.task_name,
        args.model, args.provider,
        s["n_entities"], s["n_attributes"],
        s["filled_cells"], s["filled_cells"] + s["null_cells"],
        s["fill_rate"] * 100,
        s["total_input_tokens"], s["total_output_tokens"],
        s["total_cost_usd"],
        output["run_info"]["duration_s"],
        output_path,
    )


if __name__ == "__main__":
    main()